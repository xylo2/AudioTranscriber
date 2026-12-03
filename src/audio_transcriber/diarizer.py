# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Utilisateur_A
"""
Diarisation légère hors-ligne (stéréo + empreinte vocale spectrale NumPy).

License: GNU General Public License v3.0 (GPL-3.0-or-later)
"""

import os
from typing import Dict, List, Optional, Set
import numpy as np
from audio_transcriber.audio_loader import AudioSignalLoader
from audio_transcriber.models import TranscriptSegment
from audio_transcriber.profile_store import (
    load_speaker_profiles,
    save_speaker_profiles,
)
from audio_transcriber.voice_features import (
    extract_voice_signature,
    is_dual_channel_dialogue,
)


class SpeakerDiarizer:
    """Attribue et persiste les profils vocaux d'un fichier à l'autre."""

    def __init__(
        self,
        max_speakers: int = 6,
        similarity_threshold: float = 0.82,
        speaker_prefix: str = "Interlocuteur",
        profiles_path: str = "",
    ) -> None:
        """Initialise le diarizer et charge les profils JSON s'ils existent."""
        self.max_speakers: int = max(1, int(max_speakers))
        self.similarity_threshold: float = float(similarity_threshold)
        self.speaker_prefix: str = speaker_prefix.strip() or "Interlocuteur"
        self.profiles_path: str = profiles_path.strip()
        self._labels: List[str] = []
        self._centroids: List[np.ndarray] = []
        self._counts: List[int] = []
        if self.profiles_path and os.path.isfile(self.profiles_path):
            self.load_profiles(self.profiles_path)

    def clear_profiles(self) -> None:
        """Réinitialise tous les profils vocaux en mémoire."""
        self._labels.clear()
        self._centroids.clear()
        self._counts.clear()

    def rename_speaker(self, old_label: str, new_label: str) -> bool:
        """Renomme un profil vocal existant (ex. Interlocuteur_1 -> Alice)."""
        clean_new: str = new_label.strip()
        if not clean_new or old_label not in self._labels:
            return False
        if clean_new != old_label and clean_new in self._labels:
            return False
        idx: int = self._labels.index(old_label)
        self._labels[idx] = clean_new
        if self.profiles_path:
            self.save_profiles(self.profiles_path)
        return True

    def save_profiles(self, file_path: Optional[str] = None) -> str:
        """Sauvegarde atomiquement les empreintes vocales au format JSON local."""
        target: str = (file_path or self.profiles_path).strip()
        return save_speaker_profiles(target, self._labels, self._centroids, self._counts)

    def load_profiles(self, file_path: Optional[str] = None) -> int:
        """Charge les empreintes vocales depuis un fichier JSON existant."""
        target: str = (file_path or self.profiles_path).strip()
        labels, centroids, counts = load_speaker_profiles(target)
        self._labels = labels
        self._centroids = centroids
        self._counts = counts
        return len(self._labels)
    def assign_speakers(
        self, file_path: str, segments: List[TranscriptSegment]
    ) -> List[str]:
        """Renseigne seg.speaker en place et retourne la liste ordonnée des voix."""
        if not segments:
            return []
        if not self.profiles_path:
            self.clear_profiles()
        samples, sample_rate = AudioSignalLoader.load_audio(file_path)
        if samples.size == 0 or sample_rate <= 0:
            default_lbl: str = self._next_speaker_label()
            for seg in segments:
                seg.speaker = default_lbl
            return [default_lbl]

        _, n_channels = samples.shape
        if self.max_speakers >= 2 and n_channels >= 2 and self._is_dual_channel_dialogue(samples):
            speakers = self._assign_by_stereo_channels(samples, sample_rate, segments)
        else:
            speakers = self._assign_by_vocal_embedding(samples.mean(axis=1), sample_rate, segments)

        if self.profiles_path and self._labels:
            self.save_profiles(self.profiles_path)
        return speakers

    def _next_speaker_label(self, reserved: Optional[Set[str]] = None) -> str:
        """Génère le prochain libellé libre (ex. Interlocuteur_1)."""
        idx: int = len(self._labels) + 1
        blocked: Set[str] = set(self._labels) | (reserved or set())
        candidate: str = f"{self.speaker_prefix}_{idx}"
        while candidate in blocked:
            idx += 1
            candidate = f"{self.speaker_prefix}_{idx}"
        return candidate

    def _find_best_centroid(
        self, emb: np.ndarray, pool_limit: int, blocked: Set[str]
    ) -> tuple[int, float]:
        """Recherche l'indice et la similarité du centroïde le plus proche."""
        best_idx: int = -1
        best_sim: float = -1.0
        for idx, center in enumerate(self._centroids[:pool_limit]):
            if self._labels[idx] in blocked or center.shape != emb.shape:
                continue
            sim: float = float(np.dot(emb, center))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        return best_idx, best_sim

    def _match_or_register_embedding(
        self,
        emb: np.ndarray,
        max_match_pool: Optional[int] = None,
        excluded_labels: Optional[Set[str]] = None,
    ) -> str:
        """Associe une empreinte à un centroïde proche ou crée un nouveau profil."""
        pool_limit: int = len(self._centroids) if max_match_pool is None else max_match_pool
        blocked: Set[str] = excluded_labels or set()
        best_idx, best_sim = self._find_best_centroid(emb, pool_limit, blocked)
        if best_idx >= 0 and best_sim >= self.similarity_threshold:
            n: int = self._counts[best_idx]
            updated: np.ndarray = (self._centroids[best_idx] * n + emb) / float(n + 1)
            self._centroids[best_idx] = updated / (float(np.linalg.norm(updated)) or 1.0)
            self._counts[best_idx] = n + 1
            return self._labels[best_idx]
        if len(self._centroids) < self.max_speakers:
            lbl: str = self._next_speaker_label(reserved=blocked)
            self._labels.append(lbl)
            self._centroids.append(emb)
            self._counts.append(1)
            return lbl
        if best_idx >= 0:
            return self._labels[best_idx]
        fallback = next((lbl for lbl in self._labels if lbl not in blocked), None)
        return fallback if fallback is not None else self._next_speaker_label(reserved=blocked)
    @staticmethod
    def _is_dual_channel_dialogue(samples: np.ndarray) -> bool:
        """Détecte si deux canaux distincts portent des interlocuteurs séparés."""
        return is_dual_channel_dialogue(samples)

    @staticmethod
    def _extract_voice_signature(chunk: np.ndarray, sample_rate: int) -> np.ndarray | None:
        """Calcule une empreinte spectrale multi-trames (16 bandes log + ZCR)."""
        return extract_voice_signature(chunk, sample_rate)

    def _resolve_channel_labels(
        self, channel_chunks: Dict[int, List[np.ndarray]], sample_rate: int, existing_count: int
    ) -> Dict[int, str]:
        """Associe un libellé de locuteur à chaque canal stéréo actif."""
        channel_labels: Dict[int, str] = {}
        for ch_idx in (0, 1):
            if not channel_chunks[ch_idx]:
                continue
            other_labels: Set[str] = set(channel_labels.values())
            emb = self._extract_voice_signature(np.concatenate(channel_chunks[ch_idx]), sample_rate)
            if emb is not None:
                channel_labels[ch_idx] = self._match_or_register_embedding(
                    emb, max_match_pool=existing_count, excluded_labels=other_labels
                )
            else:
                channel_labels[ch_idx] = self._next_speaker_label(reserved=other_labels)
        return channel_labels

    def _assign_by_stereo_channels(
        self, samples: np.ndarray, sample_rate: int, segments: List[TranscriptSegment]
    ) -> List[str]:
        """Attribue les locuteurs selon le canal stéréo dominant (gauche/droite)."""
        seen: List[str] = []
        total_len, _ = samples.shape
        existing_count: int = len(self._centroids)
        seg_channels: List[int] = []
        channel_chunks: Dict[int, List[np.ndarray]] = {0: [], 1: []}
        for seg in segments:
            i0: int = max(0, min(total_len, int(seg.start * sample_rate)))
            i1: int = max(i0 + 1, min(total_len, int(seg.end * sample_rate)))
            chunk: np.ndarray = samples[i0:i1]
            ch_idx: int = 0 if float(np.mean(chunk[:, 0] ** 2)) >= float(np.mean(chunk[:, 1] ** 2)) else 1
            seg_channels.append(ch_idx)
            channel_chunks[ch_idx].append(chunk[:, ch_idx])
        channel_labels = self._resolve_channel_labels(channel_chunks, sample_rate, existing_count)
        for seg, ch_idx in zip(segments, seg_channels):
            lbl: str = channel_labels[ch_idx]
            seg.speaker = lbl
            if lbl not in seen:
                seen.append(lbl)
        return seen

    def _assign_by_vocal_embedding(
        self, mono: np.ndarray, sample_rate: int, segments: List[TranscriptSegment]
    ) -> List[str]:
        """Attribue les locuteurs en mono par comparaison des empreintes spectrales."""
        speakers_order: List[str] = []
        total_len: int = mono.size
        for seg in segments:
            i0: int = max(0, min(total_len, int(seg.start * sample_rate)))
            i1: int = max(i0 + 1, min(total_len, int(seg.end * sample_rate)))
            emb = self._extract_voice_signature(mono[i0:i1], sample_rate)
            if emb is None:
                lbl: str = speakers_order[-1] if speakers_order else self._next_speaker_label()
            else:
                lbl = self._match_or_register_embedding(emb)
            seg.speaker = lbl
            if lbl not in speakers_order:
                speakers_order.append(lbl)
        return speakers_order
