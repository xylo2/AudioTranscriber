# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Utilisateur_A
"""
Extraction d'empreintes spectrales NumPy et détection stéréo bi-canal.

License: GNU General Public License v3.0 (GPL-3.0-or-later)
"""

from typing import List
import numpy as np


def is_dual_channel_dialogue(samples: np.ndarray) -> bool:
    """Détecte si deux canaux distincts portent des interlocuteurs séparés."""
    left: np.ndarray = samples[:, 0]
    right: np.ndarray = samples[:, 1]
    norm_l: float = float(np.linalg.norm(left))
    norm_r: float = float(np.linalg.norm(right))
    if norm_l < 1e-5 or norm_r < 1e-5:
        return False
    corr: float = abs(float(np.dot(left, right)) / (norm_l * norm_r))
    return corr < 0.45


def _collect_frame_spectra(
    chunk: np.ndarray, global_rms: float
) -> tuple[List[np.ndarray], List[float]]:
    """Calcule les spectres log et taux de passage par zéro sur les trames actives."""
    frame_len: int = min(2048, chunk.size)
    win: np.ndarray = np.hanning(frame_len)
    max_start: int = max(0, chunk.size - frame_len)
    n_frames: int = min(8, max(1, chunk.size // frame_len))
    starts = np.linspace(0, max_start, num=n_frames, dtype=int)
    spectra: List[np.ndarray] = []
    zcrs: List[float] = []
    for st in starts:
        frame: np.ndarray = chunk[st : st + frame_len]
        f_rms: float = float(np.sqrt(np.mean(frame ** 2)))
        if f_rms < global_rms * 0.25:
            continue
        norm_f: np.ndarray = frame / f_rms
        spec: np.ndarray = np.abs(np.fft.rfft(norm_f * win)) + 1e-8
        spectra.append(np.log(spec))
        zcrs.append(float(np.mean(np.abs(np.diff(np.signbit(norm_f))))))
    return spectra, zcrs


def extract_voice_signature(chunk: np.ndarray, sample_rate: int) -> np.ndarray | None:
    """Calcule une empreinte spectrale multi-trames (16 bandes log + ZCR)."""
    min_samples: int = max(256, sample_rate // 10)
    if chunk.size < min_samples:
        return None
    global_rms: float = float(np.sqrt(np.mean(chunk ** 2)))
    if global_rms < 1e-4:
        return None
    spectra, zcrs = _collect_frame_spectra(chunk, global_rms)
    if not spectra:
        return None
    mean_log_spec: np.ndarray = np.mean(np.vstack(spectra), axis=0)
    bins: np.ndarray = np.array_split(mean_log_spec[: min(256, mean_log_spec.size)], 16)
    band_means: np.ndarray = np.array([float(np.mean(b)) for b in bins], dtype=np.float32)
    feat: np.ndarray = np.append(band_means, np.float32(float(np.mean(zcrs)) * 10.0))
    norm: float = float(np.linalg.norm(feat))
    return (feat / norm) if norm > 1e-8 else None
