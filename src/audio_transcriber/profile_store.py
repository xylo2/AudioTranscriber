# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Utilisateur_A
"""
Persistance atomique et désérialisation JSON des empreintes vocales.

License: GNU General Public License v3.0 (GPL-3.0-or-later)
"""

import json
import os
import tempfile
from typing import Any, Dict, List, Tuple
import numpy as np


def save_speaker_profiles(
    target_path: str,
    labels: List[str],
    centroids: List[np.ndarray],
    counts: List[int],
) -> str:
    """Sauvegarde atomiquement les empreintes vocales au format JSON local."""
    clean_target: str = target_path.strip()
    if not clean_target:
        raise ValueError("Aucun chemin de sauvegarde des profils défini.")
    abs_target: str = os.path.abspath(clean_target)
    parent: str = os.path.dirname(abs_target) or "."
    os.makedirs(parent, exist_ok=True)
    entries: List[Dict[str, Any]] = [
        {"label": lbl, "count": int(cnt), "centroid": [round(float(x), 6) for x in vec.tolist()]}
        for lbl, vec, cnt in zip(labels, centroids, counts)
    ]
    payload: Dict[str, Any] = {"version": 2, "profiles": entries}
    fd, tmp_path = tempfile.mkstemp(prefix=".voices_", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, abs_target)
    except Exception:
        if os.path.isfile(tmp_path):
            os.remove(tmp_path)
        raise
    return abs_target


def load_speaker_profiles(
    target_path: str,
) -> Tuple[List[str], List[np.ndarray], List[int]]:
    """Charge et valide les empreintes vocales depuis un fichier JSON."""
    clean_target: str = target_path.strip()
    if not clean_target or not os.path.isfile(clean_target):
        return [], [], []
    try:
        with open(clean_target, "r", encoding="utf-8") as fh:
            data: Any = json.load(fh)
    except (OSError, ValueError):
        return [], [], []
    raw_list: Any = data.get("profiles", []) if isinstance(data, dict) else []
    labels: List[str] = []
    centroids: List[np.ndarray] = []
    counts: List[int] = []
    for item in raw_list:
        parsed = _parse_profile_entry(item, labels)
        if parsed is not None:
            lbl, unit_vec, cnt = parsed
            labels.append(lbl)
            centroids.append(unit_vec)
            counts.append(cnt)
    return labels, centroids, counts


def _parse_profile_entry(
    item: Any, existing_labels: List[str]
) -> Tuple[str, np.ndarray, int] | None:
    """Valide une entrée de profil vocal et normalise son centroïde."""
    if not isinstance(item, dict):
        return None
    lbl: str = str(item.get("label", "")).strip()
    raw_vec: Any = item.get("centroid", [])
    if not lbl or lbl in existing_labels or not isinstance(raw_vec, list) or not raw_vec:
        return None
    try:
        vec = np.array([float(v) for v in raw_vec], dtype=np.float32)
    except (TypeError, ValueError):
        return None
    norm: float = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm <= 1e-8:
        return None
    return lbl, vec / norm, max(1, int(item.get("count", 1)))
