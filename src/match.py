"""Comparación coseno entre el enrolamiento y las caras de la galería."""

import numpy as np


def compute_scores(embeddings: np.ndarray, enrollment: np.ndarray) -> np.ndarray:
    """Calcula Y @ X, verificando el tamaño y manteniendo scores coseno."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    enrollment = np.asarray(enrollment, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[1] != 512:
        raise ValueError("Y debe tener forma (N, 512).")
    if enrollment.shape != (512,):
        raise ValueError("X debe tener forma (512,).")
    if embeddings.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    return embeddings @ enrollment


def matching_indices(scores: np.ndarray, threshold: float = 0.45) -> np.ndarray:
    """Índices j para los que score[j] supera estrictamente el umbral."""
    return np.flatnonzero(np.asarray(scores) > threshold)
