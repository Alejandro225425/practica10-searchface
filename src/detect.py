"""Detección de caras y manejo de cajas mediante MTCNN."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_rgb_image(path: str | Path) -> Image.Image:
    """Carga una imagen como PIL RGB y corrige su orientación EXIF."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def create_mtcnn(device: str | None = None, min_face_size: int = 20):
    """Crea un MTCNN de facenet-pytorch que conserva todas las detecciones."""
    import torch
    from facenet_pytorch import MTCNN

    selected_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    return MTCNN(
        image_size=112,
        margin=0,
        min_face_size=min_face_size,
        keep_all=True,
        device=torch.device(selected_device),
        post_process=False,
    )


def clip_bbox(bbox, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Redondea y limita una caja a los límites de la imagen."""
    x1, y1, x2, y2 = (float(value) for value in bbox)
    left = max(0, min(width, int(np.floor(x1))))
    top = max(0, min(height, int(np.floor(y1))))
    right = max(0, min(width, int(np.ceil(x2))))
    bottom = max(0, min(height, int(np.ceil(y2))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def detect_faces(mtcnn, image: Image.Image) -> list[dict]:
    """Detecta caras; una imagen sin resultados produce una lista vacía."""
    boxes, probabilities, landmarks = mtcnn.detect(image, landmarks=True)
    if boxes is None or probabilities is None or landmarks is None:
        return []

    width, height = image.size
    detections = []
    for bbox, probability, points in zip(boxes, probabilities, landmarks):
        if bbox is None or probability is None or points is None:
            continue
        clipped = clip_bbox(bbox, width, height)
        if clipped is None:
            continue
        points = np.asarray(points, dtype=np.float32)
        if points.shape != (5, 2) or not np.isfinite(points).all():
            continue
        detections.append({
            "bbox": clipped,
            "probability": float(probability),
            "landmarks": points,
        })

    return sorted(detections, key=lambda item: (item["bbox"][0], item["bbox"][1]))


def largest_face(detections: list[dict]) -> dict:
    """Selecciona la mayor cara, estrategia determinista ante varias detecciones."""
    if not detections:
        raise ValueError("MTCNN no detectó ninguna cara en la imagen.")
    return max(
        detections,
        key=lambda item: (
            (item["bbox"][2] - item["bbox"][0])
            * (item["bbox"][3] - item["bbox"][1])
        ),
    )


def detect_gallery(mtcnn, image_paths: list[str | Path]):
    """Detecta la galería y devuelve BB, landmarks paralelos y conteos por imagen."""
    rows = []
    all_landmarks = []
    per_image_counts = {}

    for k, image_path in enumerate(image_paths, start=1):
        image = load_rgb_image(image_path)
        detections = detect_faces(mtcnn, image)
        per_image_counts[k] = len(detections)
        for detection in detections:
            rows.append([k, *detection["bbox"]])
            all_landmarks.append(detection["landmarks"])

    bb = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
    landmark_array = np.asarray(all_landmarks, dtype=np.float32).reshape(-1, 5, 2)
    return bb, landmark_array, per_image_counts
