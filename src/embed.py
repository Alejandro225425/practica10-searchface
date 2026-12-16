"""Carga de AdaFace y extracción de embeddings faciales alineados."""

from pathlib import Path
import importlib.util

import cv2
import numpy as np


_TEMPLATE_112 = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def load_adaface_model(
    checkpoint_path: str | Path,
    adaface_repo: str | Path,
    device: str | None = None,
):
    """Carga IR-50 del repositorio oficial mk-minchul/AdaFace."""
    import torch

    repo_path = Path(adaface_repo)
    network_path = repo_path / "net.py"
    checkpoint_path = Path(checkpoint_path)
    if not network_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {network_path}; clone mk-minchul/AdaFace."
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {checkpoint_path}; descargue el checkpoint IR-50 "
            "oficial desde el enlace documentado en README.md."
        )

    spec = importlib.util.spec_from_file_location(
        "official_adaface_net", network_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo importar la arquitectura {network_path}.")
    net = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(net)

    selected_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    model = net.build_model("ir_50")
    checkpoint = torch.load(
        checkpoint_path, map_location=selected_device, weights_only=False
    )
    state_dict = checkpoint.get("state_dict", checkpoint)
    model_state = {
        key[len("model."):]: value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }
    if not model_state:
        model_state = state_dict
    model.load_state_dict(model_state, strict=True)
    model.to(selected_device)
    model.eval()
    return model, selected_device


def align_face(image, bbox, landmarks, output_size: int = 112) -> np.ndarray:
    """Alinea cinco puntos faciales MTCNN al estándar AdaFace de 112x112 RGB."""
    if landmarks is None:
        raise ValueError("Se requieren los cinco landmarks de MTCNN para alinear.")
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("Los landmarks deben tener forma (5, 2) y ser finitos.")

    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(x2)), min(height, int(y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("La caja facial está vacía tras limitarla a la imagen.")

    scale = output_size / 112.0
    target = _TEMPLATE_112 * scale
    transform, _ = cv2.estimateAffinePartial2D(
        points, target, method=cv2.LMEDS
    )
    if transform is None:
        raise RuntimeError("No fue posible estimar la transformación de alineamiento.")

    return cv2.warpAffine(
        rgb,
        transform,
        (output_size, output_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def image_to_adaface_tensor(aligned_rgb: np.ndarray, device: str):
    """Convierte RGB a BGR y normaliza según la inferencia oficial de AdaFace."""
    import torch

    if aligned_rgb.shape != (112, 112, 3):
        raise ValueError(
            f"Se esperaba una imagen alineada 112x112x3; llegó {aligned_rgb.shape}."
        )
    bgr = np.ascontiguousarray(aligned_rgb[:, :, ::-1], dtype=np.float32)
    normalized = (bgr / 255.0 - 0.5) / 0.5
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)
    return tensor.to(device=device, dtype=torch.float32)


def embed_face(model, image, bbox, landmarks, device: str) -> np.ndarray:
    """Obtiene el embedding L2-normalizado de una cara."""
    import torch
    import torch.nn.functional as functional

    aligned_rgb = align_face(image, bbox, landmarks)
    tensor = image_to_adaface_tensor(aligned_rgb, device)
    with torch.inference_mode():
        embedding, _ = model(tensor)
        embedding = functional.normalize(embedding, p=2, dim=1)
    return embedding[0].detach().cpu().numpy().astype(np.float32)
