"""Visualización de detecciones, puntuaciones y comparaciones."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detect import load_rgb_image


def _font(size: int = 18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def save_aligned_face(aligned_rgb: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(aligned_rgb).save(path, quality=95)


def annotate_gallery(
    image_paths,
    bb: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    output_dir: str | Path,
):
    """Guarda imágenes anotadas y una lámina con la galería completa."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    marked = []
    saved_paths = []

    for k, image_path in enumerate(image_paths, start=1):
        image = load_rgb_image(image_path)
        draw = ImageDraw.Draw(image)
        face_indices = np.flatnonzero(bb[:, 0].astype(int) == k)
        for j in face_indices:
            score = float(scores[j])
            if score <= threshold:
                continue
            _, x1, y1, x2, y2 = bb[j]
            box = (int(x1), int(y1), int(x2), int(y2))
            draw.rectangle(box, outline=(255, 0, 0), width=max(4, image.width // 500))
            label = f"{score:.3f}"
            draw.text(
                (box[0], max(0, box[1] - 25)),
                label,
                fill=(255, 0, 0),
                font=_font(max(18, image.width // 90)),
                stroke_width=2,
                stroke_fill=(255, 255, 255),
            )

        output_path = output_dir / f"{Path(image_path).stem}_anotada.jpg"
        image.save(output_path, quality=90)
        marked.append(image.copy())
        saved_paths.append(output_path)

    _save_gallery_sheet(marked, image_paths, output_dir / "galeria_anotada.jpg")
    return saved_paths, output_dir / "galeria_anotada.jpg"


def _save_gallery_sheet(images, image_paths, output_path: Path) -> None:
    columns = 2
    cell_width = 760
    cell_height = 510
    rows = max(1, (len(images) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)

    for index, (image, image_path) in enumerate(zip(images, image_paths)):
        image.thumbnail((cell_width - 24, cell_height - 56), Image.Resampling.LANCZOS)
        x = (index % columns) * cell_width + (cell_width - image.width) // 2
        y = (index // columns) * cell_height + 36
        sheet.paste(image, (x, y))
        draw.text(
            ((index % columns) * cell_width + 12, (index // columns) * cell_height + 8),
            Path(image_path).name,
            fill="black",
            font=_font(22),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def compose_comparison(
    enrollment_rgb: np.ndarray,
    matched_faces: list[np.ndarray],
    matched_labels: list[str],
    output_path: str | Path,
) -> None:
    """Compone el enrolamiento a la izquierda y las coincidencias a su derecha."""
    tile = 180
    margin = 20
    labels = ["Enrolamiento", *matched_labels]
    faces = [enrollment_rgb, *matched_faces]
    width = margin + len(faces) * (tile + margin)
    canvas = Image.new("RGB", (width, tile + 2 * margin + 32), "white")
    draw = ImageDraw.Draw(canvas)

    for index, (face, label) in enumerate(zip(faces, labels)):
        card = Image.fromarray(face).convert("RGB")
        card.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        x = margin + index * (tile + margin) + (tile - card.width) // 2
        y = margin + (tile - card.height) // 2
        canvas.paste(card, (x, y))
        text_box = draw.textbbox((0, 0), label, font=_font(16))
        text_width = text_box[2] - text_box[0]
        text_x = margin + index * (tile + margin) + (tile - text_width) // 2
        draw.text((text_x, tile + margin + 6), label, fill="black", font=_font(16))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=95)
