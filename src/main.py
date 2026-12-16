"""Pipeline de búsqueda facial: MTCNN + AdaFace IR-50."""

import argparse
import csv
import random
from pathlib import Path

import numpy as np

from .detect import create_mtcnn, detect_faces, detect_gallery, largest_face, load_rgb_image
from .embed import align_face, embed_face, load_adaface_model
from .match import compute_scores, matching_indices
from .viz import annotate_gallery, compose_comparison, save_aligned_face


THRESHOLDS = (0.35, 0.45, 0.55)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline(
    data_dir: str | Path = "data",
    output_dir: str | Path = "results",
    checkpoint_path: str | Path = "pretrained/adaface_ir50_ms1mv2.ckpt",
    adaface_repo: str | Path = "third_party/AdaFace",
    device: str | None = None,
    threshold: float = 0.45,
):
    """Ejecuta la detección, extracción, matching y generación de resultados."""
    random.seed(17)
    np.random.seed(17)

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    enrollment_path = data_dir / "loreto.jpg"
    if not enrollment_path.is_file():
        raise FileNotFoundError(f"No se encontró la imagen de enrolamiento: {enrollment_path}")

    gallery_dir = data_dir / "fotos"
    image_paths = sorted(
        path for path in gallery_dir.iterdir()
        if path.is_file() and path.suffix == ".jpg" and not path.name.startswith(".")
    )
    if not image_paths:
        raise FileNotFoundError(f"No se encontraron imágenes .jpg en {gallery_dir}.")

    mtcnn = create_mtcnn(device=device)
    model, model_device = load_adaface_model(
        checkpoint_path, adaface_repo, device=device
    )

    enrollment_image = load_rgb_image(enrollment_path)
    enrollment_detection = largest_face(detect_faces(mtcnn, enrollment_image))
    enrollment_aligned = align_face(
        enrollment_image,
        enrollment_detection["bbox"],
        enrollment_detection["landmarks"],
    )
    X = embed_face(
        model,
        enrollment_image,
        enrollment_detection["bbox"],
        enrollment_detection["landmarks"],
        model_device,
    )

    BB, gallery_landmarks, per_image_counts = detect_gallery(mtcnn, image_paths)
    embedding_rows = []
    aligned_faces = []
    for row, landmarks in zip(BB, gallery_landmarks):
        k = int(row[0])
        image = load_rgb_image(image_paths[k - 1])
        bbox = tuple(int(value) for value in row[1:])
        aligned = align_face(image, bbox, landmarks)
        aligned_faces.append(aligned)
        embedding_rows.append(embed_face(model, image, bbox, landmarks, model_device))

    Y = (
        np.stack(embedding_rows).astype(np.float32)
        if embedding_rows
        else np.empty((0, 512), dtype=np.float32)
    )
    scores = compute_scores(Y, X)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_aligned_face(enrollment_aligned, output_dir / "enrollment_face.jpg")
    _write_csv(
        output_dir / "bb.csv",
        ["j", "k", "x1", "y1", "x2", "y2"],
        [
            {
                "j": j,
                "k": int(row[0]),
                "x1": int(row[1]),
                "y1": int(row[2]),
                "x2": int(row[3]),
                "y2": int(row[4]),
            }
            for j, row in enumerate(BB)
        ],
    )
    score_rows = []
    for j, (row, score) in enumerate(zip(BB, scores)):
        score_rows.append({
            "j": j,
            "k": int(row[0]),
            "x1": int(row[1]),
            "y1": int(row[2]),
            "x2": int(row[3]),
            "y2": int(row[4]),
            "score": f"{float(score):.8f}",
        })
    _write_csv(
        output_dir / "scores.csv",
        ["j", "k", "x1", "y1", "x2", "y2", "score"],
        score_rows,
    )
    _write_csv(
        output_dir / "scores_matrix.csv",
        ["j", "k", "score"],
        [{"j": row["j"], "k": row["k"], "score": row["score"]} for row in score_rows],
    )

    threshold_rows = []
    for value in THRESHOLDS:
        indices = matching_indices(scores, value)
        threshold_rows.append({
            "threshold": f"{value:.2f}",
            "matches": len(indices),
            "face_indices_j": ";".join(str(int(j)) for j in indices),
        })
    _write_csv(
        output_dir / "thresholds.csv",
        ["threshold", "matches", "face_indices_j"],
        threshold_rows,
    )

    matched_indices = matching_indices(scores, threshold)
    annotated_paths, gallery_sheet = annotate_gallery(
        image_paths, BB, scores, threshold, output_dir / "gallery_marked"
    )
    compose_comparison(
        enrollment_aligned,
        [aligned_faces[j] for j in matched_indices],
        [f"img {int(BB[j, 0])}, j={int(j)}, {scores[j]:.3f}" for j in matched_indices],
        output_dir / "comparacion.jpg",
    )

    print(f"Dispositivo: {model_device}")
    print(f"Imágenes de galería: {len(image_paths)}")
    for k, count in per_image_counts.items():
        print(f"  {image_paths[k - 1].name}: {count} cara(s)")
    print(f"BB: {BB.shape}; X: {X.shape}; Y: {Y.shape}; scores: {scores.shape}")
    print(f"Coincidencias con umbral > {threshold:.2f}: {len(matched_indices)}")
    for j in matched_indices:
        print(f"  j={j}, k={int(BB[j, 0])}, bbox={BB[j, 1:].astype(int).tolist()}, "
              f"score={scores[j]:.6f}")
    print(f"Imágenes anotadas: {len(annotated_paths)}")
    print(f"Lámina: {gallery_sheet}")
    print(f"Comparación: {output_dir / 'comparacion.jpg'}")

    return {
        "image_paths": image_paths,
        "enrollment_image": enrollment_image,
        "enrollment_detection": enrollment_detection,
        "enrollment_aligned": enrollment_aligned,
        "X": X,
        "BB": BB,
        "gallery_landmarks": gallery_landmarks,
        "Y": Y,
        "scores": scores,
        "per_image_counts": per_image_counts,
        "matched_indices": matched_indices,
        "aligned_faces": aligned_faces,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--checkpoint", default="pretrained/adaface_ir50_ms1mv2.ckpt")
    parser.add_argument("--adaface-repo", default="third_party/AdaFace")
    parser.add_argument("--device", default=None, help="Por ejemplo: cpu o cuda:0")
    parser.add_argument("--threshold", type=float, default=0.45)
    arguments = parser.parse_args()
    run_pipeline(
        data_dir=arguments.data_dir,
        output_dir=arguments.output_dir,
        checkpoint_path=arguments.checkpoint,
        adaface_repo=arguments.adaface_repo,
        device=arguments.device,
        threshold=arguments.threshold,
    )


if __name__ == "__main__":
    main()
