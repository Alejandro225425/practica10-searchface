import unittest

import numpy as np
from PIL import Image

from src.detect import clip_bbox, detect_faces
from src.match import compute_scores, matching_indices


class _NoDetectionMTCNN:
    def detect(self, image, landmarks=False):
        return None, None, None


class PipelineHelperTests(unittest.TestCase):
    def test_bbox_is_clipped_and_empty_boxes_are_rejected(self):
        self.assertEqual(clip_bbox((-5.2, 2.4, 25.1, 18.1), 20, 15), (0, 2, 20, 15))
        self.assertIsNone(clip_bbox((4, 4, 3, 5), 20, 15))

    def test_no_mtcnn_detections_returns_an_empty_list(self):
        image = Image.new("RGB", (20, 20))
        self.assertEqual(detect_faces(_NoDetectionMTCNN(), image), [])

    def test_empty_gallery_and_strict_threshold(self):
        self.assertEqual(compute_scores(np.empty((0, 512)), np.ones(512)).shape, (0,))
        self.assertEqual(matching_indices(np.asarray([0.35, 0.45, 0.46]), 0.45).tolist(), [2])

    def test_invalid_embedding_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            compute_scores(np.ones((2, 128)), np.ones(512))


if __name__ == "__main__":
    unittest.main()
