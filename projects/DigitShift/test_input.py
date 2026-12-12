import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from digitshift import load_image


class InputTests(unittest.TestCase):
    def test_numeric_matrix_keeps_fractional_intensities(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.json"
            path.write_text(json.dumps([[2.5] * 8] * 8), encoding="utf-8")
            np.testing.assert_array_equal(load_image(path), np.full((8, 8), 2.5))

    def test_invalid_pixel_types_and_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.json"
            for value in [True, "12", None, float("nan"), float("inf"), 17, -1]:
                with self.subTest(value=value):
                    path.write_text(json.dumps([[value] * 8] * 8), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_image(path)

    def test_ragged_and_flat_images_are_not_reshaped(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.json"
            for image in [[0] * 64, [[0] * 8] * 7 + [[0] * 7]]:
                with self.subTest(image=image):
                    path.write_text(json.dumps(image), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_image(path)


class CommandArguments(unittest.TestCase):
    def test_evaluation_does_not_silently_ignore_image(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from unittest.mock import patch
        from digitshift import main

        message = StringIO()
        with patch("sys.argv", ["digitshift.py", "evaluate", "--image", "example.json"]), redirect_stderr(message):
            with self.assertRaises(SystemExit) as exc:
                main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("only supported by predict", message.getvalue())


class ImageFileBoundaries(unittest.TestCase):
    def test_oversized_or_deeply_nested_files_fail_with_a_clear_message(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.json"
            for value, message in ((" " * 65537, "64 KiB"), ("[" * 2500, "UTF-8 JSON image")):
                with self.subTest(message=message):
                    path.write_text(value, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_image(path)

    def test_utf8_bom_is_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "image.json"
            path.write_text(json.dumps([[1] * 8] * 8), encoding="utf-8-sig")
            np.testing.assert_array_equal(load_image(path), np.ones((8, 8)))

    def test_shifted_prediction_respects_view_order_and_normalization(self):
        from digitshift import predict_views

        class PositionModel:
            def predict(self, rows):
                np.testing.assert_equal(rows.max(axis=1), np.ones(5))
                return rows.argmax(axis=1)

        sample = np.zeros((8, 8))
        sample[3, 3] = 16
        self.assertEqual(predict_views(PositionModel(), sample), {
            "clean": 27, "left": 26, "right": 28, "up": 19, "down": 35,
        })
