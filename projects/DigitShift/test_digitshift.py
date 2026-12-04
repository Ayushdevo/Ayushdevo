import unittest
import numpy as np
from digitshift import OFFSETS, shift, split

class ExperimentTests(unittest.TestCase):
    def test_split_excludes_shared_originals(self):
        images, _, train, dev, test = split()
        indices = np.concatenate((train, dev, test))
        np.testing.assert_array_equal(np.sort(indices), np.arange(len(images)))

    def test_translation_direction_and_padding(self):
        images = np.zeros((1, 8, 8))
        images[0, 3, 4] = 1
        for dy, dx in OFFSETS.values():
            translated = shift(images, dy, dx)
            self.assertEqual(translated.sum(), 1)
            self.assertEqual(translated[0, 3+dy, 4+dx], 1)
        images[:] = 0
        images[0, 0, 0] = 1
        self.assertEqual(shift(images, 0, -1).sum(), 0)

if __name__ == "__main__":
    unittest.main()
