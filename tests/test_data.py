import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from maid.data import loader


class DataTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = torch.full((2, 3, 32, 32), 0.500001)
        self.y = torch.tensor([0, 1])

    def save(self):
        torch.save({"images": self.x, "labels": self.y}, self.root / "samples.pt")

    def test_float_precision(self):
        self.save()
        x, y = next(iter(loader(self.root, 2)))
        self.assertTrue(torch.equal(x, self.x))
        self.assertTrue(torch.equal(y, self.y))

    def test_invalid_pixels(self):
        for value in [float("nan"), -0.01, 1.1]:
            self.x[0, 0, 0, 0] = value
            self.save()
            with self.assertRaises(ValueError):
                loader(self.root, 2)

    def test_invalid_labels(self):
        self.y[1] = 3
        self.save()
        with self.assertRaises(ValueError):
            loader(self.root, 2)

    def test_ambiguous_sources(self):
        self.save()
        (self.root / "0_normal").mkdir()
        with self.assertRaises(ValueError):
            loader(self.root, 2)

    def test_wrong_image_size(self):
        for label in ("0_normal", "1_adversarial"):
            directory = self.root / label
            directory.mkdir()
            Image.new("RGB", (64, 64)).save(directory / "input.png")
        with self.assertRaisesRegex(ValueError, "32x32"):
            next(iter(loader(self.root, 2)))
