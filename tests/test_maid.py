import json
import unittest
from unittest.mock import patch
from maid.__main__ import main
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image
import torch
from maid.model import MAID
from maid.features import ImageFeatures, target_network
from maid.engine import fingerprint, fit, test_groups as evaluate_groups


class PipelineTest(unittest.TestCase):
    def test_pipeline(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        cfg = json.loads(Path("config.json").read_text())
        cfg["training"].update(epochs=1, batch_size=3, micro_batch=2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target.pt"
            torch.save(target_network(None).state_dict(), target)
            cfg["features"].update(checkpoint=str(target), backbones=["resnet18"])
            features = ImageFeatures(**cfg["features"], pretrained=False)
            model = MAID(features.channels, features.global_dim, **cfg["model"])
            x = torch.rand(2, 3, 32, 32)
            logits, weights = model(*features(x))
            self.assertEqual(logits.shape, (2,))
            self.assertEqual(weights.shape, (2, 4, 4))
            torch.testing.assert_close(weights.sum(-1), torch.ones(2, 4))
            for split in ("train", "val", "test/a", "test/b"):
                for k, label in enumerate(["0_normal", "1_adversarial"]):
                    folder = root / split / label
                    folder.mkdir(parents=True)
                    for j in range(2):
                        Image.new("RGB", (32, 32), (k*200, j*100, 20)).save(folder / f"{j}.png")
            path = root / "best.pt"
            before = model.classifier.weight.detach().clone()
            fit(features, model, root, cfg, path, "cpu")
            self.assertFalse(torch.equal(before, model.classifier.weight))
            saved = torch.load(path, weights_only=True)
            model.load_state_dict(saved["model"])
            report = json.loads(path.with_suffix(".history.json").read_text())
            self.assertEqual(report["metadata"]["target_sha256"], fingerprint(target))
            self.assertEqual(report["history"][0]["val_accuracy"], saved["val_accuracy"])
            self.assertTrue(all(p.grad is None for p in features.parameters()))
            scores = evaluate_groups(features, model, root / "test", 2, "cpu")
            self.assertEqual(set(scores["accuracy"]), {"a", "b"})
            self.assertEqual(scores["macro_accuracy"], sum(scores["accuracy"].values())/2)

            output = root / "scores.json"
            argv = ["maid", "evaluate", "--data", str(root), "--weights", str(path),
                    "--device", "cpu", "--output", str(output)]
            with patch("sys.argv", argv), patch("maid.__main__.ImageFeatures",
                                                return_value=features), patch("sys.stdout"):
                main()
            self.assertEqual(json.loads(output.read_text())["accuracy"], scores["accuracy"])
            target.write_bytes(b"changed")
            with patch("sys.argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit):
                main()
