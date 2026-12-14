import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from .engine import fingerprint, fit, test_groups
from .features import ImageFeatures
from .model import MAID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "evaluate"])
    ap.add_argument("--config", type=Path, help="Training configuration (default: config.json)")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--weights", type=Path, default=Path("runs/best.pt"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, help="Evaluation JSON file")
    args = ap.parse_args()
    if args.output and args.action != "evaluate":
        ap.error("--output is only valid for evaluate")
    if args.output and args.output.suffix != ".json":
        ap.error("--output must be a .json file")
    if args.weights.suffix not in {".pt", ".pth"}:
        ap.error("--weights must be a .pt or .pth file")
    if args.action == "train":
        cfg = json.loads((args.config or Path("config.json")).read_text(encoding="utf8"))
    else:
        if args.config:
            ap.error("evaluate reads the configuration from --weights")
        saved = torch.load(args.weights, map_location="cpu", weights_only=True)
        cfg = saved["config"]
    seed = cfg["training"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not cfg["features"]["checkpoint"]:
        ap.error("A trained target checkpoint is required")
    target = Path(cfg["features"]["checkpoint"])
    if not target.is_file():
        ap.error(f"Missing target checkpoint: {target}")
    if target.resolve() == args.weights.resolve():
        ap.error("Target and detector checkpoints must have distinct paths")
    if args.action == "evaluate":
        metadata = saved.get("metadata", {})
        if "target_sha256" in metadata and metadata["target_sha256"] != fingerprint(target):
            ap.error("Target checkpoint differs from the one used for training")
    features = ImageFeatures(**cfg["features"]).to(args.device)
    model = MAID(features.channels, features.global_dim, **cfg["model"]).to(args.device)
    if args.action == "train":
        fit(features, model, args.data, cfg, args.weights, args.device)
    else:
        if metadata.get("backbones", features.weight_names) != features.weight_names:
            ap.error("Pretrained backbone versions differ from training")
        model.load_state_dict(saved["model"])
        scores = test_groups(features, model, args.data / "test",
                             cfg["training"]["micro_batch"], args.device)
        scores.update(epoch=saved["epoch"], val_accuracy=saved["val_accuracy"],
                      detector_sha256=fingerprint(args.weights))
        result = json.dumps(scores, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8") as stream:
                print(result, file=stream)
        print(result)


if __name__ == "__main__":
    main()
