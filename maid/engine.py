import hashlib
import json
import platform
from pathlib import Path

import torchvision
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from .data import loader


def train_epoch(features, model, batches, optimizer, micro, device):
    features.eval()
    model.train()
    loss_sum = count = 0
    for images, labels in batches:
        optimizer.zero_grad(set_to_none=True)
        for x, y in zip(images.split(micro), labels.split(micro)):
            logits, _ = model(*features(x.to(device)))
            loss = bce(logits, y.to(device).float(), reduction="sum")
            (loss / len(labels)).backward()
            loss_sum += loss.item()
            count += len(y)
        optimizer.step()
    return loss_sum / count


@torch.no_grad()
def evaluate(features, model, batches, device):
    features.eval()
    model.eval()
    correct = count = 0
    for x, y in batches:
        logits, _ = model(*features(x.to(device)))
        correct += ((logits >= 0).cpu() == y).sum().item()
        count += len(y)
    return correct / count


def fingerprint(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit(features, model, root, cfg, path, device):
    t = cfg["training"]
    for key in ("batch_size", "micro_batch", "epochs"):
        if type(t[key]) is not int or t[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 < t["lr"] < float("inf"):
        raise ValueError("lr must be finite and positive")
    train = loader(root / "train", t["batch_size"], True)
    val = loader(root / "val", t["micro_batch"])
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "device": str(device),
        "target_sha256": fingerprint(cfg["features"]["checkpoint"]),
        "backbones": features.weight_names,
        "train_size": len(train.dataset), "val_size": len(val.dataset),
    }
    history = []
    best = -1
    for epoch in range(t["epochs"]):
        loss = train_epoch(features, model, train, opt, t["micro_batch"], device)
        acc = evaluate(features, model, val, device)
        print(f"epoch={epoch+1} loss={loss:.5f} val_acc={acc:.4f}", flush=True)
        history.append({"epoch": epoch + 1, "loss": loss, "val_accuracy": acc})
        report = {"config": cfg, "metadata": metadata, "history": history}
        path.with_suffix(".history.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        if acc > best:
            best = acc
            torch.save(dict(model=model.state_dict(), config=cfg, metadata=metadata,
                            epoch=epoch+1, val_accuracy=acc), path)


def test_groups(features, model, root, batch, device):
    groups = sorted(p for p in Path(root).iterdir() if p.is_dir())
    if not groups:
        raise ValueError("No test groups found")
    scores = {p.name: evaluate(features, model, loader(p, batch), device) for p in groups}
    return {"accuracy": scores, "macro_accuracy": sum(scores.values()) / len(scores)}
