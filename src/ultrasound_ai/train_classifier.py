import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ultrasound_ai.datasets import load_breastmnist_datasets
from ultrasound_ai.evaluation import (
    bootstrap_binary_metrics,
    evaluate_subgroups,
    save_roc_plot,
    select_youden_threshold,
)
from ultrasound_ai.models import build_classifier


def train_and_evaluate(
    *,
    arch: str = "ultrasound_cnn",
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-3,
    image_size: int = 64,
    pretrained: bool = False,
    data_dir: str = "./data",
    out_dir: str = "./results",
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds = load_breastmnist_datasets(root=data_dir, image_size=image_size, download=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_classifier(arch, num_classes=2, pretrained=pretrained).to(device)
    # Class-weighted loss handles imbalance common in medical screening datasets
    counts = np.bincount(train_ds.labels, minlength=2)
    weights = torch.tensor([len(train_ds) / (2.0 * max(c, 1)) for c in counts], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_auc = -1.0
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path / f"{arch}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_true, val_prob, _ = _predict_loader(model, val_loader, device)
        val_metrics = bootstrap_binary_metrics(val_true, val_prob, n_boot=100)
        val_auc = val_metrics["roc_auc"]["value"]
        if val_auc >= best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), ckpt_path)
        print(f"[{arch}] epoch={epoch}/{epochs} val_roc_auc={val_auc:.4f}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_true, val_prob, _ = _predict_loader(model, val_loader, device)
    best_threshold = select_youden_threshold(val_true, val_prob)

    test_true, test_prob, test_subgroups = _predict_loader(model, test_loader, device)
    report = {
        "architecture": arch,
        "device": str(device),
        "epochs": epochs,
        "image_size": image_size,
        "selected_threshold": best_threshold,
        "test_metrics_with_95ci": bootstrap_binary_metrics(
            test_true, test_prob, threshold=best_threshold, n_boot=500, seed=seed
        ),
        "subgroup_analysis": evaluate_subgroups(
            test_true, test_prob, test_subgroups, threshold=best_threshold
        ),
    }

    (out_path / f"{arch}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_roc_plot(test_true, test_prob, out_path / f"{arch}_roc.png", title=f"{arch} BreastMNIST ROC")
    return report


def _predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    ys: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    subs: list[str] = []
    with torch.no_grad():
        for xb, yb, sb in loader:
            logits = model(xb.to(device))
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            ys.append(yb.numpy())
            probs.append(p)
            subs.extend(sb)
    return np.concatenate(ys), np.concatenate(probs), subs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and benchmark Ultrasound CNN classifier.")
    parser.add_argument("--arch", default="ultrasound_cnn", choices=["ultrasound_cnn", "resnet18", "mobilenet_v3_small"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--out-dir", default="./results")
    args = parser.parse_args()
    result = train_and_evaluate(
        arch=args.arch,
        epochs=args.epochs,
        image_size=args.image_size,
        pretrained=args.pretrained,
        out_dir=args.out_dir,
    )
    print(json.dumps(result, indent=2))
