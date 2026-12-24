import argparse
import json
import torch
from torch.utils.data import DataLoader

from ultrasound_ai.datasets import SyntheticLocalizationDataset
from ultrasound_ai.evaluation import evaluate_detection_map50
from ultrasound_ai.models import build_detector


def _collate(batch: list) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    return [b[0] for b in batch], [b[1] for b in batch]


def run_detector_smoke(
    epochs: int = 2,
    count: int = 16,
    pretrained_backbone: bool = False,
    score_thresh: float = 0.35,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = SyntheticLocalizationDataset(count=count, size=128, seed=42)
    val_ds = SyntheticLocalizationDataset(count=max(4, count // 4), size=128, seed=99)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, collate_fn=_collate)

    model = build_detector(num_classes=2, pretrained_backbone=pretrained_backbone).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4)

    for _ in range(epochs):
        model.train()
        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for images, targets in val_loader:
            outputs = model([img.to(device) for img in images])
            for out, gt in zip(outputs, targets):
                keep = out["scores"] >= score_thresh
                preds.append({
                    "boxes": out["boxes"][keep].cpu().numpy(),
                    "scores": out["scores"][keep].cpu().numpy(),
                })
                gts.append({"boxes": gt["boxes"].numpy()})

    return evaluate_detection_map50(preds, gts, iou_threshold=0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train/verify anatomical localization detector.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--pretrained-backbone", action="store_true")
    parser.add_argument("--score-thresh", type=float, default=0.35)
    args = parser.parse_args()
    print(
        json.dumps(
            run_detector_smoke(
                epochs=args.epochs,
                count=args.count,
                pretrained_backbone=args.pretrained_backbone,
                score_thresh=args.score_thresh,
            ),
            indent=2,
        )
    )
