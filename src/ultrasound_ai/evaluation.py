from dataclasses import dataclass
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve


@dataclass(frozen=True)
class MetricWithCI:
    value: float
    ci_low: float
    ci_high: float


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float((2 * precision * sensitivity) / (precision + sensitivity)) if (precision + sensitivity) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else 0.0
    return {
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def bootstrap_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and 95% bootstrap confidence intervals."""
    point = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    keys = ["sensitivity", "specificity", "roc_auc", "pr_auc", "f1"]
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_binary_metrics(yt, yp, threshold=threshold)
        for k in keys:
            samples[k].append(m[k])

    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = samples[k] if samples[k] else [point[k]]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out[k] = {
            "value": point[k],
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
        }
    return out


def evaluate_subgroups(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subgroups: list[str],
    *,
    threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Slice sensitivity, specificity, and ROC-AUC across clinical/acquisition subgroups."""
    arr_sub = np.asarray(subgroups)
    report: dict[str, dict[str, float]] = {}
    for grp in sorted(set(subgroups)):
        mask = arr_sub == grp
        metrics = compute_binary_metrics(y_true[mask], y_prob[mask], threshold=threshold)
        metrics["n"] = int(mask.sum())
        report[grp] = metrics
    return report


def save_roc_plot(y_true: np.ndarray, y_prob: np.ndarray, output_path: str | Path, title: str = "Ultrasound ROC Curve") -> None:
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {auc:.3f}", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("1 - Specificity (False Positive Rate)")
    ax.set_ylabel("Sensitivity (True Positive Rate)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def select_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select the probability threshold maximizing Youden's J (sensitivity + specificity - 1) on validation data."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    thr = float(thresholds[best_idx])
    return round(min(max(thr, 0.05), 0.95), 4)


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two [x1, y1, x2, y2] bounding boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_detection_map50(
    predictions: list[dict[str, np.ndarray]],
    targets: list[dict[str, np.ndarray]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute precision, recall, and AP@0.5 for single-class anatomical localization."""
    scored: list[tuple[float, int]] = []
    total_gt = 0

    for pred, gt in zip(predictions, targets):
        gt_boxes = gt["boxes"]
        total_gt += len(gt_boxes)
        matched = set()
        order = np.argsort(-pred["scores"])
        for idx in order:
            pbox = pred["boxes"][idx]
            pscore = float(pred["scores"][idx])
            best_iou = 0.0
            best_gt = -1
            for g_idx, gbox in enumerate(gt_boxes):
                if g_idx in matched:
                    continue
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt = g_idx
            if best_iou >= iou_threshold and best_gt >= 0:
                matched.add(best_gt)
                scored.append((pscore, 1))
            else:
                scored.append((pscore, 0))

    if total_gt == 0:
        return {"ap50": 0.0, "precision": 0.0, "recall": 0.0}

    scored.sort(key=lambda item: -item[0])
    tps = np.cumsum([s[1] for s in scored])
    fps = np.cumsum([1 - s[1] for s in scored])
    recalls = tps / total_gt if len(scored) else np.array([0.0])
    precisions = tps / np.maximum(tps + fps, 1) if len(scored) else np.array([0.0])

    # 11-point interpolated AP@0.5
    ap = 0.0
    for t in np.linspace(0.0, 1.0, 11):
        mask = recalls >= t
        ap += float(precisions[mask].max()) if mask.any() else 0.0
    ap /= 11.0

    return {
        "ap50": round(ap, 4),
        "precision": round(float(precisions[-1]) if len(precisions) else 0.0, 4),
        "recall": round(float(recalls[-1]) if len(recalls) else 0.0, 4),
    }
