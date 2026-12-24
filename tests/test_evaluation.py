import numpy as np

from ultrasound_ai.datasets import patient_grouped_split
from ultrasound_ai.evaluation import (
    bootstrap_binary_metrics,
    compute_iou,
    evaluate_detection_map50,
    evaluate_subgroups,
    select_youden_threshold,
)


def test_bootstrap_ci_and_subgroup_analysis() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.8, 0.9, 0.7, 0.6, 0.85, 0.15, 0.45])
    subgroups = ["low_contrast"] * 5 + ["high_contrast"] * 5

    ci = bootstrap_binary_metrics(y_true, y_prob, n_boot=200, seed=42)
    assert 0.0 <= ci["sensitivity"]["ci95_low"] <= ci["sensitivity"]["value"] <= ci["sensitivity"]["ci95_high"] <= 1.0
    assert 0.0 <= ci["specificity"]["ci95_low"] <= ci["specificity"]["value"] <= ci["specificity"]["ci95_high"] <= 1.0
    assert ci["roc_auc"]["value"] > 0.7

    sub = evaluate_subgroups(y_true, y_prob, subgroups)
    assert set(sub.keys()) == {"low_contrast", "high_contrast"}
    assert sub["low_contrast"]["n"] == 5

    # Ensure Youden's J recovers a sensible threshold when probabilities sit below 0.5
    shifted_probs = np.array([0.05, 0.10, 0.15, 0.35, 0.42, 0.38, 0.12, 0.40, 0.08, 0.36])
    thr = select_youden_threshold(y_true, shifted_probs)
    assert 0.15 < thr < 0.40


def test_patient_grouped_split_prevents_leakage() -> None:
    pids = ["p1", "p1", "p2", "p2", "p3", "p4", "p5", "p6"]
    tr, va = patient_grouped_split(pids, test_size=0.25, seed=42)
    assert {pids[i] for i in tr}.isdisjoint({pids[i] for i in va})


def test_detection_iou_and_map50() -> None:
    iou = compute_iou(np.array([0, 0, 10, 10]), np.array([0, 0, 10, 10]))
    assert iou == 1.0

    preds = [{"boxes": np.array([[10, 10, 50, 50]]), "scores": np.array([0.95])}]
    gts = [{"boxes": np.array([[12, 12, 48, 48]])}]
    res = evaluate_detection_map50(preds, gts, iou_threshold=0.5)
    assert res["ap50"] == 1.0
