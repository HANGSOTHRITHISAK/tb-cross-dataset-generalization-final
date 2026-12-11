"""Metrics and score output for the exploratory three-class comparison."""

import csv
from collections import Counter
from itertools import groupby

import torch

from src.data.comparative import training_class
from src.data.datasets import ManifestDataset
from src.training.pilot import classification_metrics
from src.training.smoke import _finite


class ComparativeDataset(ManifestDataset):
    """Preserve source records while exposing the explicitly harmonized class."""

    def __getitem__(self, index):
        batch = super().__getitem__(index)
        batch["label"] = torch.tensor(
            training_class(self.records[index]), dtype=torch.long
        )
        return batch


# Count positive and negative decisions separately so the two types of classification error stay visible.
def binary_metrics(labels, scores, predictions):
    """Reuse the primary evaluator's count and tie-correct AUROC definitions."""
    counts = Counter(zip(labels, predictions, strict=True))
    tn, fp, fn, tp = (counts[pair] for pair in ((0, 0), (0, 1), (1, 0), (1, 1)))

    def ratio(a, b):
        return a / b if b else None

    # For AUROC, a positive above a negative earns one win. A tie earns half, so count twice the
    # wins using integers.
    twice_wins = lower_negatives = 0
    for _, group in groupby(
        sorted(zip(scores, labels, strict=True)), key=lambda pair: pair[0]
    ):
        tied = [label for _, label in group]
        pos = sum(tied)
        neg = len(tied) - pos
        twice_wins += pos * (2 * lower_negatives + neg)
        lower_negatives += neg
    return {
        "sample_count": len(labels),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": ratio(tn + tp, len(labels)),
        "precision": ratio(tp, tp + fp),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "auroc": ratio(twice_wins, 2 * (tp + fn) * (tn + fp)),
    }


# Use development scores only. Among eligible cutoffs, prefer higher recall, fewer false positives, then the higher cutoff.
def choose_threshold(rows, target=0.8):
    """Validation-only maximum recall, then minimum FP, then highest cutoff."""
    tp = fp = 0
    candidates = []
    total_tb = sum(row["true_class"] == 2 for row in rows)
    ordered = sorted(rows, key=lambda row: row["tb_score"], reverse=True)
    # Include all images with the same score before judging this cutoff.
    for score, group in groupby(ordered, key=lambda row: row["tb_score"]):
        for row in group:
            tp += int(row["true_class"] == 2)
            fp += int(row["true_class"] != 2)
        if tp / (tp + fp) >= target:
            candidates.append(
                {
                    "threshold": score,
                    "tp": tp,
                    "fp": fp,
                    "fn": total_tb - tp,
                    "precision": tp / (tp + fp),
                    "recall": tp / total_tb,
                }
            )
    if not candidates:
        raise ValueError(
            "Validation precision target unattainable; stop before testing"
        )
    return max(candidates, key=lambda row: (row["tp"], -row["fp"], row["threshold"]))


# Save all three logits so the reported probabilities, argmax class and TB cutoff decision can be
# checked later.
def predict(model, loader, device, guard):
    rows = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            guard()
            images = batch["image"].to(device)
            _finite(images, "comparative evaluation input")
            logits = model(images)
            if logits.shape != (len(images), 3):
                raise ValueError("Expected three evaluation logits")
            _finite(logits, "comparative evaluation logits")
            values = logits.cpu()
            scores = values.double().softmax(dim=1)[:, 2].tolist()
            for sid, label, predicted, raw, score in zip(
                batch["sample_id"],
                batch["label"].tolist(),
                values.argmax(1).tolist(),
                values.tolist(),
                scores,
                strict=True,
            ):
                rows.append(
                    {
                        "sample_id": sid,
                        "dataset": sid.split(":", 1)[0],
                        "true_class": label,
                        "argmax_class": predicted,
                        "logit_healthy": raw[0],
                        "logit_sick_non_tb": raw[1],
                        "logit_tb": raw[2],
                        "tb_score": score,
                    }
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            guard()
    if [row["sample_id"] for row in rows] != [
        r.sample_id for r in loader.dataset.records
    ]:
        raise ValueError("Evaluation traversal differs from designated partition")
    return rows


def save_predictions(path, rows, threshold=None):
    output = [dict(row) for row in rows]
    if threshold is not None:
        for row in output:
            row["predicted_tb"] = int(row["tb_score"] >= threshold)
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


# Use the frozen TB cutoff for binary metrics and keep the three-class decision for internal evaluation.
def summarize(rows, threshold, *, internal):
    labels = [int(row["true_class"] == 2) for row in rows]
    scores = [row["tb_score"] for row in rows]
    result = {
        "binary": binary_metrics(labels, scores, [int(s >= threshold) for s in scores])
    }
    if internal:
        matrix = torch.zeros((3, 3), dtype=torch.int64)
        for row in rows:
            matrix[row["true_class"], row["argmax_class"]] += 1
        result["three_class"] = classification_metrics(matrix)
    return result
