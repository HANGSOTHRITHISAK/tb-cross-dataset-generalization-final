"""Verify the primary outputs on CPU and build the review ZIP from saved evidence."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path("results")
RUN = ROOT / "ain320-generalization-primary"
OUTPUT = ROOT / "AIN320_CV_Generalization_Review.zip"
FROZEN = ROOT / "ain320_frozen_evaluation.json"
SOURCE = ROOT / "ain320_frozen_evaluation.py"
DISPLAY = {
    "tbx11k_internal": "TBX11K holdout",
    "shenzhen": "Shenzhen",
    "montgomery": "Montgomery",
}
BOOTSTRAPS = 2000


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# Use the ordering of TB scores to assess discrimination across cutoffs.
def auc(positive, negative):
    difference = positive[:, None] - negative[None, :]
    return float(np.mean(difference > 0) + 0.5 * np.mean(difference == 0))


# Read predictions back from disk before reporting the cohort metrics.
def readback(name, dataset, spec, threshold):
    with (RUN / f"{name}-predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["dataset"] == name for row in rows)
    ids = [row["sample_id"] for row in rows]
    assert len(ids) == len(set(ids)) == dataset["sample_count"]
    assert (
        hashlib.sha256("\n".join(ids).encode()).hexdigest()
        == dataset["ordered_membership_sha256"]
    )
    assert ids == sorted(ids)
    internal = name == "tbx11k_internal"
    three = [[0] * 3 for _ in range(3)]
    binary = [[0] * 2 for _ in range(2)]
    labels, scores, predictions = [], [], []
    subgroup_fp = Counter()
    for row in rows:
        logits = [
            float(row[f"logit_{key}"]) for key in ("healthy", "sick_non_tb", "tb")
        ]
        assert all(math.isfinite(value) for value in logits)
        normalized = [math.exp(value - max(logits)) for value in logits]
        score = float(row["tb_score"])
        assert math.isclose(normalized[2] / sum(normalized), score, rel_tol=1e-14)
        label, prediction = int(row["true_tb"]), int(row["predicted_tb"])
        assert prediction == int(score >= threshold)
        if internal:
            true_class, predicted_class = (
                int(row["true_internal_class"]),
                int(row["argmax_internal_class"]),
            )
            assert label == int(true_class == 2)
            assert predicted_class == max(range(3), key=logits.__getitem__)
            three[true_class][predicted_class] += 1
            subgroup_fp[true_class] += prediction
        else:
            assert not row["true_internal_class"] and not row["argmax_internal_class"]
            assert row["sample_id"].startswith(f"{name}:")
            assert row["sample_id"].rsplit("_", 1)[-1] == str(label)
        assert (
            math.isfinite(float(row["batch_forward_seconds"]))
            and float(row["batch_forward_seconds"]) > 0
        )
        binary[label][prediction] += 1
        labels.append(label)
        scores.append(score)
        predictions.append(prediction)
    batches = Counter(int(row["batch_number"]) for row in rows)
    assert list(batches) == list(range(1, (len(rows) + 1) // 2 + 1))
    assert all(
        batches[int(row["batch_number"])] == int(row["batch_size"]) for row in rows
    )
    assert all(size == 2 for size in list(batches.values())[:-1])
    assert list(batches.values())[-1] == 2 - len(rows) % 2
    labels = np.array(labels)
    scores = np.array(scores)
    predictions = np.array(predictions)
    positive, negative = scores[labels == 1], scores[labels == 0]
    (tn, fp), (fn, tp) = binary
    metrics = {
        "sample_count": len(rows),
        "tb_count": tp + fn,
        "tb_prevalence": (tp + fn) / len(rows),
        "confusion_matrix": binary,
        "accuracy": (tp + tn) / len(rows),
        "precision": tp / (tp + fp) if tp + fp else None,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "auroc": auc(positive, negative),
    }
    if internal:
        assert [sum(row) for row in three] == spec["class_counts"]
    else:
        assert [tn + fp, fn + tp] == spec["class_counts"]
    intervals = bootstrap(positive, negative, threshold)
    return metrics, three, subgroup_fp, intervals


# Resample within the label groups to estimate image-level uncertainty.
def bootstrap(positive, negative, threshold):
    rng = np.random.default_rng(42)
    values = []
    for _ in range(BOOTSTRAPS):
        pos = rng.choice(positive, len(positive))
        neg = rng.choice(negative, len(negative))
        values.append(
            (np.mean(pos >= threshold), np.mean(neg < threshold), auc(pos, neg))
        )
    limits = np.quantile(values, [0.025, 0.975], axis=0).T.tolist()
    return dict(zip(("sensitivity", "specificity", "auroc"), limits, strict=True))


def pct(value):
    return "undefined" if value is None else f"{value:.2%}"


def main():
    frozen = json.loads(FROZEN.read_bytes())
    threshold = frozen["threshold"]
    receipt = json.loads((RUN / "receipt.json").read_bytes())
    all_metrics = json.loads((RUN / "metrics.json").read_bytes())
    assert receipt["status"] == "passed" and receipt["phase"] == "complete"
    assert (
        receipt["supervisor"]["worker_exit_code"] == 0
        and not receipt["supervisor"]["forced_timeout"]
    )
    assert (
        set(receipt["datasets"])
        == set(frozen["datasets"])
        == set(all_metrics["datasets"])
    )
    assert receipt["images_inferred"] == {
        "tbx11k_internal": 1238,
        "shenzhen": 662,
        "montgomery": 138,
    }
    assert (
        threshold
        == all_metrics["threshold"]
        == receipt["validation_candidate"]["threshold"]
        == 0.7812682332673001
    )
    assert (
        digest(frozen["checkpoint"])
        == receipt["checkpoint_sha256"]
        == frozen["checkpoint_sha256"]
    )
    assert digest(frozen["baseline_config"]) == receipt["baseline_config_sha256"]
    assert digest(frozen["protocol"]) == frozen["protocol_sha256"]
    assert digest(FROZEN) == receipt["evaluation_config_sha256"]
    assert digest(SOURCE) == receipt["evaluation_source_sha256"]
    assert (
        digest("results/m3b-io-recovery/epoch-01-boundary-final/receipt.json")
        == receipt["recovery_receipt_sha256"]
    )
    assert (
        digest("results/m3b-io-recovery/epoch-01-boundary-final/io-recovery.json")
        == receipt["recovery_sidecar_sha256"]
    )
    assert (
        digest("results/m3b-baseline/session-01/receipt.json")
        == receipt["original_session_receipt_sha256"]
    )
    for key in ("receipt", "metrics"):
        path = Path(frozen["development_evidence"]["directory"]) / f"{key}.json"
        assert digest(path) == frozen["development_evidence"][f"{key}_sha256"]
    gpu = receipt["gpu_telemetry"]
    assert not gpu["overheated"] and gpu["unavailable_reason"] is None
    temps = [row["temperature_c"] for row in gpu["samples"]]
    assert temps and max(temps) < frozen["gpu"]["stop_temperature_c"]
    assert all(
        row["thermal_slowdown"].lower() == "not active" for row in gpu["samples"]
    )
    assert gpu["peak_reserved_bytes"] <= frozen["gpu"]["max_cuda_reserved_mib"] * 2**20

    measured = {}
    confidence = {}
    table = [
        "| Dataset | n | TB prevalence | Accuracy | Precision | Sensitivity | Specificity | F1 | AUROC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    confusion = []
    runtime = []
    for name, spec in frozen["datasets"].items():
        data = receipt["datasets"][name]
        assert (
            data["all_image_bytes_matched_manifest"]
            and data["partition"] == spec["partition"]
        )
        if "manifest" in spec:
            assert digest(spec["manifest"]) == data["manifest_sha256"] == spec["sha256"]
        metrics, matrix, subgroup, intervals = readback(name, data, spec, threshold)
        result = all_metrics["datasets"][name]
        assert json.loads((RUN / f"{name}-metrics.json").read_bytes()) == result
        for key, value in metrics.items():
            expected = result["binary"][key]
            if isinstance(value, float):
                assert math.isclose(expected, value, abs_tol=1e-15)
            else:
                assert expected == value
        if name == "tbx11k_internal":
            internal = result["three_class_argmax"]
            assert internal["confusion_matrix"] == matrix
            assert internal["sample_count"] == sum(map(sum, matrix))
            diag = sum(matrix[i][i] for i in range(3))
            assert math.isclose(internal["accuracy"], diag / internal["sample_count"])
            recalls = [matrix[i][i] / sum(matrix[i]) for i in range(3)]
            macro = (
                sum(
                    2 * matrix[i][i] / (sum(matrix[i]) + sum(row[i] for row in matrix))
                    for i in range(3)
                )
                / 3
            )
            assert internal["per_class_recall"] == recalls
            assert math.isclose(internal["macro_f1"], macro, abs_tol=1e-15)
            false_positives = result["negative_subgroup_false_positives"]
            assert false_positives["healthy"] == {
                "fp": subgroup[0],
                "count": sum(matrix[0]),
            }
            assert false_positives["sick_non_tb"] == {
                "fp": subgroup[1],
                "count": sum(matrix[1]),
            }
        measured[name] = metrics
        confidence[name] = intervals
        percentages = " | ".join(
            pct(metrics[key])
            for key in (
                "tb_prevalence",
                "accuracy",
                "precision",
                "sensitivity",
                "specificity",
                "f1",
            )
        )
        table.append(
            f"| {DISPLAY[name]} | {metrics['sample_count']} | {percentages} | {metrics['auroc']:.4f} |"
        )
        confusion.append(f"- **{DISPLAY[name]}** {metrics['confusion_matrix']}")
        runtime.append(
            f"- **{DISPLAY[name]}** {result['dataset_seconds_including_io']:.2f} s, {result['forward_batches']} forward batches"
        )

    reference = measured["tbx11k_internal"]
    comparisons = []
    for name in ("shenzhen", "montgomery"):
        metrics = measured[name]
        ds = 100 * (metrics["sensitivity"] - reference["sensitivity"])
        dsp = 100 * (metrics["specificity"] - reference["specificity"])
        dau = metrics["auroc"] - reference["auroc"]
        comparisons.append(
            f"- **{DISPLAY[name]} versus TBX11K** Sensitivity {ds:+.2f} percentage points, "
            f"specificity {dsp:+.2f} points and AUROC {dau:+.4f}."
        )
    healthy, sick = (false_positives[key] for key in ("healthy", "sick_non_tb"))
    dev = receipt["validation_candidate"]
    summary = (
        "# AIN 320 primary cross-dataset generalization evaluation\n\n"
        "November 11, 2026 · one frozen DenseNet-121 model · one primary pass per dataset\n\n"
        "## Binary TB endpoint\n\n"
        f"TB was predicted when the TB softmax score was at least {threshold!r}. "
        f"This cutoff was frozen before held-out inference. Development validation at that cutoff reached "
        f"{pct(dev['precision'])} precision and {pct(dev['recall'])} recall.\n\n"
        + "\n".join(table)
        + "\n\n"
        "Binary confusion matrices use rows true and columns predicted, in non-TB / TB order.\n\n"
        + "\n".join(confusion)
        + "\n\n"
        "## TBX11K three-class argmax\n\n"
        f"Accuracy **{pct(internal['accuracy'])}** and macro-F1 **{pct(internal['macro_f1'])}**. "
        f"Recall by class was {', '.join(pct(value) for value in internal['per_class_recall'])}. "
        f"The confusion matrix was {internal['confusion_matrix']}, with rows true and columns predicted in "
        "Healthy / Sick non-TB / TB order.\n\n"
        "## Generalization and limitations\n\n" + "\n".join(comparisons) + "\n\n"
        "Shenzhen and Montgomery use normal negatives. The TBX11K holdout additionally contains 548 Sick non-TB images. "
        f"At the frozen cutoff, the internal model flagged {healthy['fp']}/{healthy['count']} Healthy and "
        f"{sick['fp']}/{sick['count']} Sick non-TB images as TB. "
        "Higher TB prevalence can increase precision even when sensitivity or specificity falls. Changes in acquisition, "
        "patient mix and label definitions are plausible contributors to the measured domain differences. This design "
        "cannot isolate their individual effects. Montgomery has only 58 TB positives. The project controlled documented "
        "image-level overlap, with patient-level independence unverified.\n\n"
        "The November 16 progress report can now cite genuine held-out results. Use the same binary endpoint for "
        "cross-dataset comparisons and keep the three-class internal argmax result separate. These datasets have now "
        "been used for the primary evaluation. Any later adaptation is exploratory.\n\n"
        "## Provenance, runtime and independent review\n\n"
        f"- Source commit {receipt['git_commit']}. Epoch 1 export SHA-256 {receipt['checkpoint_sha256']}. "
        "The model-state digest, development threshold evidence, input metadata and test image hashes were verified "
        "before inference. Frozen metadata and checkpoint identities are recorded in the receipt and configuration.\n"
        "- All datasets used the repository's deterministic 224 × 224 RGB/ImageNet transform. The model ran in "
        "CUDA FP32 with batch size 2. CPU float64 softmax of the saved logits reproduced the development score rule. "
        "No training, threshold search or test-driven preprocessing ran.\n"
        + "\n".join(runtime)
        + "\n"
        f"- Supervisor wall time {receipt['supervisor']['duration_seconds_including_imports']:.2f} s, "
        f"including imports and preflight. GPU samples ranged from {min(temps):.1f} to {max(temps):.1f} °C "
        f"and peak Torch reserved memory was {gpu['peak_reserved_bytes'] / 2**20:.0f} MiB. "
        "The run reused the 80 °C and 5,120 MiB limits and repository telemetry checks.\n"
        "- A CPU-only readback verified each saved ID, logit, score, threshold prediction, confusion matrix and reported "
        "metric. The prediction rows include the synchronized forward latency of their batch, shared by every row "
        "in that batch. Dataset wall times include reads, preprocessing and prediction output.\n"
        f"- The archive includes 95% percentile intervals for sensitivity, specificity and AUROC from {BOOTSTRAPS:,} "
        "image-level bootstrap resamples stratified by TB label (seed 42). These intervals condition on observed "
        "class counts and do not account for unknown patient clustering.\n"
    )
    handoff = RUN / "Handoff.md"
    with handoff.open("x", encoding="utf-8") as handle:
        handle.write(summary)
    ci_path = RUN / "bootstrap-intervals.json"
    with ci_path.open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "replicates": BOOTSTRAPS,
                "seed": 42,
                "method": "image-level class-stratified percentile",
                "confidence": 0.95,
                "datasets": confidence,
            },
            handle,
            indent=2,
        )
    files = {
        "Handoff.md": handoff,
        "frozen-evaluation.json": FROZEN,
        "metrics.json": RUN / "metrics.json",
        "receipt.json": RUN / "receipt.json",
        "inference.log": RUN.with_suffix(".log"),
        "bootstrap-intervals.json": ci_path,
        "development/validation-metrics.json": Path(
            frozen["development_evidence"]["directory"]
        )
        / "metrics.json",
        frozen["baseline_config"]: Path(frozen["baseline_config"]),
        frozen["protocol"]: Path(frozen["protocol"]),
        SOURCE.as_posix(): SOURCE,
        Path(__file__).relative_to(Path.cwd()).as_posix(): Path(__file__),
        **{
            f"predictions/{name}.csv": RUN / f"{name}-predictions.csv"
            for name in DISPLAY
        },
    }
    with ZipFile(OUTPUT, "x", ZIP_DEFLATED, compresslevel=9) as archive:
        for name, path in files.items():
            archive.write(path, name)
    with ZipFile(OUTPUT) as archive:
        assert set(archive.namelist()) == set(files) and archive.testzip() is None
        assert all(
            archive.read(name) == path.read_bytes() for name, path in files.items()
        )
    print("\n".join(table))
    print(
        f"Verified {len(files)} entries in {OUTPUT.resolve()} ({OUTPUT.stat().st_size:,} bytes)."
    )


if __name__ == "__main__":
    main()
