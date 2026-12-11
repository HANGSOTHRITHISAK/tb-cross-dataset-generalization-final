"""One authorized Epoch 1 validation-only inference and precision–recall analysis."""

import csv
import hashlib
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

from src.training.preflight import supervise, write_receipt

OUTPUT = Path("results/m3b-precision-recall-2026-11-11")
BOUNDARY = Path("results/m3b-io-recovery/epoch-01-boundary-final")
ORIGINAL_RECEIPT = Path("results/m3b-baseline/session-01/receipt.json")
CONFIG = Path("configs/m3b.yaml")
EXPECTED_MATRIX = [[561, 2, 7], [3, 500, 46], [4, 3, 113]]
BUDGET_SECONDS = 3600


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


# Convert counts at one candidate cutoff into the precision and recall used in the validation
# sweep.
def operating_point(tp, fp, total_tb):
    return {
        "tp": tp,
        "fp": fp,
        "fn": total_tb - tp,
        "predicted_positive": tp + fp,
        "precision": tp / (tp + fp),
        "recall": tp / total_tb,
    }


# Compare candidate operating points on validation scores before freezing the transfer rule.
def threshold_sweep(scores, labels):
    from itertools import groupby

    total_tb = sum(label == 2 for label in labels)
    tp = fp = 0
    thresholds = []
    for score, group in groupby(
        sorted(zip(scores, labels), reverse=True), key=lambda item: item[0]
    ):
        for _, label in group:
            tp += int(label == 2)
            fp += int(label != 2)
        thresholds.append({"threshold": score, **operating_point(tp, fp, total_tb)})
    return thresholds


def worker(receipt):
    import json

    # Set the same CUDA determinism flag as the original runner before importing torch.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import torchvision

    from src.data.frozen_split import load_frozen_tbx11k, metadata_sha256
    from src.data.manifest import file_sha256
    from src.data.provenance import validate_image_evidence
    from src.data.transforms import seed_everything
    from src.models import build_densenet121
    from src.training.baseline import SessionConfig, read_config
    from src.training.full_data import (
        build_loaders,
        check_telemetry,
        digest_state,
        full_partitions,
    )
    from src.training.pilot import check_resources, classification_metrics
    from src.training.smoke import GPUMonitor, _finite

    started = time.perf_counter()
    receipt["phase"] = "authentication"
    expected = {
        ORIGINAL_RECEIPT: "d11784f1ffa744585afd71c3c79baddec6ee563552ee8f25334b06f74f35ab0a",
        BOUNDARY
        / "receipt.json": "f8c862d8bef4390d36a6984c8331cde24e886bc7ac9e56941f497e6ca5ac4315",
        BOUNDARY
        / "io-recovery.json": "0c00a243e23a4eac77957348b09111686a119af527ede60186c726275c470abf",
        BOUNDARY
        / "best.pt": "028bd22dfabd72f4313c7c7024f8025e69bba39a3582aa12638e47505490d14a",
    }
    for path, checksum in expected.items():
        require(file_sha256(path) == checksum, f"Authentication failed: {path}")
    receipt["authenticated_inputs"] = {
        path.as_posix(): checksum for path, checksum in expected.items()
    }
    original = json.loads(ORIGINAL_RECEIPT.read_bytes())
    boundary = json.loads((BOUNDARY / "receipt.json").read_bytes())
    export = torch.load(BOUNDARY / "best.pt", map_location="cpu", weights_only=True)
    require(
        boundary["status"] == original["status"] == "passed"
        and boundary["completed_epoch"]
        == original["completed_epoch"]
        == export["selected_epoch"]
        == 1
        and original["experiment_id"]
        == boundary["experiment_id"]
        == export["experiment_id"]
        and original["best_validation"]
        == boundary["best_validation"]
        == export["validation"]
        and export["validation"]["confusion_matrix"] == EXPECTED_MATRIX
        and export["model_state_sha256"] == digest_state(export["model_state"]),
        "Authenticated model export and Epoch 1 receipts disagree",
    )
    require(
        file_sha256(CONFIG) == boundary["config_file_sha256"],
        "M3B config hash mismatch",
    )
    raw, config = read_config(CONFIG)
    config.validate()
    session = SessionConfig(**boundary["session_config"])
    session.validate()
    binding = export["binding"]
    source = {p.as_posix(): file_sha256(p) for p in sorted(Path("src").rglob("*.py"))}
    require(source == binding["source_sha256"], "Bound repository source changed")

    receipt["phase"] = "validation_readiness"
    manifest, assignments, summary = (
        Path(raw[key]) for key in ("manifest", "assignments", "summary")
    )
    inputs = {
        "manifest_sha256": file_sha256(manifest),
        "split_sha256": file_sha256(assignments),
        "summary_sha256": file_sha256(summary),
        "manifest_lf_sha256": metadata_sha256(manifest),
        "split_lf_sha256": metadata_sha256(assignments),
    }
    require(
        inputs == binding["inputs"] == boundary["inputs"],
        "Frozen metadata binding mismatch",
    )
    records = load_frozen_tbx11k(
        manifest,
        assignments,
        summary=summary,
        expected_split_sha256=raw["split_sha256"],
    )
    validation = full_partitions(records)["validation"]
    ids = [record.sample_id for record in validation]
    partition = boundary["partitions"]["validation"]
    require(
        len(ids) == partition["sample_count"] == 1239
        and hashlib.sha256("\n".join(ids).encode()).hexdigest()
        == partition["membership_sha256"],
        "Validation membership mismatch",
    )
    require(
        validate_image_evidence(manifest, assignments, validation)
        == "verified_real_tbx11k",
        "Validation image provenance mismatch",
    )
    receipt.update(validation_partition=partition, frozen_metadata_hashes=inputs)
    loaders, generators = build_loaders({"validation": validation}, config)
    generators["validation"].manual_seed(config.seed + 1)

    device = torch.device("cuda")
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.set_num_threads(config.num_threads)
    seed_everything(config.seed)
    props = torch.cuda.get_device_properties(device)
    driver = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        .stdout.strip()
        .splitlines()
    )
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_name": props.name,
        "gpu_memory_bytes": props.total_memory,
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
        "driver_versions": driver,
    }
    bound_environment = binding["environment"]
    for key, value in environment.items():
        bound = (
            bound_environment["packages"][key]
            if key in {"torch", "torchvision"}
            else bound_environment[key]
        )
        require(
            value == bound,
            f"Bound inference environment differs for {key}: {value!r} vs {bound!r}",
        )
    receipt.update(environment=environment, safeguards=boundary["session_config"])

    monitor = GPUMonitor(session.stop_temperature_c)
    torch.cuda.reset_peak_memory_stats(device)

    def guard():
        check_resources(monitor, device, session, started)
        check_telemetry(monitor)

    chunks = []
    observed = []
    true_labels = []
    predictions = []
    validation_loss = 0.0
    monitor.start()
    try:
        guard()
        model = build_densenet121(pretrained=False)
        model.load_state_dict(export["model_state"], strict=True)
        model.to(device).eval()
        guard()
        receipt["phase"] = "validation_inference"
        print(
            "Authenticated checkpoint and 1,239 validation images. Starting one pass.",
            flush=True,
        )
        with torch.inference_mode():
            for batch in loaders["validation"]:
                guard()
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                _finite(images, "validation inputs")
                logits = model(images)
                require(
                    logits.shape == (len(labels), 3), "Expected three logits per image"
                )
                _finite(logits, "validation logits")
                loss = torch.nn.functional.cross_entropy(
                    logits, labels, reduction="sum"
                )
                _finite(loss, "validation loss")
                validation_loss += loss.item()
                chunks.append(logits.cpu())
                predictions.extend(logits.argmax(1).tolist())
                true_labels.extend(batch["label"].tolist())
                observed.extend(batch["sample_id"])
                torch.cuda.synchronize(device)
                receipt["images_inferred"] = len(observed)
                guard()
                if len(observed) % 200 == 0 or len(observed) == len(ids):
                    print(
                        f"Validation inference: {len(observed)}/{len(ids)}", flush=True
                    )
    finally:
        monitor.stop()
        receipt["gpu_telemetry"] = {
            "samples": [
                {k: v for k, v in sample.items() if k != "gpu_uuid"}
                for sample in monitor.samples
            ],
            "unavailable_reason": monitor.unavailable_reason,
            "overheated": monitor.overheated.is_set(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        }
    guard()

    require(
        observed == ids and len(set(observed)) == len(ids),
        "Validation traversal mismatch",
    )
    logits = torch.cat(chunks)
    matrix = torch.bincount(
        torch.tensor(true_labels) * 3 + torch.tensor(predictions), minlength=9
    ).reshape(3, 3)
    receipt["phase"] = "argmax_verification"
    receipt["observed_matrix"] = matrix.tolist()
    raw_columns = (
        "sample_id",
        "true_class",
        "argmax_class",
        "logit_healthy",
        "logit_sick_non_tb",
        "logit_tb",
    )
    rows = [
        (sid, truth, pred, *values)
        for sid, truth, pred, values in zip(
            observed, true_labels, predictions, logits.tolist(), strict=True
        )
    ]
    if matrix.tolist() != EXPECTED_MATRIX:
        write_csv(OUTPUT / "predictions-unverified.csv", raw_columns, rows)
        raise ValueError(
            "Authenticated argmax matrix mismatch; threshold sweep withheld"
        )
    receipt["argmax_verified"] = True
    print(
        "Exact Epoch 1 argmax matrix verified. Computing score thresholds.", flush=True
    )

    # CPU float64 softmax uses the exact stored FP32 logits and stabilizes score arithmetic.
    scores = logits.to(torch.float64).softmax(dim=1)[:, 2].tolist()
    write_csv(
        OUTPUT / "predictions.csv",
        (*raw_columns, "tb_score"),
        ((*row, score) for row, score in zip(rows, scores, strict=True)),
    )
    thresholds = threshold_sweep(scores, true_labels)
    write_csv(
        OUTPUT / "thresholds.csv",
        tuple(thresholds[0]),
        (row.values() for row in thresholds),
    )
    target_results = {}
    for target in (75, 80):
        eligible = [
            row
            for row in thresholds
            if 100 * row["tp"] >= target * row["predicted_positive"]
        ]
        target_results[str(target)] = max(
            eligible,
            key=lambda row: (row["tp"], -row["fp"], row["threshold"]),
            default=None,
        )
    metrics = {
        "partition": "TBX11K validation",
        "checkpoint_epoch": 1,
        "argmax": {
            **classification_metrics(matrix),
            "validation_loss": validation_loss / len(ids),
            "tb": operating_point(113, 53, 120),
        },
        "threshold_rule": "TB if CPU float64 softmax of saved FP32 logits at index 2 >= threshold",
        "candidate_threshold_count": len(thresholds),
        "target_tie_break": "maximum TP, then minimum FP, then highest threshold",
        "targets_percent": target_results,
        "final_threshold_selected": False,
    }
    write_receipt(OUTPUT / "metrics.json", metrics)
    receipt.update(
        status="passed",
        phase="complete",
        duration_seconds=time.perf_counter() - started,
    )


def main():
    if sys.argv[1:] == ["--worker"] and os.environ.get("M3A_SUPERVISED") == "1":
        from src.training.receipt_io import exception_details

        OUTPUT.mkdir(exist_ok=False)
        receipt = {"status": "failed", "images_inferred": 0, "argmax_verified": False}
        try:
            worker(receipt)
        except Exception as error:  # noqa: BLE001 - Preserve the worker failure receipt.
            receipt["exception"] = exception_details(error)
            traceback.print_exc()
        write_receipt(OUTPUT / "receipt.json", receipt)
        return int(receipt["status"] != "passed")

    receipt = supervise(
        [
            sys.executable,
            "-m",
            "results.ain320_validation_precision_recall",
            "--worker",
        ],
        OUTPUT,
        max_seconds=BUDGET_SECONDS,
        cwd=Path.cwd(),
    )
    print(
        {
            key: receipt.get(key)
            for key in (
                "status",
                "phase",
                "images_inferred",
                "argmax_verified",
                "supervisor",
            )
        }
    )
    return int(receipt["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
