"""One primary frozen held-out evaluation. Invoke from the repository root."""

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from itertools import groupby
from pathlib import Path

from src.data.manifest import file_sha256, load_manifest
from src.training.preflight import supervise, write_receipt

CONFIG = Path("results/ain320_frozen_evaluation.json")
OUTPUT = Path("results/ain320-generalization-primary")
SOURCE = Path(__file__)
BOUNDARY = Path("results/m3b-io-recovery/epoch-01-boundary-final")
RECEIPT_HASH = "f8c862d8bef4390d36a6984c8331cde24e886bc7ac9e56941f497e6ca5ac4315"
SIDECAR_HASH = "0c00a243e23a4eac77957348b09111686a119af527ede60186c726275c470abf"
ORIGINAL_HASH = "d11784f1ffa744585afd71c3c79baddec6ee563552ee8f25334b06f74f35ab0a"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_json(path, expected):
    require(file_sha256(path) == expected, f"Hash mismatch: {path}")
    return json.loads(path.read_bytes())


# Count positive and negative decisions separately so the two types of classification error stay visible.
def binary_metrics(labels, scores, predictions):
    counts = Counter(zip(labels, predictions, strict=True))
    tn, fp, fn, tp = (counts[pair] for pair in ((0, 0), (0, 1), (1, 0), (1, 1)))

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    # AUROC is the probability a TB case outranks a negative, with half credit for ties.
    twice_wins = lower_negatives = 0
    for _, group in groupby(
        sorted(zip(scores, labels, strict=True)), key=lambda pair: pair[0]
    ):
        tied = [label for _, label in group]
        positive = sum(tied)
        negative = len(tied) - positive
        twice_wins += positive * (2 * lower_negatives + negative)
        lower_negatives += negative

    return {
        "sample_count": len(labels),
        "tb_count": tp + fn,
        "tb_prevalence": ratio(tp + fn, len(labels)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": ratio(tn + tp, len(labels)),
        "precision": ratio(tp, tp + fp),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "auroc": ratio(twice_wins, 2 * (tp + fn) * (tn + fp)),
    }


# Check the fixed cohort identities and labels before the inference worker opens images.
def ready_partitions(frozen, binding, raw, receipt):
    from src.data.frozen_split import load_frozen_tbx11k, metadata_sha256
    from src.data.labels import normalize_label, normalize_tbx11k_internal_label

    manifest, split, summary = (
        Path(raw[key]) for key in ("manifest", "assignments", "summary")
    )
    hashes = {
        "manifest_sha256": file_sha256(manifest),
        "split_sha256": file_sha256(split),
        "summary_sha256": file_sha256(summary),
        "manifest_lf_sha256": metadata_sha256(manifest),
        "split_lf_sha256": metadata_sha256(split),
    }
    require(hashes == binding["inputs"], "Frozen TBX11K metadata binding mismatch")
    all_tbx = load_frozen_tbx11k(
        manifest, split, summary=summary, expected_split_sha256=raw["split_sha256"]
    )
    groups = {}
    image_hashes = {row.checksum_sha256 for row in all_tbx}
    receipt["datasets"] = {}
    for name, spec in frozen["datasets"].items():
        if name == "tbx11k_internal":
            records = [row for row in all_tbx if row.split == spec["partition"]]
            labels = [
                normalize_tbx11k_internal_label(row.original_label) for row in records
            ]
            manifest_hash = hashes["manifest_sha256"]
        else:
            external_manifest = Path(spec["manifest"])
            manifest_hash = file_sha256(external_manifest)
            require(
                manifest_hash == spec["sha256"], f"Frozen {name} manifest hash mismatch"
            )
            records = load_manifest(external_manifest)
            labels = [normalize_label(name, row.original_label) for row in records]
            for row, label in zip(records, labels, strict=True):
                require(
                    row.dataset == name
                    and row.split == spec["partition"]
                    and row.source_partition == "official_external_release"
                    and row.canonical_label == label
                    and row.sample_id == f"{name}:{row.image_path.stem}"
                    and row.image_path.stem.rsplit("_", 1)[-1] == str(label),
                    f"Label or split mismatch: {row.sample_id}",
                )
                require(
                    row.checksum_sha256 not in image_hashes,
                    f"Exact overlap: {row.sample_id}",
                )
                image_hashes.add(row.checksum_sha256)

        require(
            Counter(labels) == dict(enumerate(spec["class_counts"])),
            f"{name} frozen class counts mismatch",
        )
        records.sort(key=lambda row: row.sample_id)
        for row in records:
            require(
                row.image_mode in {"L", "P", "RGB"},
                f"Unexpected audited image mode: {row.sample_id}",
            )
            require(
                file_sha256(row.image_path) == row.checksum_sha256,
                f"Image checksum mismatch: {row.sample_id}",
            )
        groups[name] = records
        ids = "\n".join(row.sample_id for row in records)
        receipt["datasets"][name] = {
            "sample_count": len(records),
            "class_counts": spec["class_counts"],
            "partition": spec["partition"],
            "manifest_sha256": manifest_hash,
            "ordered_membership_sha256": hashlib.sha256(ids.encode()).hexdigest(),
            "all_image_bytes_matched_manifest": True,
        }
    receipt["tbx11k_metadata"] = hashes
    return groups


# Record per-image outputs so full-cohort metrics can later be checked without running the network
# again.
def infer_dataset(model, loader, records, device, name, threshold, guard, receipt):
    import torch

    from src.data.labels import harmonize_tbx11k_internal_to_binary
    from src.training.pilot import classification_metrics
    from src.training.smoke import _finite

    internal = name == "tbx11k_internal"
    rows = []
    labels, scores, predictions = [], [], []
    matrix = torch.zeros(9, dtype=torch.int64)
    started = time.perf_counter()
    with torch.inference_mode():
        batches = iter(loader)
        for batch_number in range(1, len(loader) + 1):
            guard()
            batch = next(batches)
            images = batch["image"].to(device)
            _finite(images, "evaluation inputs")
            forward_started = time.perf_counter()
            logits = model(images)
            torch.cuda.synchronize(device)
            batch_seconds = time.perf_counter() - forward_started
            require(logits.shape == (len(images), 3), "Expected three logits per image")
            _finite(logits, "evaluation logits")
            score = logits.cpu().double().softmax(dim=1)[:, 2].tolist()
            raw_labels = batch["label"].int().tolist()
            argmax = logits.argmax(1).tolist()
            if internal:
                matrix += torch.bincount(
                    3 * torch.tensor(raw_labels) + torch.tensor(argmax), minlength=9
                )
            for sample_id, raw_label, argmax_class, values, tb_score in zip(
                batch["sample_id"],
                raw_labels,
                argmax,
                logits.tolist(),
                score,
                strict=True,
            ):
                label = (
                    harmonize_tbx11k_internal_to_binary(raw_label)
                    if internal
                    else raw_label
                )
                prediction = int(tb_score >= threshold)
                rows.append(
                    (
                        name,
                        sample_id,
                        raw_label if internal else None,
                        argmax_class if internal else None,
                        label,
                        prediction,
                        *values,
                        tb_score,
                        batch_number,
                        len(images),
                        batch_seconds,
                    )
                )
                labels.append(label)
                scores.append(tb_score)
                predictions.append(prediction)
            receipt["images_inferred"][name] = len(rows)
            guard()
            if len(rows) % 200 == 0 or len(rows) == len(records):
                print(f"{name}: {len(rows)}/{len(records)} images", flush=True)

    require(
        [row[1] for row in rows] == [row.sample_id for row in records],
        f"{name} traversal mismatch",
    )
    with (OUTPUT / f"{name}-predictions.csv").open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "dataset",
                "sample_id",
                "true_internal_class",
                "argmax_internal_class",
                "true_tb",
                "predicted_tb",
                "logit_healthy",
                "logit_sick_non_tb",
                "logit_tb",
                "tb_score",
                "batch_number",
                "batch_size",
                "batch_forward_seconds",
            )
        )
        writer.writerows(rows)
    result = {
        "binary": binary_metrics(labels, scores, predictions),
        "dataset_seconds_including_io": time.perf_counter() - started,
        "forward_batches": len(loader),
    }
    if internal:
        result["three_class_argmax"] = classification_metrics(matrix.reshape(3, 3))
        result["negative_subgroup_false_positives"] = {
            label: {
                "fp": sum(row[5] for row in rows if row[2] == index),
                "count": sum(row[2] == index for row in rows),
            }
            for index, label in enumerate(("healthy", "sick_non_tb"))
        }
    return result


def worker(frozen, receipt):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import torchvision

    from src.data.datasets import ManifestDataset
    from src.data.transforms import build_transform, seed_everything
    from src.models import build_densenet121
    from src.training.baseline import SessionConfig, read_config
    from src.training.full_data import check_telemetry, digest_state
    from src.training.pilot import check_resources
    from src.training.smoke import GPUMonitor

    started = time.perf_counter()
    receipt["phase"] = "authentication"
    checkpoint = Path(frozen["checkpoint"])
    require(
        file_sha256(checkpoint) == frozen["checkpoint_sha256"],
        "Frozen checkpoint hash mismatch",
    )
    boundary = checked_json(BOUNDARY / "receipt.json", RECEIPT_HASH)
    sidecar = checked_json(BOUNDARY / "io-recovery.json", SIDECAR_HASH)
    original = checked_json(
        Path("results/m3b-baseline/session-01/receipt.json"), ORIGINAL_HASH
    )
    export = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(
        original["status"] == boundary["status"] == "passed"
        and boundary["checkpoints"]["best"]["sha256"] == frozen["checkpoint_sha256"]
        and original["completed_epoch"]
        == boundary["completed_epoch"]
        == export["selected_epoch"]
        == frozen["checkpoint_epoch"]
        and original["experiment_id"]
        == boundary["experiment_id"]
        == export["experiment_id"]
        and original["best_validation"]
        == boundary["best_validation"]
        == export["validation"]
        and export["validation"]["class_names"] == ["healthy", "sick_non_tb", "tb"]
        and export["model_state_sha256"] == digest_state(export["model_state"])
        and sidecar["new_optimizer_updates"] == sidecar["new_validation_passes"] == 0,
        "Authenticated Epoch 1 evidence disagrees",
    )
    dev = frozen["development_evidence"]
    dev_path = Path(dev["directory"])
    dev_metrics = checked_json(dev_path / "metrics.json", dev["metrics_sha256"])
    dev_receipt = checked_json(dev_path / "receipt.json", dev["receipt_sha256"])
    candidate = dev_metrics["targets_percent"]["80"]
    require(
        dev_receipt["status"] == "passed"
        and dev_receipt["argmax_verified"]
        and dev_receipt["images_inferred"] == 1239
        and dev_receipt["authenticated_inputs"][checkpoint.as_posix()]
        == frozen["checkpoint_sha256"]
        and dev_metrics["partition"] == "TBX11K validation"
        and dev_metrics["argmax"]["confusion_matrix"]
        == export["validation"]["confusion_matrix"]
        and dev_metrics["threshold_rule"]
        == "TB if CPU float64 softmax of saved FP32 logits at index 2 >= threshold"
        and candidate["threshold"] == frozen["threshold"] == 0.7812682332673001,
        "Development-only threshold evidence mismatch",
    )
    require(
        file_sha256(frozen["protocol"]) == frozen["protocol_sha256"],
        "Protocol hash mismatch",
    )
    config_path = Path(frozen["baseline_config"])
    require(
        file_sha256(config_path) == boundary["config_file_sha256"],
        "Baseline config hash mismatch",
    )
    raw, config = read_config(config_path)
    config.validate()
    binding = export["binding"]
    require(
        {
            path.as_posix(): file_sha256(path)
            for path in sorted(Path("src").rglob("*.py"))
        }
        == binding["source_sha256"],
        "Bound repository source changed",
    )
    receipt.update(
        phase="dataset_readiness",
        checkpoint_sha256=frozen["checkpoint_sha256"],
        recovery_receipt_sha256=RECEIPT_HASH,
        recovery_sidecar_sha256=SIDECAR_HASH,
        original_session_receipt_sha256=ORIGINAL_HASH,
        model_state_sha256=export["model_state_sha256"],
        baseline_config_sha256=boundary["config_file_sha256"],
        validation_candidate=candidate,
        evaluation_config_sha256=file_sha256(CONFIG),
        evaluation_source_sha256=file_sha256(SOURCE),
        git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    groups = ready_partitions(frozen, binding, raw, receipt)
    transform = build_transform(training=False, image_size=config.image_size)
    loaders = {
        name: torch.utils.data.DataLoader(
            ManifestDataset(
                records, transform, label_space=frozen["datasets"][name]["label_space"]
            ),
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            shuffle=False,
        )
        for name, records in groups.items()
    }
    print(
        "Authenticated model, frozen threshold and all 2,038 test images. Checking GPU readiness.",
        flush=True,
    )

    receipt["phase"] = "gpu_readiness"
    require(torch.cuda.is_available(), "CUDA unavailable")
    device = torch.device("cuda")
    torch.set_num_threads(config.num_threads)
    seed_everything(config.seed)
    props = torch.cuda.get_device_properties(device)
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu_name": props.name,
        "gpu_memory_bytes": props.total_memory,
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
        "driver_versions": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=3,
        )
        .strip()
        .splitlines(),
    }
    bound_env = binding["environment"]
    for key, value in environment.items():
        expected = (
            bound_env["packages"][key]
            if key in {"torch", "torchvision"}
            else bound_env[key]
        )
        require(value == expected, f"Bound GPU environment mismatch: {key}")
    session = SessionConfig(
        max_seconds=frozen["gpu"]["hard_timeout_seconds"],
        stop_temperature_c=frozen["gpu"]["stop_temperature_c"],
        max_cuda_reserved_mib=frozen["gpu"]["max_cuda_reserved_mib"],
    )
    session.validate()
    receipt.update(environment=environment, safeguards=frozen["gpu"])
    monitor = GPUMonitor(session.stop_temperature_c)
    torch.cuda.reset_peak_memory_stats(device)

    def guard():
        check_resources(monitor, device, session, started)
        check_telemetry(monitor)

    monitor.start()
    try:
        guard()
        model = build_densenet121(pretrained=False)
        model.load_state_dict(export["model_state"], strict=True)
        model.to(device).eval()
        guard()
        receipt["phase"] = "inference"
        results = {}
        for name, records in groups.items():
            results[name] = infer_dataset(
                model,
                loaders[name],
                records,
                device,
                name,
                frozen["threshold"],
                guard,
                receipt,
            )
            write_receipt(OUTPUT / f"{name}-metrics.json", results[name])
    finally:
        monitor.stop()
        receipt["gpu_telemetry"] = {
            "samples": [
                {key: value for key, value in row.items() if key != "gpu_uuid"}
                for row in monitor.samples
            ],
            "unavailable_reason": monitor.unavailable_reason,
            "overheated": monitor.overheated.is_set(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        }
    guard()
    require(
        file_sha256(checkpoint) == frozen["checkpoint_sha256"],
        "Checkpoint changed during inference",
    )
    write_receipt(
        OUTPUT / "metrics.json", {"threshold": frozen["threshold"], "datasets": results}
    )
    receipt.update(
        status="passed",
        phase="complete",
        duration_seconds=time.perf_counter() - started,
    )


def main():
    frozen = json.loads(CONFIG.read_bytes())
    if sys.argv[1:] == ["--worker"] and os.environ.get("M3A_SUPERVISED") == "1":
        from src.training.receipt_io import exception_details

        OUTPUT.mkdir(exist_ok=False)
        receipt = {"status": "failed", "images_inferred": {}}
        try:
            worker(frozen, receipt)
        except Exception as error:  # noqa: BLE001 - Preserve the worker failure receipt.
            receipt["exception"] = exception_details(error)
            traceback.print_exc()
        write_receipt(OUTPUT / "receipt.json", receipt)
        return int(receipt["status"] != "passed")
    receipt = supervise(
        [sys.executable, "-m", "results.ain320_frozen_evaluation", "--worker"],
        OUTPUT,
        max_seconds=frozen["gpu"]["hard_timeout_seconds"],
        cwd=Path.cwd(),
    )
    print(
        {
            key: receipt.get(key)
            for key in ("status", "phase", "images_inferred", "supervisor")
        }
    )
    return int(receipt["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
