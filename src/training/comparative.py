"""Exploratory comparison, reusing the existing supervised one-epoch engine."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlparse

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torchvision
import yaml

from src.data.comparative import load_partitions, training_class
from src.data.frozen_split import metadata_sha256
from src.data.manifest import file_sha256
from src.data.transforms import build_transform, seed_everything
from src.evaluation.comparative import (
    ComparativeDataset,
    choose_threshold,
    predict,
    save_predictions,
    summarize,
)
from src.models import build_densenet121
from src.models.resnet import build_resnet18
from src.training.baseline import (
    BaselineTrainer,
    ExperimentConfig,
    SessionConfig,
    controller_digest,
)
from src.training.full_data import check_telemetry, digest_state, monitor_receipt
from src.training.pilot import check_resources
from src.training.preflight import supervise, write_receipt
from src.training.receipt_io import exception_details
from src.training.smoke import GPUMonitor

CONFIG = Path("configs/comparative.yaml")
RUNS = {
    "A": {"architecture": "imagenet_resnet18_3class", "training_sources": "tbx11k"},
    "B": {"architecture": "imagenet_densenet121_3class", "training_sources": "mixed"},
}
MODELS = {
    "imagenet_densenet121_3class": (
        build_densenet121,
        torchvision.models.DenseNet121_Weights.IMAGENET1K_V1,
    ),
    "imagenet_resnet18_3class": (
        build_resnet18,
        torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    ),
}


def settings(run_id):
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if raw["runs"] != RUNS:
        raise ValueError("Comparison runs differ from the frozen A/B protocol")
    run = raw["runs"][run_id]
    config = ExperimentConfig(**raw["experiment"], architecture=run["architecture"])
    expected = asdict(ExperimentConfig())
    expected.update(max_epochs=1, architecture=run["architecture"])
    if asdict(config) != expected or raw["threshold"] != {
        "development": "tbx11k_validation_only",
        "target_precision": 0.8,
        "rule": "maximum_recall_then_minimum_fp_then_highest_threshold",
    }:
        raise ValueError("Comparison settings differ from the frozen A/B protocol")
    return raw, run, config


def binding(raw):
    return {
        "purpose": "exploratory_comparison",
        "config_sha256": metadata_sha256(CONFIG),
        "assignments_sha256": metadata_sha256(raw["external_assignments"]),
        "source_sha256": {
            p.as_posix(): file_sha256(p) for p in sorted(Path("src").rglob("*.py"))
        },
    }


def loaders_for(groups, config):
    generators = {
        name: torch.Generator().manual_seed(config.seed + i)
        for i, name in enumerate(groups)
    }
    loaders = {
        name: torch.utils.data.DataLoader(
            ComparativeDataset(
                rows,
                build_transform(training=name == "train", image_size=config.image_size),
            ),
            batch_size=config.batch_size,
            shuffle=name == "train",
            num_workers=0,
            generator=generators[name],
        )
        for name, rows in groups.items()
    }
    return loaders, generators


def verify_weights(raw, architecture):
    """Verify the cached ImageNet artifact byte for byte before construction."""
    _, weights = MODELS[architecture]
    path = (
        Path(torch.hub.get_dir())
        / "checkpoints"
        / Path(urlparse(weights.url).path).name
    )
    if not path.is_file():
        raise FileNotFoundError(f"Frozen ImageNet weights are missing: {path.name}")
    digest = file_sha256(path)
    if digest != raw["imagenet_weight_sha256"][architecture]:
        raise ValueError(f"Frozen ImageNet weight checksum mismatch: {path.name}")
    return {"url": weights.url, "sha256": digest}


# Hash the ordered sample IDs so a comparison can detect a missing or reordered case.
def ordered_id_sha256(rows):
    return hashlib.sha256("\n".join(r.sample_id for r in rows).encode()).hexdigest()


def prepare():
    report = {"cpu_only_preparation": True, "runs": {}, "weights": {}}
    for run_id in RUNS:
        raw, run, config = settings(run_id)
        groups = load_partitions(raw, run)
        report["runs"][run_id] = {
            "architecture": config.architecture,
            "partitions": {
                name: {
                    "count": len(rows),
                    "class_counts": dict(Counter(training_class(r) for r in rows)),
                    "ordered_id_sha256": ordered_id_sha256(rows),
                }
                for name, rows in groups.items()
            },
        }
    for architecture in MODELS:
        report["weights"][architecture] = verify_weights(raw, architecture)
    report["binding"] = binding(raw)
    report["cuda_initialized"] = torch.cuda.is_initialized()
    print(json.dumps(report, indent=2))


# A checkpoint on disk may come from an interrupted run. Check the recorded outcome before
# accepting it.
def completed_receipt(folder, expected_binding, run_id):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    if (
        receipt["status"] != "passed"
        or receipt.get("phase") != "complete"
        or receipt["run"] != run_id
        or receipt.get("binding") != expected_binding
        or receipt.get("supervisor", {}).get("worker_exit_code") != 0
        or receipt["supervisor"].get("forced_timeout") is not False
    ):
        raise ValueError(f"{folder.name} requires a successful supervised receipt")
    return receipt


def load_export(folder, expected_binding, run_id):
    receipt = completed_receipt(folder, expected_binding, run_id)
    path = folder / "best.pt"
    checkpoint_hash = file_sha256(path)
    if (
        receipt.get("completed_epoch") != 1
        or receipt.get("checkpoint_usable") is not True
        or checkpoint_hash != receipt["checkpoints"]["best"]["sha256"]
    ):
        raise ValueError("Training checkpoint authentication failed")
    export = torch.load(path, map_location="cpu", weights_only=True)
    if (
        export["binding"] != expected_binding
        or digest_state(export["model_state"]) != export["model_state_sha256"]
    ):
        raise ValueError("Changed export, source, configuration or split")
    return export, checkpoint_hash


# Bind a cutoff to the checkpoint that produced the development scores.
def load_threshold(folder, expected_binding, run_id, checkpoint_hash):
    receipt = completed_receipt(folder, expected_binding, run_id)
    path = folder / "threshold.json"
    if (
        file_sha256(path) != receipt["threshold_sha256"]
        or receipt.get("checkpoint_sha256") != checkpoint_hash
    ):
        raise ValueError("Development threshold receipt failed authentication")
    frozen = json.loads(path.read_bytes())
    threshold = frozen["threshold"]
    if (
        frozen["binding"] != expected_binding
        or frozen["checkpoint_sha256"] != checkpoint_hash
        or frozen["run"] != run_id
        or frozen["partition"] != "validation"
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Threshold has invalid provenance or range")
    return threshold


# Use the saved baseline predictions to compare models on exactly the same reserved images.
def historical_reference():
    """Restrict saved primary predictions to the shared comparison subsets."""
    raw, run, _ = settings("A")
    groups = load_partitions(raw, run)
    reference = raw["historical_reference"]
    results = {}
    selected = {}
    for name, source in reference["predictions"].items():
        if file_sha256(source) != reference["sha256"][name]:
            raise ValueError("Historical prediction evidence changed")
        ids = {r.sample_id for r in groups[name]}
        with Path(source).open(encoding="utf-8", newline="") as handle:
            source_rows = [
                row for row in csv.DictReader(handle) if row["sample_id"] in ids
            ]
        rows = []
        for row in source_rows:
            logits = [
                float(row[f"logit_{key}"]) for key in ("healthy", "sick_non_tb", "tb")
            ]
            rows.append(
                {
                    "sample_id": row["sample_id"],
                    "dataset": row["dataset"],
                    "true_class": int(row["true_internal_class"])
                    if name == "tbx11k_test"
                    else 2 * int(row["true_tb"]),
                    "argmax_class": max(range(3), key=logits.__getitem__),
                    "logit_healthy": logits[0],
                    "logit_sick_non_tb": logits[1],
                    "logit_tb": logits[2],
                    "tb_score": float(row["tb_score"]),
                }
            )
        if len(rows) != len(ids) or {row["sample_id"] for row in rows} != ids:
            raise ValueError("Historical subset membership mismatch")
        selected[name] = rows
        results[name] = summarize(
            rows, reference["threshold"], internal=name == "tbx11k_test"
        )
    output = Path("results/comparative/reference")
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in selected.items():
        save_predictions(output / f"{name}.csv", rows, reference["threshold"])
    write_receipt(
        output / "metrics.json",
        {
            "description": "Historical baseline restricted to previously exposed comparison subsets",
            "threshold": reference["threshold"],
            "sources": reference["sha256"],
            "datasets": results,
        },
    )


def execute(args, output, receipt):
    raw, run, config = settings(args.run)
    groups = load_partitions(raw, run)
    active_binding = {**binding(raw), "run": args.run}
    receipt.update(binding=active_binding, run=args.run)
    operation_groups = (
        {name: groups[name] for name in ("train", "validation")}
        if args.action == "train"
        else {"validation": groups["validation"]}
        if args.action == "develop"
        else {
            name: groups[name]
            for name in ("tbx11k_test", "shenzhen_test", "montgomery_test")
        }
    )
    if not torch.cuda.is_available():
        raise RuntimeError("Authorized Phase 2 requires CUDA; no fallback")
    device = torch.device("cuda")
    torch.set_num_threads(config.num_threads)
    seed_everything(config.seed)
    session = SessionConfig()
    receipt["environment"] = {
        "python": platform.python_version(),
        # Checkpoints are loaded with weights_only; TorchVersion is a str subclass.
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "gpu_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        "gpu_capability": list(torch.cuda.get_device_capability(device)),
        "driver_versions": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        .strip()
        .splitlines(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    active_binding["environment"] = receipt["environment"]
    # Authenticate stage prerequisites before touching validation or held-out bytes.
    if args.action == "train":
        weights = verify_weights(raw, config.architecture)
        receipt["initialization"] = {
            "kind": "fresh_imagenet",
            "weights_sha256": weights["sha256"],
        }
    else:
        export, checkpoint_hash = load_export(
            output.parent / "train", active_binding, args.run
        )
        receipt["checkpoint_sha256"] = checkpoint_hash
        if args.action == "evaluate":
            threshold = load_threshold(
                output.parent / "develop", active_binding, args.run, checkpoint_hash
            )
            receipt["threshold"] = threshold

    for rows in operation_groups.values():
        for record in rows:
            if file_sha256(record.image_path) != record.checksum_sha256:
                raise ValueError(f"Image provenance mismatch: {record.sample_id}")
    receipt["partitions"] = {name: len(rows) for name, rows in operation_groups.items()}
    receipt["ordered_partition_id_sha256"] = {
        name: ordered_id_sha256(rows) for name, rows in operation_groups.items()
    }
    receipt["phase"] = "initialization"
    monitor = GPUMonitor(session.stop_temperature_c)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    def guard():
        check_resources(monitor, device, session, started)
        check_telemetry(monitor)

    monitor.start()
    try:
        guard()
        factory, _ = MODELS[config.architecture]
        model = factory(pretrained=args.action == "train", allow_download=False).to(
            device
        )
        loaders, generators = loaders_for(operation_groups, config)
        guard()
        if args.action == "train":
            trainer = BaselineTrainer(
                model,
                loaders,
                generators,
                device=device,
                config=config,
                binding=active_binding,
            )
            last_log = 0.0

            def progress():
                nonlocal last_log
                if time.perf_counter() - last_log >= 5:
                    print(
                        json.dumps(
                            {
                                k: receipt.get(k)
                                for k in (
                                    "phase",
                                    "training_samples_this_epoch",
                                    "validation_samples_this_epoch",
                                    "optimizer_steps",
                                )
                            }
                        ),
                        flush=True,
                    )
                    last_log = time.perf_counter()

            training = trainer.train_epoch(
                guard=guard, receipt=receipt, progress=progress
            )
            metrics, seconds = trainer.validate(
                guard=guard, receipt=receipt, progress=progress
            )
            trainer.finish_epoch(training, metrics, seconds)
            trainer.save_best(output / "best.pt")
            trainer.save(output / "latest.pt")
            before = controller_digest(trainer)
            trainer.restore(output / "latest.pt")
            if before != controller_digest(trainer):
                raise ValueError(
                    "Continuation checkpoint failed exact state restoration"
                )
            receipt.update(
                history=trainer.history,
                completed_epoch=trainer.completed_epochs,
                checkpoint_usable=True,
                checkpoint_restored_exactly=True,
            )
            receipt["checkpoints"] = {
                name: {
                    "sha256": file_sha256(output / f"{name}.pt"),
                    "bytes": (output / f"{name}.pt").stat().st_size,
                }
                for name in ("best", "latest")
            }
        else:
            model.load_state_dict(export["model_state"], strict=True)
            if args.action == "develop":
                rows = predict(model, loaders["validation"], device, guard)
                save_predictions(output / "validation.csv", rows)
                # This cutoff belongs to this checkpoint. It is chosen on TBX11K validation before
                # either external cohort is scored.
                selected = choose_threshold(rows, raw["threshold"]["target_precision"])
                selected.update(
                    binding=active_binding,
                    checkpoint_sha256=checkpoint_hash,
                    partition="validation",
                    run=args.run,
                )
                write_receipt(output / "threshold.json", selected)
                receipt["threshold_sha256"] = file_sha256(output / "threshold.json")
            else:
                results = {}
                for name, loader in loaders.items():
                    part_started = time.perf_counter()
                    rows = predict(model, loader, device, guard)
                    save_predictions(output / f"{name}.csv", rows, threshold)
                    results[name] = summarize(
                        rows, threshold, internal=name == "tbx11k_test"
                    )
                    results[name]["wall_seconds"] = time.perf_counter() - part_started
                write_receipt(output / "metrics.json", results)
        guard()
        receipt.update(status="passed", phase="complete")
    finally:
        monitor.stop()
        monitor_receipt(receipt, monitor, device)
        receipt["duration_seconds"] = time.perf_counter() - started
        check_telemetry(monitor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "reference", "train", "develop", "evaluate")
    )
    parser.add_argument("--run", choices=tuple(RUNS))
    parser.add_argument("--execute-phase2", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
        return 0
    if args.action == "reference" and args.execute_phase2:
        historical_reference()
        return 0
    if not args.execute_phase2 or args.run is None or args.action == "reference":
        parser.error(
            "Phase 2 requires --run and --execute-phase2 after separate authorization"
        )
    output = Path("results/comparative") / args.run / args.action
    if args.worker:
        if os.environ.get("M3A_SUPERVISED") != "1":
            raise RuntimeError("Use the public supervised entry point")
        output.mkdir(exist_ok=False)
        receipt = {"status": "failed", "steps": [], "run": args.run}
        try:
            execute(args, output, receipt)
        except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001
            receipt.update(
                status="failed",
                checkpoint_usable=False,
                exception=exception_details(error),
            )
            traceback.print_exc()
        write_receipt(output / "receipt.json", receipt)
    else:
        receipt = supervise(
            [
                sys.executable,
                "-m",
                "src.training.comparative",
                args.action,
                "--run",
                args.run,
                "--execute-phase2",
                "--worker",
            ],
            output,
            max_seconds=3600,
            cwd=Path.cwd(),
        )
    print(
        json.dumps(
            {k: receipt.get(k) for k in ("status", "run", "phase", "supervisor")}
        )
    )
    return int(receipt["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
