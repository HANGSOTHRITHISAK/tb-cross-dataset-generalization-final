"""One approved M3B boundary migration; never train or overwrite prior evidence."""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path

import torch

from src.data.frozen_split import load_frozen_tbx11k, metadata_sha256
from src.data.manifest import file_sha256
from src.training.baseline import ExperimentConfig, read_config, stopping_state
from src.training.epoch import finite_state
from src.training.full_data import ROOT, digest_state, full_partitions
from src.training.pilot import class_counts

CHECKPOINT_SHA256 = "40faa0e1e6ca237c7ddff0326e449e26d8fd712ef1954180728165e5aa78d137"
RECEIPT_SHA256 = "d11784f1ffa744585afd71c3c79baddec6ee563552ee8f25334b06f74f35ab0a"
BEST_SHA256 = "eef13bc46c8a5b10fdde9e95d1cd56a7c62f92ffd826544bed77c79e9567a34c"
EXPERIMENT_ID = "2da1f989-d938-46fb-9dfb-390afbb1dbe1"
MODULE = "src/training/driver_migration.py"
TELEMETRY_MODULE = "src/training/smoke.py"
APPROVAL = "Research HQ 2026-10-30 controlled NVIDIA driver migration"


def migrate_state(state, best, receipt, target_binding, *, migration_id):
    """Pure validated transformation, also exercised with disposable fixtures."""
    state, best, receipt = copy.deepcopy((state, best, receipt))
    payload = state.pop("m3b_payload_sha256", None)
    if payload != digest_state(state):
        raise ValueError("Corrupt continuation payload")
    finite_state(state)
    finite_state(best)
    controller = state["m3b_controller"]
    if not (
        receipt.get("status") == "passed"
        and receipt.get("session_completed") is True
        and receipt.get("checkpoint_usable") is True
        and receipt.get("experiment_id")
        == controller["experiment_id"]
        == best["experiment_id"]
        and receipt.get("completed_epoch") == state["completed_epochs"] == 1
        and state["optimizer_steps"] == receipt.get("optimizer_steps")
        and not receipt.get("experiment_finished")
        and controller["completed_sessions"] == 1
        and controller["version"] == 1
        and state["format_version"] == 1
        and "environment_migration" not in state
    ):
        raise ValueError("Requires an authentic successful unmigrated epoch-1 boundary")
    config = ExperimentConfig(**controller["experiment_config"])
    config.validate()
    stale, reason, selected = stopping_state(state["history"], config)
    if (stale, reason, selected) != (
        controller["stale_epochs"],
        controller["termination_reason"],
        state["best_validation"],
    ) or reason is not None:
        raise ValueError("Invalid selection or stopping state")
    old = state["binding"]
    if not (
        old == best["binding"]
        and old["experiment"] == asdict(config) == receipt["experiment_config"]
        and old["environment"] == receipt["environment"]
        and old["source_sha256"] == receipt["implementation"]["source_sha256"]
        and old["inputs"] == receipt["inputs"]
        and old["partitions"] == receipt["partitions"]
        and old["model_initialization"] == receipt["model_initialization"]
        and best["validation"] == state["best_validation"] == receipt["best_validation"]
        and best["selected_epoch"] == selected["epoch"]
        and digest_state(best["model_state"])
        == best["model_state_sha256"]
        == digest_state(state["best_model_state"])
    ):
        raise ValueError("Receipt/best/checkpoint bindings disagree")
    expected = copy.deepcopy(old)
    if expected["environment"]["driver_versions"] != ["610.88"]:
        raise ValueError("Unapproved origin driver")
    expected["environment"]["driver_versions"] = ["621.01"]
    if MODULE in expected["source_sha256"]:
        raise ValueError("Origin already contains migration implementation")
    expected["source_sha256"][MODULE] = target_binding["source_sha256"].get(MODULE)
    if TELEMETRY_MODULE not in expected["source_sha256"]:
        raise ValueError("Missing original telemetry implementation")
    expected["source_sha256"][TELEMETRY_MODULE] = target_binding["source_sha256"].get(
        TELEMETRY_MODULE
    )
    if (
        not all(expected["source_sha256"].get(p) for p in (MODULE, TELEMETRY_MODULE))
        or expected != target_binding
    ):
        raise ValueError("Unapproved scientific, source or environment drift")
    record = {
        "schema_version": 1,
        "migration_id": migration_id,
        "approval": APPROVAL,
        "experiment_id": controller["experiment_id"],
        "completed_epoch": 1,
        "from_binding": old,
        "to_binding": target_binding,
        "qualification": "Cross-driver bitwise equivalence is not guaranteed",
        "new_optimizer_updates": 0,
        "new_validation_passes": 0,
    }
    state["binding"] = copy.deepcopy(target_binding)
    state["environment_migration"] = record
    state["m3b_payload_sha256"] = digest_state(state)
    best["binding"] = copy.deepcopy(target_binding)
    best["environment_migration"] = record
    return state, best, record


def current_binding(old):
    """Observe runtime/metadata without image decoding, optimization or evaluation."""
    import hashlib

    environment = {
        "python": platform.python_version(),
        "system": platform.system(),
        "cuda_runtime": torch.version.cuda,
        "device": "cuda",
        "packages": {d.metadata["Name"]: d.version for d in distributions()},
        "num_threads": 2,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    if not torch.cuda.is_available():
        raise ValueError("Required CUDA device unavailable")
    props = torch.cuda.get_device_properties(0)
    environment.update(
        gpu_name=props.name,
        gpu_memory_bytes=props.total_memory,
        driver_versions=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        .strip()
        .splitlines(),
        gpu_capability=list(torch.cuda.get_device_capability(0)),
    )
    binding = copy.deepcopy(old)
    binding["environment"] = environment
    binding["source_sha256"] = {
        p.relative_to(ROOT).as_posix(): file_sha256(p)
        for p in sorted((ROOT / "src").rglob("*.py"))
    }
    raw, config = read_config(ROOT / "configs/m3b.yaml")
    config.validate()
    binding["experiment"] = asdict(config)
    binding["inputs"] = {
        "manifest_sha256": file_sha256(ROOT / raw["manifest"]),
        "split_sha256": file_sha256(ROOT / raw["assignments"]),
        "summary_sha256": file_sha256(ROOT / raw["summary"]),
        "manifest_lf_sha256": metadata_sha256(ROOT / raw["manifest"]),
        "split_lf_sha256": metadata_sha256(ROOT / raw["assignments"]),
    }
    records = load_frozen_tbx11k(
        ROOT / raw["manifest"],
        ROOT / raw["assignments"],
        summary=ROOT / raw["summary"],
        expected_split_sha256=raw["split_sha256"],
    )
    binding["partitions"] = {
        name: {
            "sample_count": len(subset),
            "class_counts": class_counts(subset, name),
            "membership_sha256": hashlib.sha256(
                "\n".join(r.sample_id for r in subset).encode()
            ).hexdigest(),
        }
        for name, subset in full_partitions(records).items()
    }
    weights = Path(torch.hub.get_dir()) / "checkpoints/densenet121-a639ec97.pth"
    if file_sha256(weights) != old["model_initialization"]["weights_sha256"]:
        raise ValueError("Cached initialization weights changed")
    return binding


def prepare(output):
    """Pinned real migration; public API cannot select a different origin/policy."""
    output = Path(output).resolve()
    if output.exists() or (ROOT / "results/m3b-baseline/session-02").exists():
        raise FileExistsError("Use a fresh migration directory before any Session 2")
    prior = ROOT / "results/m3b-baseline/session-01"
    if output == prior or output.is_relative_to(prior) or prior.is_relative_to(output):
        raise ValueError("Migration output must be separate from original evidence")
    policy_path = ROOT / "configs/m3b-driver-migration.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy != {
        "approval": APPROVAL,
        "target_source_sha256": {
            p: file_sha256(ROOT / p) for p in (MODULE, TELEMETRY_MODULE)
        },
    }:
        raise ValueError(
            "Migration implementation does not match recorded approval artifact"
        )
    for name, expected in [
        ("latest.pt", CHECKPOINT_SHA256),
        ("best.pt", BEST_SHA256),
        ("receipt.json", RECEIPT_SHA256),
    ]:
        if file_sha256(prior / name) != expected:
            raise ValueError("Original artifact authentication failed: " + name)
    if (prior / "latest.pt").stat().st_size != 113005209:
        raise ValueError("Original checkpoint size changed")
    state = torch.load(prior / "latest.pt", map_location="cpu", weights_only=True)
    best = torch.load(prior / "best.pt", map_location="cpu", weights_only=True)
    receipt = json.loads((prior / "receipt.json").read_text(encoding="utf-8"))
    if state["m3b_controller"]["experiment_id"] != EXPERIMENT_ID:
        raise ValueError("Unapproved experiment")
    for name, expected in [("latest", CHECKPOINT_SHA256), ("best", BEST_SHA256)]:
        if receipt["checkpoints"][name]["sha256"] != expected:
            raise ValueError("Original receipt checkpoint hash mismatch")
    if file_sha256(ROOT / "configs/m3b.yaml") != receipt["config_file_sha256"]:
        raise ValueError("Original scientific config file changed")
    target = current_binding(state["binding"])
    migration_id = str(uuid.uuid4())
    migrated, migrated_best, record = migrate_state(
        state, best, receipt, target, migration_id=migration_id
    )
    # Only derived files are written. A failure leaves an explicitly unusable receipt.
    output.mkdir(parents=True, exist_ok=False)
    try:
        for name, value in [("latest", migrated), ("best", migrated_best)]:
            torch.save(value, output / (name + ".pt"))
            if digest_state(
                torch.load(
                    output / (name + ".pt"), map_location="cpu", weights_only=True
                )
            ) != digest_state(value):
                raise ValueError("Derivative checkpoint readback mismatch")
        record.update(
            created_utc=datetime.now(UTC).isoformat(),
            original_artifacts={
                "latest": CHECKPOINT_SHA256,
                "best": BEST_SHA256,
                "receipt": RECEIPT_SHA256,
            },
            policy_sha256=file_sha256(policy_path),
            module_sha256=file_sha256(ROOT / MODULE),
        )
        # The checkpoint embeds the immutable transition; this sidecar adds file-level evidence.
        record["derivative_checkpoints"] = {
            name: {
                "filename": name + ".pt",
                "bytes": (output / (name + ".pt")).stat().st_size,
                "sha256": file_sha256(output / (name + ".pt")),
            }
            for name in ("latest", "best")
        }
        (output / "migration.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        # Carry boundary facts only; old GPU telemetry, timings, step logs and
        # supervisor output remain exclusively in the authenticated original.
        boundary_fields = (
            "status",
            "session_completed",
            "checkpoint_usable",
            "experiment_id",
            "completed_epoch",
            "optimizer_steps",
            "history",
            "best_epoch",
            "best_validation",
            "stale_epochs",
            "termination_reason",
            "experiment_finished",
            "session_number",
            "experiment_config",
            "session_config",
            "config_file_sha256",
            "inputs",
            "partitions",
            "model_initialization",
        )
        derived_receipt = {key: copy.deepcopy(receipt[key]) for key in boundary_fields}
        derived_receipt.update(
            purpose="M3B_migrated_completed_boundary_no_new_epoch",
            session_outcome="completed_epoch1_boundary_migrated_no_training",
            run_id=migration_id,
            environment=target["environment"],
            implementation={
                "git_commit": subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True
                ).strip(),
                "source_sha256": target["source_sha256"],
            },
            checkpoints=record["derivative_checkpoints"],
            environment_migration=record,
            migration_record_sha256=file_sha256(output / "migration.json"),
            inherited_session_completed=True,
            new_optimizer_updates=0,
            new_validation_passes=0,
            original_session_run_id=receipt["run_id"],
        )
        # session_completed authenticates the inherited complete epoch, never a new epoch.
        (output / "receipt.json").write_text(
            json.dumps(derived_receipt, indent=2), encoding="utf-8"
        )
    except BaseException:
        (output / "receipt.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "session_completed": False,
                    "checkpoint_usable": False,
                    "purpose": "failed_migration",
                }
            ),
            encoding="utf-8",
        )
        raise
    return record


def prepare_io_recovery(output):
    """CPU-only, pinned epoch-1 source transition; environment recheck remains required."""
    torch.set_num_threads(2)
    prior = ROOT / "results/m3b-driver-migration-2026-10-30/migrated-epoch-01-final"
    pins = {
        "latest.pt": "2ce72cddf64dad488e69061b9f64d18cabc226cd6e0988ea69feaacf1bf49727",
        "best.pt": "c54a0ca8576eb746169e37704168e4989f09c0af355ca750a55fc180667ecfa3",
        "receipt.json": "5544568dd0787bbd9317f0adca9ce53f90fbebe2993c12a232766bb1850f12eb",
        "migration.json": "551cda106a67d23861d58d97babcad3edcf9691ad54b0c6dd2ebc269ffd8e0fa",
    }
    for name, expected in pins.items():
        if file_sha256(prior / name) != expected:
            raise ValueError("I/O transition origin authentication failed")
    policy_path = ROOT / "configs/m3b-io-recovery.json"
    policy = json.loads(policy_path.read_text())
    source = {
        p.relative_to(ROOT).as_posix(): file_sha256(p)
        for p in sorted((ROOT / "src").rglob("*.py"))
    }
    if policy["target_source_sha256"] != source:
        raise ValueError("Unreviewed recovery source")
    state = torch.load(prior / "latest.pt", map_location="cpu", weights_only=True)
    best = torch.load(prior / "best.pt", map_location="cpu", weights_only=True)
    receipt = json.loads((prior / "receipt.json").read_text())
    payload = state.pop("m3b_payload_sha256")
    if (
        digest_state(state) != payload
        or policy["origin_source_sha256"] != state["binding"]["source_sha256"]
    ):
        raise ValueError("Recovery origin payload/source mismatch")
    allowed = {
        "src/training/receipt_io.py",
        "src/training/pilot.py",
        "src/training/preflight.py",
        "src/training/baseline.py",
        "src/training/baseline_session.py",
        "src/training/driver_migration.py",
    }
    old = state["binding"]["source_sha256"]
    changes = {p for p in set(old) | set(source) if old.get(p) != source.get(p)}
    if changes != allowed:
        raise ValueError("Unapproved recovery source scope")
    if (
        receipt["status"] != "passed"
        or not receipt["checkpoint_usable"]
        or not receipt["session_completed"]
        or state["completed_epochs"] != 1
        or state["optimizer_steps"] != 2890
        or receipt["experiment_id"] != EXPERIMENT_ID
    ):
        raise ValueError("Invalid recovery boundary")
    if file_sha256(ROOT / "configs/m3b.yaml") != receipt["config_file_sha256"]:
        raise ValueError("Scientific configuration changed")
    _, config = read_config(ROOT / "configs/m3b.yaml")
    config.validate()
    if asdict(config) != state["binding"]["experiment"]:
        raise ValueError("Scientific parameters changed")
    before = digest_state({k: v for k, v in state.items() if k != "binding"})
    record = {
        "purpose": "I/O recovery source transition, no training",
        "origin_artifacts": pins,
        "origin_binding": copy.deepcopy(state["binding"]),
        "policy_sha256": file_sha256(policy_path),
        "experiment_id": EXPERIMENT_ID,
        "new_optimizer_updates": 0,
        "new_validation_passes": 0,
        "runtime_environment_revalidation_required": True,
    }
    state["binding"]["source_sha256"] = source
    best["binding"] = copy.deepcopy(state["binding"])
    if before != digest_state({k: v for k, v in state.items() if k != "binding"}):
        raise ValueError("Recovery changed continuation state")
    record["target_binding"] = copy.deepcopy(state["binding"])
    state["io_recovery"] = record
    best["io_recovery"] = record
    state["m3b_payload_sha256"] = digest_state(state)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        for name, value in (("latest", state), ("best", best)):
            torch.save(value, output / (name + ".pt"))
            if digest_state(
                torch.load(
                    output / (name + ".pt"), map_location="cpu", weights_only=True
                )
            ) != digest_state(value):
                raise ValueError("Recovery readback failed")
        (output / "io-recovery.json").write_text(json.dumps(record, indent=2))
        receipt.update(
            purpose="M3B_inherited_epoch1_io_recovery_no_training",
            io_recovery=record,
            io_recovery_sha256=file_sha256(output / "io-recovery.json"),
        )
        receipt["implementation"]["source_sha256"] = source
        receipt["checkpoints"] = {
            name: {
                "sha256": file_sha256(output / (name + ".pt")),
                "bytes": (output / (name + ".pt")).stat().st_size,
                "filename": name + ".pt",
            }
            for name in ("latest", "best")
        }
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2))
    except BaseException:
        (output / "receipt.json").write_text(
            json.dumps(
                {
                    "status": "failed",
                    "checkpoint_usable": False,
                    "session_completed": False,
                }
            )
        )
        raise
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--io-recovery", action="store_true")
    args = parser.parse_args()
    if args.io_recovery:
        prepare_io_recovery(args.output_dir)
        print("I/O source transition complete; no training executed")
        return
    record = prepare(args.output_dir)
    print(
        json.dumps(
            {
                "migration_id": record["migration_id"],
                "new_optimizer_updates": 0,
                "new_validation_passes": 0,
                "session02_authorized": False,
            }
        )
    )


if __name__ == "__main__":
    main()
