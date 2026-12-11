"""Resume the three authenticated AIN 320 boundaries to cumulative epoch three."""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, replace
from importlib.metadata import distributions
from pathlib import Path

from src.data.frozen_split import metadata_sha256
from src.data.manifest import file_sha256
from src.data.transforms import seed_everything
from src.training import comparative as comparison
from src.training.baseline import BaselineTrainer, SessionConfig, controller_digest
from src.training.cpu_temperature import CPUTemperatureMonitor
from src.training.epoch import rng_snapshot
from src.training.full_data import (
    build_loaders,
    check_telemetry,
    digest_state,
    monitor_receipt,
)
from src.training.pilot import check_resources, state_sha256
from src.training.preflight import supervise, write_receipt
from src.training.receipt_io import exception_details
from src.training.smoke import GPUMonitor

torch = comparison.torch
ROOT = Path("results/comparative-extension")
READINESS = "readiness-final"
ORIGINS = {
    "A": (
        Path("results/comparative/A/train"),
        "a61f24e6dddf17c9a360aaadcc272258cbcafa1cf61ff722278b90d3f6c7d459",
    ),
    "B": (
        Path("results/comparative/B/train"),
        "da6df6689d87720636697e927f8c5c25845e21e5983953b9b8d8c57067fa522b",
    ),
    "historical": (
        Path("results/m3b-io-recovery/epoch-01-boundary-final"),
        "f8c862d8bef4390d36a6984c8331cde24e886bc7ac9e56941f497e6ca5ac4315",
    ),
}
RECOVERY_SHA = "0c00a243e23a4eac77957348b09111686a119af527ede60186c726275c470abf"
ADDED_COMPARISON_SOURCE = {
    "src/data/comparative.py",
    "src/evaluation/comparative.py",
    "src/models/resnet.py",
    "src/training/comparative.py",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def pinned(path, expected):
    require(file_sha256(path) == expected, f"Hash mismatch: {path}")
    return path


def checked_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    payload = state.pop("m3b_payload_sha256")
    require(digest_state(state) == payload, f"Checkpoint payload mismatch: {path}")
    return state


def environment(device):
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(comparison.torchvision.__version__),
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


def historical_transition(bound, source, live):
    """Permit only the reviewed comparison additions and exact driver transition."""
    origin = bound["environment"]
    require(
        set(source) - set(bound["source_sha256"]) == ADDED_COMPARISON_SOURCE,
        "Unexpected historical source additions",
    )
    require(
        all(source.get(k) == v for k, v in bound["source_sha256"].items()),
        "Historical bound source changed",
    )
    expected = {
        "python": live["python"],
        "system": platform.system(),
        "device": "cuda",
        "cuda_runtime": live["cuda"],
        "gpu_name": live["gpu"],
        "gpu_memory_bytes": live["gpu_memory_bytes"],
        "gpu_capability": live["gpu_capability"],
        "packages": {d.metadata["Name"]: d.version for d in distributions()},
        "num_threads": 2,
        "cublas_workspace_config": live["cublas_workspace_config"],
        "driver_versions": ["621.01"],
    }
    require(
        origin == expected and live["driver_versions"] == ["621.47"],
        "Historical environment differs beyond reviewed 621.01 to 621.47 transition",
    )
    return {**expected, "driver_versions": live["driver_versions"]}


# Carry the optimizer, random streams and learned parameters forward while extending the allowed
# epoch count.
def extension_state(state, old_config, binding):
    """Change the cap and controller stop flag on a derivative, retaining all learned state."""
    original = state["m3b_controller"]
    require(
        state["completed_epochs"] == original["completed_sessions"] == 1
        and original["experiment_config"] == asdict(old_config)
        and original["stale_epochs"] == 0
        and original["termination_reason"]
        == ("max_epochs" if old_config.max_epochs == 1 else None),
        "Origin controller is not the expected Epoch 1 boundary",
    )
    config = replace(old_config, max_epochs=3)
    updated = {
        **state,
        "binding": binding,
        "m3b_controller": {
            **original,
            "experiment_config": asdict(config),
            "termination_reason": None,
        },
    }
    return {**updated, "m3b_payload_sha256": digest_state(updated)}, config


# Verify the inherited checkpoint and its evidence before taking another optimizer step.
def authenticate(run, live):
    folder, receipt_sha = ORIGINS[run]
    receipt = read(pinned(folder / "receipt.json", receipt_sha))
    require(
        receipt["status"] == "passed"
        and receipt["checkpoint_usable"]
        and receipt["completed_epoch"] == 1,
        "Origin receipt is incomplete",
    )
    latest_sha = receipt["checkpoints"]["latest"]["sha256"]
    best_sha = receipt["checkpoints"]["best"]["sha256"]
    state = checked_state(pinned(folder / "latest.pt", latest_sha))
    best = torch.load(
        pinned(folder / "best.pt", best_sha), map_location="cpu", weights_only=True
    )
    old = state["binding"]
    require(
        best["binding"] == old
        and best["selected_epoch"] == 1
        and best["experiment_id"] == state["m3b_controller"]["experiment_id"]
        and digest_state(best["model_state"])
        == best["model_state_sha256"]
        == digest_state(state["best_model_state"])
        # The live state dict is an OrderedDict. The best export is a plain dict.
        == digest_state(dict(state["model_state"]))
        and state["best_validation"] == best["validation"],
        "Origin best export mismatch",
    )
    raw, condition, old_config = comparison.settings(
        "A" if run == "historical" else run
    )
    groups = comparison.load_partitions(raw, condition)
    groups = {k: groups[k] for k in ("train", "validation")}
    current = comparison.binding(raw)
    membership = {k: comparison.ordered_id_sha256(v) for k, v in groups.items()}
    expected_steps = len(groups["train"]) // 2
    require(
        len(groups["train"]) == (6420 if run == "B" else 5780)
        and len(groups["validation"]) == 1239
        and state["optimizer_steps"] == expected_steps
        and len(state["history"]) == 1
        and sorted(state["history"][0]["training_order"])
        == [record.sample_id for record in groups["train"]],
        "Origin partition or epoch history mismatch",
    )
    bound = old
    if run == "historical":
        recovery = read(pinned(folder / "io-recovery.json", RECOVERY_SHA))
        require(
            recovery["target_binding"] == old
            and state["io_recovery"] == recovery
            and receipt["session_completed"]
            and receipt["experiment_id"] == best["experiment_id"],
            "Historical I/O recovery provenance mismatch",
        )
        config_path = Path("configs/m3b.yaml")
        pinned(config_path, receipt["config_file_sha256"])
        base = comparison.yaml.safe_load(config_path.read_text(encoding="utf-8"))
        old_config = comparison.ExperimentConfig(**base["experiment"])
        require(
            asdict(old_config) == old["experiment"],
            "Historical scientific settings changed",
        )
        for part, values in old["partitions"].items():
            require(
                membership[part] == values["membership_sha256"],
                "Historical partition changed",
            )
        for key, path in (
            ("manifest", base["manifest"]),
            ("split", base["assignments"]),
            ("summary", base["summary"]),
        ):
            pinned(Path(path), old["inputs"][f"{key}_sha256"])
            if key != "summary":
                require(
                    metadata_sha256(path) == old["inputs"][f"{key}_lf_sha256"],
                    "Historical metadata changed",
                )
        new_env = historical_transition(old, current["source_sha256"], live)
        bound = {
            **old,
            "environment": new_env,
            "source_sha256": current["source_sha256"],
            "experiment": asdict(replace(old_config, max_epochs=3)),
        }
    else:
        require(
            old == receipt["binding"] == {**current, "run": run, "environment": live}
            and receipt["supervisor"]["worker_exit_code"] == 0
            and receipt["ordered_partition_id_sha256"] == membership,
            "Comparative origin binding changed",
        )
    provenance = {
        "latest_sha256": latest_sha,
        "best_sha256": best_sha,
        "receipt_sha256": receipt_sha,
        "origin_driver": old["environment"]["driver_versions"],
        "current_driver": live["driver_versions"],
    }
    binding = {
        **bound,
        "extension": {
            "max_epochs": 3,
            "run": run,
            "origin": provenance,
            "membership": membership,
            "runner_sha256": file_sha256(Path(__file__)),
        },
    }
    state, config = extension_state(state, old_config, binding)
    return state, config, groups


def metrics(matrix):
    result = {}
    for k, key in enumerate(("healthy", "sick_non_tb", "tb")):
        tp, actual, pred = matrix[k][k], sum(matrix[k]), sum(row[k] for row in matrix)
        result[key] = {
            "support": actual,
            "precision": tp / pred if pred else 0.0,
            "recall": tp / actual if actual else 0.0,
            "f1": 2 * tp / (pred + actual) if pred + actual else 0.0,
        }
    return result


# Continue from the verified boundary and record the new epoch separately.
def run_epoch(run, epoch, output, receipt):
    session = SessionConfig()
    device = torch.device("cuda")
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.set_num_threads(2)
    seed_everything(42)
    start = time.perf_counter()
    monitor = GPUMonitor(session.stop_temperature_c)
    cpu = CPUTemperatureMonitor(enabled=run == "historical")
    torch.cuda.reset_peak_memory_stats(device)
    monitor.start()
    cpu.start()

    def guard():
        check_resources(monitor, device, session, start)
        check_telemetry(monitor)

    last_log = -5.0

    def progress():
        nonlocal last_log
        if time.perf_counter() - last_log >= 5:
            print(
                json.dumps(
                    {
                        k: receipt.get(k)
                        for k in (
                            "phase",
                            "optimizer_steps",
                            "training_samples_this_epoch",
                            "validation_samples_this_epoch",
                        )
                    }
                ),
                flush=True,
            )
            last_log = time.perf_counter()

    try:
        guard()
        live = environment(device)
        state, config, groups = authenticate(run, live)
        binding = state["binding"]
        if epoch != 1:
            comparison.completed_receipt(output.parent / READINESS, binding, run)
        receipt.update(binding=binding, phase="input_verification", target_epoch=epoch)
        for records in groups.values():
            for record in records:
                guard()
                pinned(record.image_path, record.checksum_sha256)
        guard()
        loaders, generators = (
            build_loaders if run == "historical" else comparison.loaders_for
        )(groups, config)
        factory, _ = comparison.MODELS[config.architecture]
        trainer = BaselineTrainer(
            factory(pretrained=False),
            loaders,
            generators,
            device=device,
            config=config,
            binding=binding,
        )
        if epoch == 3:
            origin = output.parent / "epoch-02"
            old = comparison.completed_receipt(origin, binding, run)
            require(
                old["completed_epoch"] == 2 and old["checkpoint_usable"],
                "Epoch 2 receipt is incomplete",
            )
            trainer.restore(
                pinned(origin / "latest.pt", old["checkpoints"]["latest"]["sha256"])
            )
        else:
            with tempfile.TemporaryDirectory(prefix="ain320-extension-") as d:
                path = Path(d) / "resume.pt"
                torch.save(state, path)
                trainer.restore(path)
            require(
                digest_state(trainer.optimizer.state_dict())
                == digest_state(state["optimizer_state"])
                and digest_state(rng_snapshot(generators)) == digest_state(state["rng"])
                and trainer.controller_state() == state["m3b_controller"],
                "Live optimizer, RNG or controller differs from the authenticated boundary",
            )
        del state
        require(
            trainer.completed_epochs == max(1, epoch - 1)
            and not trainer.termination_reason,
            "Incorrect continuation boundary",
        )
        previous = trainer.optimizer_steps
        receipt.update(
            completed_epoch=trainer.completed_epochs,
            optimizer_steps=previous,
            phase="restored",
        )
        guard()
        if epoch == 1:
            return
        train = trainer.train_epoch(guard=guard, receipt=receipt, progress=progress)
        val, seconds = trainer.validate(guard=guard, receipt=receipt, progress=progress)
        trainer.finish_epoch(train, val, seconds)
        require(
            trainer.optimizer_steps == previous + len(loaders["train"]),
            "Unexpected update count",
        )
        trainer.save_best(output / "best.pt")
        trainer.save(output / "latest.pt")
        before = controller_digest(trainer)
        trainer.restore(output / "latest.pt")
        require(
            controller_digest(trainer) == before, "Continuation failed exact round-trip"
        )
        best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        require(
            best["binding"] == binding
            and best["selected_epoch"] == trainer.best["epoch"]
            and best["model_state_sha256"]
            == digest_state(best["model_state"])
            == digest_state(trainer.best_model),
            "Best export verification failed",
        )
        receipt.update(
            completed_epoch=epoch,
            optimizer_steps=trainer.optimizer_steps,
            training_loss=train["training_loss"],
            training_seconds=train["training_seconds"],
            validation=val,
            validation_seconds=seconds,
            per_class=metrics(val["confusion_matrix"]),
            history=trainer.history,
            best_epoch=trainer.best["epoch"],
            checkpoint_usable=True,
            checkpoint_restored_exactly=True,
            checkpoints={
                k: {
                    "sha256": file_sha256(output / f"{k}.pt"),
                    "bytes": (output / f"{k}.pt").stat().st_size,
                }
                for k in ("latest", "best")
            },
        )
        receipt["phase"] = "threshold_development"
        rows = comparison.predict(trainer.model, loaders["validation"], device, guard)
        require(
            sum(row["argmax_class"] == row["true_class"] for row in rows) / len(rows)
            == val["accuracy"],
            "Validation predictions disagree with checkpoint-selection metrics",
        )
        comparison.save_predictions(output / "validation.csv", rows)
        try:
            selected = comparison.choose_threshold(rows, 0.8)
        except ValueError as error:
            if not str(error).startswith("Validation precision target unattainable"):
                raise
            selected = {
                "status": "unattainable",
                "threshold": None,
                "target_precision": 0.8,
            }
        else:
            selected.update(
                status="selected",
                tn=sum(row["true_class"] != 2 for row in rows) - selected["fp"],
            )
        selected.update(
            epoch=epoch,
            partition="validation",
            current_model_sha256=state_sha256(trainer.model),
            latest_sha256=receipt["checkpoints"]["latest"]["sha256"],
            predictions_sha256=file_sha256(output / "validation.csv"),
        )
        write_receipt(output / "threshold.json", selected)
        receipt["threshold_sha256"] = file_sha256(output / "threshold.json")
        guard()
    finally:
        monitor.stop()
        cpu.stop()
        monitor_receipt(receipt, monitor, device)
        receipt["cpu_monitor"] = cpu.receipt()
        receipt["duration_seconds"] = time.perf_counter() - start
        check_telemetry(monitor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=tuple(ORIGINS))
    parser.add_argument(
        "epoch",
        type=int,
        choices=(1, 2, 3),
        help="1 verifies the inherited boundary only",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    # Before continuing any model, confirm all three starting boundaries passed the same readiness
    # check.
    if args.epoch == 2:
        for run in ORIGINS:
            ready = read(ROOT / run / READINESS / "receipt.json")
            require(
                ready["status"] == "passed"
                and ready["supervisor"]["worker_exit_code"] == 0
                and ready["binding"]["extension"]["runner_sha256"]
                == file_sha256(Path(__file__)),
                f"Missing current successful readiness: {run}",
            )
        if args.run != "A":
            prior = "A" if args.run == "B" else "B"
            prior_receipt = read(ROOT / prior / "epoch-03" / "receipt.json")
            require(
                prior_receipt["status"] == "passed"
                and prior_receipt["completed_epoch"] == 3
                and prior_receipt["supervisor"]["worker_exit_code"] == 0,
                "Previous model is incomplete",
            )
    output = (
        ROOT / args.run / (READINESS if args.epoch == 1 else f"epoch-{args.epoch:02}")
    )
    if args.worker:
        require(
            os.environ.get("M3A_SUPERVISED") == "1", "Use the supervised entry point"
        )
        output.mkdir(exist_ok=False)
        receipt = {
            "run": args.run,
            "status": "failed",
            "steps": [],
            "phase": "readiness",
        }
        try:
            # Epoch 1 readiness restores the source boundary without an update.
            run_epoch(args.run, args.epoch, output, receipt)
            receipt.update(status="passed", phase="complete")
        except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001
            receipt["exception"] = exception_details(error)
            traceback.print_exc()
        write_receipt(output / "receipt.json", receipt)
    else:
        receipt = supervise(
            [
                sys.executable,
                "-B",
                "-m",
                "scripts.comparative_extension",
                args.run,
                str(args.epoch),
                "--worker",
            ],
            output,
            max_seconds=3600,
            cwd=Path.cwd(),
        )
    print(
        json.dumps(
            {
                k: receipt.get(k)
                for k in (
                    "status",
                    "phase",
                    "completed_epoch",
                    "optimizer_steps",
                    "exception",
                    "supervisor",
                )
            }
        ),
        flush=True,
    )
    return int(receipt["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
