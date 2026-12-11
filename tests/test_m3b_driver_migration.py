# Only the reviewed driver transition may carry the old model state forward.
from __future__ import annotations

import copy
import json
import os
import time

import pytest
import torch

from src.training import baseline, full_data, pilot
from src.training import driver_migration as migration
from src.training.epoch import rng_snapshot
from src.training.smoke import GPUMonitor
from tests import test_m2, test_m3b

development_fixture = test_m2.development_fixture


def origin(fixture, path, device="cpu"):
    binding = {
        "purpose": "M3B",
        "experiment": baseline.asdict(baseline.ExperimentConfig()),
        "environment": {
            "driver_versions": ["610.88"],
            "device": device,
            "packages": {"fixture": "1"},
        },
        "source_sha256": {
            "src/old.py": "unchanged",
            migration.TELEMETRY_MODULE: "old-telemetry",
        },
        "inputs": {"fixture": "frozen"},
        "partitions": {"fixture": "frozen"},
        "model_initialization": {"fixture": "seed42"},
    }
    trainer = test_m3b.make_trainer(fixture, device, binding)
    test_m3b.fixture_epoch(trainer)
    trainer.save(path / "latest.pt")
    trainer.save_best(path / "best.pt")
    state = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
    best = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    receipt = {
        "status": "passed",
        "session_completed": True,
        "checkpoint_usable": True,
        "experiment_finished": False,
        "experiment_id": trainer.experiment_id,
        "completed_epoch": 1,
        "optimizer_steps": trainer.optimizer_steps,
        "experiment_config": binding["experiment"],
        "environment": binding["environment"],
        "implementation": {"source_sha256": binding["source_sha256"]},
        "inputs": binding["inputs"],
        "partitions": binding["partitions"],
        "model_initialization": binding["model_initialization"],
        "best_validation": trainer.best,
    }
    target = copy.deepcopy(binding)
    target["environment"]["driver_versions"] = ["621.01"]
    target["source_sha256"][migration.MODULE] = "approved-module-digest"
    target["source_sha256"][migration.TELEMETRY_MODULE] = "approved-telemetry-digest"
    return trainer, state, best, receipt, target


def test_pure_transition_preserves_all_state(development_fixture, tmp_path):
    trainer, state, best, receipt, target = origin(development_fixture, tmp_path)
    original_digest = full_data.digest_state((state, best, receipt, target))
    result, selected, record = migration.migrate_state(
        state, best, receipt, target, migration_id="fixture"
    )
    assert full_data.digest_state((state, best, receipt, target)) == original_digest
    for key in state.keys() - {"binding", "m3b_payload_sha256"}:
        assert full_data.digest_state(result[key]) == full_data.digest_state(state[key])
    assert result["m3b_controller"]["experiment_id"] == trainer.experiment_id
    assert selected["binding"] == result["binding"] == target
    assert record["from_binding"] == state["binding"]
    assert record["to_binding"]["environment"]["driver_versions"] == ["621.01"]
    assert record["new_optimizer_updates"] == record["new_validation_passes"] == 0
    path = tmp_path / "migrated.pt"
    torch.save(result, path)
    restored = test_m3b.make_trainer(development_fixture, binding=target)
    restored.restore(path)
    assert pilot.state_sha256(restored.model) == state["model_sha256"]
    assert baseline.controller_digest(restored) == baseline.controller_digest(trainer)
    # Default restore still refuses the old environment even when migration code exists.
    with pytest.raises(ValueError, match="Changed scientific"):
        restored.restore(tmp_path / "latest.pt")


@pytest.mark.parametrize(
    "change",
    [
        "driver",
        "origin_driver",
        "package",
        "source",
        "extra_source",
        "missing_source",
        "inputs",
        "config",
        "purpose",
        "failed",
        "partial",
        "unusable",
        "epoch",
        "experiment",
        "payload",
        "best",
        "repeat",
    ],
)
def test_unapproved_migration_rejected(development_fixture, tmp_path, change):
    _, state, best, receipt, target = origin(development_fixture, tmp_path)
    if change == "driver":
        target["environment"]["driver_versions"] = ["622.00"]
    elif change == "origin_driver":
        state["binding"]["environment"]["driver_versions"] = ["609.00"]
        receipt["environment"] = copy.deepcopy(state["binding"]["environment"])
        best["binding"] = copy.deepcopy(state["binding"])
        state["m3b_payload_sha256"] = full_data.digest_state(
            {k: v for k, v in state.items() if k != "m3b_payload_sha256"}
        )
    elif change == "package":
        target["environment"]["packages"]["fixture"] = "2"
    elif change == "source":
        target["source_sha256"]["src/old.py"] = "changed"
    elif change == "extra_source":
        target["source_sha256"]["src/extra.py"] = "new"
    elif change == "missing_source":
        target["source_sha256"].pop(migration.MODULE)
    elif change == "inputs":
        target["inputs"] = {"fixture": "changed"}
    elif change == "config":
        target["experiment"]["patience"] = 4
    elif change == "purpose":
        target["purpose"] = "M3A"
    elif change == "failed":
        receipt["status"] = "failed"
    elif change == "partial":
        receipt["session_completed"] = False
    elif change == "unusable":
        receipt["checkpoint_usable"] = False
    elif change == "epoch":
        receipt["completed_epoch"] = 2
    elif change == "experiment":
        receipt["experiment_id"] = "different"
    elif change == "payload":
        state["rng"]["torch_cpu"][0] ^= 1
    elif change == "best":
        best["model_state"]["classifier.bias"] += 1
    elif change == "repeat":
        state, best, _ = migration.migrate_state(
            state, best, receipt, target, migration_id="first"
        )
    with pytest.raises(ValueError):
        migration.migrate_state(state, best, receipt, target, migration_id="denied")


def test_public_policy_pin_before_checkpoint_read(tmp_path, monkeypatch):
    monkeypatch.setattr(migration, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / migration.MODULE).parent.mkdir(parents=True)
    (tmp_path / migration.MODULE).write_text("changed source")
    (tmp_path / migration.TELEMETRY_MODULE).write_text("fixture telemetry")
    (tmp_path / "configs/m3b-driver-migration.json").write_text(
        json.dumps({"approval": migration.APPROVAL, "target_source_sha256": {}})
    )
    with pytest.raises(ValueError, match="implementation"):
        migration.prepare(tmp_path / "derivative")
    assert not (tmp_path / "derivative").exists()


def test_public_origin_pin_before_deserialization(tmp_path, monkeypatch):
    monkeypatch.setattr(migration, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    module = tmp_path / migration.MODULE
    module.parent.mkdir(parents=True)
    module.write_text("fixture")
    (tmp_path / migration.TELEMETRY_MODULE).write_text("fixture telemetry")
    (tmp_path / "configs/m3b-driver-migration.json").write_text(
        json.dumps(
            {
                "approval": migration.APPROVAL,
                "target_source_sha256": {
                    migration.MODULE: migration.file_sha256(module),
                    migration.TELEMETRY_MODULE: migration.file_sha256(
                        tmp_path / migration.TELEMETRY_MODULE
                    ),
                },
            }
        )
    )
    prior = tmp_path / "results/m3b-baseline/session-01"
    prior.mkdir(parents=True)
    (prior / "latest.pt").write_bytes(b"not authenticated")
    monkeypatch.setattr(
        torch, "load", lambda *a, **kw: pytest.fail("must authenticate before unpickle")
    )
    with pytest.raises(ValueError, match="authentication"):
        migration.prepare(tmp_path / "derivative")
    assert not (tmp_path / "derivative").exists()


@pytest.mark.skipif(
    os.environ.get("M3B_TEST_CUDA_FIXTURES") != "1",
    reason="Explicit bounded CUDA fixture opt-in",
)
def test_cuda_migrated_fixture_repeated_continuation(development_fixture, tmp_path):
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    started = time.perf_counter()
    safety = baseline.SessionConfig(max_seconds=90)
    monitor = GPUMonitor(80)
    monitor.start()

    def guard():
        pilot.check_resources(monitor, torch.device("cuda"), safety, started)
        full_data.check_telemetry(monitor)

    try:
        guard()
        assert (torch.tensor([1.0, 2.0], device="cuda") * 2).cpu().tolist() == [
            2.0,
            4.0,
        ]
        _, state, best, receipt, target = origin(development_fixture, tmp_path, "cuda")
        migrated, _, _ = migration.migrate_state(
            state, best, receipt, target, migration_id="synthetic-only"
        )
        path = tmp_path / "migrated.pt"
        torch.save(migrated, path)
        observed = []
        for _ in range(2):
            trainer = test_m3b.make_trainer(development_fixture, "cuda", target)
            trainer.restore(path)
            assert baseline.controller_digest(trainer) == full_data.digest_state(
                {
                    "engine": full_data.digest_state(
                        {
                            "optimizer": state["optimizer_state"],
                            "scaler": state["scaler_state"],
                            "rng": state["rng"],
                            "completed_epochs": state["completed_epochs"],
                            "optimizer_steps": state["optimizer_steps"],
                            "best": state["best_validation"],
                            "best_model": state["best_model_state"],
                            "history": state["history"],
                        }
                    ),
                    "controller": state["m3b_controller"],
                }
            )
            guard()
            r = {"steps": []}
            training = trainer.train_epoch(guard=guard, receipt=r)
            metrics, seconds = trainer.validate(guard=guard, receipt=r)
            trainer.finish_epoch(training, metrics, seconds)
            observed.append(
                (
                    pilot.state_sha256(trainer.model),
                    full_data.digest_state(trainer.optimizer.state_dict()),
                    full_data.digest_state(rng_snapshot(trainer.generators)),
                    [s["loss"] for s in r["steps"]],
                    [s["sample_ids"] for s in r["steps"]],
                )
            )
            assert trainer.optimizer_steps == 6 and trainer.completed_epochs == 2
        assert observed[0] == observed[1]
        guard()
    finally:
        monitor.stop()
        full_data.check_telemetry(monitor)


@pytest.mark.parametrize(
    "temperature,expected,trips",
    [
        ("52.80", 52.8, False),
        ("79.99", 79.99, False),
        ("80.00", 80, True),
        ("80.01", 80.01, True),
        ("NaN", None, False),
        ("inf", None, False),
        ("N/A", None, False),
    ],
)
def test_fractional_telemetry_keeps_strict_guard(
    monkeypatch, temperature, expected, trips
):
    from types import SimpleNamespace

    from src.training import smoke

    monkeypatch.setattr(
        smoke.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            stdout=f"redacted, RTX 2060, {temperature}, 1, 400, Not Active"
        ),
    )
    monitor = GPUMonitor(80)
    monitor.sample()
    assert monitor.samples[-1]["temperature_c"] == expected
    assert monitor.overheated.is_set() is trips
    if trips or expected is None:
        with pytest.raises(RuntimeError):
            full_data.check_telemetry(monitor)
    else:
        full_data.check_telemetry(monitor)
