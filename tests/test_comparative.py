"""CPU-only metadata, policy and model-definition checks; no model forwards."""

import csv
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image

from src.data.comparative import external_assignments, load_partitions, training_class
from src.data.manifest import file_sha256, load_manifest
from src.evaluation.comparative import binary_metrics, choose_threshold, summarize
from src.models.resnet import build_resnet18
from src.training import comparative
from src.training.comparative import CONFIG, settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prepared(monkeypatch):
    monkeypatch.chdir(ROOT)
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_metadata_only_membership_and_original_assignments(prepared, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Phase 1 metadata checks must not open images or use CUDA")

    monkeypatch.setattr(Image, "open", forbidden)
    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    expected_train = {
        "A": [2660, 2560, 560],
        "B": [2985, 2560, 875],
    }
    eval_ids = []
    original_tbx = Path("data/manifests/tbx11k_split.csv").read_bytes()
    for run_id, run in prepared["runs"].items():
        groups = load_partitions(prepared, run)
        assert Counter(training_class(r) for r in groups["train"]) == dict(
            enumerate(expected_train[run_id])
        )
        assert [
            len(groups[name])
            for name in (
                "validation",
                "tbx11k_test",
                "shenzhen_test",
                "montgomery_test",
            )
        ] == [1239, 1238, 132, 28]
        ids = [r.sample_id for group in groups.values() for r in group]
        assert len(ids) == len(set(ids))
        assert all(r.split == "train" for r in groups["train"])
        assert all(
            r.split == "validation" and r.dataset == "tbx11k"
            for r in groups["validation"]
        )
        eval_ids.append(
            {
                name: [r.sample_id for r in groups[name]]
                for name in groups
                if name != "train"
            }
        )
    assert eval_ids[0] == eval_ids[1]
    assert Path("data/manifests/tbx11k_split.csv").read_bytes() == original_tbx


def test_split_is_order_independent_and_preserves_labels(prepared):
    external = [
        r
        for name in ("shenzhen", "montgomery")
        for r in load_manifest(f"data/manifests/{name}.csv")
    ]
    rows = external_assignments(external)
    assert rows == external_assignments(list(reversed(external)))
    assert Counter(row["split"] for row in rows) == {
        "train": 640,
        "exploratory_test": 160,
    }
    assert {r["training_class"] for r in rows if r["canonical_label"] == "0"} == {"0"}
    assert {r["training_class"] for r in rows if r["canonical_label"] == "1"} == {"2"}
    with Path(prepared["external_assignments"]).open(
        encoding="utf-8", newline=""
    ) as handle:
        assert list(csv.DictReader(handle)) == rows


def test_duplicate_and_new_patient_metadata_require_review(prepared):
    external = load_manifest("data/manifests/montgomery.csv")
    with pytest.raises(ValueError, match="exact duplicate"):
        external_assignments(external + [external[0]])
    with pytest.raises(ValueError, match="group IDs"):
        external_assignments([replace(external[0], patient_id="verified-patient")])
    with pytest.raises(ValueError, match="near-duplicate"):
        external_assignments(
            [
                external[0],
                replace(external[1], metadata=external[0].metadata),
            ]
        )


def test_config_is_one_epoch_with_shared_development(prepared):
    for run_id in prepared["runs"]:
        _, _, config = settings(run_id)
        assert config.max_epochs == 1 and config.batch_size == 2
        assert config.learning_rate == config.weight_decay == 0.0001
    assert prepared["threshold"]["development"] == "tbx11k_validation_only"


def test_frozen_matrix_rejects_a_run_source_change(prepared, tmp_path, monkeypatch):
    path = tmp_path / "comparative.yaml"
    prepared["runs"]["A"]["training_sources"] = "mixed"
    path.write_text(yaml.safe_dump(prepared), encoding="utf-8")
    monkeypatch.setattr(comparative, "CONFIG", path)
    with pytest.raises(ValueError, match="frozen A/B"):
        settings("A")


@pytest.mark.parametrize(
    ("phase", "worker_exit_code", "partition", "accepted"),
    [
        ("complete", 0, "validation", True),
        ("complete", 0, "shenzhen_test", False),
        ("complete", 1, "validation", False),
        ("validation", 0, "validation", False),
    ],
)
def test_threshold_requires_supervised_validation_receipt(
    tmp_path, phase, worker_exit_code, partition, accepted
):
    binding = {"run": "A"}
    threshold = {
        "binding": binding,
        "checkpoint_sha256": "checkpoint-A",
        "run": "A",
        "partition": partition,
        "threshold": 0.8,
    }
    path = tmp_path / "threshold.json"
    path.write_text(json.dumps(threshold), encoding="utf-8")
    receipt = {
        "status": "passed",
        "phase": phase,
        "run": "A",
        "binding": binding,
        "checkpoint_sha256": "checkpoint-A",
        "threshold_sha256": file_sha256(path),
        "supervisor": {"worker_exit_code": worker_exit_code, "forced_timeout": False},
    }
    (tmp_path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    if accepted:
        assert comparative.load_threshold(tmp_path, binding, "A", "checkpoint-A") == 0.8
        with pytest.raises(ValueError, match="authentication"):
            comparative.load_threshold(tmp_path, binding, "A", "checkpoint-B")
    else:
        with pytest.raises(ValueError, match="receipt|provenance"):
            comparative.load_threshold(tmp_path, binding, "A", "checkpoint-A")


def test_evaluation_refuses_missing_development_before_reading_images(
    prepared, tmp_path, monkeypatch
):
    def forbid_read(*args, **kwargs):
        raise AssertionError("Held-out image bytes were opened before authorization")

    def check_export(folder, binding, run):
        # The bound versions must survive a weights-only checkpoint round trip.
        path = tmp_path / "binding.pt"
        torch.save(binding, path)
        assert torch.load(path, weights_only=True) == binding
        return {}, "checkpoint-A"

    monkeypatch.setattr(comparative, "file_sha256", forbid_read)
    monkeypatch.setattr(comparative, "binding", lambda _: {})
    monkeypatch.setattr(comparative, "load_export", check_export)
    monkeypatch.setattr(comparative, "seed_everything", lambda _: None)
    monkeypatch.setattr(comparative.torch, "set_num_threads", lambda _: None)
    properties = SimpleNamespace(total_memory=6144 * 2**20)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "fixture")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: properties)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    monkeypatch.setattr(
        comparative.subprocess, "check_output", lambda *a, **kw: "621.47"
    )
    args = SimpleNamespace(run="A", action="evaluate")
    with pytest.raises(FileNotFoundError, match="develop.*receipt.json"):
        comparative.execute(args, tmp_path / "evaluate", {})


@pytest.mark.parametrize("action", ["train", "develop", "evaluate", "reference"])
def test_phase2_entry_points_require_explicit_flag(action, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Phase 1 must not launch a supervised GPU worker")

    monkeypatch.setattr(comparative, "supervise", forbidden)
    monkeypatch.setattr("sys.argv", ["comparative", action, "--run", "A"])
    with pytest.raises(SystemExit) as error:
        comparative.main()
    assert error.value.code == 2


def test_resnet_definition_only_without_download_or_forward(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Definition check attempted CUDA or model forward")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.nn.Module, "_call_impl", forbidden)
    model = build_resnet18(pretrained=False)
    assert model.fc.in_features == 512 and model.fc.out_features == 3
    assert sum(p.numel() for p in model.parameters()) == 11178051
    assert next(model.parameters()).device.type == "cpu"


def test_count_metrics_match_primary_evaluator_without_inference():
    # One tied positive/negative pair receives half credit.
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.6, 0.8], [0, 0, 0, 1])
    assert metrics["auroc"] == 0.875
    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]
    assert metrics["precision"] == 1 and metrics["sensitivity"] == 0.5
    assert binary_metrics([0], [0.1], [0])["auroc"] is None


def test_validation_threshold_groups_ties_and_stops_if_unattainable():
    rows = [
        {"true_class": 2, "tb_score": 0.9},
        {"true_class": 2, "tb_score": 0.8},
        {"true_class": 0, "tb_score": 0.8},
        {"true_class": 1, "tb_score": 0.1},
    ]
    selected = choose_threshold(rows, 0.8)
    assert selected["threshold"] == 0.9 and selected["recall"] == 0.5
    with pytest.raises(ValueError, match="unattainable"):
        choose_threshold(
            [{"true_class": 0, "tb_score": 0.9}, {"true_class": 2, "tb_score": 0.1}]
        )


def test_three_class_and_binary_endpoints_remain_distinct():
    rows = [
        {"true_class": 0, "argmax_class": 1, "tb_score": 0.1},
        {"true_class": 1, "argmax_class": 1, "tb_score": 0.2},
        {"true_class": 2, "argmax_class": 2, "tb_score": 0.9},
    ]
    result = summarize(rows, 0.8, internal=True)
    assert result["binary"]["accuracy"] == 1
    assert result["three_class"]["accuracy"] == pytest.approx(2 / 3)
    assert "three_class" not in summarize(rows, 0.8, internal=False)
