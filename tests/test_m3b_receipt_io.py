# Exercise receipt publication while another process reads progress.
import json
import os
import threading
from pathlib import Path

import pytest

from scripts.m3b_progress import latest_progress
from src.training import receipt_io
from tests import test_m3b
from tests.test_m3b import fixture_session

development_fixture = test_m3b.development_fixture


def test_actual_runner_progress_is_consumed(development_fixture, tmp_path, capsys):
    fixture_session(development_fixture, tmp_path / "session")
    log = tmp_path / "session.log"
    log.write_text(capsys.readouterr().out, encoding="utf-8")
    progress = latest_progress(log)
    assert progress["session_number"] == 1
    assert "training_samples_this_epoch" in progress


def test_log_monitor_does_not_block_receipt_publishing(tmp_path):
    log = tmp_path / "session.log"
    log.write_text('{"phase":"training","optimizer_steps":1}\n')
    errors = []

    def writer():
        try:
            for i in range(100):
                receipt_io.publish_json(tmp_path / "receipt.json", {"i": i})
        except OSError as e:
            errors.append(e)

    with log.open() as held_log:
        thread = threading.Thread(target=writer)
        thread.start()
        while thread.is_alive():
            latest_progress(log)
        thread.join()
        assert held_log.read()
    assert not errors
    assert json.loads((tmp_path / "receipt.json").read_text())["i"] == 99


@pytest.mark.skipif(os.name != "nt", reason="Windows handle sharing")
def test_windows_ordinary_reader_conflict_is_visible(tmp_path):
    path = tmp_path / "receipt.json"
    receipt_io.publish_json(path, {"old": True})
    with path.open() as held:
        with pytest.raises(PermissionError) as caught:
            receipt_io.publish_json(path, {"new": True})
        details = receipt_io.exception_details(caught.value)
        assert "replace_receipt" in details["traceback"]
        assert "receipt.json" in details["traceback"]
        assert json.load(held) == {"old": True}
    receipt_io.publish_json(path, {"new": True})
    assert json.loads(path.read_text()) == {"new": True}


@pytest.mark.parametrize("code,retries", [(32, 4), (33, 4), (5, 1)])
def test_persistent_failure_not_suppressed(tmp_path, monkeypatch, code, retries):
    calls = []

    def deny(*args):
        calls.append(1)
        error = PermissionError(13, "injected denial", "receipt.json")
        error.winerror = code
        raise error

    monkeypatch.setattr(Path, "replace", deny)
    monkeypatch.setattr(receipt_io.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        receipt_io.publish_json(tmp_path / "receipt.json", {})
    assert len(calls) == retries


def test_verified_transient_sharing_recovers(tmp_path, monkeypatch):
    real = Path.replace
    calls = []

    def once(self, target):
        calls.append(1)
        if len(calls) == 1:
            error = PermissionError("sharing violation")
            error.winerror = 32
            raise error
        return real(self, target)

    monkeypatch.setattr(Path, "replace", once)
    monkeypatch.setattr(receipt_io.time, "sleep", lambda _: None)
    receipt_io.publish_json(tmp_path / "receipt.json", {"ok": True})
    assert len(calls) == 2


def test_real_worker_failure_retains_filesystem_traceback(
    development_fixture, tmp_path, monkeypatch
):
    from src.training import baseline

    def denied(*args, **kwargs):
        raise PermissionError(13, "deliberate data-read denial", "fixture-image.png")

    monkeypatch.setattr(baseline.BaselineTrainer, "train_epoch", denied)
    output = tmp_path / "failed"
    with pytest.raises(PermissionError):
        fixture_session(development_fixture, output)
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["failure_reason"] == "filesystem_error"
    assert receipt["exception"]["filename"] == "fixture-image.png"
    assert "deliberate data-read denial" in receipt["exception"]["traceback"]
    assert not receipt["checkpoint_usable"]


def test_transition_rejects_unauthenticated_origin(tmp_path, monkeypatch):
    from src.training import driver_migration

    monkeypatch.setattr(driver_migration, "ROOT", tmp_path)
    monkeypatch.setattr(driver_migration, "file_sha256", lambda p: "corrupted")
    with pytest.raises(ValueError, match="authentication"):
        driver_migration.prepare_io_recovery(tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


def test_transition_rejects_unreviewed_source_before_load(tmp_path, monkeypatch):
    from src.training import driver_migration

    pins = {
        "latest.pt": "2ce72cddf64dad488e69061b9f64d18cabc226cd6e0988ea69feaacf1bf49727",
        "best.pt": "c54a0ca8576eb746169e37704168e4989f09c0af355ca750a55fc180667ecfa3",
        "receipt.json": "5544568dd0787bbd9317f0adca9ce53f90fbebe2993c12a232766bb1850f12eb",
        "migration.json": "551cda106a67d23861d58d97babcad3edcf9691ad54b0c6dd2ebc269ffd8e0fa",
    }
    monkeypatch.setattr(driver_migration, "ROOT", tmp_path)
    monkeypatch.setattr(driver_migration, "file_sha256", lambda p: pins[p.name])
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/m3b-io-recovery.json").write_text(
        json.dumps({"target_source_sha256": {"unexpected": "hash"}})
    )
    with pytest.raises(ValueError, match="Unreviewed"):
        driver_migration.prepare_io_recovery(tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()
