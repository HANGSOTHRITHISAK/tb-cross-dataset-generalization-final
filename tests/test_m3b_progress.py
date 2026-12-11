# Ignore incomplete log lines while a training worker is still writing.
import json
import threading

from scripts.m3b_progress import latest_progress


def test_reads_only_complete_log_progress_during_concurrent_append(tmp_path):
    log = tmp_path / "session.log"
    log.write_text("", encoding="utf-8")
    done = threading.Event()

    def writer():
        with log.open("a", encoding="utf-8") as f:
            for i in range(100):
                f.write(json.dumps({"phase": "training", "optimizer_steps": i}) + "\n")
                f.flush()
        done.set()

    thread = threading.Thread(target=writer)
    thread.start()
    while not done.is_set():
        progress = latest_progress(log)
        assert progress is None or 0 <= progress["optimizer_steps"] < 100
    thread.join()
    assert latest_progress(log)["optimizer_steps"] == 99


def test_ignores_partial_and_unrelated_lines(tmp_path):
    log = tmp_path / "session.log"
    log.write_text(
        '{"phase":"training","optimizer_steps":5}\nnot-json\n{"phase":',
        encoding="utf-8",
    )
    assert latest_progress(log)["optimizer_steps"] == 5
