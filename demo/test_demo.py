"""Run with the project interpreter. --live checks only the four report cases."""

import json
import statistics
import sys
import time

from app import PRESETS, ROOT, Evidence, live


def check_report_cases():
    db = Evidence()
    report = json.loads((ROOT / "docs/report/image-records.json").read_bytes())
    assert report["threshold"] == db.models["B3"][2]
    assert set(PRESETS) == {r["sample_id"] for r in report["qualitative"]}
    for r in report["qualitative"]:
        sid = r["sample_id"]
        assert db.results[sid]["B3"][2] == float(r["tb_score"])
        assert db.image(sid).startswith(b"\x89PNG")
    assert [
        sum(s.startswith(site) for s in db.samples)
        for site in ("tbx11k", "shenzhen", "montgomery")
    ] == [1238, 132, 28]


def test_report_cases():
    # A source-only checkout has no radiographs. Run this integration check
    # when the evidence package and the four report cases have been installed.
    import pytest
    from app import ARCHIVE

    if not ARCHIVE.is_file():
        pytest.skip("Extract research-evidence.zip to check the recorded report cases")
    try:
        check_report_cases()
    except FileNotFoundError as exc:
        pytest.skip(f"Report-case integration input is missing: {exc}")


def check_live(device):
    db = Evidence()
    timings, errors = [], []
    for sid in PRESETS:
        for key in db.models:
            t = time.perf_counter()
            result = live(db, sid, [key], device)[key]
            scores, saved = result["scores"], db.results[sid][key]
            timings.append(result["ms"])
            errors.append(max(abs(x - y) for x, y in zip(scores, saved)))
            cut = db.models[key][2]
            print(
                device,
                sid,
                key,
                round(result["ms"], 2),
                round(time.perf_counter() - t, 3),
                errors[-1],
                flush=True,
            )
            assert (scores[2] >= cut) == (saved[2] >= cut)
            assert scores.index(max(scores)) == saved.index(max(saved))
    print(
        device,
        "median ms",
        statistics.median(timings),
        "max error",
        max(errors),
        flush=True,
    )
    assert max(errors) <= 1e-4


if __name__ == "__main__":
    check_report_cases()
    if "--live" in sys.argv:
        check_live("cpu")
        import torch

        if torch.cuda.is_available():
            check_live("cuda")
