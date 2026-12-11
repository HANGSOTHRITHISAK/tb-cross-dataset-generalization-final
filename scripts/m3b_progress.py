# Read append-only progress messages while the supervised training worker is active.
"""Read M3B progress from its append-only supervisor log, never its receipt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# A worker may still be appending its last line when the progress reader opens the log.
def latest_progress(log: Path):
    """The log is append-only and is never atomically replaced by the trainer."""
    latest = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and "phase" in item and "optimizer_steps" in item:
                latest = item
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(latest_progress(args.log)))


if __name__ == "__main__":
    main()
