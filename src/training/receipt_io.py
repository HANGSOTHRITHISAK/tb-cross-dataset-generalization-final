"""Atomic receipts: bounded sharing retries and complete failure diagnostics."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path


def exception_details(error):
    return {
        "type": type(error).__name__,
        "message": str(error),
        "errno": getattr(error, "errno", None),
        "winerror": getattr(error, "winerror", None),
        "filename": str(error.filename) if getattr(error, "filename", None) else None,
        "filename2": str(error.filename2)
        if getattr(error, "filename2", None)
        else None,
        "traceback": "".join(traceback.format_exception(error)),
    }


def publish_json(path, data):
    path = Path(path)
    # Readers should see either the prior complete receipt or the new one, even when progress is
    # being reported frequently.
    temporary = path.with_suffix(".json.tmp")
    operation = "write_temporary_receipt"
    try:
        temporary.write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        operation = "replace_receipt"
        for attempt in range(4):
            try:
                temporary.replace(path)
                return
            except PermissionError as error:
                # Access denied (5) may be ACL/security policy: never assume transient.
                if getattr(error, "winerror", None) not in (32, 33) or attempt == 3:
                    raise
                time.sleep(0.05 * (2**attempt))
    except BaseException as error:
        error.add_note(
            f"operation={operation}; temporary={temporary}; destination={path}"
        )
        raise
