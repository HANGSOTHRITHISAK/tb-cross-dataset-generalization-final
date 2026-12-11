"""Metadata-only assignments for the explicitly exploratory follow-up."""

import csv
import hashlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

from src.data.frozen_split import load_frozen_tbx11k, metadata_sha256
from src.data.labels import normalize_label, normalize_tbx11k_internal_label
from src.data.manifest import load_manifest


def training_class(record):
    if record.dataset == "tbx11k":
        return normalize_tbx11k_internal_label(record.original_label)
    # External "normal" is an operational Healthy proxy, with no Sick non-TB labels.
    return 2 * normalize_label(record.dataset, record.original_label)


def external_assignments(records, seed=42):
    """80/20 per source and class, using only IDs and existing audit metadata."""
    # This allocation assumes image-level records. Known patient groups would need to stay
    # together.
    if any(record.effective_group for record in records):
        raise ValueError(
            "Verified group IDs now exist; review grouped allocation before proceeding"
        )
    hashes = [record.checksum_sha256 for record in records]
    if None in hashes or len(set(hashes)) != len(hashes):
        raise ValueError("External exact duplicate or missing checksum requires review")
    perceptual = [int(record.metadata["dhash_256"], 16) for record in records]
    for index, left in enumerate(perceptual):
        if any((left ^ right).bit_count() <= 8 for right in perceptual[index + 1 :]):
            raise ValueError(
                "External near-duplicate candidate requires review before splitting"
            )
    result = []
    for dataset in ("shenzhen", "montgomery"):
        for label in (0, 1):
            selected = [
                r
                for r in records
                if r.dataset == dataset and r.canonical_label == label
            ]
            # Ordering by a seeded hash makes the 80/20 allocation independent of the input CSV
            # order.
            selected.sort(
                key=lambda r: hashlib.sha256(
                    f"ain320-comparison-v1:{seed}:{r.sample_id}".encode()
                ).hexdigest()
            )
            boundary = round(0.8 * len(selected))
            for index, record in enumerate(selected):
                if normalize_label(dataset, record.original_label) != label:
                    raise ValueError("External original and canonical labels disagree")
                if record.split != "external_test":
                    raise ValueError("Expected original external-test provenance")
                result.append(
                    {
                        "sample_id": record.sample_id,
                        "dataset": dataset,
                        "canonical_label": str(label),
                        "training_class": str(2 * label),
                        "split": "train" if index < boundary else "exploratory_test",
                        "checksum_sha256": record.checksum_sha256,
                    }
                )
    if len(result) != len(records):
        raise ValueError("Unexpected external source or label")
    return sorted(result, key=lambda row: row["sample_id"])


# Use the same reserved IDs for every model so changes in accuracy are paired comparisons.
def load_partitions(config, run):
    """Verify the frozen membership without opening any image files."""
    for name, expected in config["input_sha256"].items():
        if metadata_sha256(name) != expected:
            raise ValueError(f"Changed pinned input: {name}")
    raw = config["tbx11k"]
    tbx = load_frozen_tbx11k(
        raw["manifest"],
        raw["assignments"],
        summary=raw["summary"],
        expected_split_sha256=raw["split_sha256"],
    )
    external = [
        r
        for name in ("shenzhen", "montgomery")
        for r in load_manifest(f"data/manifests/{name}.csv")
    ]
    for dataset, expected in (
        ("shenzhen", {0: 326, 1: 336}),
        ("montgomery", {0: 80, 1: 58}),
    ):
        if (
            Counter(r.canonical_label for r in external if r.dataset == dataset)
            != expected
        ):
            raise ValueError("External source counts changed")
    proposed = external_assignments(external, config["experiment"]["seed"])
    path = Path(config["external_assignments"])
    with path.open(encoding="utf-8", newline="") as handle:
        if list(csv.DictReader(handle)) != proposed:
            raise ValueError("External assignments differ from the deterministic split")
    expected_rows = {row["sample_id"]: row for row in proposed}
    # Existing perceptual audit covers the full TBX release, including excluded extra/test content.
    with Path("data/audit/tbx11k_overlap_review.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        retained = {record.sample_id for record in tbx}
        if any(row["tbx_sample_id"] in retained for row in csv.DictReader(handle)):
            raise ValueError("Cross-source candidate intersects retained TBX11K")
    if {r.checksum_sha256 for r in tbx} & {r.checksum_sha256 for r in external}:
        raise ValueError("External exact overlap with retained TBX11K")
    extra = [replace(r, split=expected_rows[r.sample_id]["split"]) for r in external]
    groups = {
        "train": [r for r in tbx if r.split == "train"],
        "validation": [r for r in tbx if r.split == "validation"],
        "tbx11k_test": [r for r in tbx if r.split == "internal_test"],
        "shenzhen_test": [
            r
            for r in extra
            if r.dataset == "shenzhen" and r.split == "exploratory_test"
        ],
        "montgomery_test": [
            r
            for r in extra
            if r.dataset == "montgomery" and r.split == "exploratory_test"
        ],
    }
    if run["training_sources"] == "mixed":
        groups["train"].extend(r for r in extra if r.split == "train")
    if len({r.sample_id for group in groups.values() for r in group}) != sum(
        map(len, groups.values())
    ):
        raise ValueError("Image membership crosses experiment partitions")
    return {
        name: sorted(rows, key=lambda r: r.sample_id) for name, rows in groups.items()
    }
