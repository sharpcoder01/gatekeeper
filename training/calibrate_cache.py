"""Calibrate semantic reuse using independently judged top-result matches."""

import argparse
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, StrictBool

from gatekeeper.features import FEATURE_VERSION
from training.train_router import dataset_digest, wilson_lower


class Match(BaseModel):
    split: Literal["validation", "test"]
    group: str = Field(min_length=1)
    similarity: float = Field(ge=-1, le=1, allow_inf_nan=False)
    accepted: StrictBool


def evidence(rows: list[Match], tau: float):
    hits = [row for row in rows if row.similarity >= tau]
    return len(hits), wilson_lower(sum(row.accepted for row in hits), len(hits))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--floor", type=float, default=.94)
    args = cli.parse_args()
    if not .94 <= args.floor <= 1:
        cli.error("Cosine floor must be between 0.94 and 1")
    with args.data.open(encoding="utf-8") as handle:
        rows = [Match.model_validate_json(line) for line in handle if line.strip()]
    if len({row.group for row in rows}) != len(rows):
        cli.error("Each independent query group must appear once across both splits")
    validation = [row for row in rows if row.split == "validation"]
    test = [row for row in rows if row.split == "test"]
    thresholds = sorted({args.floor, 1, *(float(np.nextafter(row.similarity, 1)) for row in validation
                                          if args.floor <= row.similarity < 1)})
    tau = next((value for value in thresholds if (result := evidence(validation, value))[0] >= 75
                and result[1] >= .95), None)
    if tau is None:
        cli.exit(1, "No validation threshold meets semantic precision and support criteria.\n")
    hits, lower = evidence(test, tau)
    if hits < 75 or lower < .95:
        cli.exit(1, f"Independent test rejected semantic calibration ({hits} hits; bound {lower:.3f}).\n")
    artifact = {"threshold": tau, "feature_version": FEATURE_VERSION, "data_sha256": dataset_digest(args.data),
                "test_hits": hits, "test_precision_lower_bound": lower}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
