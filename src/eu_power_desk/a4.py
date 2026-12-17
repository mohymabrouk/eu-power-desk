"""A4: Chronos-3 zero-shot (research spec, section 4, arm A4), on exactly A3's inputs.

- amazon/chronos-3-small (156M parameters, Apache-2.0, training data up to 2025-01-15), pinned in MODELS, on CPU; no
  fitting. `base` (473M, the spec's backtest size) needs a GPU: --size base, its arms are then named A4_BASE_*;
- inputs, context (8192 quarter-hours = 85 days, although Chronos-3 can read 32768), covariates, NaN handling and the
  day-skipping rule are a3.py's, so A4_x vs A3_x compares the models and nothing else;
- 103 native quantile levels: 0.001, 0.005, 0.01 .. 0.99 in steps of 0.01, 0.995, 0.999. All 21 of G21 are among them:
  picked, not interpolated (a missing level would raise). Non-crossing by construction;
- OPTIONS, where the library's defaults do not fit this backtest:
  cross_learning=False: the default (True) lets all series of a batch share information. A batch holds several delivery
  days of one zone, so a later day's context would show an earlier day its own prices: look-ahead. Off, each day is
  forecast on its own, whatever else is in the batch (tests/test_a4.py checks it on the real model);
  clip_nonnegative=False: the default cuts the forecast at 0 when the context has no negative price, but power prices
  can go negative for the first time in 85 days;
  snap_integers=False: the default rounds the forecast when the context holds whole numbers only.
  Kept at the default: symmetric_averaging (the mean of the forecast and the negated forecast of the negated input,
  twice the compute). trend_differencing is off by default; context_upsampling only acts on contexts up to 1024 steps.

Arms: A4_NOCOV (price only) and A4_WX (+ the zone's weather). No twin of A3_WXT: it would be the slowest arm of all, and
every variant is one more validation choice to report.
A4_WX_FCR (--stage FCR): A4_WX for the 07:30 FCR decision, with the weather known then (12z run of D-2). Only the
battery uses it, so it is made for the battery's zone alone and not scored.

Run: uv run python -m eu_power_desk.a4 [--size small|base] [--stage FCR] [--warmup [--models M ...]]   (validation; the
test window stays locked). Writes data/forecasts/a4_validation.parquet and data/scores/a4_validation_* (a4_base_* for
base, a4_fcr_* for --stage FCR).
--warmup: scoring.WARMUP only -> data/forecasts/a4_warmup.parquet (not scored): A4_WX, or the arms in --models.
"""

from __future__ import annotations

import argparse

from . import a3, battery
from .common import setup_logging

MODELS = {  # size -> (Hugging Face repo, commit); checked 2026-12-16
    "small": ("amazon/chronos-3-small", "807c03969daac1d7048aa2af2b7dadcee11d4747"),
    "base": ("amazon/chronos-3-base", "82143e8cca0640097599f53020829e66423e1f20"),
}
OPTIONS = {"cross_learning": False, "clip_nonnegative": False, "snap_integers": False}
VARIANTS = {"NOCOV": "A3_NOCOV", "WX": "A3_WX"}  # each with the covariates of its A3 twin
FCR = "A4_WX_FCR"


class Chronos3:
    """Chronos-3 behind the two things a3.run uses (quantiles, predict), so that OPTIONS always apply."""

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.quantiles = pipeline.quantiles

    def predict(self, inputs, prediction_length: int, batch_size: int):
        return self.pipeline.predict(inputs, prediction_length=prediction_length, batch_size=batch_size, **OPTIONS)


def load_pipeline(size: str = "small", local_only: bool = False) -> Chronos3:
    """The pinned weights of one size (small: 0.3 GB)."""
    from chronos import Chronos3Pipeline
    return Chronos3(a3.load_weights(Chronos3Pipeline, *MODELS[size], local_only))


def arm_names(size: str = "small") -> dict[str, str]:
    """This size's models -> the A3 arm with the same inputs."""
    prefix = "A4" if size == "small" else f"A4_{size.upper()}"
    return {f"{prefix}_{v}": twin for v, twin in VARIANTS.items()}


def main() -> None:
    p = argparse.ArgumentParser(description="A4 Chronos-3 zero-shot on validation")
    p.add_argument("--size", choices=list(MODELS), default="small", help="base needs a GPU")
    p.add_argument("--warmup", action="store_true", help="forecast scoring.WARMUP instead of validation (not scored)")
    p.add_argument("--models", nargs="+", help="with --warmup: the arms to run")
    p.add_argument("--stage", choices=["DA", "FCR"], default="DA", help=f"FCR: {FCR}, {battery.ZONE} only, small only")
    args = p.parse_args()
    if args.stage == "FCR":
        if args.size != "small" or args.models:
            p.error("--stage FCR takes neither --size nor --models")
        a3.backtest({FCR: a3.ARMS["A3_WX"]}, load_pipeline(), "a4_fcr", args.warmup, setup_logging("a4"), FCR,
                    stage="FCR", zones=[battery.ZONE])
        return
    twins = arm_names(args.size)
    table = list(twins)
    nocov, wx = table
    arms = a3.pick_arms(p, args, table, [wx])
    pairs = [(wx, nocov), *twins.items(), *((m, "A1_WX") for m in table)]
    repo, revision = MODELS[args.size]
    a3.backtest({m: a3.ARMS[twins[m]] for m in arms}, load_pipeline(args.size),
                "a4" if args.size == "small" else f"a4_{args.size}", args.warmup, setup_logging("a4"),
                f"A4 Chronos-3 zero-shot ({repo}@{revision[:8]}, {OPTIONS})",
                others=["A1", "A1_WX", "A3_NOCOV", "A3_WX"], refs=["A1", "A1_WX", "A3_NOCOV"], pairs=pairs)


if __name__ == "__main__":
    main()
