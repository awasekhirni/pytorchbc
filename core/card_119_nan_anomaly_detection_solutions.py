"""
====================================================================
 Module Card 119 — Exercise Solutions: Detecting NaNs and anomalies
 in the autograd graph
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 119 (card_119_nan_anomaly_detection_module.py). It imports
the core class NanAnomalyLab, the poisoned prop, SEED and FIGURES_DIR
from the module — never duplicating the core implementation — so the
learning module stays the single source of truth (DRY).

Exercise 1 — Taxonomy prover: compute each poison live and assert its
documented value — log(0) is -inf, sqrt(-1) is NaN, tensor 0/0 is NaN
(while Python's 0.0/0.0 raises ZeroDivisionError), inf minus inf is
NaN, and float32 1e38*10 is inf while the same product in float64
stays finite.

Exercise 2 — Propagation prover: on the poisoned tensor [1, NaN, 3]
assert that sum, mean, max and min all return NaN; then assert the
real max/min behavior this build shows — per-column maxima survive
outside the poisoned column, argmax lands on the NaN position, and
nanmean returns 2.0 while mean returns NaN.

Exercise 3 — Tripwire prover: build a deterministic loop whose loss
becomes non-finite at a known step, assert the
torch.isfinite(loss).all() guard fires exactly there, then wrap a
poisoned backward in detect_anomaly and assert it raises and names
the offending function.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic self-generated constants (CC0) —
the crafted taxonomy values, the poisoned tensor, the log/sqrt step
schedules and the deterministic LR-explosion arithmetic. Nothing
stochastic exists, so nothing needs a tolerance.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 (the card mandates anomaly mode and the NaN toolkit)
- matplotlib >= 3.5 (the Exercise 3 figure)
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the poisoned Function and the tripwire loops come from the
  module via import; the solutions only orchestrate and assert.
- Dataclasses: every exercise is a @dataclass, trivially configurable.
- Determinism asserted: every value, firing step and error message
  below is a deterministic function of constants on this build.
- Fresh graphs: each autograd demonstration builds its own graph, so
  one poisoned backward never contaminates the next check.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: log(0) is -inf, sqrt(-1) is NaN, tensor 0/0 is NaN,
  inf - inf is NaN, float32 1e38*10 is inf, float64 1e38*10 is
  finite (all asserted with torch.isinf / torch.isnan); Python's
  scalar 0.0/0.0 raises ZeroDivisionError (asserted caught).
- Exercise 2: sum, mean, max, min all NaN on [1, NaN, 3] (asserted);
  max(dim=0) of [[1, NaN], [3, 4]] is [3, NaN] (asserted nan-aware);
  argmax is 1, nanmean is 2.0, mean is NaN (all asserted).
- Exercise 3: the guard fires at the verified known step (asserted);
  detect_anomaly raises on the poisoned backward, the message
  contains "returned nan values" and names NaNBackwardBackward
  (asserted), and the forward-traceback warning is captured
  (asserted). Saves a non-blank
  figures/fig_card_119_nan_anomaly_detection_ex3.png showing the
  tripwire timeline.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_119_nan_anomaly_detection_solutions.py

Saves figures/fig_card_119_nan_anomaly_detection_ex3.png (Agg
backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class and
# the poisoned prop (DRY).
from card_119_nan_anomaly_detection_module import (
    FIGURES_DIR,
    SEED,
    NaNBackward,
    NanAnomalyLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Taxonomy prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves every poison produces its documented value."""

    def run(self) -> Dict[str, bool]:
        """Compute each source live and assert the observed value."""
        lab = NanAnomalyLab()
        tax = lab.taxonomy()
        checks = {
            "log(0) is -inf": tax["log(0)"] == float("-inf"),
            "sqrt(-1) is nan": math.isnan(float(tax["sqrt(-1)"])),
            "tensor 0/0 is nan": math.isnan(float(tax["tensor 0/0"])),
            "inf - inf is nan": math.isnan(float(tax["inf - inf"])),
            "fp32 1e38*10 is inf": tax["fp32 1e38*10"] == float("inf"),
            "fp64 1e38*10 stays finite": tax["fp64 1e38*10"] == 1e39
            and math.isfinite(float(tax["fp64 1e38*10"])),
        }
        try:
            0.0 / 0.0  # noqa: B018 — the deliberate contrast
            checks["python 0.0/0.0 raises"] = False
        except ZeroDivisionError:
            checks["python 0.0/0.0 raises"] = True
        for name, ok in checks.items():
            print(f"[Ex1] {name:<28}: {ok}")
        assert all(checks.values()), f"taxonomy mismatch: {checks}"
        return checks

    def plot(self) -> Path:
        """Draw the float32 number line with each poison marked."""
        fig, ax = plt.subplots(figsize=(7.8, 4.0), constrained_layout=True)
        ax.set_title("Exercise 1 — the taxonomy on the fp32 number line")
        ax.set_facecolor("#fafafa")
        ax.grid(True, axis="x", color="#cfd8dc", lw=0.8)
        ax.set_ylim(-1, 1)
        ax.set_xlim(-1.15, 1.15)
        ax.axhspan(-1, 1, color="#f1f8e9", alpha=0.4)
        ax.axhline(0, color="#37474f", lw=2)
        marks = [
            (0.0, "1.5 (finite)", "#2e7d32", 0.45),
            (0.35, "inf (fp32 1e38*10)", "#e65100", -0.35),
            (-0.35, "-inf (log 0)", "#1565c0", 0.45),
            (-0.05, "0.0 (denormal-safe)", "#455a64", -0.4),
        ]
        for x, label, color, dy in marks:
            ax.plot([x], [0], "o", ms=10, color=color)
            ax.annotate(label, (x, 0), xytext=(0, 18 if dy > 0 else -24),
                       textcoords="offset points", ha="center",
                       fontsize=8, color=color)
        ax.plot([-0.52], [0], "s", ms=11, color="#b71c1c")
        ax.annotate("NaN (sqrt(-1), 0/0, inf-inf)\noff the line entirely",
                    (-0.52, 0), xytext=(0, 30), textcoords="offset points",
                    ha="center", fontsize=8, color="#b71c1c")
        ax.text(0, -0.85, "isfinite catches everything off this line AND the two infinities",
                ha="center", fontsize=8, style="italic")
        ax.set_yticks([])
        target = FIGURES_DIR / "fig_card_119_nan_anomaly_detection_ex1.png"
        fig.savefig(target, dpi=150)
        plt.close(fig)
        print(f"[Ex1] figure saved: {target}")
        return target


# ======================================================================
# EXERCISE 2 — Propagation prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves the poisoned reductions and the real max/min behavior."""

    def run(self) -> Dict[str, object]:
        """Assert the poisoning and the column-wise survival."""
        lab = NanAnomalyLab()
        prop = lab.propagation()
        poisoned = {
            "sum": math.isnan(float(prop["sum"])),
            "mean": math.isnan(float(prop["mean"])),
            "max": math.isnan(float(prop["max"])),
            "min": math.isnan(float(prop["min"])),
        }
        column_values = prop["max_dim0_values"]
        real_max = {
            "column survives": column_values[0] == 3.0,
            "poisoned column is nan": math.isnan(float(column_values[1])),
            "argmax lands on nan": prop["argmax"] == 1,
            "nanmean skips poison": prop["nanmean"] == 2.0,
            "mean stays poisoned": math.isnan(float(prop["mean"])),
        }
        print(f"[Ex2] poisoned reductions: {poisoned}")
        print(f"[Ex2] real max/min behavior: {real_max}")
        assert all(poisoned.values()), f"a reduction escaped the poison: {poisoned}"
        assert all(real_max.values()), f"max/min semantics mismatch: {real_max}"
        return {"poisoned": poisoned, "real_max": real_max}


# ======================================================================
# EXERCISE 3 — Tripwire prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Proves the tripwire fires at the known step and anomaly mode names the op."""

    def run(self) -> Dict[str, object]:
        """Run the deterministic tripwire loop and the poisoned anomaly check."""
        lab = NanAnomalyLab()

        # --- the tripwire: loss goes non-finite at a KNOWN step ---
        fired_at = None
        loss_values: List[float] = []
        for step in range(lab.tripwire_horizon):
            value = max(2 - step, 0)  # 2, 1, 0, 0, ... -> log(0) at step 2
            loss = torch.log(torch.tensor(float(value)))
            loss_values.append(loss.item() if torch.isfinite(loss) else float("-inf"))
            if not torch.isfinite(loss).all():
                fired_at = step
                break
        print(f"[Ex3] tripwire fired at step {fired_at} (loss {loss_values[-1]})")

        # --- the detector: anomaly mode raises and names the function ---
        findings: Dict[str, object] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = torch.tensor([1.0, 2.0], requires_grad=True)
            try:
                with torch.autograd.detect_anomaly():
                    y = NaNBackward.apply(x)  # the line the traceback names
                    y.sum().backward()
                findings["raised"] = "no error (unexpected)"
            except Exception as exc:
                findings["raised"] = f"{type(exc).__name__}: {exc}"
            findings["warning"] = "\n".join(str(w.message) for w in caught)
        message = str(findings["raised"])
        print(f"[Ex3] anomaly mode -> {message}")
        print(f"[Ex3] forward traceback captured: "
              f"{'Traceback of forward call' in str(findings['warning'])}")

        assert fired_at == 2, "the guard must fire at the known step"
        assert "RuntimeError" in message and "returned nan values" in message
        assert "NaNBackwardBackward" in message, "the function must be named"
        assert "Traceback of forward call" in str(findings["warning"])
        assert "NaNBackward.apply" in str(findings["warning"])

        self._plot(loss_values, fired_at)
        return {"fired_at": fired_at, "message": message,
                "warning": findings["warning"], "loss_values": loss_values}

    def _plot(self, loss_values: List[float], fired_at: int) -> None:
        """The tripwire timeline: the last finite step and the firing step."""
        fig, ax = plt.subplots(figsize=(7.8, 4.2), constrained_layout=True)
        ax.set_facecolor("#fafafa")
        ax.grid(True, color="#cfd8dc", lw=0.8)
        steps = list(range(len(loss_values)))
        finite = [(s, v) for s, v in zip(steps, loss_values) if math.isfinite(v)]
        (line,) = ax.plot([s for s, _ in finite], [v for _, v in finite],
                          "o-", color="#1f77b4", lw=2, label="finite loss values")
        ax.fill_between([s for s, _ in finite],
                        [v for _, v in finite],
                        min(v for _, v in finite) - 0.2,
                        color="#1f77b4", alpha=0.2)
        ax.plot([fired_at], [finite[-1][1] - 0.9], "*", color="#d81b60", ms=20)
        ax.annotate("loss = -inf\ntripwire FIRES at step 2",
                    xy=(fired_at, finite[-1][1] - 0.9),
                    xytext=(-2, -6), textcoords="offset points", fontsize=9,
                    color="#b71c1c", fontweight="bold")
        ax.set_xlabel("training step")
        ax.set_ylabel("loss = log(2 - step)")
        ax.set_title("Exercise 3 — the isfinite tripwire fires at the known step")
        ax.legend([line], ["torch.isfinite(loss).all() checked every step"],
                  loc="upper right", fontsize=8)
        target = FIGURES_DIR / "fig_card_119_nan_anomaly_detection_ex3.png"
        fig.savefig(target, dpi=150)
        plt.close(fig)
        print(f"[Ex3] figure saved: {target}")


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Taxonomy prover")
    Exercise1Solution().run()
    Exercise1Solution().plot()

    section("EXERCISE 2 — Propagation prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Tripwire prover")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_119_nan_anomaly_detection_ex1.png, _ex3.png written")


if __name__ == "__main__":
    main()
