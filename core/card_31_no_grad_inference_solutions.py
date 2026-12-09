"""
====================================================================
 Module Card 31 — Exercise Solutions: Stopping gradient tracking
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 31 (card_31_no_grad_inference_module.py). It imports the core
class GradStopper, SEED, FIGURES_DIR, KNOWN_MODES and section() from
the module — never copy-pasting them — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Eval-mode runner: implement predict(fn, x) that runs fn
under torch.inference_mode(); assert the outputs have no grad_fn and
are exactly equal to the tracked forward's values.

Exercise 2 — Mode-matrix auditor: run one expression under tracked /
no_grad / inference_mode, record (grad_fn present, requires_grad,
backward raises?) for each mode, and assert the matrix matches this
build's real behavior.

Exercise 3 — Timing survey: benchmark a loop of ops under the three
modes and print the medians; assert nothing about the timings
themselves, only that the three outputs are identical.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module: one random leaf
vector for the runner and the auditor, one random matrix for the
timing survey. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card mandates PyTorch.
- matplotlib >= 3.5 — the Exercise 3 figure.
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the modes, the pipeline and the timing loop come from the
  module via import (GradStopper, KNOWN_MODES); nothing is duplicated.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism where possible, honest labels where not: SEED = 42
  fixes every input; wall-clock timings are stochastic and are
  printed as "stochastic — indicative" and never asserted.
- Fail-fast validation: the runner rejects non-callable fn; the
  auditor uses a fresh leaf per mode so backward() attempts in one
  row cannot pollute another row's observation.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: predict() returns tensors with grad_fn None and
  requires_grad False, is_inference True; the values are bit-equal to
  the tracked forward (torch.equal asserted — no kernel changes
  numerics); the tracked reference still has its grad_fn.
- Exercise 2: the recorded matrix shows tracked -> grad_fn True,
  requires_grad True, backward works; no_grad -> both False and
  backward raises RuntimeError "element 0 of tensors does not
  require grad and does not have a grad_fn"; inference_mode -> both
  False, backward raises the same message, is_inference True. All
  three rows are asserted against exactly this real behavior, and
  the three output values are identical.
- Exercise 3: prints one median timing per mode, each labeled
  "stochastic — indicative", asserts only that every timing is a
  positive number and that the three mode outputs are identical
  (magnitude never asserted), and saves
  figures/fig_card_31_no_grad_inference_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_31_no_grad_inference_solutions.py

Saves figures/fig_card_31_no_grad_inference_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, the mode list and the figures directory (DRY).
from card_31_no_grad_inference_module import (
    FIGURES_DIR,
    KNOWN_MODES,
    SEED,
    GradStopper,
    section,
)


# ======================================================================
# EXERCISE 1 — Eval-mode runner
# ======================================================================

@dataclass
class EvalModeRunner:
    """
    predict(fn, x) under torch.inference_mode(), verified against the
    tracked forward.

    Attributes
    ----------
    fn : callable
        A tensor-to-tensor function (the "model"); must be callable.
    """

    fn: Callable[[torch.Tensor], torch.Tensor]

    def __post_init__(self) -> None:
        """Fail fast: a non-callable model cannot run under any mode."""
        if not callable(self.fn):
            raise TypeError(
                f"fn must be callable, got {type(self.fn).__name__}"
            )

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Run fn under inference_mode; the card's preferred mode."""
        with torch.inference_mode():
            return self.fn(x)

    def run(self) -> Dict[str, object]:
        """Prove the runner's two promises: untracked AND identical."""
        generator = torch.Generator().manual_seed(SEED)
        x = torch.rand(4, generator=generator)
        x.requires_grad_(True)  # a tracked input, like real weights
        out = self.predict(x)
        reference = self.fn(x)  # the tracked forward, outside the mode
        assert out.grad_fn is None and not out.requires_grad
        assert out.is_inference()  # the mode's extra mark
        # Exact equality: closing the gradebook changes no numerics.
        assert torch.equal(out.detach(), reference.detach())
        assert reference.grad_fn is not None  # reference stays tracked
        print(f"[Ex1] predict(): grad_fn = {out.grad_fn is not None}, "
              f"is_inference = {out.is_inference()}")
        print(f"[Ex1] values bit-equal to the tracked forward: "
              f"{torch.equal(out.detach(), reference.detach())} "
              f"(tracked grad_fn present: {reference.grad_fn is not None})")
        return {"output": out, "reference": reference}


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: demonstrate the eval-mode runner."""

    def run(self) -> None:
        """Run the runner on a small pipeline function."""
        runner = EvalModeRunner(fn=lambda t: (t * 0.9 + 0.1).sum())
        runner.run()


# ======================================================================
# EXERCISE 2 — Mode-matrix auditor
# ======================================================================

@dataclass
class ModeMatrixAuditor:
    """
    Records (grad_fn present, requires_grad, backward raises?) for the
    three modes on one shared expression, using a fresh leaf per mode
    so one row's backward() cannot pollute another row's observation.
    """

    def run(self) -> Dict[str, Dict[str, object]]:
        """Build the matrix and assert this build's real behavior."""
        generator = torch.Generator().manual_seed(SEED)
        leaf = torch.rand(3, generator=generator)
        leaf.requires_grad_(True)
        stopper = GradStopper(leaf, mode="no_grad", layers=8)
        matrix = stopper.matrix()  # one live row per mode (DRY)

        # The matrix must match this build's real behavior, asserted:
        tracked = matrix["tracked"]
        no_grad = matrix["no_grad"]
        inference = matrix["inference_mode"]
        assert tracked["grad_fn"] is True
        assert tracked["requires_grad"] is True
        assert tracked["backward_error"] is None  # backward works
        assert tracked["leaf_grad_filled"] is True
        assert no_grad["grad_fn"] is False
        assert no_grad["requires_grad"] is False
        assert no_grad["is_inference"] is False
        assert "does not require grad" in no_grad["backward_error"]
        assert inference["grad_fn"] is False
        assert inference["requires_grad"] is False
        assert inference["is_inference"] is True  # the mode's mark
        assert "does not require grad" in inference["backward_error"]
        # Same expression, same values, three recording states.
        values = [matrix[m]["value"] for m in KNOWN_MODES]
        assert max(values) - min(values) < 1e-12

        for mode in KNOWN_MODES:
            f = matrix[mode]
            err = ("none" if f["backward_error"] is None
                   else "RuntimeError")
            print(f"[Ex2] {mode:>14}: grad_fn={f['grad_fn']!s:>5}, "
                  f"requires_grad={f['requires_grad']!s:>5}, "
                  f"backward={err}, value={f['value']:.7f}")
        return matrix


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: audit and assert the mode matrix."""

    def run(self) -> None:
        """Run the auditor once; its asserts ARE the exercise."""
        ModeMatrixAuditor().run()


# ======================================================================
# EXERCISE 3 — Timing survey (stochastic — indicative)
# ======================================================================

@dataclass
class TimingSurvey:
    """
    Benchmarks a loop of ops per mode, prints medians labeled
    "stochastic — indicative", asserts NOTHING about the magnitudes,
    and only asserts that the three outputs are identical.
    """

    repeats: int = 5
    ops: int = 50

    def run(self) -> Dict[str, float]:
        """Time the three modes; verify outputs, never the times."""
        generator = torch.Generator().manual_seed(SEED)
        leaf = torch.rand(3, generator=generator)
        leaf.requires_grad_(True)
        stopper = GradStopper(leaf, mode="no_grad", layers=8)

        # Outputs must be identical in every mode (deterministic).
        outs = {mode: GradStopper(leaf, mode, 8).run()
                for mode in KNOWN_MODES}
        assert torch.equal(outs["tracked"].detach(),
                           outs["no_grad"].detach())
        assert torch.equal(outs["tracked"].detach(),
                           outs["inference_mode"].detach())

        timings: Dict[str, float] = stopper.indicative_timing(
            repeats=self.repeats, ops=self.ops
        )
        for mode in KNOWN_MODES:
            print(f"[Ex3] {mode:>14}: median {timings[mode]:.2f} ms per "
                  f"{self.ops}-op loop (stochastic — indicative)")
        # Assert nothing about the magnitudes — only sanity and the
        # output equality above. This line is deliberately NOT a
        # comparison of timings: wall-clock results move between
        # machines and runs.
        assert all(timings[m] > 0.0 for m in KNOWN_MODES)
        return timings

    def plot(self, timings: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the medians; returns the saved path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        colors = ["#ef6c00", "#1565c0", "#2e7d32"]
        modes: List[str] = list(KNOWN_MODES)
        bars = ax.bar(modes, [timings[m] for m in modes], color=colors)
        for bar, mode in zip(bars, modes):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{timings[mode]:.2f} ms", ha="center", va="bottom",
                    fontsize=10)
        ax.set_ylabel(f"ms per {self.ops}-op loop")
        ax.set_title("Exercise 3 — recording vs not recording "
                     "(stochastic — indicative)")
        # Legend outside the axes so no bar is ever covered.
        ax.legend([bars[0]], ["wall-clock timings vary by machine and "
                              "run — never asserted"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  fontsize=8)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_31_no_grad_inference_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: survey, print, plot — assert values only."""

    def run(self) -> Path:
        """Run the survey and save its figure."""
        survey = TimingSurvey()
        timings = survey.run()
        fig_path = survey.plot(timings)
        print(f"[Ex3] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Eval-mode runner")
    Exercise1Solution().run()

    section("EXERCISE 2 — Mode-matrix auditor")
    Exercise2Solution().run()

    section("EXERCISE 3 — Timing survey (stochastic — indicative)")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_31_no_grad_inference_ex3.png written")


if __name__ == "__main__":
    main()
