"""
====================================================================
 Module Card 117 — Exercise Solutions: Numerical gradient checking
 with gradcheck
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 117 (card_117_gradcheck_module.py). It imports the core class
GradCheckLab, the demo functions and the constants SEED / FIGURES_DIR
from the module — never duplicating the core implementation — so the
learning module stays the single source of truth (DRY).

Exercise 1 — Central-difference prover: prove on the quadratic
f(x) = sum(x^2) that the manual central difference reproduces the
analytic gradient 2x within fp tolerance, and observe the one-sided
cancellation wall that remains when truncation is absent.

Exercise 2 — Detector prover: make gradcheck both PASS an honest
function and FAIL a deliberately lying backward, asserting both
outcomes, catching the GradcheckError, and collecting the boolean
False that raise_exception=False yields.

Exercise 3 — Precision prover: pin down the float64 requirement's
REAL behavior on this build (UserWarning, default-tolerance failure,
passing loose-tolerance run) and assert the h-sweep minimum lies in
the verified middle region.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic self-generated values (CC0) — the
crafted quadratic coordinates, the fixed smooth sweep point 1.2, and
leaf tensors drawn under the fixed SEED = 42 imported from the
module through a local torch.Generator. No dataset name, URL, or
license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 (the card mandates gradcheck and autograd.Function)
- matplotlib >= 3.5 (the exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing, warnings.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the central-difference machinery, the demo functions and the
  tolerances all come from the module via import; only genuinely new
  teaching props (a second, differently-lying backward) are defined
  here to prove the detector catches any lie, not just the module's.
- Dataclasses: every exercise is a @dataclass, trivially configurable.
- Determinism asserted, honesty elsewhere: every boolean verdict and
  error magnitude is asserted; nothing stochastic appears at all, so
  no indicative labels are needed.
- Fail fast: each run() ends in the asserted invariants of its
  exercise; a clean exit certifies the solution matched the module's
  stated expected outcomes.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the numeric gradient of the quadratic equals 2x within
  1e-9 at h=1e-6 (asserted allclose atol=1e-8); the sweep shows the
  one-sided cancellation wall — error at h=1e-13 exceeds the error
  at h=1e-2 by orders of magnitude (asserted) — because a quadratic
  has no truncation term. Saves a non-blank
  figures/fig_card_117_gradcheck_ex1.png contrasting the quadratic's
  one-sided wall with the sin*exp V curve.
- Exercise 2: gradcheck returns True on the honest sin*exp float64
  leaf (asserted); the new lying backward (x^2 whose backward reports
  x instead of 2x) raises GradcheckError whose message contains
  "Jacobian mismatch" (asserted); raise_exception=False returns False
  (asserted). Saves a non-blank
  figures/fig_card_117_gradcheck_ex2.png comparing the numerical and
  analytical Jacobian diagonals of the lying function.
- Exercise 3: the float32 call emits a UserWarning naming the missing
  double precision (asserted via warnings.catch_warnings), fails at
  default tolerances with GradcheckError (asserted), passes with
  loosened tolerances (asserted True); the h-sweep minimum lands in
  the band 1e-7 .. 1e-4 (asserted, verified minimum at 1e-5). Saves a
  non-blank figures/fig_card_117_gradcheck_ex3.png marking the
  minimum and the default eps on the V curve.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_117_gradcheck_solutions.py

Saves figures/fig_card_117_gradcheck_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the demo functions, the seed and the figures directory (DRY).
from card_117_gradcheck_module import (
    FIGURES_DIR,
    SEED,
    GradCheckLab,
    SWEEP_HS,
    section,
    smooth_fn,
)


class OffByFactor(torch.autograd.Function):
    """
    A SECOND, different lying backward: x^2 whose backward reports x.

    The module's LyingQuadratic reports 3x; this one reports x instead
    of the true 2x. Two different lies prove the detector catches any
    wrong formula, not just the one it was trained on.
    """

    @staticmethod
    def forward(ctx, t: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Compute and remember the input for the lying backward."""
        ctx.save_for_backward(t)
        return t * t

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """WRONG on purpose: the true gradient of x^2 is 2x, not x."""
        (t,) = ctx.saved_tensors
        return grad_output * t


# ======================================================================
# EXERCISE 1 — Central-difference prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves the central difference on a quadratic and its error shape."""

    x: Optional[List[float]] = None

    def run(self) -> Dict[str, object]:
        """Assert the quadratic agreement and the one-sided cancellation wall."""
        lab = GradCheckLab()
        x = torch.tensor(self.x if self.x else [1.0, 2.0, 3.0], dtype=torch.double)
        result = lab.check_quadratic(x, h=1e-6)
        print(f"[Ex1] analytic 2x          : {result['analytic']}")
        print(f"[Ex1] numeric (h = 1e-6)   : {result['numeric']}")
        print(f"[Ex1] max abs error        : {result['max_abs_err']:.2e}")

        # A quadratic is algebraically exact under central differences, so
        # the ONLY error left is rounding — and it grows like 1/h as the
        # numerator's cancellation bites. Sweep and assert the one-sided
        # wall (no truncation term exists to form a V here).
        hs = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13]
        errs = [lab.check_quadratic(x, h=h)["max_abs_err"] for h in hs]  # type: ignore[index]
        print("[Ex1] sweep h -> max err   : "
              + ", ".join(f"{h:.0e}->{e:.1e}" for h, e in zip(hs, errs)))

        assert result["allclose"], "numeric gradient must match analytic 2x"
        assert result["max_abs_err"] < 1e-8, "quadratic error beyond fp noise"
        assert errs[-1] > errs[0] * 100, "cancellation wall must rise as h shrinks"
        assert errs == sorted(errs), "quadratic errors must grow monotonically as h shrinks"

        self._plot(lab, hs, errs)
        return {"result": result, "hs": hs, "errs": errs}

    def _plot(self, lab: GradCheckLab, hs: List[float], errs: List[float]) -> None:
        """Contrast the quadratic's one-sided wall with the sin*exp V curve."""
        fig, ax = plt.subplots(figsize=(7.5, 4.4), constrained_layout=True)
        ax.loglog(hs, errs, "o-", color="#1f77b4", lw=2,
                  label="quadratic sum(x^2): cancellation wall only")
        ax.fill_between(hs, [e * 0.5 for e in errs], [e * 2.0 for e in errs],
                        color="#1f77b4", alpha=0.25)
        sweep = lab.h_sweep()
        ax.loglog(sweep["h_values"], sweep["errors"], ".-", color="#d81b60",  # type: ignore[index]
                  lw=1.6, alpha=0.85, label="sin(x)*exp(x): the full V curve")
        ax.fill_between(sweep["h_values"],  # type: ignore[index]
                        [e * 0.5 for e in sweep["errors"]],  # type: ignore[index]
                        [e * 2.0 for e in sweep["errors"]],  # type: ignore[index]
                        color="#d81b60", alpha=0.15)
        ax.grid(True, which="both", color="#cfd8dc", lw=0.7)
        ax.set_xlabel("step size h")
        ax.set_ylabel("max |numeric - analytic|")
        ax.set_title("Exercise 1 — quadratics have no truncation error")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = FIGURES_DIR / "fig_card_117_gradcheck_ex1.png"
        fig.savefig(target, dpi=150)
        plt.close(fig)
        print(f"[Ex1] figure saved: {target}")


# ======================================================================
# EXERCISE 2 — Detector prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Makes gradcheck PASS an honest function and FAIL a lying one."""

    def run(self) -> Dict[str, object]:
        """Assert both detector outcomes on this build."""
        lab = GradCheckLab()
        honest = lab.run_gradcheck_correct()
        print(f"[Ex2] honest sin(x)*exp(x) -> gradcheck = {honest['passed']}")

        x = lab._leaf(4, torch.double)
        caught: Dict[str, object] = {}
        try:
            torch.autograd.gradcheck(OffByFactor.apply, (x,))
            caught = {"raised": None, "message": ""}
        except Exception as exc:
            caught = {"raised": type(exc).__name__, "message": str(exc)}
        quiet = torch.autograd.gradcheck(OffByFactor.apply, (x,), raise_exception=False)
        print(f"[Ex2] lying backward x   -> {caught['raised']}: "
              f"{str(caught['message']).splitlines()[0]}")
        print(f"[Ex2] with raise_exception=False -> {quiet}")

        assert honest["passed"] is True, "honest function must pass"
        assert caught["raised"] == "GradcheckError", "lying backward must raise GradcheckError"
        assert "Jacobian mismatch" in str(caught["message"]), "expected mismatch message"
        assert quiet is False, "quiet verdict must be the boolean False"

        self._plot(x)
        return {"honest": honest, "caught": caught, "quiet": quiet}

    def _plot(self, x: torch.Tensor) -> None:
        """The lying function's two Jacobian diagonals, side by side."""
        numerical = 2.0 * x.detach()  # f(x)=x^2 -> true slope 2x (numeric side)
        analytical = x.detach()      # what the lying backward reports
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        idx = range(x.numel())
        w = 0.36
        ax.bar([i - w / 2 for i in idx], numerical.tolist(), width=w,
               color="#2e7d32", label="numerical jacobian diag = 2x (truth)")
        ax.bar([i + w / 2 for i in idx], analytical.tolist(), width=w,
               color="#c62828", label="analytical (lying backward) = x")
        ax.set_xlabel("input coordinate")
        ax.set_ylabel("jacobian diagonal entry")
        ax.set_title("Exercise 2 — the detector's evidence on the lying backward")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = FIGURES_DIR / "fig_card_117_gradcheck_ex2.png"
        fig.savefig(target, dpi=150)
        plt.close(fig)
        print(f"[Ex2] figure saved: {target}")


# ======================================================================
# EXERCISE 3 — Precision prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Pins down the float64 requirement and the sweep's minimum region."""

    def run(self) -> Dict[str, object]:
        """Assert the real float32 behavior and the V-curve minimum band."""
        lab = GradCheckLab()
        findings = lab.dtype_real_behavior()
        print(f"[Ex3] float32 UserWarning   : {str(findings['user_warning'])[:70]}...")
        print(f"[Ex3] default tolerances    -> {findings['default_tolerances']['outcome']}")  # type: ignore[index]
        print(f"[Ex3] loose tolerances pass : {findings['loose_tolerances_pass']}")

        sweep = lab.h_sweep()
        print(f"[Ex3] sweep minimum at h = {sweep['best_h']:.0e} "
              f"(err {sweep['best_err']:.1e})")  # type: ignore[index]

        assert "double precision" in str(findings["user_warning"]), "dtype warning expected"
        assert findings["default_tolerances"]["outcome"] == "GradcheckError"  # type: ignore[index]
        assert findings["loose_tolerances_pass"] is True
        assert 1e-7 <= sweep["best_h"] <= 1e-4, "minimum outside the middle band"  # type: ignore[index]
        assert sweep["best_h"] == 1e-5, "verified minimum on this build"  # type: ignore[index]

        self._plot(lab, sweep)
        return {"findings": findings, "sweep": sweep}

    def _plot(self, lab: GradCheckLab, sweep: Dict[str, object]) -> None:
        """The V curve with the minimum and the default eps marked."""
        fig, ax = plt.subplots(figsize=(7.5, 4.4), constrained_layout=True)
        ax.loglog(sweep["h_values"], sweep["errors"], "o-",  # type: ignore[index]
                  color="#1f77b4", lw=2, label="float64: |numeric - analytic|")
        ax.fill_between(sweep["h_values"],  # type: ignore[index]
                        [e * 0.5 for e in sweep["errors"]],  # type: ignore[index]
                        [e * 2.0 for e in sweep["errors"]],  # type: ignore[index]
                        color="#1f77b4", alpha=0.25)
        ax.loglog([sweep["best_h"]], [sweep["best_err"]], "*",  # type: ignore[index]
                  color="#d81b60", ms=18,
                  label=f"minimum at h = {sweep['best_h']:.0e}")  # type: ignore[index]
        ax.axvline(lab.eps, color="#2e7d32", ls=":", lw=2,
                   label=f"default eps = {lab.eps:.0e}")
        ax.grid(True, which="both", color="#cfd8dc", lw=0.7)
        ax.set_xlabel("step size h")
        ax.set_ylabel("total error")
        ax.set_title("Exercise 3 — the V curve and where gradcheck's eps sits")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = FIGURES_DIR / "fig_card_117_gradcheck_ex3.png"
        fig.savefig(target, dpi=150)
        plt.close(fig)
        print(f"[Ex3] figure saved: {target}")


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Central-difference prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Detector prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Precision prover")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_117_gradcheck_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
