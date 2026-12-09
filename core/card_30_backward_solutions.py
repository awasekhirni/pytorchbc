"""
====================================================================
 Module Card 30 — Exercise Solutions: Computing gradients with
 .backward()
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 30
(card_30_backward_module.py). The core class BackwardEngine, SEED,
FIGURES_DIR, and section() are imported from the module — never
duplicated — so the learning module stays the single source of truth.

Exercise 1 — Symbolic-gradient checker: for a battery of functions
(x^2, x^3 + 2x, sigmoid(x), x*w + b) compute .grad via backward() and
compare against the closed form.

Exercise 2 — Accumulation manager: run backward() twice with and
without zero_grad in between; assert the gradients are 1x, then 2x,
then 1x after the reset.

Exercise 3 — Multi-branch gradient: with z = sum(x*y) + sum(x/y),
assert dz/dx == y + 1/y elementwise, verifying the closed form by hand
on a tiny example first.

SECTION 2 — SOURCE DATASETS

No external dataset exists or is needed. Every input is self-generated
synthetic data (CC0 — no license restrictions): random tensors are
drawn with the fixed SEED = 42 imported from the module, and the
hand-verification steps use fixed scalars (x = 2, y = 2) so every
number can be checked mentally. All generation code lives in this
file; every run is byte-identical.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 — the card is a .backward() card
- matplotlib >= 3.5 — the three exercise figures
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: BackwardEngine, SEED, FIGURES_DIR, and section() come from
  the module via import; each exercise's closed forms live in exactly
  one helper.
- Dataclasses: every exercise is a @dataclass, trivially configurable
  (tolerances, output paths).
- Single responsibility: compute, assert, and plot are separate
  methods; nothing mixes.
- Determinism where possible: seeds are fixed and every deterministic
  branch is asserted; nothing in this file is stochastic, so nothing
  is labeled indicative.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: all six closed-form checks match to 1e-6 — 2x for x^2,
  3x^2 + 2 for x^3 + 2x, s(x)*(1-s(x)) for sigmoid(x), and (w, x, n)
  for (dx, dw, db) of x*w + b, where db equals the broadcast element
  count n (a scalar bias added to a 2-vector contributes 2); the
  checker table figure figures/fig_card_30_backward_ex1.png is saved,
  non-blank.
- Exercise 2: without zeroing, .grad reads 1x then 2x (exactly 2x and
  4x for x = 2 with z = sum(x^2)); after the reset, 1x again; with
  zeroing between backwards, the second backward also reads 1x; the
  bar figure figures/fig_card_30_backward_ex2.png is saved, non-blank.
- Exercise 3: the hand check on x = 2, y = 2 gives dz/dx = y + 1/y =
  2.5, confirmed by a finite difference to ~1e-4; the elementwise
  assertion dz/dx == y + 1/y passes on the seeded vector case; the
  comparison figure figures/fig_card_30_backward_ex3.png is saved,
  non-blank.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_30_backward_solutions.py

Writes figures/fig_card_30_backward_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth (DRY).
from card_30_backward_module import (
    FIGURES_DIR,
    SEED,
    BackwardEngine,
    section,
)


# ======================================================================
# EXERCISE 1 — Symbolic-gradient checker
# ======================================================================

@dataclass
class SymbolicGradientChecker:
    """
    A battery of functions, each checked against its closed-form
    derivative with a stated tolerance.
    """

    tolerance: float = 1e-6

    def battery(self) -> List[Tuple[str, str, str, str, bool, float]]:
        """
        One row per function: (name, closed form, .grad, symbolic,
        allclose, max abs diff). Fresh leaves per function, backward()
        only, closed forms from calculus.
        """
        rows: List[Tuple[str, str, str, str, bool, float]] = []

        def record(name: str, closed_text: str, grads: Dict[str, torch.Tensor],
                   symbolic: Dict[str, torch.Tensor]) -> None:
            for leaf_name in grads:
                grad = grads[leaf_name]
                want = symbolic[leaf_name]
                diff = float((grad - want).abs().max())
                match = bool(torch.allclose(grad, want,
                                            atol=self.tolerance))
                rows.append((f"{name} (d/d{leaf_name})", closed_text,
                             str([round(v, 6) for v in grad.tolist()]),
                             str([round(v, 6) for v in want.tolist()]),
                             match, diff))
                assert match, f"{name}: gradient disagrees with calculus"

        # f(x) = x^2 -> 2x
        x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
        (x ** 2).sum().backward()
        record("x^2", "2x", {"x": x.grad}, {"x": 2 * x.detach()})

        # f(x) = x^3 + 2x -> 3x^2 + 2
        x = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
        ((x ** 3) + 2 * x).sum().backward()
        record("x^3 + 2x", "3x^2 + 2", {"x": x.grad},
               {"x": 3 * x.detach() ** 2 + 2})

        # f(x) = sigmoid(x) -> s(x) * (1 - s(x))
        x = torch.tensor([0.5, -0.5, 2.0], requires_grad=True)
        torch.sigmoid(x).sum().backward()
        s = torch.sigmoid(x.detach())
        record("sigmoid(x)", "s(x)*(1-s(x))", {"x": x.grad},
               {"x": s * (1 - s)})

        # f(x, w, b) = x*w + b -> (w, x, n) where n broadcasts b over n
        # elements: d(sum(x*w + b))/db = number of elements.
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        w = torch.tensor([3.0, 4.0], requires_grad=True)
        b = torch.tensor(1.0, requires_grad=True)
        (x * w + b).sum().backward()
        record("x*w + b", "dx=w, dw=x, db=n",
               {"x": x.grad, "w": w.grad, "b": b.grad.reshape(1)},
               {"x": w.detach(), "w": x.detach(),
                "b": torch.full((1,), float(x.numel()))})

        return rows

    def run(self) -> List[Tuple[str, str, str, str, bool, float]]:
        """Run the battery, print one line per check."""
        rows = self.battery()
        for name, closed, got, want, match, diff in rows:
            print(f"[Ex1] {name:<20} closed form {closed:<16} "
                  f"allclose: {match} (max diff {diff:.2e})")
        assert len(rows) == 6, "battery must record six checks"
        return rows

    def plot(self, rows: List[Tuple[str, str, str, str, bool, float]],
             save_to: Optional[Path] = None) -> Path:
        """Render the checker table; returns the saved path."""
        fig, ax = plt.subplots(figsize=(9.5, 3.6), constrained_layout=True)
        ax.axis("off")
        cell_text = [[name, closed, got, want, str(match), f"{diff:.1e}"]
                     for name, closed, got, want, match, diff in rows]
        table = ax.table(
            cellText=cell_text,
            colLabels=["function", "closed form", ".grad (rounded)",
                       "symbolic (rounded)", "allclose", "max diff"],
            cellLoc="center", loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1, 1.4)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")
        ax.set_title("Exercise 1 — .backward() vs calculus "
                     f"(tolerance {self.tolerance})")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_30_backward_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Accumulation manager
# ======================================================================

@dataclass
class AccumulationManager:
    """
    Runs the accumulation trap and its two cures, on x = 2.0 with
    z = sum(x^2), where the true gradient is 2x = 4.0.
    """

    x_value: float = 2.0

    def _true_grad(self) -> float:
        """The closed form: d(x^2)/dx at x = self.x_value."""
        return 2.0 * self.x_value

    def run(self) -> Dict[str, float]:
        """
        Three measurements: 1x, 2x (no zeroing), 1x again after the
        reset; plus the zero-between variant where the second backward
        also reads 1x.
        """
        true = self._true_grad()

        x = torch.tensor([self.x_value], requires_grad=True)
        (x ** 2).sum().backward()  # first backward: 1x
        first = float(x.grad)
        (x ** 2).sum().backward()  # second backward, NO zero: 2x
        second = float(x.grad)
        x.grad.zero_()  # cure 1: zero in place
        x.grad = None  # cure 2: pristine reset (covers zero_ anyway)
        (x ** 2).sum().backward()  # 1x again
        after_reset = float(x.grad)

        # The disciplined variant: zero BETWEEN backwards.
        x2 = torch.tensor([self.x_value], requires_grad=True)
        (x2 ** 2).sum().backward()
        x2.grad.zero_()  # what optimizer.zero_grad() does each step
        (x2 ** 2).sum().backward()
        zero_between = float(x2.grad)

        print(f"[Ex2] true gradient (2x at x={self.x_value}): {true}")
        print(f"[Ex2] after 1st backward        : {first} (1x)")
        print(f"[Ex2] after 2nd, NO zeroing     : {second} (2x — the trap)")
        print(f"[Ex2] after reset + backward    : {after_reset} (1x again)")
        print(f"[Ex2] zero BETWEEN backwards    : {zero_between} (1x, "
              "the disciplined loop)")

        # All four facts asserted against the closed form.
        assert first == true
        assert second == 2.0 * true
        assert after_reset == true
        assert zero_between == true
        return {"first": first, "second": second,
                "after_reset": after_reset, "zero_between": zero_between,
                "true": true}

    def plot(self, result: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the four measurements; returns the saved path."""
        fig, ax = plt.subplots(figsize=(8.2, 4.2), constrained_layout=True)
        labels = ["1st backward", "2nd, no zeroing\n(the trap)",
                  "after reset\n+ backward", "zero between\nbackwards"]
        values = [result["first"], result["second"],
                  result["after_reset"], result["zero_between"]]
        colors = ["#2e7d32", "#ef6c00", "#1565c0", "#2e7d32"]
        bars = ax.bar(labels, values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.0f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(result["true"], color="#c62828", linestyle="--",
                   linewidth=1.2)
        ax.set_ylabel("x.grad for x = 2.0, z = sum(x^2)")
        ax.set_title("Exercise 2 — the accumulation trap and its cures")
        ax.set_ylim(0, 10)
        # Legend outside the axes; it also explains the red line.
        ax.legend(["true gradient 2x = 4 (calculus)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_30_backward_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Multi-branch gradient
# ======================================================================

@dataclass
class MultiBranchGradient:
    """
    z = sum(x*y) + sum(x/y): the two paths through x sum to
    dz/dx = y + 1/y elementwise. The closed form is verified by hand
    (with a finite difference) before it is trusted as an assertion.
    """

    tolerance: float = 1e-6

    def hand_check(self) -> float:
        """
        Verify the closed form on x = 2, y = 2, where dz/dx should be
        y + 1/y = 2.5, using a central finite difference.
        """
        x_value, y_value = 2.0, 2.0
        step = 1e-6

        def z_of(x: float) -> float:
            # z(x) = x*y + x/y with y fixed at 2
            return x * y_value + x / y_value

        numeric = (z_of(x_value + step) - z_of(x_value - step)) / (2 * step)
        symbolic = y_value + 1.0 / y_value
        print(f"[Ex3] hand check at x=2, y=2: finite difference "
              f"{numeric:.6f} vs closed form {symbolic}")
        assert abs(numeric - symbolic) < 1e-4, \
            "closed form failed the hand check"
        return symbolic

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Run the seeded vector case and assert dz/dx == y + 1/y.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            (.grad on x, and the closed form y + 1/y) for the caller
            and the figure.
        """
        self.hand_check()
        generator = torch.Generator().manual_seed(SEED)
        x = torch.rand(4, generator=generator)
        x.requires_grad_(True)
        y = torch.rand(4, generator=generator)
        y.requires_grad_(True)
        z = (x * y).sum() + (x / y).sum()
        z.backward()
        closed = y.detach() + 1.0 / y.detach()
        print(f"[Ex3] x.grad      : {[round(v, 6) for v in x.grad.tolist()]}")
        print(f"[Ex3] y + 1/y     : {[round(v, 6) for v in closed.tolist()]}")
        assert torch.allclose(x.grad, closed, atol=self.tolerance), \
            "dz/dx must equal y + 1/y elementwise"
        print(f"[Ex3] allclose to {self.tolerance}: True")
        return x.grad.detach(), closed

    def plot(self, grad: torch.Tensor, closed: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Grouped bars: .grad vs closed form per element."""
        fig, ax = plt.subplots(figsize=(8.2, 4.2), constrained_layout=True)
        positions = range(len(grad))
        width = 0.35
        ax.bar([p - width / 2 for p in positions], grad.tolist(), width,
               label=".grad (backward)", color="#1f77b4")
        ax.bar([p + width / 2 for p in positions], closed.tolist(), width,
               label="y + 1/y (closed form)", color="#2e7d32")
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"elem {i}" for i in positions])
        ax.set_ylabel("dz/dx")
        ax.set_title("Exercise 3 — z = sum(x*y) + sum(x/y): "
                     "paths sum to y + 1/y")
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_30_backward_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: the symbolic-gradient checker."""

    checker: SymbolicGradientChecker = field(
        default_factory=SymbolicGradientChecker)

    def run(self) -> List[Tuple[str, str, str, str, bool, float]]:
        """Run the battery and save the table figure."""
        rows = self.checker.run()
        fig = self.checker.plot(rows)
        print(f"[Ex1] figure saved: {fig}")
        return rows


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: the accumulation manager."""

    manager: AccumulationManager = field(
        default_factory=AccumulationManager)

    def run(self) -> Dict[str, float]:
        """Run the trap and save the bars figure."""
        result = self.manager.run()
        fig = self.manager.plot(result)
        print(f"[Ex2] figure saved: {fig}")
        return result


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: the multi-branch gradient lab."""

    lab: MultiBranchGradient = field(
        default_factory=MultiBranchGradient)

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the closed-form check and save the figure."""
        grad, closed = self.lab.run()
        fig = self.lab.plot(grad, closed)
        print(f"[Ex3] figure saved: {fig}")
        return grad, closed


def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Symbolic-gradient checker")
    Exercise1Solution().run()

    section("EXERCISE 2 — Accumulation manager")
    Exercise2Solution().run()

    section("EXERCISE 3 — Multi-branch gradient")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_30_backward_ex1.png, _ex2.png, _ex3.png "
          "written")


if __name__ == "__main__":
    main()
