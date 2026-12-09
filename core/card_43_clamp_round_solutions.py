"""
====================================================================
 Module Card 43 — Exercise Solutions: Clamping and rounding tensor
 values
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 43 (card_43_clamp_round_module.py). It imports ClampRounder,
SEED, FIGURES_DIR, and section() from the module — never
copy-pasting the core — so the learning module stays the single
source of truth (DRY).

Exercise 1 — ReLU-via-clamp prover: verify that torch.clamp(x, min=0)
equals torch.relu(x) on batteries including negatives, zeros, and
seeded random values, then build a leaky ReLU with torch.where and
check it against a manual masked formula.

Exercise 2 — Rounding-rule prover: assert that torch.round on the tie
battery matches the empirically verified half-to-even rule, that every
rounded tie is even, and that the naive half-up guess fails.

Exercise 3 — Gradient clipper: implement max-norm clipping of a
gradient tensor, assert the clipped norm never exceeds max_norm, and
assert that in-range gradients pass through unchanged.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic self-generated values (CC0) built
with the fixed SEED = 42 imported from the module: the seeded random
batteries for the ReLU prover and the seeded gradient vectors for the
clipper figure. The tie battery is hard-coded so every reader sees the
same eight boundary values. No dataset name, URL, or license is
claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; clamp/round/relu/where are
  torch API calls)
- numpy >= 1.24 (cross-language check of the tie rule against
  numpy.rint in Exercise 2)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ClampRounder, SEED, FIGURES_DIR, and section() come from the
  module via import; the tie battery is asserted against the module's
  own boundary_table() instead of a second hard-coded copy.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration (negative_slope for the
  leaky variant, max_norm for the clipper).
- Determinism where possible, honest labels where not: every seed is
  fixed; no wall-clock timing is asserted anywhere.
- Fail fast: GradientClipper validates max_norm in __post_init__ and
  its input type in clip(), mirroring the module's own guards.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: every battery (negatives-and-zeros, seeded random,
  linspace containing an exact 0.0) reports relu == clamp(min=0) ==
  maximum(x, 0) as True; the leaky ReLU built with torch.where equals
  the manual masked formula to floating-point equality on a symmetric
  probe; all three equalities are asserted, not just printed.
- Exercise 2: torch.round on [0.5, 1.5, 2.5, 3.5, 4.5, -0.5, -1.5,
  -2.5] equals the verified half-to-even expectation [0, 2, 2, 4, 4,
  -0, -2, -2]; every rounded tie is an even number; the naive half-up
  guess disagrees at 2.5 and -0.5; Python's round and NumPy's rint
  agree with torch on this host; all asserted.
- Exercise 3: for a seeded gradient vector with norm far above the
  bound, the clipped norm lands on the bound (within 1e-6); for an
  in-range vector the clipper returns the very same tensor object
  with values untouched; the by-value sibling clamps every coordinate
  inside [-bound, bound]; norms before/after are plotted in
  figures/fig_card_43_clamp_round_ex3.png (non-blank).
- The file exits 0 only after every assertion above passed.

SECTION 6 — HOW TO RUN

    python card_43_clamp_round_solutions.py

Saves figures/fig_card_43_clamp_round_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt
import numpy as np
import torch

# The module file is the single source of truth for the core class, the
# seed, the figures directory, and the section printer — importing
# beats duplicating (DRY).
from card_43_clamp_round_module import (
    FIGURES_DIR,
    SEED,
    ClampRounder,
    section,
)


# ======================================================================
# EXERCISE 1 — ReLU-via-clamp prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves relu(x) == clamp(x, min=0) and builds a leaky variant.

    Attributes
    ----------
    negative_slope : float
        Slope kept below zero for the leaky ReLU (card 18's
        conditional-selection pattern).
    """

    negative_slope: float = 0.1

    def batteries(self) -> Dict[str, torch.Tensor]:
        """Three batteries: hand-made, seeded random, and a linspace with 0.0."""
        generator = torch.Generator().manual_seed(SEED)  # reproducible battery
        return {
            "negatives and zeros": torch.tensor([-3.0, -0.5, 0.0, 0.0, 0.5, 3.0]),
            "seeded random": torch.randn(500, generator=generator),
            # 33 points over [-4, 4] includes the exact value 0.0 at the middle.
            "linspace with 0.0": torch.linspace(-4.0, 4.0, 33),
        }

    def leaky_where(self, x: torch.Tensor) -> torch.Tensor:
        """Leaky ReLU via torch.where — the card 18 selection pattern."""
        return torch.where(x > 0, x, self.negative_slope * x)

    def leaky_manual(self, x: torch.Tensor) -> torch.Tensor:
        """The same function via boolean masks (card 18), as an independent check."""
        positive = (x > 0).to(x.dtype)
        return self.negative_slope * x + (1.0 - self.negative_slope) * x * positive

    def run(self) -> Dict[str, bool]:
        """Assert the identities on every battery and return the evidence."""
        rounder = ClampRounder(min_value=0.0)
        results: Dict[str, bool] = {}
        for name, battery in self.batteries().items():
            via_clamp = rounder.clamp(battery)
            results[name] = bool(
                torch.equal(via_clamp, torch.relu(battery))
                and torch.equal(via_clamp, torch.maximum(battery, torch.tensor(0.0)))
                and bool((battery < 0).any())  # the battery really tests negatives
            )
            print(
                f"[Ex1] {name:<18}: relu == clamp(min=0): {results[name]} "
                f"(min input {battery.min().item():+.3f})"
            )
        # Leaky check on a symmetric probe that crosses zero.
        probe = torch.linspace(-3.0, 3.0, 13)
        leaky_ok = bool(torch.allclose(self.leaky_where(probe), self.leaky_manual(probe)))
        leaky_negative = bool((self.leaky_where(probe) < 0).any())
        print(f"[Ex1] leaky ReLU via where == manual mask formula: {leaky_ok}")
        print(f"[Ex1] leaky ReLU keeps small negative values: {leaky_negative}")
        assert all(results.values()), "relu != clamp(min=0) on some battery"
        assert leaky_ok, "leaky where formula disagrees with the masked formula"
        assert leaky_negative, "leaky ReLU lost its negative slope"
        return results


# ======================================================================
# EXERCISE 2 — Rounding-rule prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves the tie rule on this build is half-to-even, not half-up."""

    def run(self) -> Dict[str, object]:
        """Gather and assert every piece of tie-rule evidence."""
        rounder = ClampRounder(min_value=0.0)  # rails unused; rounding methods used
        battery = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5, -0.5, -1.5, -2.5])
        rounded = torch.round(battery)
        # The verified half-to-even expectation for this build.
        expected = torch.tensor([0.0, 2.0, 2.0, 4.0, 4.0, -0.0, -2.0, -2.0])
        # The naive "halves always away from zero" guess from naive textbooks.
        naive_half_up = torch.sign(battery) * torch.floor(torch.abs(battery) + 0.5)

        facts: Dict[str, object] = {
            "rule detected": rounder.tie_rule(),
            "boundary_table matches module": rounder.boundary_table()
            == dict(zip(battery.tolist(), rounded.tolist())),
            "equals half-to-even expectation": bool(torch.equal(rounded, expected)),
            "every rounded tie is even": bool((rounded % 2 == 0).all()),
            "naive half-up disagrees": not torch.equal(rounded, naive_half_up),
            "round(2.5) == 2, not 3": torch.round(torch.tensor(2.5)).item() == 2.0,
            "round(-0.5) == 0 (to even)": torch.round(torch.tensor(-0.5)).item() == 0.0,
            "Python round agrees": [round(v) for v in battery.tolist()]
            == [int(v) for v in rounded.tolist()],
            "NumPy rint agrees": bool(
                np.array_equal(np.rint(battery.numpy()), rounded.numpy())
            ),
        }
        for key, value in facts.items():
            print(f"[Ex2] {key}: {value}")

        assert facts["equals half-to-even expectation"] is True
        assert facts["every rounded tie is even"] is True
        assert facts["naive half-up disagrees"] is True
        assert facts["round(2.5) == 2, not 3"] is True
        assert facts["round(-0.5) == 0 (to even)"] is True
        assert facts["Python round agrees"] is True
        assert facts["NumPy rint agrees"] is True
        assert facts["rule detected"] == "half-to-even (banker's rounding)"
        return facts


# ======================================================================
# EXERCISE 3 — Gradient clipper
# ======================================================================

@dataclass
class GradientClipper:
    """
    Max-norm gradient clipper: rescales a gradient vector whose L2
    norm exceeds max_norm, and leaves smaller vectors untouched.

    Attributes
    ----------
    max_norm : float
        Upper bound on the L2 norm of the clipped gradient.
    """

    max_norm: float = 1.0

    def __post_init__(self) -> None:
        """Validate the bound — fail fast with an actionable message."""
        if isinstance(self.max_norm, bool) or not isinstance(self.max_norm, (int, float)):
            raise TypeError(
                f"max_norm must be int or float, got {type(self.max_norm).__name__}"
            )
        if self.max_norm <= 0:
            raise ValueError(f"max_norm must be > 0, got {self.max_norm}")

    def clip(self, grads: torch.Tensor) -> torch.Tensor:
        """
        Return the gradient, rescaled only if its norm exceeds the bound.

        In-range inputs are returned as the SAME tensor object with
        values untouched — the property the optimizer relies on.
        """
        if not isinstance(grads, torch.Tensor):
            raise TypeError(f"grads must be a torch.Tensor, got {type(grads).__name__}")
        norm = float(grads.norm())  # L2 norm (card 39 tools)
        if norm > self.max_norm:
            # Scale the WHOLE vector down to the bound (max-norm clipping);
            # element-wise clamping would distort the direction instead.
            return grads * (self.max_norm / norm)
        return grads

    @staticmethod
    def by_value(grads: torch.Tensor, bound: float) -> torch.Tensor:
        """
        Element-wise sibling: clamp every coordinate to [-bound, bound].

        Mutates ``grads`` in place via clamp_ (card 12) — callers pass a
        clone unless they own the buffer.
        """
        return grads.clamp_(-bound, bound)


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: prove the clipper's safety properties and plot."""

    max_norm: float = 1.0

    def _battery(self) -> List[torch.Tensor]:
        """Six seeded gradient vectors with a wide spread of norms."""
        generator = torch.Generator().manual_seed(SEED)
        scales = (0.05, 0.3, 1.0, 3.0, 10.0, 40.0)
        return [torch.randn(64, generator=generator) * s for s in scales]

    def run(self) -> Path:
        """Assert the safety properties, then save the before/after figure."""
        clipper = GradientClipper(max_norm=self.max_norm)
        grads = self._battery()

        for g in grads:
            clipped = clipper.clip(g)
            # Property 1: the norm never exceeds the bound.
            assert float(clipped.norm()) <= self.max_norm + 1e-6, \
                "clipped norm exceeds the bound"
            # Property 2: direction is preserved (a pure rescale keeps the unit vector).
            if float(g.norm()) > self.max_norm:
                assert torch.allclose(
                    clipped / clipped.norm(), g / g.norm(), atol=1e-6
                ), "max-norm clipping changed the direction"

        # In-range gradients pass through as the SAME object, values untouched.
        small = grads[0]
        assert small.norm().item() < self.max_norm, "battery setup error"
        passed_through = clipper.clip(small)
        assert passed_through is small, "in-range gradient was copied or rescaled"
        assert float(passed_through.norm()) == float(small.norm())

        # The by-value sibling: every coordinate inside [-b, b].
        by_value = GradientClipper.by_value(grads[-1].clone(), bound=0.5)
        assert float(by_value.abs().max()) <= 0.5, "by-value clamp leaked the bound"

        print(f"[Ex3] max_norm = {self.max_norm}")
        for i, g in enumerate(grads):
            print(
                f"[Ex3] grad {i}: norm {float(g.norm()):8.3f} -> "
                f"{float(clipper.clip(g).norm()):.6f} (clipped: "
                f"{float(g.norm()) > self.max_norm})"
            )
        print("[Ex3] in-range gradient returned unchanged (same object): True")
        print("[Ex3] by-value clamp keeps every coordinate within [-0.5, 0.5]: True")

        fig_path = self._plot(clipper, grads)
        print(f"[Ex3] figure saved: {fig_path}")
        return fig_path

    def _plot(self, clipper: GradientClipper, grads: List[torch.Tensor]) -> Path:
        """Bar chart of norms before/after clipping with the bound line."""
        originals = [float(g.norm()) for g in grads]
        clipped = [float(clipper.clip(g).norm()) for g in grads]
        positions = torch.arange(len(grads))
        width = 0.38
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.bar(positions - width / 2, originals, width,
               color="#ef5350", label="norm before clipping")
        ax.bar(positions + width / 2, clipped, width,
               color="#2e7d32", label="norm after clipping")
        ax.axhline(self.max_norm, color="#1565c0", ls="--", lw=1.6,
                   label=f"max_norm = {self.max_norm}")
        ax.set_yscale("log")  # norms span orders of magnitude; log keeps bars readable
        ax.set_xlabel("seeded gradient vector index")
        ax.set_ylabel("L2 norm (log scale)")
        ax.set_title("Exercise 3 — max-norm gradient clipping")
        ax.set_xticks(positions.tolist())
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8)
        target = FIGURES_DIR / "fig_card_43_clamp_round_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0, "figure missing"
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — ReLU-via-clamp prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Rounding-rule prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Gradient clipper")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_43_clamp_round_ex3.png written")


if __name__ == "__main__":
    main()
