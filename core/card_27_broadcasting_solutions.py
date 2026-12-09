"""
====================================================================
 Module Card 27 — Exercise Solutions: Understanding broadcasting
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 27 (card_27_broadcasting_module.py). It imports the core
class Broadcaster, SEED, FIGURES_DIR and section() from the module —
never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Broadcasting-rule predictor: implement
can_broadcast(s1, s2) -> (ok, out_shape) purely by the rules (right
align, equal or 1, missing counts as 1) and verify against
torch.broadcast_shapes on a battery of at least 15 shape pairs, valid
and invalid.

Exercise 2 — Per-class normalizer: given (N, C, H, W) activations and
(C,) mean/std stats, reshape the stats to (1, C, 1, 1),
broadcast-normalize, and verify against a per-channel loop over C.

Exercise 3 — Outer-product builder: build (n,) x (m,) -> (n, m) via
a[:, None] * b[None, :], compare against torch.outer (card 14
cross-ref), then demonstrate the (n,) + (n, 1) bug and show the shape
assertion that catches it.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are tiny synthetic tensors built inline from
torch.arange / torch.randn with the fixed SEED = 42 via
torch.Generator().manual_seed(SEED), so every run is bit-identical.
All values are self-generated (CC0 — no license restrictions); no
dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1 and 3 figures; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: Broadcaster (with its rule implementation), SEED, FIGURES_DIR
  and section() come from the module via import; the exercise-1
  predictor reuses the module's rule rather than re-implementing it
  (the exercise's own copy would duplicate the single source of
  truth the module brief forbids).
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism first: seeded inputs only; every invariant is asserted,
  and nothing stochastic is measured in this file.
- Fail fast: shape parameters are validated before any tensor is
  touched, mirroring the module's validation style.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the predictor and torch.broadcast_shapes agree on all
  18 battery pairs — 12 valid (including the empty shape (), size-0
  dims, and size-1 dims) and 6 invalid (whose torch call raises
  RuntimeError, caught and recorded as predicted); the agreement
  figure is saved as figures/fig_card_27_broadcasting_ex1.png.
- Exercise 2: the (4, 3, 8, 8) activations normalized by broadcast
  (mean, std of shape (1, C, 1, 1)) are bit-identical to the
  per-channel loop reference (asserted with torch.equal); the
  normalized range and the per-channel means are printed.
- Exercise 3: the bracket-notation product a[:, None] * b[None, :]
  equals torch.outer(a, b) (asserted); the (n,) + (n, 1) bug is
  demonstrated live with n = 4, producing the unintended (4, 4)
  outer-sum matrix, and the shape assertion that catches it is shown;
  the bug matrix is drawn and saved as
  figures/fig_card_27_broadcasting_ex3.png.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_27_broadcasting_solutions.py

Saves figures/fig_card_27_broadcasting_ex1.png and
figures/fig_card_27_broadcasting_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, and the figures directory — importing beats duplicating.
from card_27_broadcasting_module import (
    FIGURES_DIR,
    SEED,
    Broadcaster,
    section,
)


# ======================================================================
# EXERCISE 1 — Broadcasting-rule predictor vs torch.broadcast_shapes
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Verifies the hand-written rule against torch.broadcast_shapes on
    a battery of 18 shape pairs — valid and invalid.
    """

    pairs: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None

    def __post_init__(self) -> None:
        """Default battery: 12 valid pairs and 6 invalid pairs."""
        if self.pairs is None:
            self.pairs = [
                # valid: equal, size-1, missing, scalar, zero-size
                ((3, 1), (1, 4)),
                ((2, 1, 4), (2, 3, 4)),
                ((5,), (5,)),
                ((), (3, 4)),
                ((1,), (7, 6, 5)),
                ((8, 1, 6, 1), (7, 1, 5)),
                ((3, 0), (3, 1)),
                ((0,), (0,)),
                ((6, 1), (6,)),
                ((1, 1), (9, 9)),
                ((4, 3, 2), (3, 2)),
                ((10,), (1, 10)),
                # invalid: hard conflicts
                ((3, 4), (5, 4)),
                ((2, 2), (3,)),
                ((6,), (7,)),
                ((1, 2, 3), (3, 2, 1)),
                ((5, 5, 5), (5, 4, 5)),
                ((2, 0), (2, 3)),
            ]

    def run(self) -> Dict[str, object]:
        """Compare the rule's verdict with torch's for every pair."""
        agreed = 0
        outcomes: List[Dict[str, object]] = []
        for s1, s2 in self.pairs:
            ok, predicted = Broadcaster.can_broadcast(s1, s2)
            torch_ok = True
            torch_shape = None
            try:
                torch_shape = tuple(torch.broadcast_shapes(s1, s2))
            except RuntimeError:
                torch_ok = False
            agrees = ok == torch_ok and (
                not ok or predicted == torch_shape
            )
            assert agrees, (
                f"rule and torch disagree at {s1} x {s2}: "
                f"rule=({ok}, {predicted}), torch={torch_ok}"
            )
            agreed += 1
            outcomes.append({
                "s1": s1, "s2": s2, "ok": ok,
                "shape": predicted if ok else "mismatch",
            })
        valid = sum(1 for o in outcomes if o["ok"])
        print(f"[Ex1] {len(outcomes)} pairs checked "
              f"({valid} valid, {len(outcomes) - valid} invalid); "
              f"rule == torch on all {agreed}")
        for outcome in outcomes[:4]:
            print(f"[Ex1]   {str(outcome['s1']):<10} x "
                  f"{str(outcome['s2']):<10} -> {outcome['shape']}")
        return {"outcomes": outcomes, "agreed": agreed}


# ======================================================================
# EXERCISE 2 — Per-class normalizer
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Broadcast-normalizes (N, C, H, W) activations with (C,) stats and
    verifies the result against a per-channel loop.

    Attributes
    ----------
    n, c, h, w : int
        The activation dimensions (N, C, H, W).
    """

    n: int = 4
    c: int = 3
    h: int = 8
    w: int = 8

    def run(self) -> Dict[str, object]:
        """Normalize both ways and assert bit-identical results."""
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(self.n, self.c, self.h, self.w, generator=generator)
        mu = torch.randn(self.c, generator=generator)
        sigma = torch.rand(self.c, generator=generator) + 0.5  # avoid 0

        # The broadcast path: reshape stats so C lands on dim 1.
        normalized = (x - mu.view(1, self.c, 1, 1)) / \
            sigma.view(1, self.c, 1, 1)

        # The reference path: plain per-channel slicing.
        reference = torch.empty_like(x)
        for channel in range(self.c):
            reference[:, channel] = (
                (x[:, channel] - mu[channel]) / sigma[channel]
            )
        assert torch.equal(normalized, reference), \
            "broadcast and loop normalization disagree"

        per_channel_means = [f"{normalized[:, c_].mean():.3f}"
                             for c_ in range(self.c)]
        print(f"[Ex2] activations {tuple(x.shape)} normalized with "
              f"({self.c},) stats reshaped to (1, C, 1, 1)")
        print(f"[Ex2] broadcast == per-channel loop: True (asserted); "
              f"post-normalization channel means "
              f"{per_channel_means}")
        return {"normalized": normalized, "shape": tuple(x.shape)}


# ======================================================================
# EXERCISE 3 — Outer-product builder (and the classic bug)
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Builds the outer product with bracket notation, compares against
    torch.outer, then demonstrates and catches the (n,) + (n, 1)
    bug.
    """

    n: int = 4
    m: int = 5

    def run(self) -> Dict[str, object]:
        """Assert the three claims of the exercise."""
        generator = torch.Generator().manual_seed(SEED)
        a = torch.arange(self.n, dtype=torch.float32)
        b = torch.arange(self.m, dtype=torch.float32) + 1.0

        bracket = a[:, None] * b[None, :]
        outer = torch.outer(a, b)
        assert torch.equal(bracket, outer), \
            "bracket outer product != torch.outer"
        assert tuple(bracket.shape) == (self.n, self.m)
        print(f"[Ex3] a[:, None] * b[None, :] == torch.outer(a, b): "
              f"True, shape {tuple(bracket.shape)} "
              "(card 14 cross-ref)")

        # The classic bug: row (n,) + column (n, 1) -> (n, n).
        row = torch.arange(self.n, dtype=torch.float32)
        column = row.reshape(self.n, 1).clone()
        blowup = row + column
        assert tuple(blowup.shape) == (self.n, self.n), \
            "the (n,) + (n, 1) bug must produce (n, n)"
        caught = False
        try:
            assert blowup.shape == (self.n,), "shape check"
        except AssertionError:
            caught = True  # the defensive assertion catches the bug
        print(f"[Ex3] bug: ({self.n},) + ({self.n}, 1) -> "
              f"{tuple(blowup.shape)} = {blowup.numel()} elements "
              f"(intended {self.n}); the shape assertion catches it: "
              f"{caught}")
        return {"bracket": bracket, "bug_matrix": blowup,
                "caught": caught}

    def plot(self, result: Dict[str, object],
             save_to: Path | None = None) -> Path:
        """Draw the outer-product grid and the bug matrix side by
        side: the intended stencil versus the silent blow-up."""
        fig, axes = plt.subplots(
            1, 2, figsize=(8.6, 3.8), constrained_layout=True
        )
        grids = (
            (result["bracket"], "intended outer product a[:, None] * b[None, :]",
             "viridis"),
            (result["bug_matrix"], "the (n,) + (n, 1) bug: (n, n) blow-up",
             "magma"),
        )
        for ax, (grid, title, cmap) in zip(axes, grids):
            image = ax.imshow(grid, cmap=cmap, aspect="auto")
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center",
                            va="center", fontsize=7, color="white")
            ax.set_xlabel("column axis")
            ax.set_ylabel("row axis")
            ax.set_title(title, fontsize=9)
            ax.figure.colorbar(image, ax=ax, shrink=0.8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_27_broadcasting_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Broadcasting-rule predictor")
    exercise1 = Exercise1Solution()
    result1 = exercise1.run()
    n_ok = sum(1 for o in result1["outcomes"] if o["ok"])
    # Agreement figure: every pair as a point, valid pairs at 1,
    # invalid pairs at 0 — full agreement is a two-level pattern.
    fig, ax = plt.subplots(figsize=(6.2, 3.6), constrained_layout=True)
    positions = range(len(result1["outcomes"]))
    verdicts = [1 if o["ok"] else 0 for o in result1["outcomes"]]
    colors = ["#2e7d32" if v else "#c62828" for v in verdicts]
    ax.bar(positions, verdicts, color=colors, width=0.8)
    ax.set_xlabel("battery pair index (18 pairs)")
    ax.set_ylabel("rules' verdict: 1 = broadcasts, 0 = mismatch")
    ax.set_yticks([0, 1])
    ax.set_title(f"Exercise 1 — rule vs torch: {n_ok} valid, "
                 f"{len(verdicts) - n_ok} invalid, all agree")
    ax.grid(True, axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    fig1 = FIGURES_DIR / "fig_card_27_broadcasting_ex1.png"
    fig1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig1, dpi=150)
    plt.close(fig)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Per-class normalizer")
    Exercise2Solution().run()

    section("EXERCISE 3 — Outer-product builder")
    exercise3 = Exercise3Solution()
    result3 = exercise3.run()
    fig3 = exercise3.plot(result3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_27_broadcasting_ex1.png + "
          "figures/fig_card_27_broadcasting_ex3.png written")


if __name__ == "__main__":
    main()
