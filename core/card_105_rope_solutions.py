"""
====================================================================
 Module Card 105 — Exercise Solutions: Rotary Position Embeddings
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 105
(card_105_rope_module.py). The core class RoPELab, SEED, FIGURES_DIR
and section() are imported from the module — never duplicated — so the
learning module stays the single source of truth (DRY).

Exercise 1 — Orthogonality prover: rotate a seeded random vector at
positions 0..N (including negative ones and 10^6) and assert the L2
norm is preserved at every position with a tight tolerance.

Exercise 2 — Relative-position prover: fix delta and sweep the anchor
position p; assert the rotated dot product is constant in p and that a
different delta yields a different score.

Exercise 3 — Formulation prover: assert the complex form, the
interleaved form and the block-diagonal matrix form produce the same
rotated tensor, and that rotate-half agrees with the interleaved form
across the bridge permutation.

SECTION 2 — SOURCE DATASETS

No external dataset exists or is needed. Every input is a synthetic
tensor (CC0 — no license restrictions) drawn from torch generators
seeded with SEED = 42 imported from the module, so both files produce
bit-identical runs on the same build. No dataset name, URL, or license
is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; validated on 2.15.0+cpu)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: one RoPELab instance per proof supplies the single theta
  schedule; the prover never re-implements rotation arithmetic.
- Dataclasses: each exercise is a @dataclass with its own configuration,
  trivially instantiable and inspectable.
- Deterministic where possible: every tensor is seeded; the assertions
  cover exact invariants (allclose with stated tolerances). No
  wall-clock number is ever asserted.
- Fail fast: the module's own validation raises before any proof runs,
  so a broken proof failure means a broken invariant, not a typo.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for positions -3, 0, 1, 2, 5, 23, 10^6 the norm drift
  stays below 1e-9 in float64 and below 1e-5 in float32 (observed ~2e-7);
  asserts pass; figure figures/fig_card_105_rope_ex1.png saved,
  non-blank.
- Exercise 2: with delta = 3, the score spread over p in
  {0, 5, 17, 40, 99, 237, 1000, 5000} is ~1e-15 in float64 (asserted <
  1e-9), and a different delta (delta = 7) gives a different score;
  figure figures/fig_card_105_rope_ex2.png saved, non-blank.
- Exercise 3: complex == interleaved == matrix to ~1e-7 in float32
  (asserted allclose at 1e-6), rotate-half agrees with the interleaved
  form after bridging the layout, and the observed maximum difference
  is printed; figure figures/fig_card_105_rope_ex3.png saved,
  non-blank.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_105_rope_solutions.py

Saves figures/fig_card_105_rope_ex1.png, _ex2.png, _ex3.png (Agg
backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed, the figures directory and the section header — import beats copy.
from card_105_rope_module import (
    FIGURES_DIR,
    SEED,
    RoPELab,
    section,
)


# ======================================================================
# EXERCISE 1 — Orthogonality prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove norm preservation: ||RoPE(x, p)|| == ||x|| for every position p.

    The rotation is orthogonal, so the norm survives even where the
    angle pos*theta wraps around the clock many times (pos = 10^6).
    """

    head_dim: int = 8
    positions: List[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default the position sweep (negative, small, huge)."""
        if self.positions is None:
            self.positions = [-3, 0, 1, 2, 5, 23, 10**6]

    def run(self) -> List[float]:
        """Rotate one seeded vector at each position; return the drifts."""
        lab = RoPELab(head_dim=self.head_dim)
        gen = torch.Generator().manual_seed(SEED)
        x64 = torch.randn(1, 1, 1, self.head_dim, generator=gen).to(torch.float64)
        x32 = x64.to(torch.float32)
        pos = torch.tensor(self.positions, dtype=torch.long)
        # One row per position: the SAME vector, rotated at each slot.
        wide64 = x64.expand(1, 1, len(self.positions), self.head_dim).contiguous()
        wide32 = x32.expand(1, 1, len(self.positions), self.head_dim).contiguous()
        rot64 = lab.rotate_interleaved(wide64, pos)
        rot32 = lab.rotate_interleaved(wide32, pos)
        drift64 = (wide64.norm(dim=-1) - rot64.norm(dim=-1)).abs()
        drift32 = (wide32.norm(dim=-1) - rot32.norm(dim=-1)).abs()
        for p, d in zip(self.positions, drift64[0, 0].tolist()):
            print(f"[Ex1] pos {p:>8}: float64 norm drift {d:.2e}")
        assert drift64.max().item() < 1e-9, "float64 norm not preserved"
        assert drift32.max().item() < 1e-5, "float32 norm not preserved"
        print(f"[Ex1] max drift: float64 {drift64.max().item():.2e}, "
              f"float32 {drift32.max().item():.2e} (orthogonality proven)")
        return drift64[0, 0].tolist()

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Bar chart of the norm before and after rotation per position."""
        lab = RoPELab(head_dim=self.head_dim)
        gen = torch.Generator().manual_seed(SEED)
        x = torch.randn(1, 1, 1, self.head_dim, generator=gen).to(torch.float64)
        pos = torch.tensor(self.positions, dtype=torch.long)
        wide = x.expand(1, 1, len(self.positions), self.head_dim).contiguous()
        rot = lab.rotate_interleaved(wide, pos)
        before = wide.norm(dim=-1)[0, 0].numpy()
        after = rot.norm(dim=-1)[0, 0].numpy()
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        xs = range(len(self.positions))
        ax.bar([i - 0.2 for i in xs], before, width=0.4,
               label="norm before rotation", color="#90caf9")
        ax.bar([i + 0.2 for i in xs], after, width=0.4,
               label="norm after rotation", color="#1f77b4")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(p) for p in self.positions], fontsize=8)
        ax.set_xlabel("position")
        ax.set_ylabel("L2 norm (float64)")
        ax.set_title("Exercise 1 — RoPE preserves norms at every position")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_105_rope_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Relative-position prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the score <RoPE(q, p), RoPE(k, p + delta)> depends on delta
    only — never on the anchor position p.
    """

    head_dim: int = 8
    delta: int = 3
    anchors: List[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default the anchor sweep (from 0 out to 5000)."""
        if self.anchors is None:
            self.anchors = [0, 5, 17, 40, 99, 237, 1000, 5000]

    def run(self) -> List[float]:
        """Sweep p at fixed delta; assert constancy; contrast another delta."""
        lab = RoPELab(head_dim=self.head_dim)
        gen = torch.Generator().manual_seed(SEED)
        q = torch.randn(1, 1, 1, self.head_dim, generator=gen).to(torch.float64)
        k = torch.randn(1, 1, 1, self.head_dim, generator=gen).to(torch.float64)

        def score(p: int, delta: int) -> float:
            q_rot = lab.rotate_interleaved(q, torch.tensor([p]))
            k_rot = lab.rotate_interleaved(k, torch.tensor([p + delta]))
            return (q_rot * k_rot).sum().item()

        scores = [score(p, self.delta) for p in self.anchors]
        for p, s in zip(self.anchors, scores):
            print(f"[Ex2] p={p:>5}, delta={self.delta}: score = {s:.12f}")
        spread = max(abs(s - scores[0]) for s in scores)
        assert spread < 1e-9, f"score varied with p (spread {spread:.2e})"
        other = score(0, self.delta + 4)
        assert abs(other - scores[0]) > 1e-3, "different delta gave same score"
        print(f"[Ex2] spread over {len(self.anchors)} anchors: {spread:.2e} "
              f"(constant); delta={self.delta + 4} score {other:.12f} (different)")
        return scores

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Flat line vs p at fixed delta, next to a varying line vs delta."""
        lab = RoPELab(head_dim=self.head_dim)
        gen = torch.Generator().manual_seed(SEED)
        q = torch.randn(1, 1, 1, self.head_dim, generator=gen).to(torch.float64)
        k = torch.randn(1, 1, 1, self.head_dim, generator=gen).to(torch.float64)

        def score(p: int, delta: int) -> float:
            q_rot = lab.rotate_interleaved(q, torch.tensor([p]))
            k_rot = lab.rotate_interleaved(k, torch.tensor([p + delta]))
            return (q_rot * k_rot).sum().item()

        fig, axes = plt.subplots(
            1, 2, figsize=(10.0, 4.2), constrained_layout=True
        )
        scores_p = [score(p, self.delta) for p in self.anchors]
        axes[0].plot(self.anchors, scores_p, marker="o", color="#1f77b4")
        axes[0].fill_between(
            self.anchors, scores_p, min(scores_p) - 0.05,
            color="#1f77b4", alpha=0.15,
        )
        axes[0].axhline(
            scores_p[0], color="#c62828", linestyle="--", linewidth=1,
            label=f"constant score {scores_p[0]:.4f}",
        )
        axes[0].grid(alpha=0.3)
        axes[0].set_xlabel("anchor position p")
        axes[0].set_ylabel("rotated dot product")
        axes[0].set_title(f"fixed delta = {self.delta}: flat in p")
        axes[0].legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8,
        )
        deltas = list(range(0, 33))
        scores_d = [score(0, d) for d in deltas]
        axes[1].plot(deltas, scores_d, marker=".", color="#e07b39")
        axes[1].fill_between(
            deltas, scores_d, min(scores_d) - 0.05, color="#e07b39", alpha=0.15,
        )
        axes[1].axhline(0.0, color="#90a4ae", linewidth=0.8)
        axes[1].grid(alpha=0.3)
        axes[1].set_xlabel("relative distance delta")
        axes[1].set_ylabel("rotated dot product")
        axes[1].set_title("fixed p = 0: varies with delta")
        fig.suptitle("Exercise 2 — the score depends on delta, not on p")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_105_rope_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Formulation prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Prove all three formulations are one rotation: complex ==
    interleaved == matrix, and rotate-half == interleaved after the
    layout bridge.
    """

    head_dim: int = 8
    seq_len: int = 5

    def run(self) -> dict:
        """Rotate one seeded tensor with every form; assert agreement."""
        lab = RoPELab(head_dim=self.head_dim)
        gen = torch.Generator().manual_seed(SEED)
        x = torch.randn(1, 2, self.seq_len, self.head_dim, generator=gen)
        pos = torch.arange(self.seq_len)
        inter = lab.rotate_interleaved(x, pos)
        comp = lab.rotate_complex(x, pos)
        mat = lab.rotate_matrix_form(x, pos)
        half_bridged = lab.rotate_half(lab.bridge_to_half_layout(x), pos)
        inter_bridged = lab.bridge_to_half_layout(inter)

        diffs = {
            "complex vs interleaved": (comp - inter).abs().max().item(),
            "matrix vs interleaved": (mat - inter).abs().max().item(),
            "rotate-half vs interleaved (bridged)": (
                half_bridged - inter_bridged
            ).abs().max().item(),
        }
        for label, diff in diffs.items():
            print(f"[Ex3] max |diff| {label:<36}: {diff:.2e}")
        assert torch.allclose(comp, inter, atol=1e-6), "complex form disagrees"
        assert torch.allclose(mat, inter, atol=1e-6), "matrix form disagrees"
        assert torch.allclose(
            half_bridged, inter_bridged, atol=1e-6
        ), "rotate-half disagrees after bridging"
        print("[Ex3] all four formulations agree — one rotation, four dialects")
        return diffs

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Bar chart of the observed max differences (log scale)."""
        diffs = self.run()
        fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
        labels = list(diffs)
        values = [max(v, 1e-12) for v in diffs.values()]  # keep 0.0 plottable
        ax.bar(labels, values, color="#1f77b4")
        ax.set_yscale("log")
        ax.set_ylim(1e-13, 1e-3)
        ax.set_ylabel("max |difference| (float32, log scale)")
        ax.set_title("Exercise 3 — four formulations, one rotation")
        ax.tick_params(axis="x", labelsize=8)
        # Guard line: the tolerance the asserts use.
        ax.axhline(1e-6, color="#c62828", linestyle="--", linewidth=1.2)
        ax.text(
            0.99, 1e-6, "assert tolerance 1e-6", fontsize=8, color="#c62828",
            ha="right", va="bottom", transform=ax.get_yaxis_transform(),
        )
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_105_rope_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Orthogonality prover")
    ex1 = Exercise1Solution()
    ex1.run()
    path1 = ex1.plot()
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Relative-position prover")
    ex2 = Exercise2Solution()
    ex2.run()
    path2 = ex2.plot()
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Formulation prover")
    ex3 = Exercise3Solution()
    path3 = ex3.plot()
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_105_rope_ex1.png, _ex2.png, _ex3.png written")
    for p in (path1, path2, path3):
        assert p.exists() and p.stat().st_size > 0


if __name__ == "__main__":
    main()
