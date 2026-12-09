"""
====================================================================
 Module Card 22 — Exercise Solutions: Adding and removing singleton
 dimensions
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 22 (card_22_squeeze_unsqueeze_module.py). It imports the core
class SqueezeUnsqueeze, the SEED, the FIGURES_DIR, and the section()
helper from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Batch-dim normalizer: lift a seeded (C, H, W) image to
(1, C, H, W), broadcast per-channel stats shaped (1, C, 1, 1) against
it, squeeze back, and assert shapes and values against a plain
per-channel loop.

Exercise 2 — Pairwise-difference matrix: turn a seeded (n,) vector
into an (n, n) difference matrix using one unsqueeze per side, and
assert it against a double loop.

Exercise 3 — Singleton auditor: find every singleton dim of a tensor,
produce the fully squeezed version plus the recorded positions, and
reconstruct the original with unsqueeze at exactly those positions
(round-trip assert).

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic tensors (CC0) built
with the fixed SEED = 42 imported from the module: a seeded random
image for the normalizer, a seeded random vector for the pairwise
matrix, and deterministic arange tensors reshaped to shapes with and
without singletons for the auditor. No dataset name, URL, or license
is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 (the card mandates PyTorch).
- matplotlib >= 3.5 (the exercise figures).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: SqueezeUnsqueeze, SEED, and section() come from the module via
  import; the singleton-position logic lives once, in
  SqueezeUnsqueeze.singleton_positions.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Reference-first verification: every broadcast spell is asserted
  against a plain readable loop, because the loop is what the learner
  can check by eye and the spell is what production code should use.
- Determinism: every input is seeded or an arange sequence, so every
  run() assertion is exact; no stochastic values exist here.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: a seeded (3, 4, 5) image lifts to (1, 3, 4, 5), the
  per-channel stats arrive as (1, 3, 1, 1), the normalized result
  squeezes back to (3, 4, 5), and the values match a plain per-channel
  loop to floating-point precision; the per-channel means of the
  normalized image are zero within 1e-6. Figure
  figures/fig_card_22_squeeze_unsqueeze_ex1.png saved, non-blank.
- Exercise 2: a seeded 5-vector becomes a (5, 5) difference matrix via
  v.unsqueeze(1) - v.unsqueeze(0); it matches a double loop exactly,
  its diagonal is all zeros, and it is anti-symmetric (D == -D.t()).
  Figure figures/fig_card_22_squeeze_unsqueeze_ex2.png saved.
- Exercise 3: for every battery shape (with singletons, without
  singletons, all-singleton, 1-D, 0-dim), the recorded positions,
  the fully squeezed tensor, and the ascending unsqueeze
  reconstruction round-trip exactly (torch.equal against the
  original). Figure figures/fig_card_22_squeeze_unsqueeze_ex3.png
  saved.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_22_squeeze_unsqueeze_solutions.py

Saves figures/fig_card_22_squeeze_unsqueeze_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed). Works
offline on CPU-only and GPU hosts alike.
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
from matplotlib.patches import Rectangle

import torch

# The module file is the single source of truth for the core class,
# the seed, and the figures directory — importing beats duplicating.
from card_22_squeeze_unsqueeze_module import (
    FIGURES_DIR,
    SEED,
    SqueezeUnsqueeze,
    section,
)


# ======================================================================
# EXERCISE 1 — Batch-dim normalizer
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Runner for Exercise 1: the full batch-dim normalization pattern.

    Attributes
    ----------
    c, h, w : int
        Channel, height and width of the seeded synthetic image.
    """

    c: int = 3
    h: int = 4
    w: int = 5

    def run(self) -> Dict[str, object]:
        """
        Run the broadcast normalizer and verify it against a loop.

        Returns
        -------
        dict
            The shapes at each stage plus the maximum absolute error
            against the per-channel reference loop.
        """
        generator = torch.Generator().manual_seed(SEED)
        img = torch.rand((self.c, self.h, self.w), generator=generator)

        # Per-channel statistics, reshaped into the broadcast-ready
        # (1, C, 1, 1) dialect the normalization pattern requires.
        mean = img.mean(dim=(1, 2))            # (C,)
        std = img.std(dim=(1, 2))              # (C,)
        stats_mean = mean.view(1, self.c, 1, 1)  # (1, C, 1, 1)
        stats_std = std.view(1, self.c, 1, 1)

        # Lift to (1, C, H, W), broadcast, squeeze back to (C, H, W).
        batched = SqueezeUnsqueeze(img, dim=0).unsqueeze_at()
        normalized = ((batched - stats_mean) / stats_std).squeeze(0)

        # The plain per-channel loop: what the broadcast spell means.
        ref = torch.empty_like(img)
        for c in range(self.c):
            ref[c] = (img[c] - mean[c]) / std[c]

        max_err = float((normalized - ref).abs().max().item())
        channel_means = normalized.mean(dim=(1, 2))

        print(f"[Ex1] image {tuple(img.shape)} -> unsqueeze(0) "
              f"{tuple(batched.shape)}; stats (1, C, 1, 1) = "
              f"{tuple(stats_mean.shape)}")
        print(f"[Ex1] normalized: broadcast vs per-channel loop, "
              f"max abs error = {max_err:.2e}")
        print(f"[Ex1] per-channel means after normalization: "
              f"{[round(v, 6) for v in channel_means.tolist()]} (all ~ 0)")

        assert tuple(batched.shape) == (1, self.c, self.h, self.w)
        assert tuple(stats_mean.shape) == (1, self.c, 1, 1)
        assert tuple(normalized.shape) == (self.c, self.h, self.w)
        assert torch.allclose(normalized, ref)
        assert torch.allclose(channel_means, torch.zeros(self.c), atol=1e-6)
        return {
            "input_shape": tuple(img.shape),
            "batched_shape": tuple(batched.shape),
            "stats_shape": tuple(stats_mean.shape),
            "output_shape": tuple(normalized.shape),
            "max_abs_error": max_err,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Plot per-channel mean before/after normalization; return path."""
        generator = torch.Generator().manual_seed(SEED)
        img = torch.rand((self.c, self.h, self.w), generator=generator)
        mean = img.mean(dim=(1, 2))
        std = img.std(dim=(1, 2))
        normed = ((img.unsqueeze(0) - mean.view(1, self.c, 1, 1))
                  / std.view(1, self.c, 1, 1)).squeeze(0)
        fig, ax = plt.subplots(figsize=(8.0, 4.2), constrained_layout=True)
        channels = [f"channel {c}" for c in range(self.c)]
        before = mean.tolist()
        after = normed.mean(dim=(1, 2)).tolist()
        width = 0.38
        positions = range(self.c)
        bars_before = ax.bar([p - width / 2 for p in positions], before,
                             width, color="#ef9a9a", label="before (raw)")
        bars_after = ax.bar([p + width / 2 for p in positions], after,
                            width, color="#a5d6a7", label="after (normalized)")
        for bar, value in zip(bars_before, before):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.3f}", ha="center", va="bottom", fontsize=8)
        for bar, value in zip(bars_after, after):
            ax.text(bar.get_x() + bar.get_width() / 2, abs(value),
                    f"{value:.4f}", ha="center", va="bottom", fontsize=8)
        ax.axhline(0.0, color="#455a64", linewidth=0.8, linestyle="--")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(channels)
        ax.set_ylabel("per-channel mean")
        ax.set_title("Exercise 1 — batch-dim normalizer: per-channel means "
                     "before vs after")
        # Legend outside the axes area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
                  fontsize=8, frameon=False)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_22_squeeze_unsqueeze_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Pairwise-difference matrix
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Runner for Exercise 2: the (n, 1) - (1, n) pairwise difference.

    Attributes
    ----------
    n : int
        Length of the seeded vector; the matrix is (n, n).
    """

    n: int = 5

    def run(self) -> Dict[str, object]:
        """
        Build the difference matrix and verify it against a double loop.

        Returns
        -------
        dict
            The matrix shape, the max error against the loop, and the
            two structural invariants (zero diagonal, anti-symmetry).
        """
        generator = torch.Generator().manual_seed(SEED)
        vec = (torch.rand(self.n, generator=generator) * 10).round(decimals=1)

        # One unsqueeze per side: (n, 1) column against a (1, n) row.
        diff = vec.unsqueeze(1) - vec.unsqueeze(0)

        # The plain double loop: the readable reference.
        ref = torch.empty((self.n, self.n))
        for i in range(self.n):
            for j in range(self.n):
                ref[i, j] = vec[i] - vec[j]

        max_err = float((diff - ref).abs().max().item())
        pretty = [round(v, 1) for v in vec.tolist()]  # float32 cosmetics only
        print(f"[Ex2] vector {tuple(vec.shape)} -> unsqueeze(1) "
              f"{tuple(vec.unsqueeze(1).shape)} minus unsqueeze(0) "
              f"{tuple(vec.unsqueeze(0).shape)} -> {tuple(diff.shape)}")
        print(f"[Ex2] values: {pretty}")
        print(f"[Ex2] broadcast vs double loop, max abs error = {max_err:.2e}")
        print(f"[Ex2] diagonal all zeros: {bool((diff.diagonal() == 0).all())}; "
              f"anti-symmetric (D == -D.t()): {torch.equal(diff, -diff.t())}")

        assert tuple(diff.shape) == (self.n, self.n)
        assert torch.equal(diff, ref)
        assert bool((diff.diagonal() == 0).all())
        assert torch.equal(diff, -diff.t())
        return {
            "shape": tuple(diff.shape),
            "max_abs_error": max_err,
            "zero_diagonal": True,
            "anti_symmetric": True,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Plot the annotated difference matrix; return the path."""
        generator = torch.Generator().manual_seed(SEED)
        vec = (torch.rand(self.n, generator=generator) * 10).round(decimals=1)
        diff = vec.unsqueeze(1) - vec.unsqueeze(0)
        fig, ax = plt.subplots(figsize=(6.5, 4.6), constrained_layout=True)
        ax.imshow(diff.numpy(), cmap="RdBu_r", vmin=-10.0, vmax=10.0)
        for i in range(self.n):
            for j in range(self.n):
                ax.text(j, i, f"{diff[i, j].item():.1f}", ha="center",
                        va="center", fontsize=8,
                        color="black")
        ax.set_xlabel("column index j (the (1, n) side)")
        ax.set_ylabel("row index i (the (n, 1) side)")
        ax.set_title(f"Exercise 2 — pairwise differences D[i, j] = "
                     f"v[i] - v[j] for v = "
                     f"{[round(v, 1) for v in vec.tolist()]}")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_22_squeeze_unsqueeze_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Singleton auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Runner for Exercise 3: record singleton positions, squeeze them
    all away, then reconstruct the original shape exactly.
    """

    @staticmethod
    def audit(tensor: torch.Tensor) -> Dict[str, object]:
        """
        Record singleton positions and the fully squeezed version.

        Returns
        -------
        dict
            original shape, singleton positions, squeezed shape, and
            whether squeeze stayed a view (data_ptr shared).
        """
        positions = SqueezeUnsqueeze(tensor).singleton_positions()
        squeezed = tensor.squeeze()
        return {
            "original_shape": tuple(tensor.shape),
            "positions": positions,
            "squeezed_shape": tuple(squeezed.shape),
            "squeezed_shares_storage":
                SqueezeUnsqueeze.storage_shared(tensor, squeezed),
            "squeezed": squeezed,
        }

    @staticmethod
    def reconstruct(squeezed: torch.Tensor,
                    positions: List[int]) -> torch.Tensor:
        """
        Re-insert size-1 axes at exactly the recorded positions.

        Inserting in ascending order is the key: an insert at position
        p only shifts axes after p, and every later recorded position
        is greater than p, so each recorded index still points at the
        right slot when its turn comes.
        """
        out = squeezed
        for position in sorted(positions):
            out = out.unsqueeze(position)
        return out

    def run(self) -> List[Dict[str, object]]:
        """
        Round-trip a battery of shapes and assert exact reconstruction.

        Returns
        -------
        list of dict
            One audit row per battery shape.
        """
        battery_shapes: List[Tuple[int, ...]] = [
            (1, 4, 1, 3),   # two dimples
            (2, 3),         # no dimples at all
            (1, 1, 5),      # two leading dimples
            (1, 1, 1),      # all dimples
            (6,),           # 1-D
            (),             # 0-dim (no axes to record)
        ]
        rows: List[Dict[str, object]] = []
        print("[Ex3] original       positions   squeezed     round-trip")
        for shape in battery_shapes:
            numel = 1
            for size in shape:
                numel *= size
            tensor = torch.arange(numel, dtype=torch.float32).reshape(shape)
            report = self.audit(tensor)
            rebuilt = self.reconstruct(report["squeezed"],
                                       list(report["positions"]))  # type: ignore[arg-type]
            ok = torch.equal(rebuilt, tensor) and tuple(rebuilt.shape) == shape
            assert ok, f"round trip failed for {shape}"
            rows.append({
                "original_shape": shape,
                "positions": report["positions"],
                "squeezed_shape": report["squeezed_shape"],
                "round_trip": ok,
            })
            print(f"      {str(shape):<15} {str(report['positions']):<12} "
                  f"{str(report['squeezed_shape']):<12} {ok}")
        assert all(row["round_trip"] for row in rows)
        return rows

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw the squeeze/reconstruct ladder for one case; return path."""
        rows = self.run()
        case = rows[0]  # the (1, 4, 1, 3) showcase
        fig, ax = plt.subplots(figsize=(9.0, 4.2), constrained_layout=True)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")

        def shape_box(x: float, y: float, text: str, highlight: bool) -> None:
            ax.add_patch(Rectangle((x, y), 2.6, 1.5,
                                   facecolor="#ffccbc" if highlight
                                   else "#e0e0e0",
                                   edgecolor="#bf360c" if highlight
                                   else "#455a64", linewidth=1.3))
            ax.text(x + 1.3, y + 0.75, text, ha="center", va="center",
                    fontsize=9, fontweight="bold")

        shape_box(0.4, 5.4, str(case["original_shape"]), highlight=True)
        ax.annotate("", xy=(3.6, 6.15), xytext=(3.1, 6.15),
                    arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                    color="#455a64"))
        ax.text(3.35, 6.8, "squeeze()", ha="center", fontsize=8,
                style="italic")
        shape_box(3.7, 5.4, str(case["squeezed_shape"]), highlight=False)
        ax.annotate("", xy=(7.1, 6.15), xytext=(6.4, 6.15),
                    arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                    color="#455a64"))
        ax.text(6.75, 6.8, f"unsqueeze at {list(case['positions'])}",
                ha="center", fontsize=8, style="italic")
        shape_box(7.2, 5.4, str(case["original_shape"]), highlight=True)
        ax.text(5.0, 3.6, f"positions recorded: {list(case['positions'])}",
                ha="center", fontsize=10, fontweight="bold")
        ax.text(5.0, 2.6, "reconstruction re-inserts size-1 axes in "
                "ascending order,\nso every recorded index still points at "
                "its own slot", ha="center", fontsize=8.5)
        ax.text(5.0, 1.2, "round-trip equality asserted with torch.equal "
                "(values and shape)", ha="center", fontsize=9)
        ax.set_title("Exercise 3 — singleton auditor round trip",
                     fontsize=10)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_22_squeeze_unsqueeze_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Batch-dim normalizer")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Pairwise-difference matrix")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Singleton auditor")
    ex3 = Exercise3Solution()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_22_squeeze_unsqueeze_ex1.png, _ex2.png, "
          "_ex3.png written")


if __name__ == "__main__":
    main()
