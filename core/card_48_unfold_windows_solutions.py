"""
====================================================================
 Module Card 48 — Exercise Solutions: Unfolding tensors into sliding
 windows
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 48 (card_48_unfold_windows_module.py). It imports the core
class WindowUnfolder, SEED, FIGURES_DIR and section() from the module
— never copy-pasting the core implementation — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Formula prover: for a battery of (n, window, step)
combinations, assert the number of windows equals (n - window)//step
+ 1 AND every window's contents equal the manual loop slice.

Exercise 2 — Feature extractor: compute per-window mean, std and max
from the unfolded view, and assert each equals the same statistic
computed by a manual loop per window.

Exercise 3 — Patch extractor: turn a 2-D (H, W) tensor into an
(n_h, n_w, p, p) patch grid via double unfold, and assert every patch
equals the manual slice.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is self-generated synthetic data (CC0 — no
license restrictions): torch.arange tapes and matrices plus one
seeded random signal built from SEED = 42 imported from the module,
so every run is bit-identical. No dataset name, URL, or license is
claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a Tensor.unfold card; the builtin call
  is the ground truth each exercise proves against.
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the count formula and the loop verifier are reused from
  WindowUnfolder; the local helpers exist only because the exercise
  asks to write them, and each is proven against the module's own
  wrappers.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism: every assertion is deterministic; the seeded battery
  is identical every run.
- Honesty at the corners: window == n, step > n and the legal zero
  window are part of the asserted battery, and non-divisible patch
  sizes have their dropped-remainder count asserted, not hidden.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the battery of ten (n, window, step) combinations
  passes — window count equals (n - window)//step + 1 in every case,
  window contents equal the loop slices elementwise, and the printed
  battery table lists each combination with its count; saves
  figures/fig_card_48_unfold_windows_ex1.png, non-blank.
- Exercise 2: per-window mean, std and max from the view equal the
  loop-computed statistics (allclose on float64) for the seeded
  signal across a battery of window/step combos; prints the first
  few rows for inspection; saves
  figures/fig_card_48_unfold_windows_ex2.png, non-blank.
- Exercise 3: an (H, W) grid patchified by double unfold equals the
  manual slice H[i*p:(i+1)*p, j*p:(j+1)*p] for every patch; a
  non-divisible H asserts the honest dropped-remainder count
  (H - p)//p + 1; saves figures/fig_card_48_unfold_windows_ex3.png,
  non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_48_unfold_windows_solutions.py

Saves figures/fig_card_48_unfold_windows_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating.
from card_48_unfold_windows_module import (
    FIGURES_DIR,
    SEED,
    WindowUnfolder,
    section,
)


# ======================================================================
# EXERCISE 1 — Formula prover (count formula + loop contents)
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: prove the count formula and the contents."""

    battery: Tuple[Tuple[int, int, int], ...] = (
        (10, 4, 2),
        (10, 1, 1),
        (7, 3, 3),
        (9, 9, 1),   # window == n -> exactly one window
        (4, 2, 7),   # step > n   -> exactly one window
        (4, 0, 2),   # window 0   -> empty windows (legal on this build)
        (100, 50, 25),
        (97, 13, 7),
        (64, 8, 8),
        (1000, 10, 1),
    )

    def run(self) -> List[int]:
        """
        Assert count and contents for the whole battery; return the
        counts for the printed table.
        """
        counts: List[int] = []
        for n, window, step in self.battery:
            x = torch.arange(n, dtype=torch.float64)
            windows = x.unfold(0, window, step)
            expected = (n - window) // step + 1
            assert windows.shape == (expected, window), (n, window, step)
            # Loop ground truth: slice each window manually.
            for i in range(expected):
                start = i * step
                assert torch.equal(
                    windows[i], x[start : start + window]
                ), (n, window, step, i)
            counts.append(expected)
            print(f"[Ex1] n={n:<5} window={window:<3} step={step:<3} -> "
                  f"{expected} window(s), contents == loop")
        assert WindowUnfolder.num_windows(9, 9, 1) == 1
        assert WindowUnfolder.num_windows(4, 0, 2) == 3  # legal zero window
        return counts

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Window count vs window size for one tape, plus the formula line."""
        n, step = 20, 2
        sizes = list(range(1, 11))
        counts = [WindowUnfolder.num_windows(n, w, step) for w in sizes]
        formula = [(n - w) // step + 1 for w in sizes]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        # Fill under the curve so the plot area carries visible ink.
        ax.fill_between(sizes, counts, color="#1565c0", alpha=0.18)
        ax.fill_between(sizes, counts, [0] * len(sizes), color="#c62828",
                        alpha=0.10)
        ax.plot(sizes, counts, "o-", color="#1565c0", markersize=7,
                label="actual count (from torch)")
        ax.plot(sizes, formula, "x--", color="#c62828", markersize=9,
                linewidth=2.0, label="formula (n-w)//s+1")
        for w, c in zip(sizes, counts):
            ax.annotate(str(c), (w, c), textcoords="offset points",
                        xytext=(0, 9), ha="center", fontsize=8,
                        color="#0d47a1")
        ax.set_xlabel("window size w (tape n=20, step s=2)", fontsize=9)
        ax.set_ylabel("number of windows", fontsize=9)
        ax.set_title("Exercise 1 — the count formula, proven", fontsize=11)
        ax.set_xticks(sizes)
        ax.set_yticks(range(0, max(counts) + 2))
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, max(counts) + 2)
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_48_unfold_windows_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Feature extractor (per-window mean/std/max)
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: window features, view vs loop."""

    combos: Tuple[Tuple[int, int], ...] = ((4, 1), (4, 2), (7, 3), (10, 5))

    @staticmethod
    def window_features(x: torch.Tensor, window: int, step: int
                        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The exercise's local extractor: mean/std/max per window from
        the unfolded view (reductions along the LAST axis — the
        window axis always lands last).
        """
        windows = x.unfold(0, window, step)
        return (windows.mean(dim=-1), windows.std(dim=-1),
                windows.max(dim=-1).values)

    def run(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assert view features == loop features for the whole battery;
        return the last battery's features for inspection.
        """
        generator = torch.Generator().manual_seed(SEED)
        signal = torch.randint(1, 100, (60,), generator=generator,
                               dtype=torch.float64)
        features: Tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
            torch.tensor([]), torch.tensor([]), torch.tensor([]),
        )
        for window, step in self.combos:
            if window == 0:
                continue  # statistics of empty windows are undefined
            count = (signal.numel() - window) // step + 1
            mean, std, mx = self.window_features(signal, window, step)
            # Loop ground truth, one window at a time.
            loop_mean, loop_std, loop_max = [], [], []
            for i in range(count):
                w = signal[i * step : i * step + window]
                loop_mean.append(w.mean())
                loop_std.append(w.std())
                loop_max.append(w.max())
            assert torch.allclose(mean, torch.stack(loop_mean)), (window, step)
            assert torch.allclose(std, torch.stack(loop_std)), (window, step)
            assert torch.allclose(mx, torch.stack(loop_max)), (window, step)
            features = (mean, std, mx)
            print(f"[Ex2] w={window} s={step}: {count} windows, "
                  f"mean[:3]={[round(v, 1) for v in mean[:3].tolist()]} "
                  "== loop")
        return features

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Signal with the per-window mean/std/max curves."""
        generator = torch.Generator().manual_seed(SEED)
        signal = torch.randint(1, 100, (60,), generator=generator,
                               dtype=torch.float64)
        window, step = 6, 2
        mean, std, mx = self.window_features(signal, window, step)
        starts = [i * step for i in range(len(mean))]
        fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
        ax.plot(range(60), signal.tolist(), "-", color="#b0bec5",
                label="signal")
        ax.plot(starts, mean.tolist(), "s-", color="#c62828",
                markersize=4, label="per-window mean")
        ax.plot(starts, mx.tolist(), "^--", color="#1565c0",
                markersize=4, label="per-window max")
        ax.fill_between(
            starts, (mean - std).tolist(), (mean + std).tolist(),
            color="#c62828", alpha=0.15, label="mean ± std",
        )
        ax.set_xlabel("index (window starts for the features)", fontsize=9)
        ax.set_ylabel("value", fontsize=9)
        ax.set_title(
            f"Exercise 2 — per-window features (w={window}, s={step})",
            fontsize=11,
        )
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_48_unfold_windows_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Patch extractor (2-D double unfold)
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: the ViT-style patch grid, proven by hand."""

    patch: int = 4

    @staticmethod
    def extract_patches(grid: torch.Tensor, p: int) -> torch.Tensor:
        """
        The exercise's local extractor: (H, W) -> (n_h, n_w, p, p) via
        unfold on dim 0 then dim 1, both with (p, p). Returns a VIEW.
        """
        if grid.dim() != 2:
            raise ValueError(f"expected a 2-D grid, got {grid.dim()}-D")
        if isinstance(p, bool) or not isinstance(p, int) or p <= 0:
            raise ValueError(f"patch size must be a positive int, got {p!r}")
        return grid.unfold(0, p, p).unfold(1, p, p)

    def run(self) -> torch.Tensor:
        """
        Assert every patch equals the manual slice; also assert the
        honest dropped-remainder count for a non-divisible height.
        """
        h, w, p = 8, 8, self.patch
        grid = torch.arange(h * w, dtype=torch.float64).reshape(h, w)
        patches = self.extract_patches(grid, p)
        n_h, n_w = (h - p) // p + 1, (w - p) // p + 1
        assert patches.shape == (n_h, n_w, p, p)
        for i in range(n_h):
            for j in range(n_w):
                assert torch.equal(
                    patches[i, j], grid[i * p : (i + 1) * p, j * p : (j + 1) * p]
                ), (i, j)
        print(f"[Ex3] (8, 8) p={p} -> {tuple(patches.shape)}, every patch "
              "== manual slice")
        # Non-divisible height drops the remainder — asserted, not hidden.
        ragged = torch.arange(10 * 8, dtype=torch.float64).reshape(10, 8)
        ragged_patches = self.extract_patches(ragged, p)
        assert ragged_patches.shape == ((10 - p) // p + 1, (8 - p) // p + 1,
                                         p, p)
        assert ragged_patches.shape[0] == 2  # 10 = 4+4+2: the 2 rows drop
        print(f"[Ex3] (10, 8) p={p} -> {tuple(ragged_patches.shape)} "
              "(remainder dropped honestly)")
        return patches

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The grid, the patch mosaic, and the first patch zoomed."""
        h, w, p = 8, 8, self.patch
        grid = torch.arange(h * w, dtype=torch.float64).reshape(h, w)
        patches = self.extract_patches(grid, p)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        axes[0].imshow(grid, cmap="viridis")
        axes[0].set_title("(a) input grid (H, W) = (8, 8)", fontsize=10)
        axes[0].set_xlabel("W", fontsize=9)
        axes[0].set_ylabel("H", fontsize=9)
        mosaic = patches.permute(0, 2, 1, 3).reshape(h, w)
        axes[1].imshow(mosaic, cmap="viridis")
        axes[1].set_title(f"(b) patch mosaic (n_h, p, n_w, p) -> ({h}, {w})",
                          fontsize=10)
        axes[1].set_xlabel("W (patches reassembled)", fontsize=9)
        axes[1].set_ylabel("H (patches reassembled)", fontsize=9)
        axes[2].imshow(patches[1, 1], cmap="viridis")
        for i in range(p):
            for j in range(p):
                axes[2].text(j, i, f"{patches[1, 1, i, j].item():g}",
                             ha="center", va="center", fontsize=8,
                             color="white")
        axes[2].set_title("(c) one patch == H[p:2p, p:2p]", fontsize=10)
        axes[2].set_xlabel("within-patch col", fontsize=9)
        axes[2].set_ylabel("within-patch row", fontsize=9)
        fig.suptitle(
            f"Exercise 3 — double unfold patches (p={p}), verified by hand",
            fontsize=12,
        )
        target = save_to if save_to else (
            FIGURES_DIR / "fig_card_48_unfold_windows_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Formula prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Feature extractor")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Patch extractor")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    assert fig1.exists() and fig1.stat().st_size > 0
    assert fig2.exists() and fig2.stat().st_size > 0
    assert fig3.exists() and fig3.stat().st_size > 0
    print("figures/fig_card_48_unfold_windows_ex1.png, _ex2.png, "
          "_ex3.png written")


if __name__ == "__main__":
    main()
