"""
====================================================================
 Module Card 98 — Exercise Solutions: Visualizing CNN feature maps
 and filters
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 98 (card_98_feature_maps_module.py). It imports the core class
FeatureMapExplorer, SEED, FIGURES_DIR, and section() from the module —
never duplicating the core implementation — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Hook prover: register a forward hook on the SECOND conv
layer (index 3), run the model, and assert the captured tensor is
torch.equal to a hand-built two-stage manual forward (the prefix
model[:3] applied to the image, then layer 3 applied to that result),
across several different images.

Exercise 2 — Filter prover: assert filter_slices() has shape (4, 1, 3,
3), assert the vertical-edge slice equals the hand-built Sobel-x kernel
with torch.equal, and save a labeled filter-grid figure.

Exercise 3 — Stimulus prover: sweep a single bright pixel over at least
six positions and assert the center-surround channel's argmax equals the
stimulus position exactly for every one; plot argmax against true
position.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
Every input is self-generated synthetic data (CC0 — no license
restrictions) built with the fixed SEED = 42 imported from the module:
the quadrant image and single-pixel stimulus images from the module's
own builders, plus one seeded noise image built here with
torch.Generator().manual_seed(SEED). No dataset name, URL, or license
is claimed beyond that.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the explorer, SEED, and FIGURES_DIR come from the module via
  import; the hook prover's two-stage manual forward exists once.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  with its own configuration.
- Determinism: every image and every model build is seeded, so every
  asserted equality is exact — no tolerance needed on this CPU build.
- Assertion over print: each run() asserts its deterministic outcome;
  the plots are evidence, not the proof.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for the quadrant image, an all-ones image, a bright-pixel
  image and a seeded noise image, the hook-captured second-conv output
  equals the hand-built two-stage manual forward bit-for-bit
  (torch.equal True); prints one line per image and the max absolute
  difference (0.0); saves figures/fig_card_98_feature_maps_ex1.png
  showing the captured map next to the zero difference map.
- Exercise 2: filter_slices() returns shape (4, 1, 3, 3); the
  vertical-edge slice torch.equal's the hand-built Sobel-x kernel;
  prints all four kernels' names; saves
  figures/fig_card_98_feature_maps_ex2.png with the four labeled
  filters.
- Exercise 3: for six interior positions the center-surround channel's
  argmax equals the stimulus position EXACTLY (asserted); prints the
  sweep table; saves figures/fig_card_98_feature_maps_ex3.png with
  argmax plotted against true position on the identity diagonal.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_98_feature_maps_solutions.py

Saves figures/fig_card_98_feature_maps_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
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

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_98_feature_maps_module import (
    FIGURES_DIR,
    FILTER_NAMES,
    SEED,
    CONV2_INDEX,
    FeatureMapExplorer,
    section,
)


@dataclass
class Exercise1Solution:
    """Hook prover: captured second-conv output == hand-built manual forward."""

    def probe_images(self) -> List[torch.Tensor]:
        """Four deterministic images: quadrant, ones, bright pixel, noise."""
        explorer = FeatureMapExplorer()
        images = [explorer.make_quadrant_image()]
        images.append(torch.ones(1, 1, explorer.image_size, explorer.image_size))
        pixel = torch.zeros(1, 1, explorer.image_size, explorer.image_size)
        pixel[0, 0, 5, 10] = 1.0
        images.append(pixel)
        # the only stochastic input, pinned by the shared SEED
        generator = torch.Generator().manual_seed(SEED)
        images.append(torch.randn(1, 1, explorer.image_size, explorer.image_size,
                                  generator=generator))
        return images

    def run(self) -> List[Tuple[str, bool, float]]:
        """Prove the equality image by image; assert every one."""
        explorer = FeatureMapExplorer()
        model = explorer.build_cnn()
        results: List[Tuple[str, bool, float]] = []
        for index, image in enumerate(self.probe_images()):
            hooked = explorer.capture(model, image, model[CONV2_INDEX])
            # the hand-built two-stage manual forward the exercise demands:
            # first the prefix (conv1 -> ReLU -> MaxPool), then layer 3.
            with torch.no_grad():
                intermediate = model[:3](image)
                manual = model[CONV2_INDEX](intermediate)
            equal = torch.equal(hooked, manual)
            max_diff = (hooked - manual).abs().max().item()
            results.append((f"image {index}", equal, max_diff))
            print(f"[Ex1] image {index}: torch.equal={equal}, "
                  f"max |captured-manual| = {max_diff:.1e}")
            assert equal, f"hook capture differs from manual forward on image {index}"
            assert max_diff == 0.0
        return results

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Show the captured map next to the (all-zero) difference map."""
        explorer = FeatureMapExplorer()
        model = explorer.build_cnn()
        image = explorer.make_quadrant_image()
        hooked = explorer.capture(model, image, model[CONV2_INDEX])
        with torch.no_grad():
            manual = model[CONV2_INDEX](model[:3](image))
        difference = (hooked - manual).abs()[0, 0]
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), constrained_layout=True)
        im0 = axes[0].imshow(hooked[0, 0].detach().numpy(), cmap="viridis")
        axes[0].set_title("(a) hook-captured conv2 map, channel 0")
        fig.colorbar(im0, ax=axes[0], fraction=0.046)
        im1 = axes[1].imshow(difference.numpy(), cmap="magma", vmin=0.0, vmax=1.0)
        axes[1].set_title(f"(b) |captured - manual|, max = "
                         f"{difference.max().item():.1e}")
        fig.colorbar(im1, ax=axes[1], fraction=0.046)
        fig.suptitle("Exercise 1 — hook prover (torch.equal, bit-for-bit)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_98_feature_maps_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise2Solution:
    """Filter prover: shapes, kernel identity, and a labeled filter grid."""

    def run(self) -> torch.Tensor:
        """Assert the slice shape and the Sobel-x identity; return filters."""
        explorer = FeatureMapExplorer()
        filters = explorer.filter_slices(explorer.build_cnn())
        assert filters.shape == (4, 1, 3, 3), (
            f"expected (4, 1, 3, 3), got {tuple(filters.shape)}"
        )
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        )
        # compare against an INDEPENDENT constant, not a second model slice
        assert torch.equal(filters[0, 0], sobel_x), "vertical-edge filter changed"
        for index, name in enumerate(FILTER_NAMES):
            print(f"[Ex2] filter {index}: {name}, "
                  f"sum={filters[index, 0].sum().item():+.1f}, "
                  f"min={filters[index, 0].min().item():+.0f}, "
                  f"max={filters[index, 0].max().item():+.0f}")
        return filters

    def plot(self, filters: torch.Tensor, save_to: Optional[Path] = None) -> Path:
        """Draw the four filters as a labeled 1x4 grid."""
        fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.2), constrained_layout=True)
        symmetric = float(filters.abs().max())
        for index, (ax, name) in enumerate(zip(axes, FILTER_NAMES)):
            image = ax.imshow(filters[index, 0].numpy(), cmap="RdBu_r",
                              vmin=-symmetric, vmax=symmetric, interpolation="nearest")
            ax.set_title(f"({index + 1}) {name}")
            ax.set_xticks(range(3))
            ax.set_xticklabels([-1, 0, 1], fontsize=7)
            ax.set_yticks(range(3))
            ax.set_yticklabels([-1, 0, 1], fontsize=7)
            for r in range(3):
                for c in range(3):
                    ax.text(c, r, f"{filters[index, 0, r, c].item():+.0f}",
                            ha="center", va="center", fontsize=7)
        fig.suptitle("Exercise 2 — first-layer filters conv1.weight[:, :1]")
        # legend outside the plot area (style-guide rule)
        fig.legend(
            [plt.Line2D([0], [0], color="#c62828", lw=2),
             plt.Line2D([0], [0], color="#1565c0", lw=2)],
            ["positive weight", "negative weight"],
            loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=8, ncol=2,
        )
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_98_feature_maps_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Stimulus prover: the response argmax tracks the bright pixel exactly."""

    positions: Tuple[Tuple[int, int], ...] = (
        (3, 3), (5, 8), (8, 5), (10, 10), (12, 3), (3, 12),
    )

    def run(self) -> List[Tuple[int, int]]:
        """Sweep the stimulus; assert exact tracking for every position."""
        explorer = FeatureMapExplorer()
        model = explorer.build_cnn()
        observed: List[Tuple[int, int]] = []
        for row, col in self.positions:
            peak = explorer.stimulus_response(model, row, col)
            observed.append(peak)
            print(f"[Ex3] stimulus at ({row:2d}, {col:2d}) -> "
                  f"center-channel argmax at ({peak[0]:2d}, {peak[1]:2d}) "
                  f"{'EXACT' if peak == (row, col) else 'MISMATCH'}")
            assert peak == (row, col), (
                f"response peak {peak} does not track stimulus ({row}, {col})"
            )
        return observed

    def plot(self, observed: List[Tuple[int, int]],
             save_to: Optional[Path] = None) -> Path:
        """argmax vs true position on the identity diagonal."""
        fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
        truth = [p for p in self.positions]
        ax.plot([p[1] for p in truth], [p[0] for p in truth], "o",
                color="#9e9e9e", markersize=9, label="true stimulus position")
        ax.plot([p[1] for p in observed], [p[0] for p in observed], "x",
                color="#c62828", markersize=9, markeredgewidth=2,
                label="response argmax (center-surround channel)")
        ax.plot([0, 15], [0, 15], "--", color="#455a64", linewidth=1,
                label="identity (perfect tracking)")
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 15)
        ax.set_title("Exercise 3 — the response peak follows the moving stimulus")
        # legend outside the plot area so data points are never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_98_feature_maps_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Hook prover (torch.equal, second conv layer)")
    exercise1 = Exercise1Solution()
    exercise1.run()
    fig1 = exercise1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Filter prover (shapes + Sobel-x identity)")
    exercise2 = Exercise2Solution()
    filters = exercise2.run()
    fig2 = exercise2.plot(filters)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Stimulus prover (argmax tracks the stimulus)")
    exercise3 = Exercise3Solution()
    observed = exercise3.run()
    fig3 = exercise3.plot(observed)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_98_feature_maps_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
