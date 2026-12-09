"""
====================================================================
 Module Card 78 — Exercise Solutions: Applying Dropout and Dropout2d
 for regularization
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 78 (card_78_dropout_module.py). It imports the core class DropoutLab,
the seed, the figures directory and the section() helper from the module
file — never duplicating them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Zero-fraction prover: sweep p in {0.1, ..., 0.9} over a
200x500 activation matrix and prove the measured zero fraction equals p
within 0.01 in train mode.

Exercise 2 — Scaling prover: prove the survivors equal original/(1-p)
exactly and that the output mean is preserved within tolerance.

Exercise 3 — Dropout2d prover: prove channel-wise zeroing on (N, C, H, W)
maps — every channel either all-zero or all rescaled by 1/(1-p), and the
benched-channel fraction near p.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
Every tensor is synthetic and self-generated (CC0 — no license
restrictions), drawn under the fixed SEED = 42 imported from the module,
with the generation code inside this file. No dataset name, URL or
license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 (the card mandates PyTorch; nn.Dropout and nn.Dropout2d)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: DropoutLab, SEED, FIGURES_DIR and section() come from the module
  via import; the survivor-scale formula is computed once per exercise.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  with its own knobs (matrix shape, tolerance, channel geometry).
- Fail fast: each run() validates its configuration before measuring.
- Determinism: every measurement re-seeds locally, so run() outcomes are
  bit-stable and assertable; only wall-clock times are indicative.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints one measured zero fraction per p (0.1 ... 0.9) and
  asserts every one is within 0.01 of p; saves
  figures/fig_card_78_dropout_ex1.png (measured points on the theory
  diagonal), non-blank.
- Exercise 2: for p in {0.25, 0.5, 0.75} asserts survivors equal
  original/(1-p) via torch.allclose and the output mean matches the
  input mean within 0.05 input standard deviations; saves
  figures/fig_card_78_dropout_ex2.png, non-blank.
- Exercise 3: on a (16, 32, 6, 6) map asserts zero mixed channels and a
  benched-channel fraction within 0.06 of p; saves
  figures/fig_card_78_dropout_ex3.png (per-channel verdict map),
  non-blank.
- main() exits 0 only after every assertion above has passed, and prints
  a DONE line naming the three figures.

SECTION 6 — HOW TO RUN

    python card_78_dropout_solutions.py

Saves figures/fig_card_78_dropout_ex1.png, _ex2.png and _ex3.png (Agg
backend — headless-safe, nothing is displayed). Runs offline in seconds.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed and the figures directory — importing beats duplicating (DRY).
from card_78_dropout_module import FIGURES_DIR, SEED, DropoutLab, section


# ======================================================================
# EXERCISE 1 — Zero-fraction prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Sweeps p and proves the measured zero fraction tracks p.

    Attributes
    ----------
    rows, cols : int
        Shape of the activation matrix; 200x500 = 100000 elements keeps
        the binomial sampling noise far below the 0.01 assertion band.
    tolerance : float
        Allowed absolute deviation of the measured fraction from p.
    """

    rows: int = 200
    cols: int = 500
    tolerance: float = 0.01

    def run(self) -> List[Tuple[float, float]]:
        """Measure one zero fraction per p; assert each is within band."""
        results: List[Tuple[float, float]] = []
        for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            # A fresh seed per p keeps every printed number reproducible.
            torch.manual_seed(SEED)
            lab = DropoutLab(p=p)
            stats = lab.measured_stats(torch.randn(self.rows, self.cols))
            measured = stats["zero_fraction"]
            results.append((p, measured))
            print(f"[Ex1] p={p:.1f}: measured zero fraction {measured:.4f} "
                  f"(theory {p:.1f}, band +-{self.tolerance})")
            # The assertion is the proof: measured fraction tracks p.
            assert abs(measured - p) <= self.tolerance, \
                f"zero fraction {measured} too far from p={p}"
        return results

    def plot(self, results: List[Tuple[float, float]],
             save_to: Path | None = None) -> Path:
        """Measured points over the theory diagonal; returns the path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
        ps = [p for p, _ in results]
        ms = [m for _, m in results]
        ax.plot([0.0, 1.0], [0.0, 1.0], "-", color="#9e9e9e",
                label="theory: zero fraction = p")
        ax.plot(ps, ms, "o", color="#1f77b4", markersize=7,
                label="measured (200x500, train mode)")
        for p, m in results:
            # A thin line makes each deviation visible at a glance.
            ax.plot([p, p], [p, m], "-", color="#c62828", linewidth=0.8)
        ax.plot([], [], "-", color="#c62828", linewidth=0.8,
                label="deviation from theory (exaggerated by axis scale)")
        ax.set_xlabel("drop probability p")
        ax.set_ylabel("measured zero fraction")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Exercise 1 — measured zero fraction vs p (train mode)")
        ax.grid(alpha=0.3)
        # Legend outside the axes so the data area stays clear.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_78_dropout_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Scaling prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the survivor values equal original/(1-p) and the mean is
    preserved.

    Attributes
    ----------
    mean_band : float
        Allowed deviation of the output mean from the input mean,
        expressed in input standard deviations (statistical tolerance —
        the mean is preserved only in expectation).
    """

    mean_band: float = 0.05

    def run(self) -> List[Dict[str, float]]:
        """One measurement per p; survivor equality and mean band asserted."""
        rows: List[Dict[str, float]] = []
        for p in (0.25, 0.5, 0.75):
            torch.manual_seed(SEED)
            lab = DropoutLab(p=p)
            x = torch.randn(200, 500) * 3.0 + 1.5
            out = lab.forward(x, training=True)
            survivor = out != 0
            # Survivor equality: benched elements were exactly zeroed and
            # every survivor was multiplied by exactly 1/(1-p).
            assert torch.allclose(
                out[survivor], x[survivor] / (1.0 - p), rtol=1e-6, atol=1e-7
            ), f"survivors are not original/(1-p) at p={p}"
            mean_in, mean_out = x.mean().item(), out.mean().item()
            band = self.mean_band * x.std().item()
            assert abs(mean_out - mean_in) <= band, \
                f"mean not preserved at p={p}: {mean_in} -> {mean_out}"
            measured_scale = (out[survivor] / x[survivor]).mean().item()
            rows.append({
                "p": p,
                "survivor_scale": measured_scale,
                "theory_scale": 1.0 / (1.0 - p),
                "mean_in": mean_in,
                "mean_out": mean_out,
            })
            print(f"[Ex2] p={p:.2f}: survivor scale {measured_scale:.6f} "
                  f"(theory {1.0 / (1.0 - p):.6f}) | mean {mean_in:.4f} -> "
                  f"{mean_out:.4f} (band {band:.4f})")
        return rows

    def plot(self, rows: List[Dict[str, float]],
             save_to: Path | None = None) -> Path:
        """Survivor scale, measured vs theory, per p; returns the path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
        ps = [row["p"] for row in rows]
        theory = [row["theory_scale"] for row in rows]
        measured = [row["survivor_scale"] for row in rows]
        width = 0.35
        ax.bar([p - width / 2 for p in ps], theory, width,
               color="#9e9e9e", label="theory 1/(1-p)")
        ax.bar([p + width / 2 for p in ps], measured, width,
               color="#1f77b4", label="measured survivor scale")
        for p, m in zip(ps, measured):
            ax.text(p + width / 2, m + 0.05, f"{m:.3f}", ha="center",
                    va="bottom", fontsize=8)
        ax.set_xlabel("drop probability p")
        ax.set_ylabel("rescale factor applied to survivors")
        ax.set_title("Exercise 2 — survivors scaled by 1/(1-p); mean preserved")
        # Legend outside the axes, below the panel.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_78_dropout_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Dropout2d prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves Dropout2d zeroes whole channels on (N, C, H, W) maps.

    Attributes
    ----------
    n, c, h, w : int
        Map geometry; 16x32 = 512 channels keeps the binomial noise of
        the benched-channel fraction well inside the 0.06 band.
    fraction_band : float
        Allowed deviation of the benched-channel fraction from p.
    """

    n: int = 16
    c: int = 32
    h: int = 6
    w: int = 6
    fraction_band: float = 0.06

    def run(self) -> Dict[str, float]:
        """Verdict per channel; zero mixed channels and fraction asserted."""
        torch.manual_seed(SEED)
        lab = DropoutLab(p=0.5)
        feat = torch.randn(self.n, self.c, self.h, self.w) + 5.0
        stats = lab.channel_stats(feat)
        print(f"[Ex3] map {tuple(feat.shape)} -> {stats['n_channels']} channels: "
              f"all-zero {stats['all_zero']}, all-scaled {stats['all_scaled']}, "
              f"mixed {stats['mixed']}")
        print(f"[Ex3] benched-channel fraction {stats['zero_fraction']:.4f} "
              f"(theory 0.5, band +-{self.fraction_band})")
        # Whole-channel contract: no channel may be partially benched.
        assert stats["mixed"] == 0, "a mixed channel contradicts Dropout2d"
        # Every channel was either benched entirely or kept entirely.
        assert stats["all_zero"] + stats["all_scaled"] == stats["n_channels"]
        assert abs(stats["zero_fraction"] - 0.5) <= self.fraction_band, \
            "benched-channel fraction too far from p"
        return stats

    def plot(self, stats: Dict[str, float], save_to: Path | None = None) -> Path:
        """Per-channel verdict map (benched vs kept); returns the path."""
        torch.manual_seed(SEED)
        lab = DropoutLab(p=0.5)
        out, orig = lab.channel_dropout(
            torch.randn(self.n, self.c, self.h, self.w) + 5.0
        )
        # One grid cell per (n, c) channel: red = benched, blue = kept.
        verdict = (out == 0).all(dim=(2, 3)).float()
        fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
        ax.imshow(verdict.numpy(), cmap="coolwarm", vmin=0.0, vmax=1.0,
                  aspect="auto", interpolation="nearest")
        ax.set_xlabel("channel c")
        ax.set_ylabel("batch index n")
        ax.set_title("Exercise 3 — Dropout2d verdicts per (n, c) channel")
        from matplotlib.patches import Patch
        # Legend outside the axes with proxy patches for the two colors.
        ax.legend(
            handles=[Patch(color="#3b4cc0", label="kept entirely (x 1/(1-p))"),
                     Patch(color="#b40426", label="benched entirely (all zero)")],
            loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=2,
        )
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_78_dropout_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Zero-fraction prover")
    ex1 = Exercise1Solution()
    results1 = ex1.run()
    path1 = ex1.plot(results1)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Scaling prover")
    ex2 = Exercise2Solution()
    results2 = ex2.run()
    path2 = ex2.plot(results2)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Dropout2d prover")
    ex3 = Exercise3Solution()
    results3 = ex3.run()
    path3 = ex3.plot(results3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    for path in (path1, path2, path3):
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"
    print("all three exercise solutions verified; figures "
          "fig_card_78_dropout_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
