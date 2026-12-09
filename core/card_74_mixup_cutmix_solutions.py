"""
====================================================================
 Module Card 74 — Exercise Solutions: MixUp and CutMix
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 74 (card_74_mixup_cutmix_module.py). It imports the core class
MixUpCutMixLab, SEED, FIGURES_DIR, the source-image factory and the
section() helper from the module — never copy-pasting it — so the
learning module stays the single source of truth (DRY).

Exercise 1 — MixUp prover: prove the blended batch equals
lambda * x + (1 - lambda) * x[perm] pixel for pixel, that the soft
labels equal lambda * onehot(y) + (1 - lambda) * onehot(y[perm]] with
rows summing to 1, that lambda stays inside [0, 1], and that lambda
= 1 and lambda = 0 give the pure original and pure partner.

Exercise 2 — CutMix prover: prove the patch region equals the
partner's pixels exactly, the outside region equals the original
exactly, and the partner-class label weight equals the patch area
fraction within 1e-6 for several boxes.

Exercise 3 — Beta survey: for alpha in {0.2, 1.0, 5.0}, sample 5000
seeded lambdas each, assert every mean is within 0.03 of 0.5 and all
samples lie in [0, 1], and document the spread honestly.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed (offline sandbox). All batches are synthetic and
self-generated (CC0, no license restrictions) — the two
deterministic pattern images from make_source_images() plus small
tensors built under the fixed SEED = 42 imported from the module.
Every stochastic element re-seeds the global torch RNG first (this
build's transforms and distributions read the global RNG), so every
asserted number is identical on every run.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 — the card is a PyTorch card; the exercises are torch
  ops plus the built-in torchvision transforms
- torchvision >= 0.29 — the built-in v2.MixUp cross-checked in
  Exercise 1
- matplotlib >= 3.5 (the three exercise figures, Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: MixUpCutMixLab, SEED, FIGURES_DIR, make_source_images and
  section() are imported from the module; the blend formula is
  written once and reused by every assertion.
- Dataclasses: every exercise solution is a @dataclass so it is
  trivially instantiable with its own configuration.
- Prove, do not trust: exercises assert exact tensor equalities
  (torch.equal) and area identities rather than printed text.
- Determinism: every measurement is seeded and asserted within
  tolerance; nothing wall-clock-dependent is measured.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the manual blend matches the formula exactly
  (torch.equal), the built-in v2.MixUp output is reproduced from the
  extracted lambda and the roll(1) pairing (allclose, verified on
  this build), soft-label rows sum to 1, every sampled lambda lies in
  [0, 1], and the extremes lambda = 1 / lambda = 0 return the pure
  original / pure partner batches exactly. Figure
  figures/fig_card_74_mixup_cutmix_ex1.png plots pixel intensity
  against lambda with the realized lambda marked.
- Exercise 2: for four different boxes the patch equals the
  partner's pixels exactly, the outside equals the original exactly,
  and the partner-class label weight equals (x2-x1)*(y2-y1)/(H*W)
  within 1e-6; the built-in v2.CutMix label equals its own pasted
  area. Figure figures/fig_card_74_mixup_cutmix_ex2.png draws the
  four patches.
- Exercise 3: for alpha in {0.2, 1.0, 5.0} over 5000 seeded draws
  the means are within 0.03 of 0.5 (about 0.514 / 0.496 / 0.501 on
  this build), all draws lie in [0, 1], the standard deviation
  shrinks monotonically (about 0.42 / 0.29 / 0.15) and the
  near-extreme fraction collapses (about 0.41 / 0.02 / 0.00) —
  printed honestly from the data. Figure
  figures/fig_card_74_mixup_cutmix_ex3.png shows the three
  histograms.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_74_mixup_cutmix_solutions.py

Writes figures/fig_card_74_mixup_cutmix_ex1.png,
figures/fig_card_74_mixup_cutmix_ex2.png and
figures/fig_card_74_mixup_cutmix_ex3.png (Agg backend —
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
import torch

# The module file is the single source of truth for the core class,
# the seed, the figure directory and the source-image factory.
from card_74_mixup_cutmix_module import (
    FIGURES_DIR,
    SEED,
    MixUpCutMixLab,
    make_source_images,
    section,
)


def _demo_batch(size: int = 16, classes: int = 4
                ) -> Tuple[torch.Tensor, torch.Tensor]:
    """A small deterministic batch: the two source images, mirrored."""
    a_img, b_img = make_source_images(size)
    images = torch.stack([a_img, b_img, a_img.flip(-1), b_img.flip(-1)])
    labels = torch.arange(classes)[: images.shape[0]]
    return images, labels


# ======================================================================
# EXERCISE 1 — MIXUP PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the MixUp algebra exactly, cross-checks the built-in
    v2.MixUp, and settles the lambda extremes.
    """

    alpha: float = 0.4
    n_lambda_samples: int = 1000

    def run(self) -> Dict[str, object]:
        """Assert the formula, the library parity and the extremes."""
        lab = MixUpCutMixLab(alpha=self.alpha, num_classes=4)
        images, labels = _demo_batch()
        lam = float(lab.sample_lambda())
        perm = lab.draw_perm(4).tolist()
        mixed_images, mixed_labels = lab.mixup(images, labels, lam, perm)

        # Formula, pixel for pixel.
        manual_images = lam * images + (1.0 - lam) * images[torch.tensor(perm)]
        y = lab.one_hot(labels)
        manual_labels = lam * y + (1.0 - lam) * y[torch.tensor(perm)]
        print(f"[Ex1] lam (seeded) = {lam:.4f}, perm = {perm}")
        assert torch.equal(mixed_images, manual_images), "image formula broken"
        assert torch.equal(mixed_labels, manual_labels), "label formula broken"
        assert torch.allclose(mixed_labels.sum(1), torch.ones(4), atol=1e-6)
        print("[Ex1] manual blend == lam*x + (1-lam)*x[perm]: exactly True")

        # Bounds over many seeded draws.
        draws = lab.sample_lambda(self.n_lambda_samples)
        assert bool(((draws >= 0.0) & (draws <= 1.0)).all()), "lam out of [0, 1]"
        print(f"[Ex1] {self.n_lambda_samples} draws: all inside [0, 1] "
              f"(min {float(draws.min()):.4f}, max {float(draws.max()):.4f})")

        # Built-in parity (roll pairing, shared lam — verified on build).
        parity = lab.reproduce_v2_mixup(images, labels)
        assert parity["images_match"] and parity["labels_match"], "library mismatch"
        print(f"[Ex1] built-in v2.MixUp reproduced from extracted lam="
              f"{parity['lam']:.4f} + roll(1) pairing: True")

        # The extremes.
        up_images, up_labels = lab.mixup(images, labels, 1.0, perm)
        down_images, down_labels = lab.mixup(images, labels, 0.0, perm)
        assert torch.equal(up_images, images) and torch.equal(up_labels, y)
        assert torch.equal(down_images, images[torch.tensor(perm)])
        assert torch.equal(down_labels, y[torch.tensor(perm)])
        print("[Ex1] lam=1 -> pure original, lam=0 -> pure partner: exactly True")
        return {"lam": lam, "perm": perm, "parity": parity}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Pixel intensity as a function of lambda, realized lambda marked."""
        lab = MixUpCutMixLab(alpha=self.alpha, num_classes=4)
        images, labels = _demo_batch()
        perm = lab.draw_perm(4).tolist()
        lam = float(lab.sample_lambda())
        row, c, h, w = 0, 0, 4, 4
        a = float(images[row, c, h, w])
        b = float(images[int(perm[0]), c, h, w])
        fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
        xs = torch.linspace(0.0, 1.0, 201).numpy()
        ax.plot(xs, [lam * a + (1 - lam) * b for lam in xs],
                color="#1f77b4", label="lam*pixel_A + (1-lam)*pixel_B")
        ax.scatter([lam], [lam * a + (1 - lam) * b], color="#c62828", zorder=3,
                   label=f"realized lam = {lam:.3f}")
        ax.set_xlabel("lambda (mixing weight)")
        ax.set_ylabel(f"mixed pixel value at ({row}, {c}, {h}, {w})")
        ax.set_title("Exercise 1 — MixUp is a straight line in lambda")
        # Legend kept OUTSIDE the plot area so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_74_mixup_cutmix_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — CUTMIX PROVER
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the CutMix geometry and the area-accounting label for
    several boxes, and against the built-in v2.CutMix.
    """

    boxes: Tuple[Tuple[int, int, int, int], ...] = (
        (4, 5, 12, 13), (0, 0, 16, 16), (2, 10, 15, 12), (8, 1, 9, 6),
    )

    def run(self) -> List[Dict[str, float]]:
        """Assert patch equality, outside equality and area labels."""
        lab = MixUpCutMixLab(alpha=0.4, num_classes=4)
        images, labels = _demo_batch()
        perm = lab.draw_perm(4).tolist()
        partner = torch.tensor(perm)
        records: List[Dict[str, float]] = []
        for box in self.boxes:
            x1, y1, x2, y2 = box
            cut_images, cut_labels = lab.cutmix(images, labels, box, perm)
            area = (x2 - x1) * (y2 - y1) / (images.shape[-2] * images.shape[-1])
            # Patch == partner's pixels, exactly; outside == original, exactly.
            assert torch.equal(
                cut_images[..., y1:y2, x1:x2],
                images[partner][..., y1:y2, x1:x2],
            )
            masked_out = cut_images.clone()
            masked_out[..., y1:y2, x1:x2] = 0.0
            masked_orig = images.clone()
            masked_orig[..., y1:y2, x1:x2] = 0.0
            assert torch.equal(masked_out, masked_orig)
            # Label == area fraction.
            weight = float(cut_labels[0, int(labels[int(perm[0])])])
            assert abs(weight - area) < 1e-6
            assert torch.allclose(cut_labels.sum(1), torch.ones(4), atol=1e-6)
            print(f"[Ex2] box {str(box):<16} area {area:.4f} == "
                  f"partner label weight {weight:.4f}")
            records.append({"box": float(area), "weight": weight})
        # Built-in check: label equals ITS pasted area.
        v2_images, v2_labels = lab.v2_cutmix(images, labels)
        diff = (v2_images - images).abs().sum(dim=(0, 1))
        rows = (diff.sum(dim=1) > 1e-12).nonzero().flatten()
        cols = (diff.sum(dim=0) > 1e-12).nonzero().flatten()
        assert rows.numel() > 0 and cols.numel() > 0, "built-in pasted nothing"
        v2_area = (int(cols.max()) + 1 - int(cols.min())) * (
            int(rows.max()) + 1 - int(rows.min())
        ) / (images.shape[-2] * images.shape[-1])
        row0 = v2_labels[0].clone()
        row0[int(labels[0])] = 0.0
        assert abs(float(row0.max()) - v2_area) < 1e-6
        print(f"[Ex2] built-in v2.CutMix: label weight {float(row0.max()):.4f} "
              f"== measured pasted area {v2_area:.4f}")
        return records

    def plot(self, records: Optional[List[Dict[str, float]]] = None,
             save_to: Optional[Path] = None) -> Path:
        """One row of patched images, patch outlined, area annotated."""
        records = records if records is not None else self.run()
        lab = MixUpCutMixLab(alpha=0.4, num_classes=4)
        images, labels = _demo_batch()
        perm = lab.draw_perm(4).tolist()
        n = len(self.boxes)
        fig, axes = plt.subplots(1, n, figsize=(2.9 * n, 3.0),
                                 constrained_layout=True)
        for ax, box in zip(axes, self.boxes):
            x1, y1, x2, y2 = box
            cut_images, _ = lab.cutmix(images, labels, box, perm)
            ax.imshow(cut_images[0].permute(1, 2, 0).numpy())
            ax.add_patch(plt.Rectangle(
                (x1 - 0.5, y1 - 0.5), x2 - x1, y2 - y1,
                linewidth=1.4, edgecolor="#ff3d00", facecolor="none"))
            area = (x2 - x1) * (y2 - y1) / (16 * 16)
            ax.set_title(f"box {box}\narea = {area:.2f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("Exercise 2 — the patch is the partner's pixels; "
                     "the label is the area", fontsize=10)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_74_mixup_cutmix_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — BETA SURVEY
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Surveys lambda's distribution for three alphas, asserting the mean
    and bounds and reporting the spread honestly from the data.
    """

    alphas: Tuple[float, ...] = (0.2, 1.0, 5.0)
    n: int = 5000
    mean_tolerance: float = 0.03

    def run(self) -> Dict[float, Dict[str, float]]:
        """Sample, assert means and bounds, print the honest spread."""
        lab = MixUpCutMixLab(alpha=0.4, num_classes=4)
        survey = lab.beta_survey(self.alphas, n=self.n)
        print(f"[Ex3] {self.n} seeded draws per alpha (SEED = {SEED})")
        for alpha, stats in survey.items():
            assert abs(stats["mean"] - 0.5) <= self.mean_tolerance, \
                f"alpha={alpha} mean drifted from 0.5"
            assert stats["in_unit_interval"], "lambda out of [0, 1]"
            print(f"[Ex3] alpha={alpha:<4} mean {stats['mean']:.4f} "
                  f"(target 0.5 +/- {self.mean_tolerance}), std {stats['std']:.4f}, "
                  f"draws within 0.01 of 0 or 1: {stats['extreme_frac']:.2%}")
        # Spread shrinks monotonically with alpha — verified on this build.
        stds = [survey[a]["std"] for a in self.alphas]
        assert stds[0] > stds[1] > stds[2], "std must shrink as alpha grows"
        print(f"[Ex3] std ordering {['%.3f' % s for s in stds]}: honest "
              "documentation — small alpha concentrates lambda at the "
              "extremes, large alpha near 0.5")
        return survey

    def plot(self, survey: Optional[Dict[float, Dict[str, float]]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Histogram of lambda for each alpha."""
        survey = survey if survey is not None else self.run()
        lab = MixUpCutMixLab(alpha=0.4, num_classes=4)
        fig, axes = plt.subplots(1, len(self.alphas), figsize=(11.5, 3.4),
                                 constrained_layout=True, sharey=True)
        colors = ("#c62828", "#1f77b4", "#2e7d32")
        for ax, alpha, color in zip(axes, self.alphas, colors):
            torch.manual_seed(SEED)
            dist = torch.distributions.Beta(
                torch.tensor(float(alpha)), torch.tensor(float(alpha))
            )
            draws = dist.sample((self.n,)).numpy()
            ax.hist(draws, bins=40, range=(0.0, 1.0), color=color, alpha=0.85)
            stats = survey[float(alpha)]
            ax.set_title(
                f"alpha = {alpha}\nmean {stats['mean']:.3f}, "
                f"std {stats['std']:.3f}", fontsize=9)
            ax.set_xlabel("lambda")
        axes[0].set_ylabel("draws")
        fig.suptitle("Exercise 3 — the alpha dial: symmetric Beta(alpha, alpha) "
                     "spreads (seeds fixed)", fontsize=10)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_74_mixup_cutmix_ex3.png"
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
    section("EXERCISE 1 — MixUp prover")
    ex1 = Exercise1Solution()
    ex1.run()
    print(f"[Ex1] figure saved: {ex1.plot()}")

    section("EXERCISE 2 — CutMix prover")
    ex2 = Exercise2Solution()
    records = ex2.run()
    print(f"[Ex2] figure saved: {ex2.plot(records)}")

    section("EXERCISE 3 — Beta survey")
    ex3 = Exercise3Solution()
    survey = ex3.run()
    print(f"[Ex3] figure saved: {ex3.plot(survey)}")

    section("DONE")
    print("figures/fig_card_74_mixup_cutmix_ex{1,2,3}.png written")


if __name__ == "__main__":
    main()
