"""
====================================================================
 Module Card 73 — Exercise Solutions: torchvision.transforms.v2
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 73 (card_73_transforms_v2_module.py). It imports the core
class TransformsV2Lab, SEED, FIGURES_DIR, the synthetic-image factory
and the section() helper from the module — never copy-pasting it — so
the learning module stays the single source of truth (DRY).

Exercise 1 — Normalize prover: prove that v2.Normalize(mean, std) is
exactly the manual per-channel formula (x - mean) / std, and that
normalizing an image with its own per-channel mean and std yields
channel mean 0 and channel standard deviation 1.

Exercise 2 — Pipeline builder: build a Compose chain stage by stage
and assert the dtype and value range after every stage: uint8 0-255
becomes float32 0-1 becomes a normalized finite float tensor.

Exercise 3 — Flip-statistics auditor: measure the flip rate of
v2.RandomHorizontalFlip for p in {0.25, 0.5, 0.75} over 2000 seeded
applications and assert each measurement is within 0.05 of its
target.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed (offline sandbox). All images are synthetic and self-generated
(CC0, no license restrictions) — either the deterministic pattern
from make_synthetic_image() (pure arithmetic, no randomness) or small
tensors built inline under the fixed SEED = 42 imported from the
module. Every stochastic measurement re-seeds the global torch RNG
first (this build's v2 random transforms read the global RNG), so all
asserted numbers are identical on every run.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 and torchvision >= 0.29 — the card is a
  torchvision.transforms.v2 card; every exercise is a v2 API call
- matplotlib >= 3.5 (the three exercise figures, Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: TransformsV2Lab, SEED, FIGURES_DIR, make_synthetic_image and
  section() are imported from the module; the normalize formula is
  written once per exercise and reused for every statistic pair.
- Dataclasses: every exercise solution is a @dataclass so it is
  trivially instantiable with its own configuration.
- Fail fast in the library's spirit: exercises assert the same
  invariants the module teaches (dtype, shape, range, finite) instead
  of trusting printed text.
- Determinism where possible, honest labels where not: every seeded
  measurement is asserted within tolerance; no wall-clock timing is
  measured at all, so nothing here is stochastic.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for the ImageNet pair, a uniform pair, and the image's
  own statistics, v2.Normalize matches the manual formula to a max
  absolute difference below 1e-6 (exactly 0.0 on this build for
  exact-arithmetic pairs); with the image's own statistics the
  normalized channels have mean within 1e-6 of 0 and standard
  deviation within 1e-5 of 1. The wrong-length statistics case is
  caught at apply time (RuntimeError, verified on this build). Figure
  figures/fig_card_73_transforms_v2_ex1.png shows per-channel
  histograms before and after normalization.
- Exercise 2: the stage-by-stage chain is asserted at every stage —
  uint8 with 0-255, then float32 in [0, 1], then the resized frame,
  then the flipped frame (still [0, 1]), then the normalized frame
  (finite, spread beyond the unit interval). Figure
  figures/fig_card_73_transforms_v2_ex2.png shows the strip.
- Exercise 3: measured rates for p = 0.25, 0.5, 0.75 stay within 0.05
  of target (about 0.253 / 0.503 / 0.760 on this build) and repeat
  exactly when re-run under the same seed. Figure
  figures/fig_card_73_transforms_v2_ex3.png plots measured vs target.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_73_transforms_v2_solutions.py

Writes figures/fig_card_73_transforms_v2_ex1.png,
figures/fig_card_73_transforms_v2_ex2.png and
figures/fig_card_73_transforms_v2_ex3.png (Agg backend —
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
import torchvision.transforms.v2 as v2

# The module file is the single source of truth for the core class,
# the seed, the figure directory and the synthetic-image factory.
from card_73_transforms_v2_module import (
    FIGURES_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEED,
    TransformsV2Lab,
    make_synthetic_image,
    section,
)


# ======================================================================
# EXERCISE 1 — NORMALIZE PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the Normalize arithmetic on three different statistic pairs
    plus the self-statistics identity, and the wrong-length failure.

    Attributes
    ----------
    lab : Optional[TransformsV2Lab]
        The lab whose image is normalized; defaults to the standard
        synthetic photo (24x32, uint8) when left None.
    """

    lab: Optional[TransformsV2Lab] = None

    def run(self) -> Dict[str, float]:
        """
        Compare v2.Normalize with the manual formula on three
        statistic pairs, verify the identity, and catch the
        wrong-length failure. Returns the measured max differences.
        """
        lab = self.lab if self.lab is not None else TransformsV2Lab()
        scaled = lab.to_float_unit()
        results: Dict[str, float] = {}
        for label, mean, std in (
            ("imagenet", IMAGENET_MEAN, IMAGENET_STD),
            ("uniform", (0.5, 0.5, 0.5), (0.2, 0.2, 0.2)),
            ("ones", (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
        ):
            library = v2.Normalize(mean, std)(scaled)
            manual = (scaled - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(
                std
            ).view(3, 1, 1)
            diff = float((library - manual).abs().max())
            results[label] = diff
            print(f"[Ex1] {label:<9} statistics: max |v2 - manual| = {diff:.2e}")
            assert diff < 1e-6, f"{label} pair diverged from the manual formula"

        # The identity: normalize with the image's OWN statistics.
        own_mean = scaled.mean(dim=(1, 2))
        own_std = scaled.std(dim=(1, 2))
        identity = v2.Normalize(own_mean.tolist(), own_std.tolist())(scaled)
        mean_err = float((identity.mean(dim=(1, 2))).abs().max())
        std_err = float((identity.std(dim=(1, 2)) - 1.0).abs().max())
        results["identity_mean_err"] = mean_err
        results["identity_std_err"] = std_err
        print(f"[Ex1] own-stats identity: max |mean| = {mean_err:.2e}, "
              f"max |std - 1| = {std_err:.2e}")
        assert mean_err <= 1e-6 and std_err <= 1e-5, "identity rescaling failed"

        # The documented failure: 2-entry mean for a 3-channel image.
        try:
            v2.Normalize([0.5, 0.5], [0.2, 0.2, 0.2])(scaled)
            raise AssertionError("wrong-length statistics should fail")
        except RuntimeError as exc:
            print(f"[Ex1] wrong-length mean caught at apply time: {exc}")
        return results

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Before/after per-channel histograms of the ImageNet pair."""
        lab = self.lab if self.lab is not None else TransformsV2Lab()
        scaled = lab.to_float_unit()
        normalized = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)(scaled)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0),
                                 constrained_layout=True, sharey=True)
        colors = ("#c62828", "#2e7d32", "#1565c0")
        for channel in range(3):
            axes[0].hist(scaled[channel].flatten().numpy(), bins=24,
                         alpha=0.55, color=colors[channel],
                         label=f"channel {channel}")
            axes[1].hist(normalized[channel].flatten().numpy(), bins=24,
                         alpha=0.55, color=colors[channel])
        for ax, title in zip(axes, ("before: unit-interval floats",
                                   "after: (x - mean) / std")):
            ax.set_title(title)
            ax.set_xlabel("pixel value")
        axes[0].set_ylabel("pixel count")
        # Legend kept OUTSIDE the plot area so bars are never covered.
        axes[0].legend(loc="upper center", bbox_to_anchor=(1.12, 1.28),
                       ncol=3, fontsize=8, frameon=False)
        fig.suptitle("Exercise 1 — v2.Normalize equals (x - mean) / std, "
                     "channel by channel")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_73_transforms_v2_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — PIPELINE BUILDER
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Builds the Compose chain stage by stage and asserts the dtype and
    value range at every stage boundary.
    """

    def run(self) -> List[Tuple[str, torch.Tensor]]:
        """Apply each stage in isolation, asserting its contract."""
        image = make_synthetic_image()
        stages: List[Tuple[str, v2.Transform]] = [
            ("raw uint8 photo", None),
            ("ToImage()", v2.ToImage()),
            ("ToDtype(float32, scale=True)", v2.ToDtype(torch.float32, scale=True)),
            ("Resize((32, 32))", v2.Resize((32, 32))),
            ("RandomHorizontalFlip(p=1.0)", v2.RandomHorizontalFlip(p=1.0)),
            ("Normalize(mean, std)", v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)),
        ]
        trace: List[Tuple[str, torch.Tensor]] = []
        current = image
        for name, stage in stages:
            if stage is not None:
                current = stage(current)
            trace.append((name, current))
            lo, hi = float(current.min()), float(current.max())
            print(f"[Ex2] after {name:<32} dtype={str(current.dtype):<15} "
                  f"range [{lo:+.4f}, {hi:+.4f}] shape={tuple(current.shape)}")
        # Stage-by-stage contracts (asserted on the trace):
        raw = trace[0][1]
        assert raw.dtype == torch.uint8 and raw.min() == 0 and raw.max() == 255, \
            "raw stage must be uint8 spanning 0-255"
        scaled = trace[2][1]
        assert scaled.dtype == torch.float32, "dtype stage must yield float32"
        assert float(scaled.min()) >= 0.0 and float(scaled.max()) <= 1.0, \
            "scale stage must map into the unit interval"
        assert float(scaled[raw == 255].max()) == 1.0, "255 must map to 1.0"
        resized = trace[3][1]
        assert tuple(resized.shape) == (3, 32, 32), "resize stage shape"
        flipped = trace[4][1]
        assert tuple(flipped.shape) == (3, 32, 32) and not torch.equal(
            flipped, resized
        ), "p=1.0 flip must change the (asymmetric) image"
        normalized = trace[5][1]
        assert bool(torch.isfinite(normalized).all()), "normalized must be finite"
        assert float(normalized.min()) < 0.0 < float(normalized.max()), \
            "normalized values must straddle zero"
        return trace

    def plot(self, trace: Optional[List[Tuple[str, torch.Tensor]]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Stage-by-stage strip figure of the asserted trace."""
        trace = trace if trace is not None else self.run()
        labels = [
            "raw\nuint8",
            "ToImage\nuint8",
            "ToDtype\nfloat [0,1]",
            "Resize\n(32,32)",
            "Flip\np=1.0",
            "Normalize\n(x-mu)/std",
        ]
        h = w = 32
        gap = 2
        canvas = torch.ones(h, len(trace) * (w + gap) - gap, 3)
        for i, (_, stage_tensor) in enumerate(trace):
            # Early stages are still 24x32; pad each into the common
            # 32x32 cell (bottom-left) so one strip can show them all.
            if stage_tensor.dtype == torch.uint8:
                img = stage_tensor.float() / 255.0  # raw 8-bit for display
            else:
                img = stage_tensor.float().clamp(0.0, 1.0)  # display clip only
            sh, sw = img.shape[1], img.shape[2]
            cell = canvas[:, i * (w + gap):i * (w + gap) + w, :]
            cell[:sh, :sw, :] = img.permute(1, 2, 0)
        fig, ax = plt.subplots(figsize=(10.5, 3.4), constrained_layout=True)
        ax.imshow(canvas.numpy())
        centers = [i * (w + gap) + w / 2 for i in range(len(trace))]
        ax.set_xticks(centers)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_yticks([])
        ax.set_title("Exercise 2 — dtype and range asserted after every stage "
                     "(normalized clipped to [0, 1] for display only)")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_73_transforms_v2_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — FLIP-STATISTICS AUDITOR
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Audits the flip-rate coin over three probabilities under the fixed
    SEED; measurements are deterministic and asserted within 0.05.
    """

    n_trials: int = 2000
    tolerance: float = 0.05

    def run(self, lab: Optional[TransformsV2Lab] = None) -> Dict[float, float]:
        """Measure and assert the flip rate for p in {0.25, 0.5, 0.75}."""
        lab = lab if lab is not None else TransformsV2Lab()
        audit: Dict[float, float] = {}
        print(f"[Ex3] {self.n_trials} seeded applications per probability "
              f"(SEED = {SEED})")
        for p in (0.25, 0.5, 0.75):
            measured = lab.flip_rate(p, self.n_trials)
            audit[p] = measured
            ok = abs(measured - p) <= self.tolerance
            print(f"[Ex3] p = {p:.2f}: measured {measured:.4f} "
                  f"(target {p:.2f} +/- {self.tolerance}) -> "
                  f"{'within tolerance' if ok else 'DRIFTED'}")
            assert ok, f"flip rate drifted: {measured} vs {p}"
        # Seeded measurements must repeat exactly — same RNG sequence.
        assert lab.flip_rate(0.5, self.n_trials) == audit[0.5], \
            "seeded coin must repeat"
        return audit

    def plot(self, audit: Optional[Dict[float, float]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Grouped bar chart: measured vs target flip rate."""
        audit = audit if audit is not None else self.run()
        ps = sorted(audit)
        width = 0.36
        fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
        bars_target = ax.bar([p - width / 2 for p in ps], ps, width,
                             color="#90a4ae", label="target p")
        bars_measured = ax.bar([p + width / 2 for p in ps], [audit[p] for p in ps],
                               width, color="#1f77b4",
                               label="measured over 2000 seeded flips")
        for bar in list(bars_target) + list(bars_measured):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{bar.get_height():.3f}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xticks(ps)
        ax.set_xticklabels([f"p = {p:.2f}" for p in ps])
        ax.set_ylabel("flip rate")
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Exercise 3 — RandomHorizontalFlip audit "
                     "(measured within 0.05 of target)")
        # Legend kept OUTSIDE the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  ncol=2, fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_73_transforms_v2_ex3.png"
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
    section("EXERCISE 1 — Normalize prover")
    ex1 = Exercise1Solution()
    ex1.run()
    print(f"[Ex1] figure saved: {ex1.plot()}")

    section("EXERCISE 2 — Pipeline builder")
    ex2 = Exercise2Solution()
    trace = ex2.run()
    print(f"[Ex2] figure saved: {ex2.plot(trace)}")

    section("EXERCISE 3 — Flip-statistics auditor")
    ex3 = Exercise3Solution()
    audit = ex3.run()
    print(f"[Ex3] figure saved: {ex3.plot(audit)}")

    section("DONE")
    print("figures/fig_card_73_transforms_v2_ex{1,2,3}.png written")


if __name__ == "__main__":
    main()
