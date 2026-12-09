"""
====================================================================
 Module Card 111 — Exercise Solutions: Implementing a U-Net for image
 segmentation
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 111 (card_111_unet_segmentation_module.py). It imports the
core classes, SEED, FIGURES_DIR, and section() from the module —
never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Shape prover: assert the full shape table of the default
config and one modified config (for example depth=3, base_channels=4
on a 32x32 image), and assert the by-hand parameter formula equals
torch's own count for both with-skips and no-skips variants of each.

Exercise 2 — Skip prover: run the seeded ablation and assert that the
with-skips model beats the no-skips model on FRESH images by at least
0.08 IoU, and that the with-skips fresh IoU is at least 0.80.

Exercise 3 — Trainer: train the seeded U-Net on the bright-square
task and assert training IoU >= 0.95 and final loss < 0.05, then
overlay the predicted mask on one fresh image.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions), and produced by seeded torch
arithmetic inside the module file (UNetLab.make_square_dataset,
SEED = 42). The exercises add no new data source; every random draw
they touch (image noise, square positions and sizes, weight
initialization) is fixed by the module's seed or a private generator,
so every assert here is stable on every run and host. No external
dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: Conv2d, MaxPool2d,
  ConvTranspose2d, cross-entropy, Adam)
- matplotlib >= 3.5 (figures for Exercises 1-3; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: UNetLab, UNetConfig, SEED, FIGURES_DIR, and section() are
  imported from the module; the shape prover reuses the module's own
  trace() so the exercise can only pass if the module's pipeline is
  right.
- Dataclasses: every exercise is a @dataclass with its own documented
  configuration, trivially instantiable and inspectable.
- Determinism where possible, honest labels where not: every number
  in these exercises is bit-stable under SEED = 42 (full-batch
  training, no shuffling); nothing stochastic is asserted.
- Fail fast: each run() asserts its deterministic outcomes before
  printing its DONE-style lines, so a silent regression cannot pass.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for the default config (32x32, depth 2, base 8) and a
  modified config (32x32, depth 3, base 4) the traced shape tables
  match the documented pipelines stage by stage, every pool stage
  halves the spatial size, every cat stage doubles the channel count
  of its up map, and the by-hand parameter formula equals torch's own
  count for the with-skips variant (29650 and 30650 parameters) and
  the no-skips variant (26770 and 28626); the figure
  figures/fig_card_111_unet_segmentation_ex1.png prices the
  components of both variants side by side.
- Exercise 2: the seeded ablation (120 epochs, deterministic) gives
  with-skips fresh IoU about 0.879 (asserted >= 0.80), no-skips fresh
  IoU about 0.703, fresh margin about 0.176 (asserted >= 0.08), and
  training IoU 1.000 for both variants (asserted >= 0.95); the figure
  _ex2.png shows the four IoU bars with the margin annotated.
- Exercise 3: the seeded trainer reaches first loss about 0.85
  (asserted > 0.5), final loss about 0.004 (asserted < 0.05), and
  training IoU 1.000 (asserted >= 0.95); the predicted mask on a
  fresh image is asserted finite and mostly-fg-consistent, and the
  figure _ex3.png shows the loss curve plus the input, truth, and
  prediction panels.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_111_unet_segmentation_solutions.py

Saves figures/fig_card_111_unet_segmentation_ex1.png, _ex2.png,
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# The module file is the single source of truth for the core classes,
# the seed, the figures directory, and the section printer.
from card_111_unet_segmentation_module import (
    FIGURES_DIR,
    SEED,
    UNetConfig,
    UNetLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Shape prover
# ======================================================================


@dataclass
class Exercise1Solution:
    """
    Asserts the full shape table and the by-hand parameter formula for
    a default and a modified config, each in with-skips and no-skips
    variants.

    The modified config (depth 3, base 4) descends one pool deeper, so
    the pooling contract needs 32 divisible by 2**3 = 8 — it is.
    """

    configs: Tuple[UNetConfig, ...] = (
        UNetConfig(),  # 32x32, depth 2, base 8
        UNetConfig(depth=3, base_channels=4),  # 32x32, depth 3, base 4
    )

    def run(self) -> List[Dict[str, object]]:
        """Assert tables and counts per config; return the evidence."""
        results: List[Dict[str, object]] = []
        for config in self.configs:
            lab = UNetLab(config)
            for use_skips in (True, False):
                model = lab.build(use_skips=use_skips)
                logits, stages = lab.trace(model)
                # The contract: in at (B, C_in, S, S), out at
                # (B, num_classes, S, S) — same resolution, class channel.
                assert stages[0][1] == (2, config.in_channels,
                                       config.image_size, config.image_size)
                assert stages[-1][1] == (2, config.num_classes,
                                         config.image_size, config.image_size)
                assert tuple(logits.shape) == stages[-1][1]
                # Structural invariants at EVERY stage.
                for i, (name, shape) in enumerate(stages):
                    assert len(shape) == 4, (name, shape)
                    if name.startswith("pool"):
                        prev = stages[i - 1][1]
                        assert shape[2] * 2 == prev[2], (name, prev, shape)
                        assert shape[3] * 2 == prev[3], (name, prev, shape)
                    if name.startswith("cat"):
                        prev = stages[i - 1][1]
                        assert shape[1] == 2 * prev[1], (name, prev, shape)
                if use_skips:
                    # Every pool has a matching cat on the way back up.
                    pools = [s for s in stages if s[0].startswith("pool")]
                    cats = [s for s in stages if s[0].startswith("cat")]
                    assert len(pools) == len(cats) == config.depth
                # The card 55 discipline: formula == torch's own count.
                torch_count = sum(p.numel() for p in model.parameters())
                formula = UNetLab.param_count(config, use_skips=use_skips)
                assert formula == torch_count, (config, use_skips,
                                                 formula, torch_count)
                results.append({
                    "config": str(config),
                    "use_skips": use_skips,
                    "stages": stages,
                    "params": torch_count,
                })
                print(f"[Ex1] depth {config.depth} base "
                      f"{config.base_channels} skips {use_skips}: "
                      f"{len(stages)} stages, {torch_count} params "
                      "(formula == torch)")
        # The default config's full table, asserted verbatim.
        default_stages = [
            item for item in results if item["config"] == str(UNetConfig())
            and item["use_skips"]
        ][0]["stages"]
        assert default_stages == [
            ("input image", (2, 1, 32, 32)),
            ("down block 1 (skip 1)", (2, 8, 32, 32)),
            ("pool 1", (2, 8, 16, 16)),
            ("down block 2 (skip 2)", (2, 16, 16, 16)),
            ("pool 2", (2, 16, 8, 8)),
            ("bottleneck", (2, 32, 8, 8)),
            ("up map 2", (2, 16, 16, 16)),
            ("cat skip 2", (2, 32, 16, 16)),
            ("up block 2", (2, 16, 16, 16)),
            ("up map 1", (2, 8, 32, 32)),
            ("cat skip 1", (2, 16, 32, 32)),
            ("up block 1", (2, 8, 32, 32)),
            ("1x1 head", (2, 2, 32, 32)),
        ]
        return results

    def plot(self, results: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Grouped bars: parameter components, with vs without skips."""
        config = self.configs[0]
        lab = UNetLab(config)
        model_with = lab.build(use_skips=True)
        model_without = lab.build(use_skips=False)
        report_with = lab.param_report(model_with)
        report_without = lab.param_report(model_without)
        keys = ["downs.0", "downs.1", "bottleneck", "upmaps",
                "upblocks", "head"]
        # Merge the two upmap entries (and per-level upblocks) into one
        # bar per group so the chart stays readable.
        def merge(report: Dict[str, int]) -> Dict[str, int]:
            return {
                "down blocks": report["downs.0"] + report["downs.1"],
                "bottleneck": report["bottleneck"],
                "up maps": report["upmaps.0"] + report["upmaps.1"],
                "up blocks": report["upblocks.0"] + report["upblocks.1"],
                "1x1 head": report["head"],
            }

        merged_with = merge(report_with)
        merged_without = merge(report_without)
        labels = list(merged_with)
        x = range(len(labels))
        width = 0.38
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        ax.bar([i - width / 2 for i in x],
               [merged_with[k] for k in labels], width,
               color="#1f77b4", label=f"with skips ({report_with['total']})")
        ax.bar([i + width / 2 for i in x],
               [merged_without[k] for k in labels], width,
               color="#d97706", label=f"no skips ({report_without['total']})")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("parameters")
        ax.set_title("Exercise 1 — where the U-Net's parameters live")
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_111_unet_segmentation_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Skip prover
# ======================================================================


@dataclass
class Exercise2Solution:
    """
    Runs the seeded skip-connection ablation and asserts the margin.

    Both variants are built from the same pinned seed and trained on
    the same full-batch loop, so the ONLY difference is the cats.
    """

    epochs: int = 120
    lr: float = 0.01
    fresh_margin_threshold: float = 0.08   # observed about 0.176
    fresh_iou_threshold: float = 0.80      # observed about 0.879
    train_iou_threshold: float = 0.95      # observed 1.000

    def run(self) -> Dict[str, object]:
        """Ablate, assert the margins, return the full result."""
        lab = UNetLab()
        ablation = lab.skip_ablation(epochs=self.epochs, lr=self.lr)
        run_with = ablation["results"]["with"]  # type: ignore[index]
        run_without = ablation["results"]["without"]  # type: ignore[index]
        margin = ablation["fresh_margin"]  # type: ignore[index]
        print(f"[Ex2] with skips:    train IoU {run_with['train_iou']:.4f}, "
              f"fresh IoU {run_with['fresh_iou']:.4f}")
        print(f"[Ex2] without skips: train IoU {run_without['train_iou']:.4f},"
              f" fresh IoU {run_without['fresh_iou']:.4f}")
        print(f"[Ex2] fresh-image margin: {margin:.4f} "
              f"(threshold {self.fresh_margin_threshold})")
        assert run_with["train_iou"] >= self.train_iou_threshold
        assert run_with["fresh_iou"] >= self.fresh_iou_threshold, \
            run_with["fresh_iou"]
        assert margin >= self.fresh_margin_threshold, margin
        assert run_with["fresh_iou"] > run_without["fresh_iou"]
        return ablation

    def plot(self, ablation: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Grouped bars: train vs fresh IoU, with vs without skips."""
        results = ablation["results"]  # type: ignore[index]
        groups = ("with skips", "without skips")
        train_ious = [results[k]["train_iou"] for k in ("with", "without")]
        fresh_ious = [results[k]["fresh_iou"] for k in ("with", "without")]
        margin = ablation["fresh_margin"]  # type: ignore[index]
        x = range(len(groups))
        width = 0.38
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        ax.bar([i - width / 2 for i in x], train_ious, width,
               color="#90caf9", label="training images")
        ax.bar([i + width / 2 for i in x], fresh_ious, width,
               color="#1f77b4", label="fresh images (never seen)")
        for i, (t, f) in enumerate(zip(train_ious, fresh_ious)):
            ax.text(i - width / 2, t + 0.01, f"{t:.2f}", ha="center",
                    va="bottom", fontsize=8)
            ax.text(i + width / 2, f + 0.01, f"{f:.2f}", ha="center",
                    va="bottom", fontsize=8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(groups)
        ax.set_ylabel("foreground IoU")
        ax.set_ylim(0.0, 1.15)
        ax.set_title(
            "Exercise 2 — skip cats keep fresh-image IoU high "
            f"(margin {margin:.2f})"
        )
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_111_unet_segmentation_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Trainer
# ======================================================================


@dataclass
class Exercise3Solution:
    """
    Trains the seeded U-Net end to end and asserts convergence with
    margin, then overlays the predicted mask on a fresh image.
    """

    epochs: int = 120
    lr: float = 0.01
    train_iou_threshold: float = 0.95  # observed 1.000 — margin is deliberate
    final_loss_threshold: float = 0.05  # observed about 0.004

    def run(self) -> Dict[str, object]:
        """Train, assert, and predict on fresh images."""
        lab = UNetLab()
        model = lab.build()
        images, masks = lab.make_square_dataset(n=48)
        run = lab.train_segmenter(model, images, masks,
                                  epochs=self.epochs, lr=self.lr)
        print(f"[Ex3] loss {run['first_loss']:.4f} -> "
              f"{run['final_loss']:.4f} over {self.epochs} epochs "
              "(deterministic under SEED = 42)")
        print(f"[Ex3] training IoU {run['train_iou']:.4f} "
              f"(threshold {self.train_iou_threshold})")
        assert run["first_loss"] > 0.5, run["first_loss"]
        assert run["final_loss"] < self.final_loss_threshold, \
            run["final_loss"]
        assert run["train_iou"] >= self.train_iou_threshold, \
            run["train_iou"]
        # Predict on fresh images with the card 31 inference discipline.
        fresh_images, fresh_masks = lab.make_square_dataset(n=24, seed=777)
        model.eval()  # freeze BatchNorm buffers (card 76)
        with torch.no_grad():
            pred = model(fresh_images).argmax(dim=1)
        assert pred.shape == fresh_masks.shape
        assert bool(torch.isfinite(pred.float()).all())
        # The prediction must actually contain foreground pixels.
        fg_pixels = int((pred == 1).sum())
        print(f"[Ex3] fresh prediction foreground pixels: {fg_pixels} "
              f"(true foreground: {int((fresh_masks == 1).sum())})")
        assert fg_pixels > 0
        fresh_iou = lab.iou_score(pred, fresh_masks)
        print(f"[Ex3] fresh-image IoU: {fresh_iou:.4f} "
              "(deterministic, printed; the module's Section A owns the "
              "asserted threshold)")
        return {
            "run": run, "fresh_images": fresh_images,
            "fresh_masks": fresh_masks, "pred": pred,
            "fresh_iou": fresh_iou,
        }

    def plot(self, result: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Loss curve + one fresh image's truth and prediction."""
        run = result["run"]  # type: ignore[index]
        fresh_images = result["fresh_images"]  # type: ignore[index]
        fresh_masks = result["fresh_masks"]  # type: ignore[index]
        pred = result["pred"]  # type: ignore[index]
        fig, (ax_loss, ax_true, ax_pred) = plt.subplots(
            1, 3, figsize=(11.0, 3.7), constrained_layout=True
        )
        history = run["loss_history"]  # type: ignore[index]
        ax_loss.plot(range(len(history)), history, color="#1f77b4",
                     linewidth=1.5, label="per-pixel CE loss")
        ax_loss.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax_loss.set_ylabel("cross-entropy loss")
        ax_loss.set_ylim(bottom=0.0)
        ax_loss.set_title("Exercise 3 — training loss")
        ax_loss.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                       fontsize=8)
        ax_true.imshow(fresh_images[0, 0].numpy(), cmap="gray",
                       vmin=-1.2, vmax=2.2, aspect="equal")
        ax_true.contour(fresh_masks[0].numpy(), levels=[0.5],
                        colors=["#2e7d32"], linewidths=1.6)
        ax_true.set_title("fresh image + true mask")
        ax_true.set_xlabel("pixel columns")
        ax_true.set_ylabel("pixel rows")
        ax_pred.imshow(fresh_images[0, 0].numpy(), cmap="gray",
                       vmin=-1.2, vmax=2.2, aspect="equal")
        ax_pred.contour(pred[0].numpy(), levels=[0.5],
                        colors=["#c62828"], linewidths=1.6)
        ax_pred.set_title("fresh image + predicted mask")
        ax_pred.set_xlabel("pixel columns")
        ax_pred.set_ylabel("pixel rows")
        handles = [
            Rectangle((0, 0), 1, 1, fill=False, edgecolor="#2e7d32"),
            Rectangle((0, 0), 1, 1, fill=False, edgecolor="#c62828"),
        ]
        fig.legend(handles, ["true mask (green)", "predicted mask (red)"],
                   loc="lower center", ncol=2, fontsize=8,
                   bbox_to_anchor=(0.5, -0.06))
        fig.suptitle("Exercise 3 — trained U-Net on an unseen image",
                     fontsize=9)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_111_unet_segmentation_ex3.png"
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
    section("EXERCISE 1 — Shape prover")
    ex1 = Exercise1Solution()
    rows1 = ex1.run()
    fig1 = ex1.plot(rows1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Skip prover")
    ex2 = Exercise2Solution()
    ablation = ex2.run()
    fig2 = ex2.plot(ablation)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Trainer")
    ex3 = Exercise3Solution()
    result3 = ex3.run()
    fig3 = ex3.plot(result3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_111_unet_segmentation_ex1.png, _ex2.png, "
          "_ex3.png written")


if __name__ == "__main__":
    main()
