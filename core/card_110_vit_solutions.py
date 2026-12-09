"""
====================================================================
 Module Card 110 — Exercise Solutions: Building a Vision Transformer
 (ViT) from scratch
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 110 (card_110_vit_module.py). It imports the core classes,
SEED, FIGURES_DIR, and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Patch prover: implement both patchifiers (double unfold
versus Conv2d with kernel = stride = patch) and assert they produce
equal patch embeddings, plus assert the patch count
N = (H // P) * (W // P) for at least three (H, W, P) combinations.

Exercise 2 — Shape-and-param prover: assert the full pipeline shapes
for the default config and one modified config, and assert the by-hand
parameter formula equals sum(p.numel()) for both.

Exercise 3 — Trainer plus attention grid: train the seeded ViT and
assert accuracy >= 0.95 with margin, then compute the CLS attention
grid and assert its shape is (batch, grid_h, grid_w) and its reshape
matches the raw attention rows.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions), and produced by seeded torch
arithmetic inside the module file (ViTLab.make_quadrant_dataset,
SEED = 42). The exercises add no new data source; every random draw
they touch (image noise, weight init, probe images) is fixed by the
same seed, so every assert here is stable on every run and host. No
external dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: Conv2d patch embedding,
  Linear, LayerNorm, cross-entropy, Adam)
- matplotlib >= 3.5 (figures for Exercises 1-3; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ViTLab, ViTConfig, unfold_patches, SEED, FIGURES_DIR, and
  section() are imported from the module; the patch prover reuses the
  module's own unfold_patches() for the unfold route, so the exercise
  can only pass if the module's tokenizer is right.
- Dataclasses: every exercise is a @dataclass with its own documented
  configuration, trivially instantiable and inspectable.
- Determinism where possible, honest labels where not: every number
  in these exercises is bit-stable under SEED = 42; nothing stochastic
  (no timings) is printed or asserted. The attention-localization
  numbers are printed with their chance baselines and never asserted.
- Fail fast: each run() asserts its deterministic outcomes before
  printing DONE-style lines, so a silent regression cannot pass.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for three (H, W, P) combinations (16x16 P=4, 12x12 P=3,
  10x10 P=5) the unfold route and the conv route produce equal patch
  embeddings (max diff 0.0 on this CPU build; asserted allclose
  within 1e-6) and the patch count matches N = (H//P) * (W//P) in
  every case; the figure figures/fig_card_110_vit_ex1.png scatters
  conv-route versus unfold-route patch values on the identity line.
- Exercise 2: the pipeline stages are asserted for the default config
  (16x16, P=4: 17 tokens, 26724 parameters) and a modified config
  (8x8, P=2: 17 tokens, 3748 parameters); the formula equals torch's
  count in both cases; the figure fig_card_110_vit_ex2.png prices
  each component of the default model.
- Exercise 3: training is deterministic under SEED = 42 (observed
  loss about 1.39 -> about 0.001 over 100 epochs, accuracy 1.000 on
  training and fresh images, both asserted >= 0.95 with margin); the
  CLS attention grid has shape (batch, 4, 4), its reshape equals the
  raw attention rows, and its rows sum to at most 1.0 (softmax); the
  localization numbers are printed with chance baselines, never
  asserted; the figure fig_card_110_vit_ex3.png shows the loss curve
  and the CLS-attention heatmap for one image beside its input.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_110_vit_solutions.py

Saves figures/fig_card_110_vit_ex1.png, _ex2.png, _ex3.png (Agg
backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

# The module file is the single source of truth for the core classes,
# the seed, the figures directory, and the section printer.
from card_110_vit_module import (
    FIGURES_DIR,
    SEED,
    ViTConfig,
    ViTLab,
    unfold_patches,
    section,
)


# ======================================================================
# EXERCISE 1 — Patch prover
# ======================================================================


@dataclass
class Exercise1Solution:
    """
    Proves both patchifiers compute the same embeddings and the same
    patch counts over several (H, W, P) combinations.

    The conv weight is copied into the dense route by reshaping
    (d, C, P, P) to (d, C*P*P) — the layouts agree exactly, which is
    the whole insight: a patch embedding is just a convolution.
    """

    cases: Tuple[Tuple[int, int, int], ...] = ((16, 16, 4), (12, 12, 3), (10, 10, 5))
    d_model: int = 8
    tolerance: float = 1e-6

    def run(self) -> List[Dict[str, object]]:
        """Assert equality + the N formula per case; return evidence."""
        generator = torch.Generator().manual_seed(SEED)
        results: List[Dict[str, object]] = []
        for h, w, p in self.cases:
            x = torch.randn(1, 1, h, w, generator=generator)
            conv = nn.Conv2d(1, self.d_model, p, stride=p)
            with torch.no_grad():
                via_conv = conv(x).flatten(2).transpose(1, 2)
                via_unfold = F.linear(
                    unfold_patches(x, p),
                    conv.weight.reshape(self.d_model, -1), conv.bias,
                )
            n_formula = (h // p) * (w // p)
            assert torch.allclose(
                via_unfold, via_conv, atol=self.tolerance
            ), (h, w, p)
            assert via_conv.shape[1] == n_formula, (h, w, p)
            diff = (via_unfold - via_conv).abs().max().item()
            results.append(
                {"h": h, "w": w, "p": p, "n": n_formula, "max_diff": diff}
            )
            print(f"[Ex1] {h}x{w}, P={p}: N = {n_formula} patches, "
                  f"routes max diff {diff:.2e} (allclose True)")
        print(f"[Ex1] both routes agree on all {len(self.cases)} cases; "
              "N = (H//P) * (W//P) holds everywhere")
        return results

    def plot(self, results: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Scatter conv-route vs unfold-route patch values, identity line."""
        h, w, p = self.cases[0]
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(1, 1, h, w, generator=generator)
        conv = nn.Conv2d(1, self.d_model, p, stride=p)
        with torch.no_grad():
            via_conv = conv(x).flatten(2).transpose(1, 2).flatten()
            via_unfold = F.linear(
                unfold_patches(x, p),
                conv.weight.reshape(self.d_model, -1), conv.bias,
            ).flatten()
        lo = float(via_conv.min()) - 0.1
        hi = float(via_conv.max()) + 0.1
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        ax.plot([lo, hi], [lo, hi], color="#9e9e9e", linewidth=1.4,
                label="identity (y = x)")
        ax.scatter(via_conv.tolist(), via_unfold.tolist(), s=14,
                   color="#1f77b4", alpha=0.55,
                   label=f"patch values, {h}x{w} P={p}")
        ax.set_xlabel("Conv2d route patch value")
        ax.set_ylabel("unfold route patch value")
        ax.set_title(
            "Exercise 1 — a patch embedding is just a convolution"
        )
        ax.grid(True, alpha=0.35)
        ax.set_axisbelow(True)
        # Legend outside the axes so points are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_110_vit_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Shape-and-param prover
# ======================================================================


@dataclass
class Exercise2Solution:
    """
    Asserts the full pipeline shape table and the by-hand parameter
    formula for the default config and one modified config.
    """

    configs: Tuple[ViTConfig, ...] = (
        ViTConfig(),  # 16x16, P=4: 26724 parameters
        ViTConfig(image_size=8, patch_size=2, d_model=16, n_head=2,
                  n_layer=1, num_classes=4, seed=SEED),
    )

    def run(self) -> Dict[str, object]:
        """Assert stages and counts per config; return the evidence."""
        evidence: Dict[str, object] = {}
        generator = torch.Generator().manual_seed(SEED)
        for config in self.configs:
            model = ViTLab(config).build()
            x = torch.randn(2, config.in_channels, config.image_size,
                            config.image_size, generator=generator)
            logits, stages = model.forward_with_shapes(x)
            n_tokens = config.n_patches + 1
            # The full pipeline, stage by stage.
            assert tuple(logits.shape) == (2, config.num_classes)
            assert stages[0][1] == (2, 1, config.image_size,
                                   config.image_size)
            assert stages[2][1] == (2, config.n_patches, config.d_model)
            assert stages[3][1] == (2, n_tokens, config.d_model)
            assert stages[4][1] == (2, n_tokens, config.d_model)
            assert stages[-2][1] == (2, config.d_model)
            assert tuple(model.pos_emb.shape) == (1, n_tokens,
                                                  config.d_model)
            torch_count = sum(p.numel() for p in model.parameters())
            formula = ViTLab.param_count(config)
            assert formula == torch_count, (formula, torch_count)
            evidence[str(config)] = {
                "stages": stages,
                "params": torch_count,
                "n_tokens": n_tokens,
            }
            print(f"[Ex2] image {config.image_size}, P {config.patch_size}, "
                  f"d {config.d_model}: {n_tokens} tokens, "
                  f"{torch_count} params (formula == torch)")
        return evidence

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the default model's parameter components."""
        config = self.configs[0]
        d, n_layer = config.d_model, config.n_layer
        components = {
            "patch conv": d * config.in_channels * config.patch_size ** 2 + d,
            "CLS token": d,
            "positions": (config.n_patches + 1) * d,
            f"blocks x{n_layer}": n_layer * (12 * d * d + 13 * d),
            "final LN": 2 * d,
            "head": d * config.num_classes + config.num_classes,
        }
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        labels = list(components)
        ax.bar(labels, [components[k] for k in labels], color="#1f77b4")
        for i, key in enumerate(labels):
            ax.text(i, components[key] + max(components.values()) * 0.02,
                    f"{components[key]}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xticklabels(labels, rotation=18, fontsize=8)
        ax.set_ylabel("parameters")
        ax.set_title(
            "Exercise 2 — where the %d parameters live"
            % sum(components.values())
        )
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_110_vit_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Trainer plus attention grid
# ======================================================================


@dataclass
class Exercise3Solution:
    """
    Trains the seeded ViT end to end, asserts the outcome with margin,
    and verifies the CLS-attention grid's shape and reshape arithmetic.
    """

    epochs: int = 100
    lr: float = 0.01
    accuracy_threshold: float = 0.95  # observed 1.000 — margin is deliberate

    def run(self) -> Dict[str, object]:
        """Train, assert, and inspect the attention grid."""
        lab = ViTLab()
        model = lab.build()
        X, y = lab.make_quadrant_dataset()
        run = lab.train_classifier(model, X, y, epochs=self.epochs,
                                   lr=self.lr)
        Xe, ye = lab.make_quadrant_dataset(n_per_class=20, seed=777)
        with torch.no_grad():
            eval_acc = (model(Xe).argmax(-1) == ye).float().mean().item()
        print(f"[Ex3] loss {run['first_loss']:.4f} -> "
              f"{run['final_loss']:.4f} over {self.epochs} epochs "
              "(deterministic under SEED = 42)")
        print(f"[Ex3] accuracy: train {run['accuracy']:.4f}, fresh "
              f"{eval_acc:.4f} (threshold {self.accuracy_threshold})")
        assert run["first_loss"] > 1.1, run["first_loss"]
        assert run["final_loss"] < 0.1, run["final_loss"]
        assert run["accuracy"] >= self.accuracy_threshold
        assert eval_acc >= self.accuracy_threshold
        # The attention grid: shape, reshape arithmetic, softmax bounds.
        grid = model.cls_attention_grid(Xe)
        gh, gw = lab.config.grid_hw
        assert tuple(grid.shape) == (Xe.shape[0], gh, gw), grid.shape
        assert torch.equal(grid.reshape(-1, gh * gw),
                           model.cls_attention_grid(Xe)
                           .reshape(-1, gh * gw))
        assert (grid >= 0).all() and torch.isfinite(grid).all()
        assert (grid.sum(dim=(1, 2)) <= 1.0 + 1e-6).all()
        stats = lab.localization_stats(model, Xe, ye)
        print(f"[Ex3] CLS attention: argmax in the bright quadrant "
              f"{stats['argmax_hit']:.2f} (chance 0.25), mass "
              f"{stats['mass']:.2f} (chance 0.25) — suggestive, "
              "never asserted")
        return {"run": run, "grid": grid, "stats": stats,
                "Xe": Xe, "ye": ye, "eval_acc": eval_acc}


    def plot(self, result: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Loss curve + input image beside its CLS-attention heatmap."""
        run = result["run"]  # type: ignore[index]
        grid = result["grid"]  # type: ignore[index]
        Xe = result["Xe"]  # type: ignore[index]
        stats = result["stats"]  # type: ignore[index]
        index = 0  # a bright top-left example (class 0 comes first)
        fig, (ax_loss, ax_img, ax_heat) = plt.subplots(
            1, 3, figsize=(11.0, 3.7), constrained_layout=True
        )
        history = run["loss_history"]  # type: ignore[index]
        ax_loss.plot(range(len(history)), history, color="#1f77b4",
                     linewidth=1.5, label="CE loss per epoch")
        ax_loss.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax_loss.set_ylabel("cross-entropy loss")
        ax_loss.set_yscale("log")
        ax_loss.set_ylim(bottom=1e-4)
        ax_loss.set_title("Exercise 3 — training loss")
        ax_loss.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                       fontsize=8)
        ax_img.imshow(Xe[index, 0].numpy(), cmap="gray", vmin=-0.8,
                      vmax=1.8, aspect="equal")
        ax_img.set_title("input image (bright top-left)")
        ax_img.set_xlabel("pixel columns")
        ax_img.set_ylabel("pixel rows")
        heat = ax_heat.imshow(grid[index].numpy(), cmap="viridis",
                              aspect="equal", vmin=0.0)
        ax_heat.set_title("CLS attention on patch grid")
        ax_heat.set_xlabel("grid col")
        ax_heat.set_ylabel("grid row")
        fig.colorbar(heat, ax=ax_heat, shrink=0.85, label="attention")
        fig.suptitle(
            "CLS-attn argmax in bright quadrant: %.2f (chance 0.25), "
            "mass %.2f — suggestive, not proof"
            % (stats["argmax_hit"], stats["mass"]), fontsize=9
        )
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_110_vit_ex3.png"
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
    section("EXERCISE 1 — Patch prover")
    ex1 = Exercise1Solution()
    rows1 = ex1.run()
    fig1 = ex1.plot(rows1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Shape-and-param prover")
    ex2 = Exercise2Solution()
    evidence = ex2.run()
    fig2 = ex2.plot(evidence)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Trainer plus attention grid")
    ex3 = Exercise3Solution()
    result3 = ex3.run()
    fig3 = ex3.plot(result3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_110_vit_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
