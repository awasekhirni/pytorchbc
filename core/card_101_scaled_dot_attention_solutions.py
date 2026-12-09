"""
====================================================================
 Module Card 101 — Exercise Solutions: Scaled Dot-Product Attention
 from scratch
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 101 (card_101_scaled_dot_attention_module.py). It imports
the core class AttentionLab plus SEED and FIGURES_DIR from the module
— never copy-pasting them — so the learning module stays the single
source of truth for the formula (DRY).

Exercise 1 — Formula prover: assert the manual forward equals
torch.nn.functional.scaled_dot_product_attention on unbatched,
batched, and batched multi-head shapes.

Exercise 2 — Mask prover: assert an additive -inf upper-triangular
mask reproduces is_causal=True when L equals S, and that a padding
mask drives the masked columns' weights to essentially zero.

Exercise 3 — Scale prover: measure the mean absolute dot product for
head sizes 4, 64, 256, and 1024 and assert the ratio to sqrt(d_k)
stays inside the verified band [0.70, 0.90].

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic, self-generated (CC0, no license
restrictions) from standard-normal draws through torch.Generator
objects seeded with the fixed SEED = 42 imported from the module;
the generation code lives in this file, so every number is
reproducible bit for bit on every run.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; the reference call is
  torch.nn.functional.scaled_dot_product_attention)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: AttentionLab, SEED, and FIGURES_DIR come from the module via
  import; each prover exists exactly once in this file.
- Dataclasses: every exercise is a @dataclass with a documented
  run() (asserting its deterministic outcomes) and a separate
  plot() — computation and figures never mix.
- Determinism where possible: every random draw goes through a
  seeded generator, so the assertions have generous margin and still
  hold bit for bit; nothing stochastic is asserted anywhere.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for shapes (6, 8), (2, 6, 8), and (2, 3, 6, 8) the
  manual output matches the fused reference with max differences of
  order 1e-16 (asserted allclose); the figure
  fig_card_101_scaled_dot_attention_ex1.png is saved, non-blank.
- Exercise 2: the additive mask equals is_causal=True for square
  sequences (asserted allclose), the boolean keep-mask equals the
  additive one (asserted), and every padded column's weight is below
  1e-12 (asserted); the figure
  fig_card_101_scaled_dot_attention_ex2.png is saved, non-blank.
- Exercise 3: the four measured ratios land inside (0.70, 0.90)
  (asserted, measured 0.75 / 0.81 / 0.77 / 0.74 on this build); the
  figure fig_card_101_scaled_dot_attention_ex3.png is saved,
  non-blank, with the band drawn.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_101_scaled_dot_attention_solutions.py

Saves figures/fig_card_101_scaled_dot_attention_ex1.png, _ex2.png,
and _ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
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
# the seed, and the figures directory — importing beats duplicating.
from card_101_scaled_dot_attention_module import (
    FIGURES_DIR,
    SEED,
    GROWTH_RATIO_BAND,
    AttentionLab,
    section,
)


def _qkv(
    shape: Tuple[int, ...], seed: int = SEED
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic standard-normal Q, K, V of one shared shape."""
    generator = torch.Generator().manual_seed(seed)
    Q = torch.randn(*shape, generator=generator, dtype=torch.float64)
    K = torch.randn(*shape, generator=generator, dtype=torch.float64)
    V = torch.randn(*shape, generator=generator, dtype=torch.float64)
    return Q, K, V


# ======================================================================
# EXERCISE 1 — Formula prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Manual attention versus torch's fused kernel, shape by shape.

    run() proves the formula: for unbatched (L, d), batched
    (B, L, d), and batched multi-head (B, H, L, d) inputs the manual
    forward equals F.scaled_dot_product_attention to float64
    precision. plot() saves the proof as a figure.
    """

    shapes: Tuple[Tuple[int, ...], ...] = ((6, 8), (2, 6, 8), (2, 3, 6, 8))

    def run(self) -> Dict[str, float]:
        """Assert manual == fused for every shape; return max diffs."""
        lab = AttentionLab()
        diffs: Dict[str, float] = {}
        for shape in self.shapes:
            Q, K, V = _qkv(shape)
            out_manual, weights = lab.forward(Q, K, V)
            out_fused = lab.reference(Q, K, V)
            diffs[str(shape)] = float((out_manual - out_fused).abs().max().item())
            assert out_manual.shape == V.shape, "output must be shaped like V"
            assert weights.shape == Q.shape[:-2] + (Q.shape[-2], K.shape[-2])
            assert torch.allclose(out_manual, out_fused, rtol=1e-10, atol=1e-12)
            assert torch.allclose(weights.sum(dim=-1),
                                  torch.ones_like(weights.sum(dim=-1)))
            print(f"[Ex1] shape {str(shape):<14} max |manual - SDPA| = "
                  f"{diffs[str(shape)]:.2e}  -> allclose")
        return diffs

    def plot(self, diffs: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Save the proof figure: one weights heatmap + per-shape diffs."""
        lab = AttentionLab()
        Q, K, V = _qkv(self.shapes[-1])
        _, weights = lab.forward(Q, K, V)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
        image = axes[0].imshow(weights[0, 0].numpy(), cmap="YlOrRd",
                               vmin=0.0, vmax=1.0, aspect="auto")
        axes[0].set_title("Ex1 — manual attention weights (B, H, L, S)")
        axes[0].set_xlabel("keys (S)")
        axes[0].set_ylabel("queries (L)")
        fig.colorbar(image, ax=axes[0], shrink=0.85, label="weight")
        labels = [s.replace(" ", "") for s in diffs]
        values = [max(v, 1e-19) for v in diffs.values()]
        bars = axes[1].bar(labels, values, color="#1f77b4")
        axes[1].set_yscale("log")
        axes[1].set_ylim(1e-18, 1e-12)
        axes[1].set_ylabel("max |manual - SDPA| (log scale)")
        axes[1].set_xlabel("input shape (L, d) / (B, L, d) / (B, H, L, d)")
        axes[1].set_title("Ex1 — agreement with the fused kernel")
        for bar, value in zip(bars, values):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value * 2,
                         f"{value:.0e}", ha="center", va="bottom", fontsize=8)
        axes[1].axhline(1e-12, color="#c62828", linestyle="--", linewidth=1.2)
        axes[1].text(0.02, 0.92, "dashed line: allclose tolerance floor",
                     transform=axes[1].transAxes, fontsize=8, va="top",
                     color="#c62828")
        fig.suptitle("Exercise 1 — formula prover")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_101_scaled_dot_attention_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Mask prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Two mask families, both proven against the built-in flags.

    run() asserts (a) the additive -inf upper-triangular mask equals
    is_causal=True when L == S, and (b) a padding mask leaves every
    masked column with weight below 1e-12. plot() shows both masks'
    weight matrices.
    """

    seq_len: int = 6
    valid_len: int = 3

    def run(self) -> Dict[str, float]:
        """Prove both masks; return summary numbers for the figure."""
        lab = AttentionLab()
        n = self.seq_len
        Q, K, V = _qkv((2, 2, n, 4))
        additive = lab.causal_mask(n, n)
        boolean_keep = torch.tril(torch.ones(n, n, dtype=torch.bool))
        out_additive, weights_causal = lab.forward(Q, K, V, attn_mask=additive)
        out_flag = lab.reference(Q, K, V, is_causal=True)
        out_boolean, _ = lab.forward(Q, K, V, attn_mask=boolean_keep)
        assert torch.allclose(out_additive, out_flag), (
            "additive -inf mask must reproduce is_causal=True when L == S"
        )
        assert torch.allclose(out_boolean, out_additive), (
            "boolean keep-mask must reproduce the additive mask"
        )
        pad = lab.padding_mask(n, self.valid_len)
        _, weights_padded = lab.forward(Q, K, V, attn_mask=pad)
        masked_max = float(weights_padded[..., :, self.valid_len:].max().item())
        assert masked_max < 1e-12, "masked columns must get ~zero weight"
        assert torch.allclose(weights_causal.sum(dim=-1),
                              torch.ones_like(weights_causal.sum(dim=-1)))
        print(f"[Ex2] additive -inf == is_causal=True (allclose, L = S = {n})")
        print(f"[Ex2] boolean keep-mask == additive mask (allclose)")
        print(f"[Ex2] padded columns max weight = {masked_max:.1e} < 1e-12")
        return {
            "causal_max_weight": float(weights_causal.max().item()),
            "masked_max_weight": masked_max,
        }

    def plot(self, summary: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Save the two weight heatmaps (causal and padding)."""
        lab = AttentionLab()
        n = self.seq_len
        Q, K, V = _qkv((1, 1, n, 4))
        _, weights_causal = lab.forward(Q, K, V, is_causal=True)
        pad = lab.padding_mask(n, self.valid_len)
        _, weights_padded = lab.forward(Q, K, V, attn_mask=pad)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
        for ax, weights, title in (
            (axes[0], weights_causal[0, 0], "causal (-inf above diagonal)"),
            (axes[1], weights_padded[0, 0],
             f"padding (last {n - self.valid_len} keys banned)"),
        ):
            image = ax.imshow(weights.numpy(), cmap="YlOrRd", vmin=0.0,
                              vmax=1.0, aspect="auto")
            ax.set_title(f"Ex2 — {title}")
            ax.set_xlabel("keys (S)")
            ax.set_ylabel("queries (L)")
            fig.colorbar(image, ax=ax, shrink=0.85, label="weight")
        fig.suptitle("Exercise 2 — mask prover: banned positions get zero weight")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_101_scaled_dot_attention_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Scale prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    The sqrt(d_k) growth story, measured and asserted.

    run() measures mean |Q.K| for d_k in {4, 64, 256, 1024} and
    asserts every ratio mean|dot| / sqrt(d_k) stays inside the
    verified band [0.70, 0.90]. plot() draws the ratios with the
    band, plus the unscaled-softmax saturation measurement.
    """

    d_ks: Tuple[int, ...] = (4, 64, 256, 1024)

    def run(self) -> List[Dict[str, float]]:
        """Measure the growth table and assert the band."""
        rows = AttentionLab.dot_magnitude_stats(d_ks=self.d_ks, pairs=512)
        lo, hi = GROWTH_RATIO_BAND
        for row in rows:
            assert lo < row["ratio"] < hi, (
                f"ratio {row['ratio']:.3f} outside band {GROWTH_RATIO_BAND}"
            )
            print(f"[Ex3] d_k={int(row['d_k']):5d}  mean|dot|="
                  f"{row['mean_abs_dot']:7.3f}  sqrt(d_k)={row['sqrt_dk']:7.3f}"
                  f"  ratio={row['ratio']:.3f}")
        saturation = AttentionLab.saturation_stats(d_k=1024, n_keys=64)
        assert saturation["unscaled_max"] > 0.9
        assert saturation["scaled_max"] < 0.25
        print(f"[Ex3] d_k=1024 softmax: unscaled max weight "
              f"{saturation['unscaled_max']:.3f} vs scaled "
              f"{saturation['scaled_max']:.3f}")
        return rows

    def plot(self, rows: List[Dict[str, float]],
             save_to: Optional[Path] = None) -> Path:
        """Save the ratio/band figure plus the saturation bars."""
        saturation = AttentionLab.saturation_stats(d_k=1024, n_keys=64)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
        d_ks = [int(row["d_k"]) for row in rows]
        ratios = [row["ratio"] for row in rows]
        bars = axes[0].bar([str(d) for d in d_ks], ratios, color="#1f77b4")
        lo, hi = GROWTH_RATIO_BAND
        axes[0].axhline(lo, color="#c62828", linestyle="--", linewidth=1.2,
                        label=f"verified band low ({lo:.2f})")
        axes[0].axhline(hi, color="#c62828", linestyle="--", linewidth=1.2,
                        label=f"verified band high ({hi:.2f})")
        for bar, ratio in zip(bars, ratios):
            axes[0].text(bar.get_x() + bar.get_width() / 2, ratio + 0.01,
                         f"{ratio:.2f}", ha="center", va="bottom", fontsize=8)
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_xlabel("head size d_k")
        axes[0].set_ylabel("mean |Q.K| / sqrt(d_k)")
        axes[0].set_title("Ex3 — dot growth ratio stays in the band")
        # Legend outside the axes so the bars are never covered.
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       ncol=2, fontsize=8)
        sat_bars = axes[1].bar(
            ["unscaled\n(no 1/sqrt(d_k))", "scaled\n(by 1/sqrt(d_k))"],
            [saturation["unscaled_max"], saturation["scaled_max"]],
            color=["#c62828", "#2e7d32"],
        )
        for bar, value in zip(sat_bars,
                              (saturation["unscaled_max"],
                               saturation["scaled_max"])):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.02,
                         f"{value:.2f}", ha="center", va="bottom", fontsize=9)
        axes[1].set_ylim(0.0, 1.15)
        axes[1].set_ylabel("largest softmax weight (mean over rows)")
        axes[1].set_title("Ex3 — d_k=1024: scaling prevents saturation")
        fig.suptitle("Exercise 3 — scale prover")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_101_scaled_dot_attention_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions, each with its own plot and checks."""
    section("EXERCISE 1 — Formula prover")
    ex1 = Exercise1Solution()
    diffs = ex1.run()
    fig1 = ex1.plot(diffs)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Mask prover")
    ex2 = Exercise2Solution()
    summary = ex2.run()
    fig2 = ex2.plot(summary)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Scale prover")
    ex3 = Exercise3Solution()
    rows = ex3.run()
    fig3 = ex3.plot(rows)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("all three exercise solutions passed their assertions")


if __name__ == "__main__":
    main()
