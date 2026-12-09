"""
====================================================================
 Module Card 103 — Exercise Solutions: Building a Multi-Head
 Attention module from scratch
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 103 (card_103_multi_head_attention_module.py). It imports
the core class MultiHeadAttentionLab, SEED, FIGURES_DIR and section()
from the module — never copy-pasting them — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Equivalence prover: copy the lab's hand-made weights
into nn.MultiheadAttention and assert allclose outputs for
self-attention AND cross-attention.

Exercise 2 — Single-head prover: show that h=1 degenerates to the
plain scaled dot-product attention of card 101 —
softmax(Q K^T / sqrt(d_k)) V followed by W_O.

Exercise 3 — Weights prover: assert in_proj_weight has shape
(3*d_model, d_model), that its three row blocks equal W_Q, W_K, W_V,
and that average_attn_weights=False yields (B, h, L, L) maps whose
rows sum to 1.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic, self-generated (CC0 — no license
restrictions) and deterministic: query, key and value tensors are
drawn from torch.randn with a torch.Generator seeded with the fixed
SEED = 42 imported from the module, and the projection weights come
from MultiHeadAttentionLab.make_weights(). No dataset name, URL, or
license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (nn.MultiheadAttention is the reference under test)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the seed, the figures directory and the section()
  header helper all come from the module via import; each prover
  reuses MultiHeadAttentionLab rather than re-implementing attention.
- Dataclasses: every exercise is a @dataclass with its own small
  configuration, trivially instantiable and inspectable.
- Determinism everywhere: every input tensor uses a seeded local
  generator, so every asserted allclose is stable across machines
  and runs; there are no stochastic values in this file.
- Assertions as deliverables: each run() ends in hard asserts over
  the exact numbers it prints, so a clean exit is a proof, not a
  hope.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: manual and library outputs agree for self-attention
  (q, k, v from x) and cross-attention (q from x, k/v from y) with
  max abs diff below 1e-5 — on this build exactly 0.0 at dropout 0;
  the attention maps agree too. Figure
  figures/fig_card_103_multi_head_attention_ex1.png is written and
  non-blank.
- Exercise 2: the h=1 lab output equals the inline plain formula
  softmax(Q K^T / sqrt(d_model)) V @ W_O with max abs diff below
  1e-5 (about 4e-7 in float32), and the library's h=1 output equals
  the same formula. Figure
  figures/fig_card_103_multi_head_attention_ex2.png is written.
- Exercise 3: in_proj_weight.shape == (3*d_model, d_model); the row
  blocks equal W_Q, W_K, W_V exactly; average_attn_weights=False
  returns (B, h, L, L) maps with every row summing to 1 (within
  1e-5); the averaged call equals the per-head mean. Figure
  figures/fig_card_103_multi_head_attention_ex3.png is written.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_103_multi_head_attention_solutions.py

Writes figures/fig_card_103_multi_head_attention_ex1.png, _ex2.png
and _ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating (DRY).
from card_103_multi_head_attention_module import (
    FIGURES_DIR,
    SEED,
    MultiHeadAttentionLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Equivalence prover (manual MHA == nn.MultiheadAttention)
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the manual implementation equals nn.MultiheadAttention with
    copied weights, in self-attention AND cross-attention mode.
    """

    d_model: int = 16
    num_heads: int = 4

    def run(self) -> Dict[str, object]:
        """Assert the equivalence in both modes; return the report."""
        lab = MultiHeadAttentionLab(d_model=self.d_model,
                                    num_heads=self.num_heads)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 5, self.d_model), generator=generator)
        y = torch.randn((2, 7, self.d_model), generator=generator)
        self_report = lab.match_reference(x)
        cross_report = lab.match_reference(x, context=y)
        for label, report in (("self", self_report), ("cross", cross_report)):
            print(f"[Ex1] {label:<5}: output allclose="
                  f"{report['output_allclose']} (max diff "
                  f"{report['output_max_abs_diff']:.2e}) | maps allclose="
                  f"{report['attn_allclose']} (max diff "
                  f"{report['attn_max_abs_diff']:.2e})")
        assert self_report["output_allclose"] and self_report["attn_allclose"]
        assert cross_report["output_allclose"] and cross_report["attn_allclose"]
        assert self_report["output_max_abs_diff"] < 1e-5
        assert cross_report["output_max_abs_diff"] < 1e-5
        assert cross_report["ref_attn_shape"] == (2, self.num_heads, 5, 7), \
            "cross maps must be (B, h, L_q, L_kv)"
        return {"self": self_report, "cross": cross_report}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Bar chart of the max diffs plus one per-head map."""
        lab = MultiHeadAttentionLab(d_model=self.d_model,
                                    num_heads=self.num_heads)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 5, self.d_model), generator=generator)
        weights = lab.make_weights()
        out, attn = lab.forward(x, weights=weights)
        module = lab.reference_module(weights=weights)
        module.eval()
        ref_out, ref_attn = module(x, x, x, need_weights=True,
                                   average_attn_weights=False)
        fig, (ax_bar, ax_map) = plt.subplots(
            1, 2, figsize=(10.5, 4.0), constrained_layout=True
        )
        diffs = [
            float((out - ref_out).abs().max()),
            float((attn - ref_attn).abs().max()),
        ]
        bars = ax_bar.bar(["output\n(self-attn)", "attn maps\n(self-attn)"],
                         diffs, color=["#4C72B0", "#55A868"])
        for bar, value in zip(bars, diffs):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{value:.1e}", ha="center", va="bottom", fontsize=9)
        ax_bar.axhline(1e-5, color="#C44E52", linestyle="--",
                       label="allclose tolerance 1e-5")
        ax_bar.set_ylabel("max |manual - nn.MultiheadAttention|")
        ax_bar.set_title("Exercise 1 — manual equals the library")
        ax_bar.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                      fontsize=8)
        image = ax_map.imshow(attn[0, 0].detach().numpy(), cmap="viridis",
                              vmin=0.0, vmax=1.0)
        ax_map.set_title("head 1 attention map (batch 0)")
        ax_map.set_xlabel("key position")
        ax_map.set_ylabel("query position")
        fig.colorbar(image, ax=ax_map, shrink=0.85, label="attention weight")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_103_multi_head_attention_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Single-head prover (h=1 == plain scaled dot-product)
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove that one head degenerates to card 101's plain formula:
    softmax(Q K^T / sqrt(d_k)) V followed by the output projection.
    """

    d_model: int = 8

    def run(self) -> Dict[str, object]:
        """Assert h=1 equals the plain formula, in lab and library."""
        report = MultiHeadAttentionLab(
            d_model=self.d_model, num_heads=4
        ).single_head_equivalence()
        print(f"[Ex2] h=1 lab vs plain formula : allclose="
              f"{report['lab_vs_plain_allclose']} (max diff "
              f"{report['lab_vs_plain_max_abs_diff']:.2e})")
        print(f"[Ex2] h=1 nn  vs plain formula : allclose="
              f"{report['library_vs_plain_allclose']} (max diff "
              f"{report['library_vs_plain_max_abs_diff']:.2e})")
        assert report["lab_vs_plain_allclose"], "lab h=1 != plain formula"
        assert report["library_vs_plain_allclose"], "nn h=1 != plain formula"
        assert report["lab_vs_plain_max_abs_diff"] < 1e-5
        assert report["library_vs_plain_max_abs_diff"] < 1e-5
        assert report["attn_shape"] == (2, 1, 5, 5), \
            "h=1 must return exactly one head of maps"
        return report

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The single-head map and the (tiny) difference matrix."""
        lab = MultiHeadAttentionLab(d_model=self.d_model, num_heads=1)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 5, self.d_model), generator=generator)
        weights = lab.make_weights()
        out, attn = lab.forward(x, weights=weights)
        q = F.linear(x, weights["W_q"], weights["b_q"])
        k = F.linear(x, weights["W_k"], weights["b_k"])
        v = F.linear(x, weights["W_v"], weights["b_v"])
        scale = 1.0 / math.sqrt(lab.d_k)  # d_k == d_model when h == 1
        plain_attn = (q @ k.transpose(-1, -2) * scale).softmax(dim=-1)
        plain = F.linear(plain_attn @ v, weights["W_o"], weights["b_o"])
        # Per-token max abs diff: (B, L) — the two batches as lines.
        per_token_diff = (out - plain).abs().amax(dim=-1).detach().numpy()
        fig, (ax_map, ax_diff) = plt.subplots(
            1, 2, figsize=(10.5, 4.0), constrained_layout=True
        )
        image = ax_map.imshow(plain_attn[0].detach().numpy(), cmap="viridis",
                              vmin=0.0, vmax=1.0)
        ax_map.set_title("h=1 attention map (plain formula, batch 0)")
        ax_map.set_xlabel("key position")
        ax_map.set_ylabel("query position")
        fig.colorbar(image, ax=ax_map, shrink=0.85, label="attention weight")
        tokens = range(1, per_token_diff.shape[1] + 1)
        for batch in range(per_token_diff.shape[0]):
            ax_diff.plot(tokens, per_token_diff[batch], marker="o",
                         label=f"batch {batch}")
        ax_diff.axhline(1e-5, color="#C44E52", linestyle="--",
                        label="allclose tolerance 1e-5")
        ax_diff.set_yscale("log")
        ax_diff.set_xlabel("token position")
        ax_diff.set_ylabel("max |lab - plain| (log scale)")
        ax_diff.set_title("h=1: difference vs the plain formula")
        # Legend kept outside the plot area so the lines are never covered.
        ax_diff.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                       fontsize=8, ncol=3)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_103_multi_head_attention_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Weights prover (packing semantics + per-head maps)
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Prove the in_proj_weight packing semantics and the per-head map
    contract: (3*d_model, d_model) rows [0:d]=W_Q, [d:2d]=W_K,
    [2d:3d]=W_V; average_attn_weights=False -> (B, h, L, L) rows
    summing to 1; the averaged call equals the head mean.
    """

    d_model: int = 16
    num_heads: int = 4

    def run(self) -> Dict[str, object]:
        """Assert the packing and the map contract; return the evidence."""
        lab = MultiHeadAttentionLab(d_model=self.d_model,
                                    num_heads=self.num_heads)
        weights = lab.make_weights()
        module = lab.reference_module(weights=weights)
        d = self.d_model
        packed = module.in_proj_weight.detach()
        # --- shape + slicing semantics (exact: copy_ preserves values) ----
        assert tuple(packed.shape) == (3 * d, d), \
            f"in_proj_weight must be (3*d_model, d_model), got {tuple(packed.shape)}"
        assert torch.equal(packed[:d], weights["W_q"]), \
            "rows [0:d_model] must be W_Q"
        assert torch.equal(packed[d:2 * d], weights["W_k"]), \
            "rows [d_model:2*d_model] must be W_K"
        assert torch.equal(packed[2 * d:], weights["W_v"]), \
            "rows [2*d_model:3*d_model] must be W_V"
        assert torch.equal(module.out_proj.weight.detach(), weights["W_o"])
        print(f"[Ex3] in_proj_weight {tuple(packed.shape)}: W_Q rows "
              f"[0:{d}], W_K rows [{d}:{2 * d}], W_V rows [{2 * d}:{3 * d}]")
        print(f"[Ex3] out_proj.weight {tuple(module.out_proj.weight.shape)} "
              f"== W_O (exact)")
        # --- the per-head map contract --------------------------------------
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 5, self.d_model), generator=generator)
        module.eval()
        _, per_head = module(x, x, x, need_weights=True,
                             average_attn_weights=False)
        assert tuple(per_head.shape) == (2, self.num_heads, 5, 5), \
            f"average_attn_weights=False must give (B, h, L, L), got {tuple(per_head.shape)}"
        row_sums = per_head.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), \
            "every attention row must sum to 1"
        print(f"[Ex3] average_attn_weights=False -> {tuple(per_head.shape)}; "
              f"max |row sum - 1| = "
              f"{float((row_sums - 1).abs().max()):.1e}")
        # --- the averaged call is the head mean ------------------------------
        _, averaged = module(x, x, x, need_weights=True,
                             average_attn_weights=True)
        assert tuple(averaged.shape) == (2, 5, 5)
        assert torch.allclose(averaged, per_head.mean(dim=1), atol=1e-6), \
            "average_attn_weights=True must equal the head mean"
        print(f"[Ex3] average_attn_weights=True -> {tuple(averaged.shape)} "
              "== mean over heads")
        return {
            "packed_shape": tuple(packed.shape),
            "per_head_shape": tuple(per_head.shape),
            "row_sum_gap": float((row_sums - 1).abs().max()),
            "averaged_is_mean": True,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The four per-head maps plus what averaging hides."""
        lab = MultiHeadAttentionLab(d_model=self.d_model,
                                    num_heads=self.num_heads)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 5, self.d_model), generator=generator)
        module = lab.reference_module()
        module.eval()
        _, per_head = module(x, x, x, need_weights=True,
                             average_attn_weights=False)
        averaged = per_head.mean(dim=1)
        fig, axes = plt.subplots(
            1, self.num_heads + 1, figsize=(12.5, 3.4),
            constrained_layout=True
        )
        for head in range(self.num_heads):
            image = axes[head].imshow(per_head[0, head].detach().numpy(),
                                      cmap="viridis", vmin=0.0, vmax=1.0)
            axes[head].set_title(f"head {head + 1}", fontsize=9)
            axes[head].set_xlabel("key position", fontsize=8)
            axes[head].set_ylabel("query position", fontsize=8)
            axes[head].tick_params(labelsize=7)
        axes[-1].imshow(averaged[0].detach().numpy(), cmap="viridis",
                        vmin=0.0, vmax=1.0)
        axes[-1].set_title("average_attn_weights=True\n(the head mean)",
                           fontsize=9)
        axes[-1].set_xlabel("key position", fontsize=8)
        axes[-1].set_ylabel("query position", fontsize=8)
        axes[-1].tick_params(labelsize=7)
        fig.colorbar(image, ax=axes.tolist(), shrink=0.8, pad=0.02,
                      label="attention weight")
        fig.suptitle(
            "Exercise 3 — per-head maps (B, h, L, L) vs the head-averaged "
            "summary", fontsize=10
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_103_multi_head_attention_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and verify the figures."""
    section("EXERCISE 1 — Equivalence prover (manual == nn.MultiheadAttention)")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Single-head prover (h=1 == plain scaled dot-product)")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Weights prover (packing semantics + map contract)")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("three exercise figures written under build/figures/")


if __name__ == "__main__":
    main()
