"""
====================================================================
 Module Card 124 — Exercise Solutions: LoRA (Low-Rank Adaptation)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 124 (card_124_lora_module.py). It imports the core classes,
SEED, FIGURES_DIR, and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — savings prover: verify the trainable budget with torch's
own count (r=4 on a 512-by-512 layer: 4,096 against 262,144) and
assert the init equivalence (Delta W = 0 at start).

Exercise 2 — merge prover: assert that a plain nn.Linear built with
weight W + (alpha/r) B @ A produces the same output as the wrapper
(allclose), and that unmerge restores the original weight.

Exercise 3 — trainer: train the LoRA adapter on the drifted task,
assert the loss drops below a margin verified empirically, and assert
the frozen-only baseline stays bit-identical.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module — the 'pretrained'
layer and its drifted task come from LoRALab.pretrained_task(), the
merge proof uses a small seeded 8-by-8 base with a deterministic
nonzero adapter state, and every number is reproducible on every run.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch card (validated on
  2.15.0+cpu)
- matplotlib >= 3.5 — the exercise figures
- numpy >= 1.24 — the rank-sweep arrays in the Exercise 1 figure
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: LoRALinear, LoRALab, SEED and section() come from the module
  via import; each solution reuses the lab instead of re-implementing
  the wrapper.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Deterministic branches asserted: every proof ends with the
  assertions that make it; the one numerically loose comparison
  (merged vs wrapper outputs) uses atol=1e-5 because (W + Delta) x
  and W x + Delta x differ by float32 rounding — the tolerance is
  stated, not hidden.
- Fail fast: Exercise 1 re-derives every count from torch's own
  parameter walk before asserting anything.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints the budget table — adapter 4,096 trainable
  values against 262,144 for full fine-tuning at r=4 on a
  512-by-512 layer, both counted by torch itself — and the init
  equivalence (allclose, max difference 0.0, Delta W exactly zero);
  saves figures/fig_card_124_lora_ex1.png with the rank sweep and the
  full fine-tuning crossover at rank 256.
- Exercise 2: the merged plain linear's output matches the wrapper's
  (allclose, observed max abs difference below 1e-6) and unmerge
  restores the original weight (observed max abs difference below
  1e-6); saves figures/fig_card_124_lora_ex2.png with the
  merged-vs-wrapper scatter on the diagonal.
- Exercise 3: the frozen-only baseline stays bit-identical at about
  2.8016 across all 400 steps (asserted first == last); the LoRA
  adapter falls from the same 2.8016 to about 0.87 (asserted below
  1.4 and below 0.7 times the frozen final); saves
  figures/fig_card_124_lora_ex3.png with both loss curves.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_124_lora_solutions.py

Saves figures/fig_card_124_lora_ex1.png, figures/fig_card_124_lora_ex2.png
and figures/fig_card_124_lora_ex3.png (Agg backend — headless-safe,
nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# The module file is the single source of truth for the core classes,
# the seed, and the figures directory (DRY).
from card_124_lora_module import (
    FIGURES_DIR,
    SEED,
    LoRALab,
    LoRALinear,
    section,
)


# ======================================================================
# EXERCISE 1 — savings prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the budget law and the identity init, both with torch's own
    accounting.
    """

    d: int = 512
    r_headline: int = 4

    def run(self) -> Dict[str, object]:
        """
        Count trainable and full values for a real d-by-d layer and
        assert the law, then prove the adapter starts as identity.
        """
        lab = LoRALab()
        report = lab.param_savings(d=self.d, r_headline=self.r_headline)
        # The budget law, from torch's own parameter walk.
        assert report["full"] == self.d * self.d == 262144
        assert report["headline_trainable"] == (
            self.r_headline * (self.d + self.d)
        ) == 4096
        assert report["crossover_rank"] == self.d // 2 == 256
        for r, n in report["sweep"]:
            assert n == r * (self.d + self.d), "budget law broken"

        # The identity init: day one changes nothing.
        init = lab.init_equivalence(d=8, r=4)
        assert init["allclose"] and init["delta_zero"]
        assert init["max_diff"] == 0.0, "B=0 must add exactly nothing"

        print(f"[Ex1] r={self.r_headline} on {self.d}x{self.d}: adapter "
              f"trainable {report['headline_trainable']:,} vs full "
              f"{report['full']:,} (torch's own count)")
        print(f"[Ex1] sweep crosses the full line at rank "
              f"{report['crossover_rank']}")
        print(f"[Ex1] init equivalence: allclose {init['allclose']}, "
              f"max diff {init['max_diff']:.1e}, Delta W exactly zero: "
              f"{init['delta_zero']}")
        return report

    def plot(self, report: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """The rank sweep with the full fine-tuning crossover."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        sweep = report["sweep"]
        ranks = np.array([r for r, _ in sweep])
        params = np.array([n for _, n in sweep])
        ax.plot(ranks, params, color="#1565c0", marker="o", markersize=4,
                linewidth=1.6, label="LoRA trainable: r*(d_in+d_out)")
        full = int(report["full"])
        ax.axhline(full, color="#c62828", linestyle="--", linewidth=1.6,
                   label=f"full fine-tuning: {full:,}")
        crossover = int(report["crossover_rank"])
        ax.plot([crossover], [full], marker="*", markersize=14,
                color="#f9a825", linestyle="none",
                label=f"crossover at r = {crossover}")
        ax.set_yscale("log")
        ax.set_xlabel("rank r (512 x 512 layer)")
        ax.set_ylabel("trainable values (log scale)")
        ax.set_title("Exercise 1 — the trainable budget vs rank")
        ax.grid(True, which="both", alpha=0.25)
        # Legend outside the plot area so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1,
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_124_lora_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — merge prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the merge equivalence and the unmerge restoration, stage by
    stage, on a deterministic nonzero adapter state.
    """

    d: int = 8
    r: int = 2

    def run(self) -> Dict[str, object]:
        """
        Build the wrapper, craft a nonzero adapter, capture the wrapper's
        output BEFORE merging, then assert all three stages.
        """
        torch.manual_seed(SEED)
        pre = nn.Linear(self.d, self.d, bias=False)
        wrapper = LoRALinear(pre, r=self.r, alpha=2.0 * self.r, seed=SEED)
        # A deterministic 'trained' adapter: nonzero A and B.
        gen = torch.Generator().manual_seed(SEED)
        with torch.no_grad():
            wrapper.lora_A.normal_(0.0, 0.5, generator=gen)
            wrapper.lora_B.normal_(0.0, 0.5, generator=gen)
        x = torch.randn(4, self.d,
                        generator=torch.Generator().manual_seed(SEED))
        w_before = pre.weight.detach().clone()
        wrapper_out = wrapper(x).detach().clone()

        # Stage 1: the merged PLAIN linear equals the wrapper.
        plain = wrapper.merged_linear()  # computed BEFORE the merge
        plain_out = plain(x).detach()
        assert torch.allclose(plain_out, wrapper_out, atol=1e-5), (
            "merged plain linear != wrapper"
        )
        # Stage 2: after the in-place merge, the base ALONE equals the
        # wrapper (the bypass is now redundant).
        wrapper.merge()
        assert torch.allclose(pre(x).detach(), wrapper_out, atol=1e-5), (
            "merged base alone != wrapper"
        )
        # Stage 3: unmerge restores the original weight.
        wrapper.unmerge()
        assert torch.allclose(pre.weight, w_before, atol=1e-6), (
            "unmerge must restore the original weight"
        )

        merged_diff = (plain_out - wrapper_out).abs().max().item()
        restore_diff = (pre.weight - w_before).abs().max().item()
        print(f"[Ex2] merged plain linear vs wrapper: max abs diff "
              f"{merged_diff:.1e} (allclose, atol=1e-5)")
        print(f"[Ex2] unmerge restores the original W: max abs diff "
              f"{restore_diff:.1e}")
        return {
            "merged_diff": merged_diff,
            "restore_diff": restore_diff,
            "wrapper_out": wrapper_out,
            "plain_out": plain_out,
        }

    def plot(self, result: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Merged vs wrapper outputs — every point on the diagonal."""
        fig, ax = plt.subplots(figsize=(5.6, 5.0),
                                constrained_layout=True)
        wrapper_out = result["wrapper_out"].flatten().numpy()
        plain_out = result["plain_out"].flatten().numpy()
        ax.scatter(wrapper_out, plain_out, s=42, color="#1565c0",
                   label="output pairs (merged vs wrapper)")
        ax.grid(True, alpha=0.3)
        lo = float(min(wrapper_out.min(), plain_out.min()))
        hi = float(max(wrapper_out.max(), plain_out.max()))
        ax.plot([lo, hi], [lo, hi], color="#c62828", linestyle="--",
                linewidth=1.4, label="perfect agreement (diagonal)")
        ax.set_xlabel("wrapper output y = W x + (alpha/r) B(A x)")
        ax.set_ylabel("merged plain-linear output (W + Delta) x")
        ax.set_title("Exercise 2 — merge is a no-op numerically\n"
                     f"(max abs diff {result['merged_diff']:.1e})")
        # Legend outside the plot area so points are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1,
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_124_lora_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — trainer
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Train the adapter on the drifted task and prove the contrast: the
    frozen baseline cannot move, the adapter recovers most of the gap.
    """

    lab: LoRALab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default lab so the dataclass stays trivially instantiable."""
        if self.lab is None:
            self.lab = LoRALab()

    def run(self) -> Dict[str, object]:
        """Run the training demo and assert every invariant."""
        demo = self.lab.train_demo()
        # The frozen baseline: bit-identical across all steps — nothing
        # trains, so nothing moves.
        assert demo["frozen_first"] == demo["frozen_final"], (
            "frozen baseline must be bit-identical"
        )
        # The adapter starts exactly at the frozen loss (the B=0 trick)
        # and falls with margin (thresholds verified empirically).
        assert demo["lora_first"] == demo["frozen_first"], (
            "LoRA must start exactly at the frozen loss"
        )
        assert demo["lora_final"] < 1.4, "adapter failed to adapt below 1.4"
        assert demo["lora_final"] < 0.7 * demo["frozen_final"], (
            "adapter must beat the frozen baseline with margin"
        )
        assert demo["trainable"] == 8 * (32 + 32) and demo["full"] == 32 * 32
        print(f"[Ex3] frozen-only baseline: {demo['frozen_first']:.4f} -> "
              f"{demo['frozen_final']:.4f} (bit-identical, asserted)")
        print(f"[Ex3] LoRA adapter: {demo['lora_first']:.4f} -> "
              f"{demo['lora_final']:.4f} (asserted below 1.4 and below "
              "0.7x the frozen final)")
        print(f"[Ex3] trainable {demo['trainable']} of {demo['full']} "
              "values on the layer")
        return demo

    def plot(self, demo: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Both loss curves: one flat, one falling."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        steps = range(1, len(demo["frozen_losses"]) + 1)
        ax.grid(True, alpha=0.3)
        ax.fill_between(steps, demo["lora_losses"], color="#2e7d32",
                        alpha=0.12)
        ax.plot(steps, demo["frozen_losses"], color="#c62828",
                linewidth=1.8, linestyle="--",
                label=f"frozen only (flat at {demo['frozen_final']:.2f}, "
                      "asserted)")
        ax.plot(steps, demo["lora_losses"], color="#2e7d32", linewidth=1.8,
                label=f"LoRA r=8 (falls to {demo['lora_final']:.2f}, "
                      "asserted)")
        ax.set_xlabel("SGD step")
        ax.set_ylabel("mean-squared error")
        ax.set_title("Exercise 3 — the frozen baseline cannot move; the "
                     "adapter adapts")
        # Legend outside the plot area so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1,
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_124_lora_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — savings prover")
    ex1 = Exercise1Solution()
    report = ex1.run()
    fig1 = ex1.plot(report)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — merge prover")
    ex2 = Exercise2Solution()
    result = ex2.run()
    fig2 = ex2.plot(result)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — trainer")
    ex3 = Exercise3Solution()
    demo = ex3.run()
    fig3 = ex3.plot(demo)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_124_lora_ex1.png + fig_card_124_lora_ex2.png + "
          "fig_card_124_lora_ex3.png written")


if __name__ == "__main__":
    main()
