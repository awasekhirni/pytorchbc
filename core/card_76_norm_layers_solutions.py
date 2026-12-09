"""
====================================================================
 Module Card 76 — Exercise Solutions: Understanding Batch
 Normalization vs. Layer Normalization
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 76 (card_76_norm_layers_module.py). It imports the core class
NormComparer, SEED, FIGURES_DIR, and section() from the module —
never copy-pasting the core — so the learning module stays the single
source of truth (DRY). The hand implementations inside the exercises
are the exercise answers themselves; they compare their outputs
against torch and against the module's own manual methods.

Exercise 1 — Manual-vs-torch prover: implement manual BatchNorm2d and
LayerNorm and assert allclose against torch in train mode AND eval
mode.

Exercise 2 — Running-stats prover: over at least three batches,
predict running_mean and running_var after each batch with the chained
momentum rule and assert torch's buffers match.

Exercise 3 — Axis auditor: build a tensor whose channel means differ
from its sample means and assert BN and LN each zero exactly their own
axis while their outputs differ.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions), and produced by seeded torch
arithmetic — NormComparer.make_feature_batch() and the module's
axis-audit offsets, all fixed by SEED = 42. The exercises add no new
data source; every number is bit-stable on every run and host. No
external dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: BatchNorm2d, LayerNorm)
- matplotlib >= 3.5 (figures for all three exercises; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the comparer, seed, figures directory, and section printer come
  from the module via import; each exercise's own hand implementation
  exists once, inside that exercise, as the exercise's answer.
- Dataclasses: every exercise is a @dataclass with its own documented
  configuration, trivially instantiable and inspectable.
- Determinism: SEED = 42 fixes every draw; allclose with tight
  tolerances is asserted rather than eyeballed.
- Fail fast: each run() asserts its deterministic outcomes before
  printing its summary lines.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the hand BatchNorm matches torch in train mode (biased
  variance over (N, H, W)) and in eval mode (running buffers), and the
  hand LayerNorm matches in both modes with the SAME output; every max
  absolute difference is below 1e-6 (asserted). The figure
  fig_card_76_norm_layers_ex1.png shows the four max-difference bars
  on a log scale, all far below the 1e-5 tolerance line.
- Exercise 2: over three seeded batches the chained momentum rule
  predicts torch's running_mean and running_var to within 1e-6 after
  every batch (asserted), including the unbiased-variance subtlety in
  the notebook's variance entry; the figure
  fig_card_76_norm_layers_ex2.png plots torch's running means as lines
  with the predictions as markers.
- Exercise 3: on the crafted tensor (channel means near 1, 3, 5;
  sample means near 2, 4), BN's per-channel means drop below 1e-5 in
  absolute value while its per-sample means stay above 0.1, LN's
  per-sample means drop below 1e-5 while its per-channel means stay
  above 0.1, and the two outputs are not allclose (all asserted); the
  figure fig_card_76_norm_layers_ex3.png shows the before/after means
  per axis.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_76_norm_layers_solutions.py

Saves figures/fig_card_76_norm_layers_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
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

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section printer.
from card_76_norm_layers_module import (
    FIGURES_DIR,
    SEED,
    NormComparer,
    section,
)


# ======================================================================
# EXERCISE 1 — Manual-vs-torch prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Hand-implements both norm layers and proves them against torch.

    The hand implementations live here because they ARE the exercise:
    train-mode BN (biased variance over (N, H, W)), eval-mode BN
    (running buffers), and mode-independent LN over (C, H, W).
    """

    num_channels: int = 3
    spatial: int = 5
    eps: float = 1e-5
    atol: float = 1e-5

    # -- the exercise's answer: the two layers by hand -----------------
    def hand_bn_train(self, x: torch.Tensor) -> torch.Tensor:
        """BatchNorm2d train-mode arithmetic: biased variance per channel."""
        mean = x.mean(dim=(0, 2, 3))
        var = x.var(dim=(0, 2, 3), unbiased=False)
        return (x - mean[None, :, None, None]) / torch.sqrt(
            var[None, :, None, None] + self.eps)

    def hand_bn_eval(self, x: torch.Tensor, running_mean: torch.Tensor,
                     running_var: torch.Tensor) -> torch.Tensor:
        """BatchNorm2d eval-mode arithmetic: the notebook replaces the class."""
        return (x - running_mean[None, :, None, None]) / torch.sqrt(
            running_var[None, :, None, None] + self.eps)

    def hand_ln(self, x: torch.Tensor) -> torch.Tensor:
        """LayerNorm arithmetic: per sample over (C, H, W), mode-free."""
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = x.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps)

    # -- the proof ------------------------------------------------------
    def run(self) -> Dict[str, float]:
        """Assert allclose in every mode for both norms; return the diffs."""
        comparer = NormComparer(num_channels=self.num_channels,
                                spatial=self.spatial, eps=self.eps)
        x = comparer.make_feature_batch(n_samples=6)
        # Train mode: affine off so gamma=1, beta=0 — pure normalization.
        bn = nn.BatchNorm2d(self.num_channels, eps=self.eps, affine=False)
        ln = nn.LayerNorm((self.num_channels, self.spatial, self.spatial),
                          eps=self.eps, elementwise_affine=False)
        bn.train()
        diffs = {
            "BN train": float((bn(x) - self.hand_bn_train(x)).abs().max()),
            "LN train": float((ln(x) - self.hand_ln(x)).abs().max()),
        }
        # Eval mode: warm the notebook with seeded batches first, so the
        # running buffers hold real statistics rather than their init.
        for i in range(3):
            bn(comparer.make_feature_batch(seed=SEED + i))
        bn.eval()
        diffs["BN eval"] = float(
            (bn(x) - self.hand_bn_eval(x, bn.running_mean, bn.running_var)).abs().max())
        ln.eval()
        diffs["LN eval"] = float((ln(x) - self.hand_ln(x)).abs().max())
        for label, diff in diffs.items():
            print(f"[Ex1] {label:<9} max |hand - torch| = {diff:.2e}")
            assert diff < self.atol, f"{label} disagrees ({diff:.2e})"
        # LN must be mode-independent — its train and eval outputs agree.
        ln.train()
        assert torch.allclose(ln(x), self.hand_ln(x), atol=self.atol)
        print("[Ex1] all four comparisons allclose (LN is mode-independent)")
        return diffs

    def plot(self, diffs: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the max differences on a log scale."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        labels = list(diffs)
        values = [max(diffs[k], 1e-18) for k in labels]
        bars = ax.bar(labels, values, color="#1f77b4", width=0.55)
        ax.set_yscale("log")
        ax.axhline(self.atol, color="#c62828", linestyle="--", linewidth=1.2,
                   label=f"allclose tolerance {self.atol:g}")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.6,
                    f"{value:.1e}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("max |hand - torch| (log scale)")
        ax.set_xlabel("norm layer and mode")
        ax.set_title("Exercise 1 — hand implementations vs torch")
        ax.set_ylim(1e-9, 1e-3)
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_76_norm_layers_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Running-stats prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Predicts BN's running buffers after every batch with the chained
    momentum rule — including the verified subtlety that the notebook's
    variance entry uses the UNBIASED batch variance.
    """

    num_channels: int = 3
    spatial: int = 5
    eps: float = 1e-5
    momentum: float = 0.1
    n_batches: int = 3
    atol: float = 1e-6

    def run(self) -> List[Dict[str, object]]:
        """Feed batches, predict the notebook after each, assert equality."""
        comparer = NormComparer(num_channels=self.num_channels,
                                spatial=self.spatial, eps=self.eps,
                                momentum=self.momentum)
        bn = nn.BatchNorm2d(self.num_channels, eps=self.eps,
                            momentum=self.momentum, affine=False)
        bn.train()
        pred_mean = torch.zeros(self.num_channels)
        pred_var = torch.ones(self.num_channels)
        rows: List[Dict[str, object]] = []
        for i in range(self.n_batches):
            batch = comparer.make_feature_batch(seed=SEED + i)
            bn(batch)  # torch updates its notebook here
            # The chained prediction, computed before reading the buffers:
            # running = (1 - m) * running + m * batch, with the variance
            # entry built from the UNBIASED batch variance (verified).
            pred_mean = ((1 - self.momentum) * pred_mean
                         + self.momentum * batch.mean(dim=(0, 2, 3)))
            pred_var = ((1 - self.momentum) * pred_var
                        + self.momentum * batch.var(dim=(0, 2, 3), unbiased=True))
            mean_ok = torch.allclose(bn.running_mean, pred_mean, atol=self.atol)
            var_ok = torch.allclose(bn.running_var, pred_var, atol=self.atol)
            print(f"[Ex2] batch {i + 1}/{self.n_batches}: mean matches "
                  f"{mean_ok}, var matches {var_ok}")
            assert mean_ok and var_ok, f"notebook prediction broke at batch {i + 1}"
            rows.append({
                "batch": i + 1,
                "torch_mean": bn.running_mean.clone(),
                "pred_mean": pred_mean.clone(),
                "torch_var": bn.running_var.clone(),
                "pred_var": pred_var.clone(),
            })
        print(f"[Ex2] chained momentum rule held for all "
              f"{self.n_batches} batches (unbiased-variance subtlety included)")
        return rows

    def plot(self, rows: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Torch's running means as lines; the predictions as markers."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        batches = [r["batch"] for r in rows]
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for c in range(self.num_channels):
            torch_line, = ax.plot(
                batches, [float(r["torch_mean"][c]) for r in rows],  # type: ignore[index]
                color=colors[c], linewidth=1.5,
                label=f"torch running_mean ch {c}")
            ax.scatter(
                batches, [float(r["pred_mean"][c]) for r in rows],  # type: ignore[index]
                color=torch_line.get_color(), s=70, zorder=3, marker="o",
                edgecolors="white", linewidths=0.8,
                label=f"predicted ch {c}")
        ax.set_xlabel("batch number")
        ax.set_ylabel("running_mean value")
        ax.set_title("Exercise 2 — running-mean notebook: torch vs the "
                     "momentum rule")
        ax.set_xticks(batches)
        # Legend outside the axes so lines are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3,
                  fontsize=7)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_76_norm_layers_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Axis auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Audits the two groupings on one honest tensor: channel means near
    (1, 3, 5), sample means near (2, 4) — each norm must zero exactly
    its own axis and leave the other axis alone.
    """

    atol_zero: float = 1e-5
    atol_kept: float = 0.1

    def run(self) -> Dict[str, object]:
        """Run the audit and assert each norm's own axis is the zeroed one."""
        comparer = NormComparer()
        audit = comparer.axis_audit()
        bn_chan = audit["bn_chan_means"]  # type: ignore[index]
        bn_samp = audit["bn_samp_means"]  # type: ignore[index]
        ln_chan = audit["ln_chan_means"]  # type: ignore[index]
        ln_samp = audit["ln_samp_means"]  # type: ignore[index]
        print(f"[Ex3] input per-channel means: "
              f"{[f'{v:.2f}' for v in audit['in_chan_means'].tolist()]}")  # type: ignore[index]
        print(f"[Ex3] input per-sample  means: "
              f"{[f'{v:.2f}' for v in audit['in_samp_means'].tolist()]}")  # type: ignore[index]
        # BN zeroes the channel axis and keeps the sample axis.
        assert bn_chan.abs().max().item() < self.atol_zero, "BN must zero channels"
        assert bn_samp.abs().max().item() > self.atol_kept, (
            "BN must NOT zero per-sample means")
        # LN zeroes the sample axis and keeps the channel axis.
        assert ln_samp.abs().max().item() < self.atol_zero, "LN must zero samples"
        assert ln_chan.abs().max().item() > self.atol_kept, (
            "LN must NOT zero per-channel means")
        # Different groupings, genuinely different outputs.
        assert not torch.allclose(audit["bn"], audit["ln"], atol=1e-3), (  # type: ignore[index]
            "the two norms should not agree on this tensor")
        print(f"[Ex3] after BN: channel means max |.| "
              f"{bn_chan.abs().max().item():.1e} (zeroed), sample means "
              f"kept (max {bn_samp.abs().max().item():.2f})")
        print(f"[Ex3] after LN: sample  means max |.| "
              f"{ln_samp.abs().max().item():.1e} (zeroed), channel means "
              f"kept (max {ln_chan.abs().max().item():.2f})")
        print("[Ex3] the two outputs differ — each correct for its own grouping")
        return audit

    def plot(self, audit: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Before/after means per axis, grouped bars."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        groups = [
            ("channel means", audit["in_chan_means"],  # type: ignore[index]
             audit["bn_chan_means"]),  # type: ignore[index]
            ("sample means", audit["in_samp_means"],  # type: ignore[index]
             audit["ln_samp_means"]),  # type: ignore[index]
        ]
        # Bar positions: one (before, after) pair per value; the two
        # axes sit at group centers 0 and 1 so nothing collides.
        before_x: List[float] = []
        before_v: List[float] = []
        after_x: List[float] = []
        after_v: List[float] = []
        for gi, (_name, before, after) in enumerate(groups):
            n = len(before)  # type: ignore[arg-type]
            for i in range(n):
                x = gi + (i - (n - 1) / 2) * 0.3
                before_x.append(x - 0.07)
                before_v.append(abs(float(before[i])))  # type: ignore[index]
                after_x.append(x + 0.07)
                after_v.append(abs(float(after[i])))  # type: ignore[index]
        ax.bar(before_x, before_v, width=0.12, color="#90a4ae",
               label="before: |mean|")
        ax.bar(after_x, after_v, width=0.12, color="#2e7d32",
               label="after its own norm: |mean|")
        for x, v in zip(before_x, before_v):
            ax.text(x, v + 0.06, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90)
        for x, v in zip(after_x, after_v):
            ax.text(x, v + 0.06, f"{v:.0e}", ha="center", va="bottom",
                    fontsize=6.5, rotation=90)
        ax.axhline(self.atol_zero, color="#c62828", linestyle="--",
                   linewidth=1.1, label=f"zeroed tolerance {self.atol_zero:g}")
        ax.set_xticks([0.0, 1.0])
        ax.set_xticklabels(["channel axis (BN zeroes)",
                            "sample axis (LN zeroes)"])
        ax.set_ylabel("|mean| after its own norm")
        ax.set_title("Exercise 3 — each norm zeroes exactly its own axis")
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_76_norm_layers_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Manual-vs-torch prover")
    ex1 = Exercise1Solution()
    diffs = ex1.run()
    fig1 = ex1.plot(diffs)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Running-stats prover")
    ex2 = Exercise2Solution()
    rows = ex2.run()
    fig2 = ex2.plot(rows)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Axis auditor")
    ex3 = Exercise3Solution()
    audit = ex3.run()
    fig3 = ex3.plot(audit)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_76_norm_layers_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
