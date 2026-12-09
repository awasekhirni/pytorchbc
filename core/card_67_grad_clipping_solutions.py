"""
====================================================================
 Module Card 67 — Exercise Solutions: Gradient clipping to prevent
 exploding gradients
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 67
(card_67_grad_clipping_module.py). The core class GradClipper, the
seed, the figure directory, and the toy-data builders are imported
from the module — never duplicated — so the module stays the single
source of truth (DRY).

Exercise 1 — Global-norm prover: on a seeded model with a deliberately
large gradient bundle, assert that the tensor returned by
clip_grad_norm_ equals the manual sqrt of the sum of squared
per-parameter 2-norms, and that the recomputed post-clip global norm
equals max_norm whenever the original norm exceeded it.

Exercise 2 — Value-clip prover: build a gradient matrix mixing
over-limit and in-bounds entries, apply clip_grad_value_ with
clip_value=0.5, and assert both that every element satisfies |g| <=
0.5 and that elements already within bounds are untouched.

Exercise 3 — Placement auditor: train the seeded regression with the
standard pattern zero_grad -> forward -> backward -> clip -> step
under a deliberately small max_norm, assert convergence, and document
honestly how the clipped run compares with an identical unclipped run.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. Every input is synthetic and self-generated (CC0), built from
the fixed SEED = 42 imported from the module: the Exercise 1 bundle
reuses the module's seeded two-layer MLP and batch builder; the
Exercise 2 gradients reuse the module's hand-written matrix that
mixes over-limit and in-bounds entries; the Exercise 3 runs reuse the
module's seeded y = 3x + 1 + noise regression. No dataset name, URL,
or license is invented.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: GradClipper, build_happy_model_and_batch, build_value_clip_grads,
  SEED, FIGURES_DIR, and section() all come from the module via import;
  the solutions add verification and plotting only.
- Dataclasses: each exercise is a @dataclass with its own documented
  run()/plot(), trivially instantiable and testable.
- Determinism everywhere: every run flows from SEED = 42, so every
  asserted number has margin; the clipped-vs-unclipped comparison is
  itself seeded, and only its printed summary is labeled indicative.
- Single responsibility: proving the norm identity, proving the value
  clamp, and auditing the placement are three separate classes.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the returned total_norm is a 0-dim torch.Tensor equal to
  the manual sqrt of the sum of squared per-parameter 2-norms (allclose,
  atol 1e-4); after clipping, the recomputed global norm equals
  max_norm = 1.0 within 1e-3 (torch scales by max_norm/(total+1e-6));
  every per-parameter norm shrinks by one identical scale factor
  ~0.217. Saves figures/fig_card_67_grad_clipping_ex1.png, non-blank.
- Exercise 2: after clip_grad_value_ with clip_value=0.5, every element
  satisfies |g| <= 0.5 + 1e-6 and every element that was already within
  bounds is bit-for-bit unchanged (torch.equal on the masked entries).
- Exercise 3: both runs drive the loss from ~7.15 to under 2% of the
  initial value; the limiter engages on the first 10 of 150 steps; at
  step 10 the clipped run is still measurably behind the unclipped run
  (the honest trade-off), while both end at the same noise floor.
  Saves figures/fig_card_67_grad_clipping_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_67_grad_clipping_solutions.py

Saves figures/fig_card_67_grad_clipping_ex1.png and
figures/fig_card_67_grad_clipping_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed, the toy-data builders, and the figure directory (DRY).
from card_67_grad_clipping_module import (
    FIGURES_DIR,
    SEED,
    GradClipper,
    build_happy_model_and_batch,
    build_value_clip_grads,
    section,
)


# ======================================================================
# EXERCISE 1 — Global-norm prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: prove the returned total_norm by hand."""

    max_norm: float = 1.0

    def run(self) -> Dict[str, object]:
        """Verify both identities of the global-norm clipper."""
        import torch.nn as nn  # local: only this exercise builds a loss

        clipper = GradClipper(max_norm=self.max_norm)
        model, x, y = build_happy_model_and_batch()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()

        # Identity A: the returned tensor == manual global norm.
        per_norms = [float(n) for n in clipper.per_parameter_norms(model.parameters())]
        manual = clipper.manual_global_norm(model.parameters())
        returned = clipper.clip_norm_(model.parameters())
        # Identity B: post-clip global norm == max_norm (tolerance: torch
        # internally scales by max_norm / (total_norm + 1e-6)).
        post = clipper.manual_global_norm(model.parameters())
        post_norms = [float(n) for n in clipper.per_parameter_norms(model.parameters())]
        ratios = [p / b for p, b in zip(post_norms, per_norms)]

        print(f"[Ex1] per-parameter norms (pre-clip): {[round(n, 4) for n in per_norms]}")
        print(f"[Ex1] manual global norm  = {float(manual):.6f}")
        print(f"[Ex1] returned total_norm = {float(returned):.6f} "
              f"({type(returned).__name__} on this build)")
        print(f"[Ex1] post-clip global norm = {float(post):.6f} "
              f"(max_norm = {self.max_norm})")
        print(f"[Ex1] per-parameter scale factors: {[round(r, 4) for r in ratios]}")

        assert torch.is_tensor(returned), "total_norm is not a tensor on this build"
        assert torch.allclose(returned, manual, atol=1e-4), "identity A failed"
        assert abs(float(post) - self.max_norm) <= 1e-3, "identity B failed"
        expected_scale = self.max_norm / float(manual)
        assert all(abs(r - expected_scale) < 1e-2 for r in ratios), \
            "clipping did not apply ONE common scale factor"
        assert float(manual) > self.max_norm, "preconditions: bundle must exceed max_norm"

        self._report = {
            "labels": ["layer1.weight", "layer1.bias", "layer2.weight", "layer2.bias"],
            "pre": per_norms,
            "post": post_norms,
            "manual": float(manual),
            "post_global": float(post),
        }
        fig_path = self.plot()
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return self._report

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Bar chart of per-parameter norms before/after the clip."""
        report = self._report
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        positions = range(len(report["labels"]))
        width = 0.38
        ax.bar(
            [p - width / 2 for p in positions],
            report["pre"],
            width=width,
            color="#1f77b4",
            label="norm before clip",
        )
        ax.bar(
            [p + width / 2 for p in positions],
            report["post"],
            width=width,
            color="#f5b400",
            label="norm after clip",
        )
        ax.axhline(self.max_norm, color="#c62828", linestyle=":",
                   linewidth=1.6, label=f"max_norm = {self.max_norm}")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(report["labels"], rotation=15, ha="right", fontsize=8)
        ax.set_ylabel("gradient L2 norm")
        ax.set_title("Exercise 1 — returned total_norm == manual global norm")
        ax.text(
            0.98,
            0.95,
            f"manual == returned == {report['manual']:.4f}\n"
            f"post-clip global norm == {report['post_global']:.6f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8e1"),
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_67_grad_clipping_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Value-clip prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: prove the per-element clamp contract."""

    clip_value: float = 0.5

    def run(self) -> Dict[str, object]:
        """Verify the two halves of the value-clip contract."""
        model, weight_before, bias_before = build_value_clip_grads()
        GradClipper(mode="value", clip_value=self.clip_value).clip_value_(
            model.parameters()
        )
        for name, before, after in (
            ("weight", weight_before, model.weight.grad),
            ("bias", bias_before, model.bias.grad),
        ):
            # Half 1: nothing exceeds the bound anywhere.
            bounded = float(after.abs().max()) <= self.clip_value + 1e-6
            # Half 2: entries already inside the bound are untouched.
            in_bounds = before.abs() <= self.clip_value
            untouched = torch.equal(after[in_bounds], before[in_bounds])
            clamped = int((~in_bounds).sum())
            print(f"[Ex2] {name:<6} |g|max = {float(after.abs().max()):.4f} "
                  f"(bound {self.clip_value}); in-bounds unchanged = {untouched}; "
                  f"clamped entries = {clamped}")
            assert bounded, f"{name}: element above the bound survived"
            assert untouched, f"{name}: in-bounds entry was modified"
        return {
            "bounded": True,
            "untouched": True,
            "weight_after": model.weight.grad.clone(),
        }


# ======================================================================
# EXERCISE 3 — Placement auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: audit the backward -> clip -> step pattern."""

    max_norm: float = 1.0
    n_steps: int = 150
    lr: float = 0.2

    def run(self) -> Dict[str, object]:
        """
        Train twice from identical seeds — with and without the clip —
        assert convergence, and document the honest trade-off.
        """
        clipper = GradClipper(max_norm=self.max_norm)
        clipped = clipper.training_demo(
            n_steps=self.n_steps, lr=self.lr, use_clipping=True
        )
        unclipped = clipper.training_demo(
            n_steps=self.n_steps, lr=self.lr, use_clipping=False
        )
        assert clipped["clipped_steps"] >= 1, "limiter never engaged"

        clipped_losses: List[float] = list(clipped["losses"])
        unclipped_losses: List[float] = list(unclipped["losses"])
        initial = clipped_losses[0]

        print(f"[Ex3] both runs start from loss {initial:.4f} (identical seeds)")
        print(f"[Ex3] limiter engaged on {clipped['clipped_steps']}/{self.n_steps} steps")
        print(f"[Ex3] step 10 loss: clipped {clipped_losses[9]:.4f} vs "
              f"unclipped {unclipped_losses[9]:.4f} (trade-off: clipping caps the step)")
        print(f"[Ex3] final loss:   clipped {clipped_losses[-1]:.6f} vs "
              f"unclipped {unclipped_losses[-1]:.6f} (same noise floor)")

        # Convergence with margin: both loops must land far below start.
        assert clipped_losses[-1] < 0.02 * initial, "clipped run did not converge"
        assert unclipped_losses[-1] < 0.02 * initial, "unclipped run did not converge"
        # The honest trade-off, verified deterministically on this build:
        # at step 10 the limiter is still biting, so the clipped run lags.
        assert clipped_losses[9] > unclipped_losses[9], \
            "expected the clipped run to lag while the limiter engages"
        # Once gradients fall under max_norm the clip is a no-op, so the
        # two runs reach the same optimum (tolerance for float ordering).
        assert abs(clipped_losses[-1] - unclipped_losses[-1]) < 1e-2, \
            "runs disagree at the optimum"

        fig_path = self.plot(clipped, unclipped)
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return {
            "clipped": clipped,
            "unclipped": unclipped,
        }

    def plot(
        self,
        clipped: Dict[str, object],
        unclipped: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """Loss curves of both runs + the logged total norms with the budget."""
        fig, (ax_loss, ax_norm) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        steps = range(self.n_steps)
        ax_loss.plot(steps, list(unclipped["losses"]), color="#2e7d32",
                     linewidth=1.6, label="unclipped")
        ax_loss.plot(steps, list(clipped["losses"]), color="#1f77b4",
                     linewidth=1.6, label=f"clipped (max_norm={self.max_norm})")
        ax_loss.set_xlabel("training step")
        ax_loss.set_ylabel("loss")
        ax_loss.set_yscale("log")
        ax_loss.set_title("Exercise 3 — convergence with the clip in place")
        ax_loss.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)

        ax_norm.plot(steps, list(clipped["total_norms"]), color="#c62828",
                     linewidth=1.4, label="logged total_norm (pre-clip)")
        ax_norm.axhline(self.max_norm, color="#455a64", linestyle=":",
                       linewidth=1.6, label=f"max_norm = {self.max_norm}")
        ax_norm.set_xlabel("training step")
        ax_norm.set_ylabel("global gradient norm")
        ax_norm.set_yscale("log")
        ax_norm.set_title("Gradient norms per step (clipped run)")
        ax_norm.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)

        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_67_grad_clipping_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Global-norm prover")
    Exercise1Solution(max_norm=1.0).run()

    section("EXERCISE 2 — Value-clip prover")
    Exercise2Solution(clip_value=0.5).run()

    section("EXERCISE 3 — Placement auditor")
    Exercise3Solution(max_norm=1.0, n_steps=150, lr=0.2).run()

    section("DONE")
    print("figures/fig_card_67_grad_clipping_ex1.png + "
          "figures/fig_card_67_grad_clipping_ex3.png written")


if __name__ == "__main__":
    main()
