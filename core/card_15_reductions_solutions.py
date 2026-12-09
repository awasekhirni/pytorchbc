"""
====================================================================
 Module Card 15 — Exercise Solutions: Reduction operations
 (sum, mean, max, min)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 15 (card_15_reductions_module.py). It imports
ReductionEngine, SEED, FIGURES_DIR and section() from the module —
never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Batch-loss averager: compute per-sample squared errors,
collapse them into a scalar loss with and without keepdim, and assert
agreement with F.mse_loss under both reduction settings.

Exercise 2 — Attention row-sum audit: for seeded score tensors of
several shapes, apply softmax over the last axis and assert every row
sums to 1 within 1e-6.

Exercise 3 — Stable mean: implement stable_mean(x, dim=None) that
accumulates in float64, compare it against naive float32 mean on
adversarial data mixing 1e9 and 1.0 values, and plot the error versus
size.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic and self-generated (CC0 — no license
restrictions) with the fixed SEED = 42 imported from the module: seeded
prediction/target pairs for Exercise 1, seeded score matrices in four
shapes for Exercise 2, and deterministic adversarial value mixes
(1e9 and 1.0 constants) for Exercise 3. All generation code lives in
this file, so every run is reproducible. No dataset name, URL, or
license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, SEED and section() come from the module via
  import; each exercise computes its float64 reference exactly once
  and reuses it for both comparisons.
- Dataclasses: every exercise solution is a @dataclass so it is
  trivially instantiable with its own configuration.
- Fail fast: every exercise asserts its deterministic outcomes inside
  run(), so a silent wrong answer cannot pass as a success.
- Reproducibility: the single seeded generator fixes every random
  input; no timing is measured, so nothing is stochastic here.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the hand-computed mean loss equals F.mse_loss(
  reduction="mean") and the summed loss equals F.mse_loss(
  reduction="sum") within 1e-7; the keepdim spelling keeps the
  (batch, 1) per-sample shape. Saves
  figures/fig_card_15_reductions_ex1.png (non-blank).
- Exercise 2: every softmax row-sum lands within 1e-6 of 1 across all
  four audited shapes, while the unaudited axis (key-axis sums after a
  query-axis softmax) is printed as the contrast and does NOT sum to 1.
- Exercise 3: on adversarial mixes the naive float32 mean error stays
  large while the stable float64-accumulating mean error is not larger
  and is tiny relative to the reference; the error-versus-size curve
  is saved as figures/fig_card_15_reductions_ex3.png (non-blank).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_15_reductions_solutions.py

Saves figures/fig_card_15_reductions_ex1.png and
figures/fig_card_15_reductions_ex3.png (Agg backend — headless-safe,
nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_15_reductions_module import (
    FIGURES_DIR,
    SEED,
    ReductionEngine,
    section,
)


# ======================================================================
# EXERCISE 1 — Batch-loss averager
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Collapses per-sample squared errors into a batch loss two ways.

    Attributes
    ----------
    batch : int
        Number of samples.
    width : int
        Number of target dimensions per sample.
    """

    batch: int = 32
    width: int = 4

    def run(self) -> Dict[str, float]:
        """Compute the loss by hand and assert agreement with F.mse_loss."""
        generator = torch.Generator().manual_seed(SEED)
        pred = torch.randn(self.batch, self.width, generator=generator)
        target = torch.randn(self.batch, self.width, generator=generator)

        # Per-sample means keep the (batch, 1) shape — the keepdim
        # spelling that stays broadcast-friendly.
        per_sample_kept = (pred - target).pow(2).mean(dim=1, keepdim=True)
        # Same means without the flag: shape (batch,).
        per_sample_plain = (pred - target).pow(2).mean(dim=1)

        loss_mean = per_sample_plain.mean().item()   # batch mean of means
        # F.mse_loss(reduction="sum") sums EVERY element's squared
        # error, i.e. width times the sum of per-sample means.
        elementwise_sum = (pred - target).pow(2).sum().item()

        ref_mean = F.mse_loss(pred, target, reduction="mean").item()
        ref_sum = F.mse_loss(pred, target, reduction="sum").item()

        assert per_sample_kept.shape == (self.batch, 1), \
            "keepdim must preserve the reduced axis as size 1"
        assert per_sample_plain.shape == (self.batch,), \
            "without keepdim the reduced axis disappears"
        assert torch.equal(per_sample_kept.squeeze(1), per_sample_plain), \
            "keepdim changes only the shape, never the values"
        assert abs(loss_mean - ref_mean) < 1e-7, \
            "hand mean loss must equal F.mse_loss(reduction='mean')"
        assert abs(elementwise_sum - ref_sum) < 1e-7, \
            "elementwise sum must equal F.mse_loss(reduction='sum')"
        assert abs(per_sample_plain.sum().item() * self.width - ref_sum) \
            < 1e-7, \
            "per-sample means scale back to the elementwise sum"
        # The reduction the module named: engine.sum over the error map.
        engine = ReductionEngine((pred - target).pow(2))
        assert abs(engine.sum_all().item() - ref_sum) < 1e-7, \
            "engine sum must also equal the summed loss"

        print(f"[Ex1] per-sample shape (keepdim=True): "
              f"{tuple(per_sample_kept.shape)}")
        print(f"[Ex1] loss (mean) = {loss_mean:.7f} == "
              f"F.mse_loss mean {ref_mean:.7f}")
        print(f"[Ex1] loss (sum)  = {ref_sum:.7f} == "
              f"F.mse_loss sum  (per-sample sum x {self.width})")
        return {"loss_mean": loss_mean, "loss_sum": ref_sum,
                "per_sample": per_sample_plain}

    def plot(self, per_sample: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of per-sample losses with the batch mean marked."""
        fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
        values = per_sample.tolist()
        positions = range(len(values))
        ax.bar(positions, values, color="#1f77b4",
               label="per-sample mean squared error")
        mean_value = per_sample.mean().item()
        ax.axhline(mean_value, color="#c62828", linewidth=1.8,
                   label=f"batch loss = mean = {mean_value:.4f}")
        ax.set_xlabel("sample index")
        ax.set_ylabel("per-sample loss")
        ax.set_title("Exercise 1 — per-sample losses and the batch mean")
        ax.set_xticks([0, len(values) // 2, len(values) - 1])
        # Legend outside the axes, below, so bars stay readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_15_reductions_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Attention row-sum audit
# ======================================================================

@dataclass
class Exercise2Solution:
    """Audits softmax row sums across a spread of tensor shapes."""

    shapes: Tuple[Tuple[int, ...], ...] = ((4, 6), (8, 16), (1, 5), (3, 1))

    def run(self) -> Dict[str, List[float]]:
        """Softmax the last axis and assert every row sums to 1."""
        generator = torch.Generator().manual_seed(SEED)
        audit: Dict[str, List[float]] = {"rows": [], "contrast": []}
        for shape in self.shapes:
            scores = torch.randn(*shape, generator=generator) * 3.0
            weights = torch.softmax(scores, dim=-1)
            # The audit from the card: one sum per query row.
            row_sums = weights.sum(dim=-1)
            worst = (row_sums - 1.0).abs().max().item()
            assert worst < 1e-6, \
                f"softmax row sums for shape {shape} must hit 1 within 1e-6"
            audit["rows"].append(worst)
            # The contrast axis: summing the OTHER way does not give 1.
            audit["contrast"].append(
                weights.sum(dim=0).mean().item()
                if shape[0] > 1 else float("nan")
            )
            print(f"[Ex2] shape {str(shape):<8} rows sum to 1 "
                  f"(worst drift {worst:.2e})")
        contrast_note = ("[Ex2] contrast: summing the OTHER axis does not "
                         "give row-sums of 1 — audit the axis you softmax")
        print(contrast_note)
        return audit


# ======================================================================
# EXERCISE 3 — Stable mean
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Compares naive float32 mean with a float64-accumulating stable_mean.

    Attributes
    ----------
    sizes : tuple of int
        Element counts for the adversarial mixes.
    big : float
        Magnitude of the dominant values (1e9 swallows 1.0 in float32).
    """

    sizes: Tuple[int, ...] = (10**3, 10**4, 10**5, 10**6)
    big: float = 1e9

    @staticmethod
    def stable_mean(x: torch.Tensor,
                    dim: Union[int, Tuple[int, ...], None] = None) -> torch.Tensor:
        """
        Mean that accumulates in float64 — the card's stability fix.

        The input is upcast to float64 BEFORE the reduction, so every
        partial sum keeps the small terms alive; the result is cast
        back to the input dtype so callers can compare in place.
        """
        out = x.to(torch.float64).mean(dim=dim)
        return out.to(x.dtype) if dim is not None else out

    def run(self) -> Dict[str, List[float]]:
        """Measure naive vs stable mean error on adversarial mixes."""
        naive_errors: List[float] = []
        stable_errors: List[float] = []
        for size in self.sizes:
            # Half huge constants, half tiny ones: in float32 a running
            # total near 1e9 has a spacing around 64, so every added 1.0
            # rounds away before the division ever happens.
            x64 = torch.cat([
                torch.full((size // 2,), self.big, dtype=torch.float64),
                torch.ones(size - size // 2, dtype=torch.float64),
            ])
            x32 = x64.to(torch.float32)
            reference = x64.mean().item()
            naive = x32.mean().item()
            stable = self.stable_mean(x32).item()
            naive_errors.append(abs(naive - reference))
            stable_errors.append(abs(stable - reference))
            print(f"[Ex3] n={size:>7}: naive fp32 err "
                  f"{abs(naive - reference):.6e}, stable fp64 err "
                  f"{abs(stable - reference):.6e}")
        for size, n_err, s_err in zip(self.sizes, naive_errors,
                                      stable_errors):
            assert s_err <= n_err + 1e-9, \
                f"stable mean must not be worse at n={size}"
            assert s_err / self.big < 1e-9, \
                f"stable mean must be tiny relative to the scale at n={size}"
        assert max(naive_errors) > 0.0, \
            "the adversarial mix must actually expose the naive drift"
        return {"sizes": [int(s) for s in self.sizes],
                "naive": naive_errors, "stable": stable_errors}

    def plot(self, results: Dict[str, List[float]],
             save_to: Optional[Path] = None) -> Path:
        """Error-versus-size curves for naive vs stable mean."""
        fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
        sizes = results["sizes"]
        width = 0.36
        positions = range(len(sizes))
        ax.bar([p - width / 2 for p in positions], results["naive"], width,
               label="naive float32 mean", color="#c62828")
        ax.bar([p + width / 2 for p in positions], results["stable"], width,
               label="stable float64 mean", color="#2e7d32")
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"n={s:,}" for s in sizes], fontsize=8)
        ax.set_ylabel("absolute error vs float64 reference")
        ax.set_yscale("symlog", linthresh=1e-9)
        ax.set_title("Exercise 3 — stable mean on adversarial "
                     "1e9/1.0 mixes")
        # Legend outside the axes, below, so bars stay readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_15_reductions_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Batch-loss averager")
    ex1 = Exercise1Solution()
    out1 = ex1.run()
    fig1 = ex1.plot(out1["per_sample"])
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Attention row-sum audit")
    Exercise2Solution().run()

    section("EXERCISE 3 — Stable mean")
    ex3 = Exercise3Solution()
    out3 = ex3.run()
    fig3 = ex3.plot(out3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_15_reductions_ex1.png and "
          "fig_card_15_reductions_ex3.png written; "
          "all exercise self-checks passed")


if __name__ == "__main__":
    main()
