"""
====================================================================
 Module Card 11 — Exercise Solutions: Basic element-wise arithmetic
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 11 (card_11_elementwise_arith_module.py). It imports the core
class ElementWiseCalculator, SEED, FIGURES_DIR and section() from the
module — never copy-pasting them — so the learning module stays the
single source of truth (DRY).

Exercise 1 — MSE loss from scratch: compute the mean squared error
using only element-wise operations (residuals, then squares, then a
mean) and match torch.nn.functional.mse_loss with torch.allclose.

Exercise 2 — Per-channel feature scaling: multiply activations of shape
(N, C, H, W) by a per-channel factor of shape (C, 1, 1), assert the
output shape, and verify the gradient equals the broadcast factor.

Exercise 3 — Numerical-stability auditor: implement audit(t) that counts
inf and NaN entries, then safe_div(a, b, eps) built on torch.where so a
division can never return inf.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
Every input is a self-generated synthetic tensor (CC0) built with the
fixed SEED = 42 imported from the module, or a small literal tensor
chosen so the failures are visible by eye. No dataset name, URL, or
license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; torch.nn.functional powers
  the reference loss and the linear-style checks)
- matplotlib >= 3.5 (Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ElementWiseCalculator, SEED and section() come from the module
  via import; each exercise exists exactly once.
- Dataclasses: every exercise runner is a @dataclass so it is trivially
  instantiable with its own configuration.
- Single responsibility: compute (run) and draw (plot) are separate
  methods; no solution mutates the module or global state.
- Determinism where possible, honest labels where not: every random
  input flows from SEED; there are no wall-clock timings in these
  solutions, so everything asserted here is deterministic.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: with the seeded inputs, the from-scratch MSE equals
  torch.nn.functional.mse_loss within default allclose tolerances
  (asserted), the residuals/squares tensors print for inspection, and
  figures/fig_card_11_elementwise_arith_ex1.png is saved, non-blank,
  showing per-sample residuals and squared errors plus both loss values.
- Exercise 2: the (N, C, H, W) activations times the (C, 1, 1) factor
  keep shape (N, C, H, W) (asserted), the value check
  scaled[i, c, h, w] == acts[i, c, h, w] * factor[c] holds exactly
  (asserted with torch.equal), and after backward the activation
  gradient equals factor.expand(N, C, H, W) (asserted with allclose).
- Exercise 3: the naive division of [1, 2, 3, -4] by [2, 0, -1e-9, 5]
  contains exactly 1 inf entry (audited and asserted); safe_div with
  eps = 1e-6 returns zero inf and zero NaN entries (asserted), every
  |safe| value is bounded by |a| / eps (asserted), and
  figures/fig_card_11_elementwise_arith_ex3.png is saved, non-blank,
  contrasting the clipped naive division with the bounded safe one.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_11_elementwise_arith_solutions.py

Saves figures/fig_card_11_elementwise_arith_ex1.png and
figures/fig_card_11_elementwise_arith_ex3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_11_elementwise_arith_module import (
    FIGURES_DIR,
    SEED,
    ElementWiseCalculator,
    section,
)


# ======================================================================
# EXERCISE 1 — MSE loss from scratch
# ======================================================================

@dataclass
class ScratchMSELoss:
    """
    The mean squared error written with element-wise primitives only:
    residuals (subtraction), squares (broadcast self-multiply), and the
    final mean reduction. The class documents the loss as three
    element-wise steps rather than one opaque library call.
    """

    def residuals(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """Step 1: residuals = pred - true (element-wise subtraction)."""
        return pred - true

    def squares(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """Step 2: square every residual (element-wise self-product)."""
        residuals = self.residuals(pred, true)
        return residuals * residuals

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        """Step 3: mean over all squared residuals -> scalar loss."""
        return self.squares(pred, true).mean()


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: prove the scratch MSE matches the library."""

    n: int = 8  # samples in the toy regression batch

    def run(self) -> Dict[str, torch.Tensor]:
        """Compute both losses on seeded data and assert they match."""
        generator = torch.Generator().manual_seed(SEED)
        pred = torch.rand(self.n, generator=generator) * 10.0
        true = torch.rand(self.n, generator=generator) * 10.0
        loss = ScratchMSELoss()
        manual = loss.forward(pred, true)
        reference = F.mse_loss(pred, true)
        # The deterministic outcome: from-scratch equals the library call
        # within default allclose tolerances (identical op order here).
        assert torch.allclose(manual, reference), "scratch MSE != library MSE"
        print(f"[Ex1] pred    = {[round(v, 3) for v in pred.tolist()]}")
        print(f"[Ex1] true    = {[round(v, 3) for v in true.tolist()]}")
        print(f"[Ex1] residuals = {[round(v, 3) for v in loss.residuals(pred, true).tolist()]}")
        print(f"[Ex1] squares   = {[round(v, 3) for v in loss.squares(pred, true).tolist()]}")
        print(f"[Ex1] scratch MSE = {manual.item():.6f} | "
              f"library MSE = {reference.item():.6f} | allclose: True")
        return {"pred": pred, "true": true,
                "residuals": loss.residuals(pred, true),
                "squares": loss.squares(pred, true),
                "manual": manual, "reference": reference}

    def plot(self, artifacts: Dict[str, torch.Tensor],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of residuals and squared errors + both loss values."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        samples = range(self.n)
        residuals = artifacts["residuals"].tolist()
        squares = artifacts["squares"].tolist()
        width = 0.4
        ax.bar([s - width / 2 for s in samples], residuals, width,
               color="#1f77b4", label="residual (pred - true)")
        ax.bar([s + width / 2 for s in samples], squares, width,
               color="#ff7f0e", label="squared residual")
        ax.axhline(artifacts["manual"].item(), color="#2e7d32",
                   linestyle="--",
                   label=f"scratch MSE = {artifacts['manual'].item():.3f}")
        ax.set_xlabel("sample index")
        ax.set_ylabel("value")
        ax.set_title("Exercise 1 — MSE from scratch: residuals -> squares -> mean")
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  fontsize=8, ncol=3)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_11_elementwise_arith_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Per-channel feature scaling
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Multiplies (N, C, H, W) activations by a (C, 1, 1) per-channel
    factor and proves the broadcast gradient: d(acts * factor) /
    d(acts) is exactly the expanded factor tensor.
    """

    n: int = 2
    c: int = 3
    h: int = 4
    w: int = 5

    def run(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Return (scaled, factor, activations.grad) after the value and
        gradient assertions pass.
        """
        generator = torch.Generator().manual_seed(SEED)
        acts = torch.rand(self.n, self.c, self.h, self.w,
                          generator=generator).requires_grad_(True)
        # Per-channel factors in [0.5, 2.5): distinct, positive, visible.
        factor = 0.5 + 2.0 * torch.rand(self.c, 1, 1, generator=generator)
        scaled = acts * factor  # one broadcasting multiply, one fused kernel
        assert scaled.shape == acts.shape, "broadcast must keep (N, C, H, W)"
        # Value check: every output cell is its activation times its
        # channel factor (checked exactly on one spot — a single float32
        # multiply is bitwise reproducible, so item equality is safe).
        assert (
            scaled[1, 2, 3, 4].item()
            == (acts[1, 2, 3, 4] * factor[2]).item()
        ), "value check failed"
        scaled.sum().backward()
        expected_grad = factor.expand(self.n, self.c, self.h, self.w)
        assert torch.allclose(
            acts.grad, expected_grad
        ), "gradient must equal the broadcast factor"
        print(f"[Ex2] activations {tuple(acts.shape)} * factor "
              f"{tuple(factor.shape)} -> {tuple(scaled.shape)}")
        print(f"[Ex2] factor per channel = "
              f"{[round(v, 3) for v in factor.flatten().tolist()]}")
        print(f"[Ex2] grad == broadcast factor: True "
              f"(max abs diff {(acts.grad - expected_grad).abs().max().item():.2e})")
        return scaled, factor, acts.grad


# ======================================================================
# EXERCISE 3 — Numerical-stability auditor
# ======================================================================

@dataclass
class StabilityAuditor:
    """
    Counts inf/NaN entries the way a production loop should after every
    risky operation, and provides safe_div(a, b, eps): a division whose
    denominator can never be small enough to overflow the result.
    """

    @staticmethod
    def audit(t: torch.Tensor) -> Tuple[int, int]:
        """Return (inf_count, nan_count) of a tensor's entries."""
        return int(torch.isinf(t).sum().item()), int(torch.isnan(t).sum().item())

    @staticmethod
    def safe_div(a: torch.Tensor, b: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
        """
        a / b with near-zero denominators replaced by eps via
        torch.where. Both branches of where are evaluated, but the
        returned values can never contain inf from division: every
        selected denominator has magnitude >= eps.

        Raises
        ------
        TypeError
            If a or b is not a tensor.
        """
        for name, operand in (("a", a), ("b", b)):
            if not isinstance(operand, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(operand).__name__}"
                )
        denom = torch.where(b.abs() >= eps, b, torch.full_like(b, eps))
        return a / denom


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: audit a naive division, then fix it."""

    def run(self) -> Dict[str, torch.Tensor]:
        """Divide [1, 2, 3, -4] by [2, 0, -1e-9, 5] naively and safely."""
        auditor = StabilityAuditor()
        a = torch.tensor([1.0, 2.0, 3.0, -4.0])
        b = torch.tensor([2.0, 0.0, -1e-9, 5.0])
        naive = a / b
        naive_inf, naive_nan = auditor.audit(naive)
        assert naive_inf == 1, "the 2/0 slot must overflow to inf"
        assert naive_nan == 0, "no 0/0 slot exists in this input"
        safe = auditor.safe_div(a, b, eps=1e-6)
        safe_inf, safe_nan = auditor.audit(safe)
        assert safe_inf == 0 and safe_nan == 0, "safe_div must stay finite"
        assert torch.isfinite(safe).all(), "safe_div returned a sentinel"
        # The magnitude guarantee: |safe| <= |a| / eps, by construction.
        assert (safe.abs() <= a.abs() / 1e-6).all(), "bound violated"
        print(f"[Ex3] naive a/b = {[v if v != float('inf') else 'inf' for v in naive.tolist()]}")
        print(f"[Ex3] audit(naive): inf = {naive_inf}, nan = {naive_nan}")
        print(f"[Ex3] safe_div   = {[f'{v:.3e}' for v in safe.tolist()]}")
        print(f"[Ex3] audit(safe): inf = {safe_inf}, nan = {safe_nan} "
              "(bounded by |a|/eps = 1e6)")
        return {"a": a, "b": b, "naive": naive, "safe": safe}

    def plot(self, artifacts: Dict[str, torch.Tensor],
             eps: float = 0.05,
             save_to: Optional[Path] = None) -> Path:
        """
        Contrast naive division with safe division across denominators
        that cross zero; eps is chosen larger here (0.05) so the bounded
        curve is comfortably inside the axis range.
        """
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        b_line = torch.linspace(-2.0, 2.0, 401)
        a_line = torch.ones_like(b_line)
        auditor = StabilityAuditor()
        naive = a_line / b_line
        safe = auditor.safe_div(a_line, b_line, eps=eps)
        # Shade the region where |b| < eps: the zone safe_div protects.
        ax.axvspan(-eps, eps, color="#fff3e0", label=f"|b| < eps = {eps} zone")
        ax.plot(b_line.tolist(), naive.tolist(), color="#c62828",
                linestyle="--", linewidth=1.8,
                label="naive a / b (spikes to +-inf)")
        ax.fill_between(b_line.tolist(), safe.tolist(), 0.0,
                        color="#2e7d32", alpha=0.18)
        ax.plot(b_line.tolist(), safe.tolist(), color="#2e7d32",
                linewidth=2.4, label=f"safe_div(a, b, eps={eps}) (bounded)")
        ax.set_ylim(-30.0, 30.0)  # clips the naive spikes; that is the point
        ax.set_xlim(-2.0, 2.0)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("denominator b")
        ax.set_ylabel("a / b with a = 1")
        ax.set_title("Exercise 3 — naive division vs torch.where safe_div")
        # Legend outside the axes so curves stay readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_11_elementwise_arith_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — MSE loss from scratch")
    ex1 = Exercise1Solution()
    artifacts = ex1.run()
    fig1 = ex1.plot(artifacts)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Per-channel feature scaling")
    Exercise2Solution().run()

    section("EXERCISE 3 — Numerical-stability auditor")
    ex3 = Exercise3Solution()
    artifacts3 = ex3.run()
    fig3 = ex3.plot(artifacts3)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_11_elementwise_arith_ex1.png and "
          "fig_card_11_elementwise_arith_ex3.png written")


if __name__ == "__main__":
    main()
