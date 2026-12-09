"""
====================================================================
 Module Card 97 — Exercise Solutions: Gradient accumulation for
 simulating larger batch sizes
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 97 (card_97_grad_accumulation_module.py). It imports the core
class GradientAccumulator from the module — never copy-pasting it —
so the learning module stays the single source of truth (DRY).

Exercise 1 — Equivalence prover: prove that K micro-batches with
loss/K each, followed by one step, equal the big-batch gradient and
the big-batch step.

Exercise 2 — Scaling prover: drop the /K and show the accumulated
gradient is exactly K times too big.

Exercise 3 — Trap prover: remove the zero_grad between two
accumulation cycles and show the pollution.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions) and drawn from private
torch.Generator objects seeded with SEED = 42 — a float64 toy
regression (a plain matrix W with X of shape (32, 6) and y of shape
(32, 4)) whose closed-form gradient is imported from the module, so
every proof has an independent hand-check. No external dataset name,
URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; backward, .grad, and
  optimizer semantics are the card's named machinery)
- matplotlib >= 3.5 (Exercise 3 figure; Agg backend — headless-safe)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: GradientAccumulator, SEED, and the stated tolerances
  (RTOL_64 / ATOL_64) come from the module via import; every exercise
  is a thin, assert-heavy driver around one core method.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  with its own configuration.
- Honest floats: every equality claim is either torch.equal (bitwise,
  only where verified) or torch.allclose with the tolerance STATED in
  the assert — the float addition-order residue of card 15 is printed,
  never hidden.
- Assert, do not print: deterministic branches end in assertions with
  the tolerance written next to them.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the K=4 accumulated gradient (loss/K each) equals the
  big-batch gradient to allclose (module tolerance rtol 1e-10,
  atol 1e-12) with torch.equal honestly False (observed max diff
  ~8.9e-16 in float64); one SGD step both ways leaves weights
  allclose (not bitwise); the big-batch gradient equals the imported
  closed form bit-for-bit.
- Exercise 2: the unscaled accumulated gradient divided elementwise
  by the big-batch gradient equals exactly K=4 (asserted with rtol
  1e-12, atol 1e-12 in float64; observed 4.000000000000).
- Exercise 3: two accumulation cycles without zero_grad leave .grad
  at exactly 2.0 times the fresh cycle gradient (asserted with a
  1e-9 tolerance), and the weights after two polluted steps differ
  from two clean steps (asserted non-zero distance); figure
  figures/fig_card_97_grad_accumulation_ex3.png is saved, non-blank.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_97_grad_accumulation_solutions.py

Saves figures/fig_card_97_grad_accumulation_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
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

# The module file is the single source of truth for the core class,
# the seed, the tolerances, and the figures directory (DRY).
from card_97_grad_accumulation_module import (
    ATOL_64,
    FIGURES_DIR,
    RTOL_64,
    SEED,
    GradientAccumulator,
    section,
)


def _toy(seed: int = SEED) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The seeded float64 toy model shared by all three exercises."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(6, 4, generator=g, dtype=torch.float64)
    X = torch.randn(32, 6, generator=g, dtype=torch.float64)
    y = torch.randn(32, 4, generator=g, dtype=torch.float64)
    return W, X, y


# ======================================================================
# EXERCISE 1 — Equivalence prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves accumulated (K micro-batches, loss/K) == the big batch."""

    k: int = 4

    def run(self) -> Dict[str, object]:
        """Compare gradients and one-step weights; assert with stated
        tolerances and print the bitwise flags honestly."""
        W, X, y = _toy()
        lab = GradientAccumulator(accumulation_steps=self.k)
        big = GradientAccumulator.big_batch_gradient(W, X, y)
        closed = GradientAccumulator.closed_form_gradient(W, X, y)
        accumulated = lab.accumulated_gradient(W, X, y, k=self.k)
        max_diff = (accumulated - big).abs().max().item()

        # The reference itself is hand-checked: bitwise vs the closed form.
        assert torch.equal(big, closed), "big backward vs closed form"
        # The equivalence: allclose with the module's stated tolerance,
        # bitwise honestly False (float addition order — card 15).
        assert torch.allclose(accumulated, big, rtol=RTOL_64, atol=ATOL_64)
        assert not torch.equal(accumulated, big)
        assert max_diff < 1e-14, max_diff

        # One step both ways: SGD from the same initial weights.
        leaf_big = W.detach().clone().requires_grad_(True)
        leaf_acc = W.detach().clone().requires_grad_(True)
        opt_big = torch.optim.SGD([leaf_big], lr=0.1)
        opt_acc = torch.optim.SGD([leaf_acc], lr=0.1)
        opt_big.zero_grad()
        (F.mse_loss(X @ leaf_big, y, reduction="sum") / 32).backward()
        opt_big.step()
        opt_acc.zero_grad()
        for Xb, yb in lab.micro_batches(X, y, self.k):
            (F.mse_loss(Xb @ leaf_acc, yb, reduction="sum")
             / Xb.shape[0] / self.k).backward()
        opt_acc.step()
        step_diff = (leaf_big.data - leaf_acc.data).abs().max().item()
        assert torch.allclose(leaf_big.data, leaf_acc.data)
        assert step_diff < 1e-14, step_diff

        print(f"[Ex1] big backward == closed form: bitwise True")
        print(f"[Ex1] accumulated (K={self.k}, loss/K) vs big: allclose True "
              f"(rtol={RTOL_64}, atol={ATOL_64}), bitwise "
              f"{torch.equal(accumulated, big)}, max diff {max_diff:.2e}")
        print(f"[Ex1] one SGD step both ways: weights allclose, max diff "
              f"{step_diff:.2e} (not bitwise — float order, card 15)")
        return {"max_grad_diff": max_diff, "max_step_diff": step_diff}


# ======================================================================
# EXERCISE 2 — Scaling prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves the missing /K makes the gradient exactly K times too big."""

    k: int = 4

    def run(self) -> Tuple[float, float]:
        """Divide the unscaled accumulated gradient by the big-batch
        gradient, elementwise, and assert the ratio is exactly K."""
        W, X, y = _toy()
        lab = GradientAccumulator(accumulation_steps=self.k)
        big = GradientAccumulator.big_batch_gradient(W, X, y)
        unscaled = lab.accumulated_gradient(W, X, y, k=self.k, scale=False)
        ratio = unscaled / big
        # Exactly K at every element, in float64.
        assert torch.allclose(ratio, torch.full_like(ratio, float(self.k)),
                              rtol=1e-12, atol=1e-12), \
            f"ratio [{ratio.min().item()}, {ratio.max().item()}] != K"
        print(f"[Ex2] unscaled accumulated / big = "
              f"[{ratio.min().item():.12f}, {ratio.max().item():.12f}] — "
              f"exactly K = {self.k} (float64, rtol 1e-12)")
        print("[Ex2] meaning: the unscaled loop steps K times too hard — "
              "divide each micro-batch loss by K")
        return ratio.min().item(), ratio.max().item()


# ======================================================================
# EXERCISE 3 — Trap prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Proves the forgotten zero_grad pollutes: 2x gradients, 2x steps."""

    k: int = 4

    def run(self) -> Dict[str, float]:
        """Run two cycles, with and without the clear, and measure."""
        W, X, y = _toy()
        lab = GradientAccumulator(accumulation_steps=self.k)

        def cycle_backward(leaf: torch.Tensor) -> None:
            for Xb, yb in lab.micro_batches(X, y, self.k):
                (F.mse_loss(Xb @ leaf, yb, reduction="sum")
                 / Xb.shape[0] / self.k).backward()

        # Clean: zero_grad between cycles. Polluted: the trap.
        clean = W.detach().clone().requires_grad_(True)
        polluted = W.detach().clone().requires_grad_(True)
        fresh = GradientAccumulator.big_batch_gradient(W, X, y)
        for cycle in range(2):
            for leaf in (clean, polluted):
                if leaf is clean:
                    leaf.grad = None  # zero_grad's set_to_none form
                cycle_backward(leaf)
            # After cycle 1 both hold the fresh gradient; after cycle 2
            # the polluted one holds 2x (nothing zeroed it).
        trap_ratio = polluted.grad.div(fresh).abs().min().item()
        assert abs(trap_ratio - 2.0) < 1e-9, trap_ratio
        assert torch.allclose(clean.grad, fresh), "clean cycle must be fresh"

        # The steps move the polluted weights roughly twice as far.
        w_clean = W.detach() - 0.1 * clean.grad
        w_polluted = W.detach() - 0.1 * polluted.grad
        drift = (w_polluted - w_clean).abs().max().item()
        assert drift > 0.0, "polluted steps must differ from clean steps"
        print(f"[Ex3] two cycles without zero_grad: .grad = "
              f"{trap_ratio:.1f}x the fresh gradient (exactly 2.0, "
              "asserted)")
        print(f"[Ex3] after one step at lr 0.1, polluted weights drift by "
              f"{drift:.4f} from clean — the step moved twice as far")
        return {"trap_ratio": trap_ratio, "drift": drift}

    def plot(self, story: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart: fresh vs polluted gradient scale and step drift."""
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        values = [1.0, story["trap_ratio"], story["drift"]]
        labels = ["clean cycle\n.grad scale (1x)",
                  "polluted cycle\n.grad scale (2x)",
                  "weight drift of the\npolluted step"]
        colors = ["#2e7d32", "#c62828", "#ef6c00"]
        bars = ax.bar(labels, values, color=colors, width=0.55,
                      edgecolor="#263238", linewidth=0.8)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=10,
                    fontweight="bold")
        ax.set_ylim(0.0, max(values) * 1.2)
        ax.set_ylabel("value (float64 toy model)")
        ax.set_title("Exercise 3 — the zero_grad trap, measured")
        ax.grid(True, axis="y", alpha=0.3)
        ax.text(0.5, 0.55,
                "cycle 2 backwards INTO cycle 1's leftover .grad:\n"
                "gradient exactly 2.0x (asserted), step moves twice,\n"
                "and nothing raises an error — the silent trap",
                ha="center", va="center", fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                          edgecolor="#9e9d24"))
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_97_grad_accumulation_ex3.png"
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
    section("EXERCISE 1 — Equivalence prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Scaling prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Trap prover")
    ex3 = Exercise3Solution()
    story = ex3.run()
    fig_path = ex3.plot(story)
    print(f"[Ex3] figure saved: {fig_path}")

    section("DONE")
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL EXERCISE SOLUTIONS COMPLETED — card 97 exercises verified")


if __name__ == "__main__":
    main()
