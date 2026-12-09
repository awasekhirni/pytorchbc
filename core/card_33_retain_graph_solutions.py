"""
====================================================================
 Module Card 33 — Exercise Solutions: Retaining graphs
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 33 (card_33_retain_graph_module.py). It imports the core
class GraphRetainer, SEED, FIGURES_DIR and section() from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Multi-head trainer: build a shared-trunk graph with two
loss heads; backward each head (the first with retain_graph=True)
and assert the combined gradients equal the gradients from one
backward on the summed loss.

Exercise 2 — Retain-vs-free prover: catch the exact RuntimeError
from a second backward without retain, then run the identical call
sequence with retain_graph=True on the first call and assert the
values come out right.

Exercise 3 — Multi-call accumulator: run k = 3 retained backwards
on one loss, assert the gradient is exactly 3x the single gradient,
then zero_() and run one more backward to return to 1x.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module: one random leaf
vector for the multi-head trainer, plus hand-picked head vectors
(a, b) chosen so every gradient is checkable by mental arithmetic.
No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card mandates PyTorch.
- matplotlib >= 3.5 — the Exercise 1 and Exercise 3 figures.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the graph builder, the analytic reference and the
  multi-backward sequences come from the module via import
  (GraphRetainer); no retention recipe is duplicated.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration (head vectors, k).
- Fresh leaves per experiment: each solution builds its own fresh
  clone of the leaf so one exercise's retained graph cannot pollute
  the next — the same isolation discipline the module uses.
- Determinism: every asserted number has a closed form (scale
  ** layers, 2 * (a + b)); nothing stochastic is asserted anywhere.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: separate retained backwards through the two heads give
  the leaf gradient 2 * (a + b) elementwise, asserted allclose to
  the gradient from one backward on the summed loss; saves
  figures/fig_card_33_retain_graph_ex1.png, non-blank.
- Exercise 2: the free path raises RuntimeError "Trying to backward
  through the graph a second time" (the real message, caught and
  printed); the identical sequence with retain_graph=True on the
  first call yields exactly 2x the analytic single gradient
  (asserted allclose).
- Exercise 3: k = 3 retained backwards on one loss give exactly 3x
  the single gradient (asserted allclose); after zero_() one more
  backward returns to exactly 1x (asserted); saves
  figures/fig_card_33_retain_graph_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_33_retain_graph_solutions.py

Saves figures/fig_card_33_retain_graph_ex1.png and
fig_card_33_retain_graph_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts
alike.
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

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, and the figures directory (DRY).
from card_33_retain_graph_module import (
    FIGURES_DIR,
    SEED,
    GraphRetainer,
    section,
)


# ======================================================================
# EXERCISE 1 — Multi-head trainer
# ======================================================================

@dataclass
class MultiHeadTrainer:
    """
    Two loss heads on one shared trunk, trained the retained way and
    checked against the one-backward-on-the-sum way.

    Attributes
    ----------
    a, b : torch.Tensor
        The head weight vectors; the closed form on the leaf is
        2 * (a + b) with trunk t = x * 2.
    """

    a: torch.Tensor
    b: torch.Tensor

    def __post_init__(self) -> None:
        """Fail fast on non-tensor or mismatched head vectors."""
        for name, vec in (("a", self.a), ("b", self.b)):
            if not isinstance(vec, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(vec).__name__}"
                )
        if self.a.shape != self.b.shape:
            raise ValueError(
                f"head vectors must share a shape, got "
                f"{tuple(self.a.shape)} and {tuple(self.b.shape)}"
            )

    def run(self) -> Dict[str, torch.Tensor]:
        """Backward each head separately; prove it equals the sum path."""
        generator = torch.Generator().manual_seed(SEED)
        leaf = torch.rand(self.a.numel(), generator=generator)
        leaf.requires_grad_(True)
        engine = GraphRetainer(leaf, scale=1.1, layers=2)
        heads = engine.multi_head(self.a, self.b)  # asserts internally
        # The closed form stated in the hint: 2 * (a + b).
        closed = 2 * (self.a + self.b)
        assert torch.allclose(heads["separate"], closed, rtol=1e-6,
                              atol=1e-6)
        print(f"[Ex1] separate retained backwards: "
              f"{heads['separate'].tolist()}")
        print(f"[Ex1] one backward on the sum:      "
              f"{heads['summed'].tolist()}")
        print(f"[Ex1] closed form 2*(a+b):          {closed.tolist()} "
              "-> allclose to both: True")
        return heads

    def plot(self, heads: Dict[str, torch.Tensor],
             save_to: Optional[Path] = None) -> Path:
        """Grouped bars: separate vs summed head gradients per feature."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        n = self.a.numel()
        width = 0.36
        positions = list(range(n))
        bars1 = ax.bar([p - width / 2 for p in positions],
                       heads["separate"].tolist(), width=width,
                       color="#1565c0", label="separate (retained)")
        bars2 = ax.bar([p + width / 2 for p in positions],
                       heads["summed"].tolist(), width=width,
                       color="#2e7d32", label="one backward on the sum")
        for bars in (bars1, bars2):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height(), f"{bar.get_height():.2f}",
                        ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(positions)
        ax.set_xticklabels([f"feature {j}" for j in positions])
        ax.set_ylabel("leaf gradient")
        ax.set_title("Exercise 1 — separate retained backwards == "
                     "backward on the sum")
        # Legend outside the axes so no bar is ever covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  fontsize=8)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_33_retain_graph_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: train two heads, prove the equality."""

    def run(self) -> Path:
        """Run the trainer and save its figure."""
        trainer = MultiHeadTrainer(a=torch.tensor([3.0, 4.0, 5.0]),
                                   b=torch.tensor([5.0, 6.0, 7.0]))
        heads = trainer.run()
        fig_path = trainer.plot(heads)
        print(f"[Ex1] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# EXERCISE 2 — Retain-vs-free prover
# ======================================================================

@dataclass
class RetainVsFreeProver:
    """
    The identical call sequence twice: once with the default free
    behavior (second backward raises), once with retain_graph=True
    on the first call (both backwards succeed and ADD).
    """

    layers: int = 2
    scale: float = 1.1

    def run(self) -> Dict[str, object]:
        """Catch the free failure, prove the retained success."""
        def build() -> torch.Tensor:
            x = torch.tensor([2.0], requires_grad=True)
            h = x
            for _ in range(self.layers):
                h = h * self.scale
            return h.sum()

        # Path 1 (free): first backward frees, second raises.
        z_free = build()
        z_free.backward()
        free_error: Optional[str]
        try:
            z_free.backward()
            free_error = None  # pragma: no cover — build raises by design
        except RuntimeError as exc:
            free_error = str(exc)
        assert free_error is not None and \
            "backward through the graph a second time" in free_error

        # Path 2 (retain): the IDENTICAL sequence, retain on the first
        # call only — done by the module's core (DRY), with values.
        engine = GraphRetainer(torch.tensor([2.0], requires_grad=True),
                               self.scale, self.layers)
        single = engine.single_grad()
        analytic = float(self.scale) ** self.layers
        twice = engine.backward_twice_with_retain()
        assert torch.allclose(single, torch.full((1,), analytic),
                              rtol=1e-6)
        assert torch.allclose(twice, 2 * torch.full((1,), analytic),
                              rtol=1e-6)

        print(f"[Ex2] free path: RuntimeError: {free_error[:60]}...")
        print(f"[Ex2] retained path: both backwards ok, grad = "
              f"{float(twice):.2f} (= 2 x {analytic:.2f}, asserted)")
        return {"free_error": free_error, "retained_grad": twice,
                "single": single}


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: prove both sides of the retain flag."""

    def run(self) -> None:
        """Run the prover; its asserts ARE the exercise."""
        RetainVsFreeProver().run()


# ======================================================================
# EXERCISE 3 — Multi-call accumulator
# ======================================================================

@dataclass
class MultiCallAccumulator:
    """
    k retained backwards on one loss: grad == k x single; then
    zero_() and one more backward returns to exactly 1x.
    """

    k: int = 3

    def run(self) -> Dict[str, torch.Tensor]:
        """Run the k-call sequence and the zero-then-fresh sequence."""
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        leaf = torch.tensor([2.0], requires_grad=True)
        engine = GraphRetainer(leaf, scale=1.1, layers=2)
        single = engine.single_grad()
        # Clone: k_backwards returns the live .grad tensor, and the
        # zero_() below would otherwise mutate our evidence in place.
        k_grad = engine.k_backwards(self.k, retain_all=False).clone()
        assert torch.allclose(k_grad, self.k * single, rtol=1e-6)
        # zero_() then ONE more backward through a FRESH graph: 1x again.
        leaf.grad.zero_()
        engine.build().backward()
        fresh = leaf.grad.clone()
        assert torch.allclose(fresh, single, rtol=1e-6)
        print(f"[Ex3] single: {float(single):.2f}; {self.k} retained "
              f"backwards: {float(k_grad):.2f} (= {self.k} x single)")
        print(f"[Ex3] after zero_() + one backward: {float(fresh):.2f} "
              "(= 1x again, asserted)")
        return {"single": single, "k_grad": k_grad, "fresh": fresh}

    def plot(self, evidence: Dict[str, torch.Tensor],
             save_to: Optional[Path] = None) -> Path:
        """Bars: 1x, k x, and back to 1x after the zero."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        values = [float(evidence["single"]),
                  float(evidence["k_grad"]),
                  float(evidence["fresh"])]
        labels = ["1 backward", f"{self.k} retained backwards",
                  "zero_() + 1 backward"]
        colors = ["#2e7d32", "#ef6c00", "#1565c0"]
        bars = ax.bar(range(len(values)), values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(".grad for x = 2.0")
        ax.set_title("Exercise 3 — k retained calls accumulate, "
                     "zeroing restores 1x")
        # Legend outside the axes so no bar is ever covered.
        ax.legend(bars, [f"{i + 1}x single" for i in range(len(values))],
                  loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  fontsize=8, ncol=3)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_33_retain_graph_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: accumulate k calls, zero, refresh, plot."""

    def run(self) -> Path:
        """Run the accumulator and save its figure."""
        accumulator = MultiCallAccumulator(k=3)
        evidence = accumulator.run()
        fig_path = accumulator.plot(evidence)
        print(f"[Ex3] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Multi-head trainer")
    Exercise1Solution().run()

    section("EXERCISE 2 — Retain-vs-free prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Multi-call accumulator")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_33_retain_graph_ex1.png + "
          "fig_card_33_retain_graph_ex3.png written")


if __name__ == "__main__":
    main()
