"""
====================================================================
 Module Card 13 — Exercise Solutions: Matrix multiplication (matmul, @, bmm)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 13 (card_13_matmul_bmm_module.py). It imports MatmulEngine,
hand_matmul, SEED, FIGURES_DIR and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Hand-matmul validator: compute C[i, j] with a triple loop
for small seeded matrices, assert torch.allclose against @, and print
the FLOP count.

Exercise 2 — Linear-layer replica: implement linear(x, W, b) =
x @ W.T + b, instantiate torch.nn.Linear, copy seeded weights in, and
assert the outputs match.

Exercise 3 — Attention score computer: build seeded Q (b, m, d) and
K (b, n, d), compute scores = Q @ K.transpose(-2, -1), assert the
shape (b, m, n) and verify one score cell equals the corresponding
dot product.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
Every input is a self-generated synthetic tensor (CC0) built with the
fixed SEED = 42 imported from the module, so every run is identical.
No dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; torch.nn powers the
  linear-layer replica)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: hand_matmul, MatmulEngine, SEED and section() come from the
  module via import; the triple loop exists exactly once in the
  curriculum's codebase.
- Dataclasses: every exercise runner is a @dataclass so it is trivially
  instantiable with its own configuration.
- Single responsibility: compute (run) and draw (plot) are separate
  methods; the linear replica never calls the library forward it is
  being compared against, except for the assertion itself.
- Determinism: every input flows from SEED; there are no wall-clock
  timings in these solutions, so everything asserted is deterministic.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for the seeded (4, 3) and (3, 5) matrices the triple
  loop equals the native @ within default allclose tolerances
  (asserted), and the printed FLOP count is 2*4*5*3 = 120.
- Exercise 2: the from-scratch linear(x, W, b) = x @ W.T + b equals the
  torch.nn.Linear module's forward output with the same seeded weights
  copied in (asserted with allclose), and equals F.linear directly
  (asserted); the printout names the (out_features, in_features) layout
  rule from the card's notes.
- Exercise 3: with the seeded Q (2, 3, 5) and K (2, 4, 5), the scores
  tensor has shape (2, 3, 4) (asserted), scores[0, 1, 2] equals the dot
  product of Q[0, 1] and K[0, 2] (asserted with allclose), and
  figures/fig_card_13_matmul_bmm_ex3.png is saved, non-blank, showing
  the batch-0 score matrix as a heatmap with the verified cell marked.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_13_matmul_bmm_solutions.py

Saves figures/fig_card_13_matmul_bmm_ex3.png (Agg backend —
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
from matplotlib.patches import Rectangle

import torch
import torch.nn as nn
import torch.nn.functional as F

# The module file is the single source of truth for the engine, the
# hand-rolled triple loop, the seed, and the figures directory.
from card_13_matmul_bmm_module import (
    FIGURES_DIR,
    SEED,
    MatmulEngine,
    hand_matmul,
    section,
)


# ======================================================================
# EXERCISE 1 — Hand-matmul validator
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: triple loop vs native kernel + FLOP count."""

    m: int = 4
    k: int = 3
    n: int = 5

    def run(self) -> Dict[str, object]:
        """Compare the hand-written triple loop against @ on seed data."""
        generator = torch.Generator().manual_seed(SEED)
        a = torch.randn(self.m, self.k, generator=generator)
        b = torch.randn(self.k, self.n, generator=generator)
        engine = MatmulEngine(a=a, b=b)
        hand = hand_matmul(a, b)      # the definition, in three loops
        native = engine.matmul()       # the optimized kernel
        assert torch.allclose(hand, native), "hand loop != native kernel"
        assert engine.flops() == 2 * self.m * self.n * self.k, "FLOPs wrong"
        max_diff = (hand - native).abs().max().item()
        print(f"[Ex1] a {tuple(a.shape)} @ b {tuple(b.shape)} -> "
              f"{tuple(native.shape)}")
        print(f"[Ex1] triple loop == native @ (allclose): True "
              f"(max abs diff {max_diff:.2e})")
        print(f"[Ex1] FLOPs = 2*m*n*k = 2*{self.m}*{self.n}*{self.k} = "
              f"{engine.flops()}")
        return {"a": a, "b": b, "hand": hand, "native": native,
                "flops": engine.flops()}


# ======================================================================
# EXERCISE 2 — Linear-layer replica
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: rebuild nn.Linear from x @ W.T + b."""

    in_features: int = 3
    out_features: int = 5
    batch: int = 2

    def run(self) -> Dict[str, object]:
        """Copy seeded weights into a real module and match it exactly."""
        generator = torch.Generator().manual_seed(SEED)
        weight = torch.randn(  # the card's layout: (out_features, in_features)
            self.out_features, self.in_features, generator=generator
        )
        bias = torch.randn(self.out_features, generator=generator)
        x = torch.randn(self.batch, self.in_features, generator=generator)

        # The from-scratch replica — no library forward inside it.
        def linear(x: torch.Tensor, weight: torch.Tensor,
                   bias: torch.Tensor) -> torch.Tensor:
            """y = x @ W.T + b, the exact computation nn.Linear performs."""
            return x @ weight.T + bias

        manual = linear(x, weight, bias)

        # A real torch module, loaded with the SAME seeded parameters.
        module = nn.Linear(self.in_features, self.out_features, bias=True)
        with torch.no_grad():  # copy_ is in-place: stay out of the graph
            module.weight.copy_(weight)
            module.bias.copy_(bias)
        module_out = module(x)
        reference = F.linear(x, weight, bias)

        assert torch.allclose(manual, module_out), "replica != nn.Linear"
        assert torch.allclose(manual, reference), "replica != F.linear"
        assert module.weight.shape == (self.out_features, self.in_features)
        print(f"[Ex2] W layout: {tuple(module.weight.shape)} = "
              f"(out_features, in_features) — the transpose is mandatory")
        print(f"[Ex2] linear(x, W, b) == nn.Linear(x) with copied weights: "
              f"True (max abs diff "
              f"{(manual - module_out).abs().max().item():.2e})")
        print(f"[Ex2] both also equal F.linear: True")
        return {"manual": manual, "module_out": module_out,
                "reference": reference}


# ======================================================================
# EXERCISE 3 — Attention score computer
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: scores = Q @ K^T with a verified cell."""

    batch: int = 2
    queries: int = 3   # m
    keys: int = 4      # n
    depth: int = 5     # d

    def run(self) -> Dict[str, object]:
        """Compute attention scores and verify one cell as a dot product."""
        generator = torch.Generator().manual_seed(SEED)
        q = torch.randn(self.batch, self.queries, self.depth,
                        generator=generator)
        k = torch.randn(self.batch, self.keys, self.depth,
                         generator=generator)
        engine = MatmulEngine(a=q, b=k.transpose(-2, -1))
        scores = engine.matmul()  # (b, m, n) — Q @ K^T
        assert scores.shape == (self.batch, self.queries, self.keys), (
            "attention score shape wrong"
        )
        # One cell of the batch-0 score matrix is the dot product of the
        # corresponding query and key vectors — the whole engine in one
        # hand check.
        cell = scores[0, 1, 2]
        expected = q[0, 1] @ k[0, 2]
        assert torch.allclose(cell, expected), "score cell != dot product"
        print(f"[Ex3] Q {tuple(q.shape)} @ K.transpose(-2, -1) "
              f"{tuple(k.transpose(-2, -1).shape)} -> "
              f"{tuple(scores.shape)}")
        print(f"[Ex3] scores[0, 1, 2] = {cell.item():.6f} == "
              f"Q[0,1] . K[0,2] = {expected.item():.6f} (allclose: True)")
        print(f"[Ex3] FLOPs for the score tensor: {engine.flops()} "
              f"(2*m*n*d*b = 2*{self.queries}*{self.keys}*{self.depth}*"
              f"{self.batch})")
        return {"q": q, "k": k, "scores": scores}

    def plot(self, artifacts: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Heatmap of the batch-0 score matrix with the verified cell."""
        scores = artifacts["scores"]
        fig, ax = plt.subplots(figsize=(6.0, 4.6), constrained_layout=True)
        matrix = scores[0].detach().numpy()
        im = ax.imshow(matrix, cmap="RdYlBu_r")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center",
                        va="center", fontsize=8)
        # Mark the hand-verified cell: row 1, column 2.
        ax.add_patch(Rectangle((2 - 0.5, 1 - 0.5), 1, 1, fill=False,
                              edgecolor="#2e7d32", linewidth=2.5))
        fig.colorbar(im, ax=ax, label="score (dot product)")
        ax.set_xlabel("key index")
        ax.set_ylabel("query index")
        ax.set_title("Exercise 3 — attention scores Q @ K^T (batch 0), "
                     "verified cell boxed")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_13_matmul_bmm_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Hand-matmul validator")
    ex1 = Exercise1Solution()
    ex1.run()

    section("EXERCISE 2 — Linear-layer replica")
    Exercise2Solution().run()

    section("EXERCISE 3 — Attention score computer")
    ex3 = Exercise3Solution()
    artifacts = ex3.run()
    fig3 = ex3.plot(artifacts)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_13_matmul_bmm_ex3.png written")


if __name__ == "__main__":
    main()
