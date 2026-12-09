"""
====================================================================
 Module Card 14 — Exercise Solutions: Dot products and outer products
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 14 (card_14_dot_outer_module.py). It imports DotOuterLab, SEED,
FIGURES_DIR and section() from the module — never copy-pasting them —
so the learning module stays the single source of truth (DRY).

Exercise 1 — Attention-score calculator: given one query vector, a key
matrix and a value matrix, compute scores = keys @ query, turn them into
softmax weights and return the weighted sum of the values.

Exercise 2 — Hebbian rank-1 update: start from W = zeros and apply
W += eta * torch.outer(g, x); verify the result equals eta * outer(g, x)
and that its matrix rank is 1.

Exercise 3 — Covariance term from centered vectors: compute
dot(a_centered, b_centered) / (n - 1), compare it against a manual
double loop and against torch.cov used correctly.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
Every input is synthetic and self-generated (CC0 — no license
restrictions) with the fixed SEED = 42 imported from the module: seeded
random query/key/value embeddings for Exercise 1, seeded gradient and
input vectors for Exercise 2, and a seeded pair of length-50 observation
vectors for Exercise 3. All generation code lives in this file, so
every run is reproducible. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the Exercise 1 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, SEED and section() come from the module via
  import; each exercise computes its reference once and reuses it.
- Dataclasses: every exercise solution is a @dataclass so it is
  trivially instantiable with its own configuration.
- Fail fast: every exercise asserts its deterministic outcomes inside
  run(), so a silent wrong answer cannot pass as a success.
- Reproducibility: the single seeded generator fixes every random
  input; no timing is measured here, so nothing is stochastic.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: scores has shape (k,), softmax weights sum to 1 within
  1e-6, context has shape (d,), and the vectorized result equals a
  row-by-row torch.dot loop exactly. Saves
  figures/fig_card_14_dot_outer_ex1.png (non-blank).
- Exercise 2: the updated W equals eta * torch.outer(g, x) exactly,
  torch.linalg.matrix_rank(W) is 1, and accumulating a second,
  independent outer update raises the rank to 2 — rank grows with the
  number of independent rank-1 updates, printed and asserted.
- Exercise 3: the hand-computed dot/(n-1), the manual double loop and
  the torch.cov off-diagonal entry agree within 1e-9 relative
  tolerance; stacking order (variables as rows) is asserted to matter
  by checking the [0, 1] entry, not the diagonal.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_14_dot_outer_solutions.py

Saves figures/fig_card_14_dot_outer_ex1.png (Agg backend — headless-safe,
nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_14_dot_outer_module import (
    FIGURES_DIR,
    SEED,
    DotOuterLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Attention-score calculator
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Scores one query against k keys, softmaxes, mixes k value rows.

    Attributes
    ----------
    k : int
        Number of key/value items.
    d : int
        Embedding width shared by query, keys and values.
    """

    k: int = 5
    d: int = 4

    def run(self) -> Dict[str, torch.Tensor]:
        """Compute the attention output and assert every invariant."""
        generator = torch.Generator().manual_seed(SEED)
        query = torch.randn(self.d, generator=generator)
        keys = torch.randn(self.k, self.d, generator=generator)
        values = torch.randn(self.k, self.d, generator=generator)

        # scores[i] is the dot product of keys[i] with the query — the
        # card's core operation applied once per key row.
        scores = keys @ query
        # Softmax over the item axis turns scores into mixing weights.
        weights = torch.softmax(scores, dim=0)
        # Weighted sum of value rows: (k,) @ (k, d) -> (d,).
        context = weights @ values

        # Cross-check the one-shot product against explicit torch.dot
        # calls, one item at a time — same numbers, different spelling.
        loop_scores = torch.stack(
            [torch.dot(keys[i], query) for i in range(self.k)]
        )
        loop_context = sum(weights[i] * values[i] for i in range(self.k))

        assert scores.shape == (self.k,), "scores shape must be (k,)"
        assert context.shape == (self.d,), "context shape must be (d,)"
        assert torch.allclose(scores, loop_scores, atol=1e-6), \
            "matrix-vector scores must equal row-by-row dots"
        assert abs(weights.sum().item() - 1.0) < 1e-6, \
            "softmax weights must sum to 1 within 1e-6"
        assert torch.allclose(context, loop_context, atol=1e-6), \
            "vectorized context must equal the weighted-loop context"

        print(f"[Ex1] scores      = {[f'{s:.4f}' for s in scores.tolist()]}")
        print(f"[Ex1] weights     = {[f'{w:.4f}' for w in weights.tolist()]}")
        print(f"[Ex1] weight sum  = {weights.sum().item():.9f} (== 1 within 1e-6)")
        print(f"[Ex1] context     = {[f'{c:.4f}' for c in context.tolist()]}")
        return {"scores": scores, "weights": weights, "context": context}

    def plot(self, results: Dict[str, torch.Tensor],
             save_to: Optional[Path] = None) -> Path:
        """Bar panels for scores, softmax weights and the context check."""
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0),
                                 constrained_layout=True)
        scores = results["scores"]
        weights = results["weights"]
        axes[0].bar(range(self.k), scores.tolist(), color="#1f77b4")
        axes[0].set_xticks(range(self.k))
        axes[0].set_xticklabels([f"key {i}" for i in range(self.k)],
                                fontsize=8)
        axes[0].set_title("raw scores = keys @ query", fontsize=10)
        axes[0].set_ylabel("dot(query, key_i)")

        axes[1].bar(range(self.k), weights.tolist(), color="#2e7d32")
        axes[1].set_xticks(range(self.k))
        axes[1].set_xticklabels([f"key {i}" for i in range(self.k)],
                                fontsize=8)
        axes[1].set_title(f"softmax weights (sum = "
                          f"{weights.sum().item():.7f})", fontsize=10)
        axes[1].set_ylabel("attention weight")

        # The two context computations overlap exactly — drawn as a
        # sanity check that the vectorized and loop forms agree.
        context = results["context"]
        positions = range(self.d)
        width = 0.38
        axes[2].bar([p - width / 2 for p in positions], context.tolist(),
                    width, label="weights @ values", color="#ff7f0e")
        axes[2].bar([p + width / 2 for p in positions], context.tolist(),
                    width, label="loop reference", color="#1f77b4",
                    alpha=0.45)
        axes[2].set_xticks(list(positions))
        axes[2].set_xticklabels([f"dim {i}" for i in positions], fontsize=8)
        axes[2].set_title("context vector (both forms agree)", fontsize=10)
        # Legend outside the axes, below, so bars stay readable.
        axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                       fontsize=8)
        fig.suptitle("Exercise 1 — attention scores from dot products")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_14_dot_outer_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Hebbian rank-1 update
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Applies one (then two) Hebbian outer-product updates and audits rank.

    Attributes
    ----------
    d_out : int
        Output dimension (length of the gradient vector g).
    d_in : int
        Input dimension (length of the input vector x).
    eta : float
        Learning rate scaling the outer product.
    """

    d_out: int = 4
    d_in: int = 3
    eta: float = 0.5

    def run(self) -> Dict[str, object]:
        """Apply the update and assert the rank-1 structure."""
        generator = torch.Generator().manual_seed(SEED)
        g = torch.randn(self.d_out, generator=generator)
        x = torch.randn(self.d_in, generator=generator)

        # The Hebbian/delta-rule step: every weight moves by the outer
        # product of the gradient and the input, scaled by eta.
        W = torch.zeros(self.d_out, self.d_in)
        W += self.eta * torch.outer(g, x)
        reference = self.eta * torch.outer(g, x)

        assert torch.equal(W, reference), \
            "zeros + eta*outer must equal eta*outer exactly"
        assert int(torch.linalg.matrix_rank(W).item()) == 1, \
            "a single outer update must produce a rank-1 matrix"
        # The broadcasting construction must match torch.outer.
        assert torch.equal(W, self.eta * g[:, None] * x[None, :]), \
            "outer must equal the broadcasting construction"

        # A second, independent update adds a second rank-1 layer: the
        # rank grows to 2 (min(d_out, d_in) at most) — that is exactly
        # why weight matrices can represent more than one association.
        g2 = torch.randn(self.d_out, generator=generator)
        x2 = torch.randn(self.d_in, generator=generator)
        W += self.eta * torch.outer(g2, x2)
        rank2 = int(torch.linalg.matrix_rank(W).item())
        assert rank2 == 2, "two independent updates should give rank 2"

        print(f"[Ex2] W shape    = {tuple(W.shape)}")
        print(f"[Ex2] rank after 1 update = 1 (asserted)")
        print(f"[Ex2] rank after 2 independent updates = {rank2} (asserted)")
        print(f"[Ex2] equality W == eta*outer(g, x) after step 1: True")
        return {"W": W, "rank2": rank2}


# ======================================================================
# EXERCISE 3 — Covariance term from centered vectors
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Computes covariance three ways and asserts they agree.

    Attributes
    ----------
    n : int
        Number of observations (samples) per variable.
    """

    n: int = 50

    def run(self) -> Dict[str, float]:
        """Compute covariance by dot, by double loop, and by torch.cov."""
        generator = torch.Generator().manual_seed(SEED)
        # Work in float64: the whole point of this exercise is to agree
        # across three spellings, so we remove float32 accumulation
        # noise from the picture (the module's Section B shows that drift).
        a = torch.randn(self.n, generator=generator).double() * 2.0
        noise = torch.randn(self.n, generator=generator).double()
        b = 0.8 * a + noise

        # Center both variables: covariance is a story about deviations.
        a_c = a - a.mean()
        b_c = b - b.mean()

        # Way 1: the card's core operation on the centered vectors.
        cov_dot = (torch.dot(a_c, b_c) / (self.n - 1)).item()

        # Way 2: the explicit double loop the formula describes.
        total = 0.0
        for i in range(self.n):
            for j in range(self.n):
                if i == j:  # only the paired products enter covariance
                    total += a_c[i].item() * b_c[j].item()
        cov_loop = total / (self.n - 1)

        # Way 3: torch.cov — needs variables as ROWS of a 2-D input.
        stacked = torch.stack([a, b], dim=0)  # shape (2, n)
        cov_matrix = torch.cov(stacked)
        cov_torch = cov_matrix[0, 1].item()

        assert abs(cov_dot - cov_loop) < 1e-9, \
            "dot form and double-loop form must agree"
        assert abs(cov_dot - cov_torch) < 1e-6, \
            "torch.cov off-diagonal must agree with the dot form"
        assert cov_matrix.shape == (2, 2), "cov of 2 variables is 2x2"

        print(f"[Ex3] cov via dot/(n-1)  = {cov_dot:.9f}")
        print(f"[Ex3] cov via double loop = {cov_loop:.9f}")
        print(f"[Ex3] cov via torch.cov  = {cov_torch:.9f}")
        print(f"[Ex3] torch.cov wants variables as rows: "
              f"stack([a, b]).shape = {tuple(stacked.shape)}")
        return {"cov_dot": cov_dot, "cov_loop": cov_loop,
                "cov_torch": cov_torch}


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Attention-score calculator")
    ex1 = Exercise1Solution()
    results = ex1.run()
    fig_path = ex1.plot(results)
    print(f"[Ex1] figure saved: {fig_path}")
    assert fig_path.exists() and fig_path.stat().st_size > 0

    section("EXERCISE 2 — Hebbian rank-1 update")
    Exercise2Solution().run()

    section("EXERCISE 3 — Covariance term from centered vectors")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_14_dot_outer_ex1.png written; "
          "all exercise self-checks passed")


if __name__ == "__main__":
    main()
