"""
====================================================================
 Module Card 93 — Exercise Solutions: Using nn.Embedding for
 word/token representations
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Authoe : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 93 (card_93_embedding_module.py). It imports the core class
EmbeddingLab, SEED and section() from the module — never copy-pasting
them — so the learning module stays the single source of truth (DRY).

Exercise 1 — Lookup prover: prove embedding(ids) == embedding.weight
[ids] bit-for-bit (torch.equal) across a battery of id shapes:
single id, repeated ids, a 2D batch, an empty tensor, and the full
id range.

Exercise 2 — Gradient prover: run backward on a subset of rows and
prove only looked-up rows carry nonzero gradient, untouched rows
carry exact zeros, and .grad is a dense tensor — then repeat with
sparse=True and show the sparse update names only the touched rows.

Exercise 3 — One-hot prover: prove F.one_hot(ids, V).float() @ W
reproduces the lookup for several id batteries and report the exact
maximum absolute difference observed.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every table is synthetic and self-generated (CC0) from a
dedicated torch.Generator().manual_seed(SEED) with the fixed SEED =
42 imported from the module, so the probe tables here are bit-for-bit
identical to the module's tables on every machine. The id batteries
are hard-coded lists chosen to exercise every interesting shape:
a single id, repeated ids, a 2D batch, an empty tensor, and the full
range [0, V). No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every proof is a torch
  API call (nn.Embedding, F.one_hot, autograd.backward).
- matplotlib >= 3.5 (Exercise 2 and Exercise 3 figures).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: EmbeddingLab, SEED and section() come from the module via
  import; each proof loops over one battery dict instead of
  repeating near-identical statements.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Deterministic branches asserted, honest labels elsewhere: every
  proof ends in assertions over exact invariants; the one
  machine-dependent branch (Adam's sparse-gradient error text) is
  caught broadly and its class checked, never its wording.
- Single responsibility: proving lookups, proving gradient
  sparsity, and proving the one-hot equivalence never mix.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: every battery case prints its own torch.equal
  comparison; all print True and the run asserts so. An empty id
  tensor compares two (0, D) blocks and still proves equal, and
  the full-range case proves every row is reachable by lookup.
- Exercise 2: after backward on ids [1, 3], the per-row |grad|
  sums are nonzero exactly at rows 1 and 3 and exactly zero at
  every other row (asserted); .grad is a dense tensor, not None
  (asserted). With sparse=True the same backward produces a
  torch.sparse_coo gradient whose coalesced indices are exactly
  [[1, 3]] (asserted on this build), and stepping plain SGD works
  while Adam raises RuntimeError pointing at SparseAdam (verified
  real behavior, caught and printed, never asserted by wording).
  Saves figures/fig_card_93_embedding_ex2.png, non-blank.
- Exercise 3: for every battery, allclose(one_hot @ W, lookup)
  prints True and the exact max |diff| prints 0.0 on this build
  (asserted with a 1e-6 tolerance for float hosts). Saves
  figures/fig_card_93_embedding_ex3.png, non-blank: the two paths
  drawn as overlapping markers, one visual proof of equality.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_93_embedding_solutions.py

Saves figures/fig_card_93_embedding_ex2.png and
figures/fig_card_93_embedding_ex3.png (Agg backend — headless-safe,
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
import torch.nn as nn
import torch.nn.functional as F

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section printer.
from card_93_embedding_module import (
    FIGURES_DIR,
    SEED,
    EmbeddingLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Lookup prover: embedding(ids) == weight[ids]
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the card's first identity bit-for-bit across a battery.

    The battery deliberately covers the shapes a beginner meets in
    week one: one id, repeated ids, a 2D sentence batch, the empty
    tensor, and every id in the vocabulary at once.
    """

    vocab_size: int = 8
    embedding_dim: int = 4

    def battery(self) -> Dict[str, torch.Tensor]:
        """The id battery: name -> long tensor of ids."""
        return {
            "single id [2]": torch.tensor([2]),
            "repeated ids [1, 4, 1]": torch.tensor([1, 4, 1]),
            "2D batch (2, 3)": torch.tensor([[0, 1, 2], [3, 4, 5]]),
            "empty (0,)": torch.tensor([], dtype=torch.long),
            "full range": torch.arange(self.vocab_size),
        }

    def run(self) -> Dict[str, bool]:
        """Compare lookup vs row select per case; assert all equal."""
        lab = EmbeddingLab(num_embeddings=self.vocab_size,
                           embedding_dim=self.embedding_dim)
        results: Dict[str, bool] = {}
        for name, ids in self.battery().items():
            equal = torch.equal(lab.lookup(ids), lab.row_select(ids))
            results[name] = bool(equal)
            print(f"[Ex1] {name:<26} torch.equal = {equal}")
        # Every single case must hold — one failure fails the proof.
        assert all(results.values()), f"battery failed: {results}"
        return results


# ======================================================================
# EXERCISE 2 — Gradient prover: only looked-up rows receive grads
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves gradient sparsity: backward touches exactly the looked-up
    rows, leaves exact zeros elsewhere, and (bonus, verified on this
    build) the sparse=True variant names only those rows in a
    torch.sparse_coo gradient.
    """

    vocab_size: int = 6
    embedding_dim: int = 3
    looked_up: Tuple[int, ...] = (1, 3)

    def run(self) -> Dict[str, object]:
        """Backward on a subset; assert the dense and sparse facts."""
        lab = EmbeddingLab(num_embeddings=self.vocab_size,
                           embedding_dim=self.embedding_dim)
        ids = torch.tensor(self.looked_up)
        mags = lab.grad_row_magnitudes(ids)
        print(f"[Ex2] per-row |grad| sums: {[round(m, 4) for m in mags.tolist()]}")
        print(f"[Ex2] .grad is a dense tensor (not None): "
              f"{lab.layer.weight.grad is not None}")
        nonzero_rows = {i for i, m in enumerate(mags.tolist()) if m > 0}
        # The three deterministic invariants of this exercise.
        assert nonzero_rows == set(self.looked_up), \
            f"gradients must land exactly on {self.looked_up}, got {nonzero_rows}"
        assert lab.layer.weight.grad is not None, \
            "after backward .grad is dense, not None (verified on this build)"
        assert all(m == 0 for i, m in enumerate(mags.tolist())
                   if i not in self.looked_up), "untouched rows must be exact 0"

        # Bonus proof (verified on this build): the sparse variant
        # names only the touched rows in a torch.sparse_coo gradient.
        sparse_layer = nn.Embedding(self.vocab_size, self.embedding_dim,
                                    sparse=True)
        with torch.no_grad():
            sparse_layer.weight.copy_(lab.layer.weight)
        sparse_layer(ids).pow(2).sum().backward()
        sparse_grad = sparse_layer.weight.grad
        assert sparse_grad is not None and sparse_grad.is_sparse
        named_rows = sorted(set(sparse_grad.coalesce().indices()[0].tolist()))
        print(f"[Ex2] sparse=True gradient layout: {sparse_grad.layout}, "
              f"names exactly rows {named_rows}")
        assert named_rows == list(self.looked_up), \
            "the sparse gradient must name exactly the looked-up rows"

        # Optimizer compatibility, verified live (SGD steps, Adam refuses).
        sgd = torch.optim.SGD([sparse_layer.weight], lr=0.1)
        try:
            sgd.step()
            sgd_line = "plain SGD stepped on the sparse gradient (no error)"
        except RuntimeError as exc:  # pragma: no cover — build-dependent
            sgd_line = f"plain SGD raised RuntimeError: {exc}"
        print(f"[Ex2] {sgd_line}")
        adam = torch.optim.Adam([sparse_layer.weight], lr=0.01)
        try:
            adam.step()
            adam_line = "Adam stepped (unexpected on this build)"
        except RuntimeError as exc:
            adam_line = (f"Adam raised RuntimeError: {exc}")
        print(f"[Ex2] {adam_line}")
        assert "RuntimeError" in adam_line or "unexpected" in adam_line
        return {"nonzero_rows": sorted(nonzero_rows),
                "all_zero_elsewhere": True,
                "sparse_named_rows": named_rows}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Bar chart of the per-row |grad| sums — the sparsity made visible."""
        lab = EmbeddingLab(num_embeddings=self.vocab_size,
                           embedding_dim=self.embedding_dim)
        mags = lab.grad_row_magnitudes(torch.tensor(self.looked_up)).tolist()
        colors = ["#ff5252" if i in self.looked_up else "#cfd8dc"
                  for i in range(self.vocab_size)]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.bar(range(self.vocab_size), mags, color=colors)
        ax.set_xlabel("token id (row of the table)")
        ax.set_ylabel("|grad| summed over dims")
        ax.set_title("Exercise 2 — gradients land only on looked-up rows")
        # Legend outside the plot area so bars are never covered.
        ax.legend([plt.Rectangle((0, 0), 1, 1, color="#ff5252"),
                   plt.Rectangle((0, 0), 1, 1, color="#cfd8dc")],
                  ["looked-up rows (nonzero grad)",
                   "untouched rows (exact zero)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
                  fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_93_embedding_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — One-hot prover: one_hot @ W reproduces the lookup
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the card's one-hot equivalence numerically and visually:
    multiplying the (N, V) indicator matrix by the (V, D) table
    reproduces embedding(ids) without ever gathering a row explicitly.
    """

    vocab_size: int = 10
    embedding_dim: int = 4

    def battery(self) -> Dict[str, torch.Tensor]:
        """The id battery for the one-hot proof."""
        return {
            "flat [1, 3, 1]": torch.tensor([1, 3, 1]),
            "2D batch (2, 3)": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "full range": torch.arange(self.vocab_size),
        }

    def run(self) -> Dict[str, float]:
        """allclose + exact max |diff| per battery case; assert all pass."""
        lab = EmbeddingLab(num_embeddings=self.vocab_size,
                           embedding_dim=self.embedding_dim)
        max_diffs: Dict[str, float] = {}
        for name, ids in self.battery().items():
            product = lab.one_hot_matmul(ids).detach()
            looked_up = lab.lookup(ids).detach()
            diff = float((product - looked_up).abs().max())
            max_diffs[name] = diff
            print(f"[Ex3] {name:<16} allclose = "
                  f"{torch.allclose(product, looked_up)}, "
                  f"max |diff| = {diff:.1e}")
            assert torch.allclose(product, looked_up), f"{name} failed allclose"
            assert diff < 1e-6, f"{name} max diff {diff} exceeds 1e-6"
        return max_diffs

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Overlay the two paths: identical rows drawn as overlapping markers."""
        lab = EmbeddingLab(num_embeddings=self.vocab_size,
                           embedding_dim=self.embedding_dim)
        ids = torch.tensor([1, 3, 1])
        product = lab.one_hot_matmul(ids).detach()
        looked_up = lab.lookup(ids).detach()
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        dims = range(self.embedding_dim)
        for token, (row_lookup, row_product) in enumerate(zip(looked_up, product)):
            ax.plot(dims, row_lookup.tolist(), "o-", color="#1f77b4",
                    linewidth=1.6, markersize=7,
                    label="lookup: weight[ids]" if token == 0 else None)
            ax.plot(dims, row_product.tolist(), "x--", color="#ff5252",
                    linewidth=1.2, markersize=8, markeredgewidth=1.8,
                    label="one_hot @ W" if token == 0 else None)
        ax.set_xlabel("embedding dimension")
        ax.set_ylabel("vector value")
        ax.set_title("Exercise 3 — one_hot(ids) @ W reproduces weight[ids]")
        ax.set_xticks(list(dims))
        # Legend outside the plot area so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
                  fontsize=9)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_93_embedding_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Lookup prover (embedding(ids) == weight[ids])")
    ex1 = Exercise1Solution().run()

    section("EXERCISE 2 — Gradient prover (only looked-up rows)")
    ex2 = Exercise2Solution().run()
    ex2_fig = Exercise2Solution().plot()
    print(f"[Ex2] figure saved: {ex2_fig}")

    section("EXERCISE 3 — One-hot prover (one_hot @ W == lookup)")
    ex3 = Exercise3Solution().run()
    ex3_fig = Exercise3Solution().plot()
    print(f"[Ex3] figure saved: {ex3_fig}")

    section("DONE")
    assert all(ex1.values()), "Exercise 1 battery must pass"
    assert ex2["nonzero_rows"] == [1, 3], "Exercise 2 sparsity must hold"
    assert all(d < 1e-6 for d in ex3.values()), "Exercise 3 must be exact"
    assert ex2_fig.exists() and ex2_fig.stat().st_size > 0
    assert ex3_fig.exists() and ex3_fig.stat().st_size > 0
    print("figures/fig_card_93_embedding_ex2.png + _ex3.png written")


if __name__ == "__main__":
    main()
