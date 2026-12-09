"""
====================================================================
 Module Card 20 — Exercise Solutions: Scatter operations for updating
 values by index
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 20 (card_20_scatter_ops_module.py). It imports the core class
ScatterWriter, SEED, FIGURES_DIR, and section() from the module —
never duplicating the core implementation (DRY).

Exercise 1 — Bag-of-words encoder: encode three documents as token-id
lists; scatter_add_ ones into per-doc count vectors; assert equality
with manual counting and with torch.bincount on the flattened ids.

Exercise 2 — One-hot builder via scatter: build zeros(n, classes) and
scatter 1.0 at each id's column with ids[:, None]; assert equality
with F.one_hot(ids, classes).float().

Exercise 3 — Gradient bridge: source (V, d) with requires_grad, ids
with duplicates, gathered = source[ids]; gathered.sum().backward();
assert source.grad equals the scatter_add accumulation pattern.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every tensor is synthetic and self-generated (CC0) with the
fixed SEED = 42 imported from the module: a hand-authored three-token
document corpus (token ids small enough to count by eye), a seeded
class-id vector for the one-hot grid, and a seeded (6, 3) embedding
matrix for the gradient bridge. No dataset name, URL, or license is
claimed; every value is reproducible from the code in this file.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ScatterWriter, SEED, FIGURES_DIR, and section() come from the
  module via import; the per-document scatter loop exists once, and
  the witnesses (manual loop, bincount) are computed independently.
- Dataclasses: every exercise solution is a @dataclass, trivially
  configurable and instantiable.
- Determinism where possible, honest labels where not: the fixed seed
  makes every tensor identical run to run; all assertions are over
  deterministic invariants and there are no timing outputs to label.
- Independent witnesses: every scatter result is asserted against at
  least one computation that does not use scatter at all.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the (3, 5) count matrix from scatter_add_ equals both
  the manual double-loop recount and torch.bincount over the
  concatenated ids, row by row (asserted); the count matrix sums to
  the total token count (asserted); the figure
  figures/fig_card_20_scatter_ops_ex1.png is saved non-blank
  (asserted).
- Exercise 2: zeros + scatter(1, ids[:, None], 1.0) equals
  F.one_hot(ids, num_classes).float() element for element (asserted
  allclose), each row sums to exactly 1.0 (asserted), and the seeded
  ids round-trip through argmax of the one-hot rows (asserted).
- Exercise 3: after gathering ids [1, 4, 1, 1, 4, 0] from a seeded
  (6, 3) matrix and one backward, source.grad equals the bincount of
  the ids broadcast across all columns (asserted elementwise) — the
  scatter-add accumulation pattern, i.e. gather's backward pass.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_20_scatter_ops_solutions.py

Saves figures/fig_card_20_scatter_ops_ex1.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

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
from card_20_scatter_ops_module import (
    FIGURES_DIR,
    SEED,
    ScatterWriter,
    section,
)


# ======================================================================
# EXERCISE 1 — Bag-of-words encoder
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Encodes token-id documents into a count matrix with scatter_add_.

    Attributes
    ----------
    documents : list of int lists
        One token-id list per document (the toy corpus, countable by
        eye: doc 0 = [0, 1, 1], doc 1 = [3, 3, 3], doc 2 = [0, 2, 4]).
    vocab_size : int
        Number of vocabulary slots (columns of the count matrix).
    """

    documents: List[List[int]] = None  # type: ignore[assignment]
    vocab_size: int = 5

    def __post_init__(self) -> None:
        """Default the corpus once (dataclass + mutable default safety)."""
        if self.documents is None:
            self.documents = [[0, 1, 1], [3, 3, 3], [0, 2, 4]]

    def run(self) -> torch.Tensor:
        """scatter_add_ the ones; verify against loop + bincount."""
        n_docs = len(self.documents)
        counts = torch.zeros(n_docs, self.vocab_size)
        manual = torch.zeros(n_docs, self.vocab_size)
        for doc_id, token_ids in enumerate(self.documents):
            ids = torch.tensor(token_ids, dtype=torch.long)
            ones = torch.ones(len(token_ids))
            # One scatter per document: each token delivers a package
            # worth 1 to its slot, and duplicates stack (segment sum).
            ScatterWriter(counts[doc_id], ids, ones).accumulate(0)
            for token in token_ids:  # independent witness, no scatter
                manual[doc_id, token] += 1.0
        print(f"[Ex1] documents: {self.documents}")
        print(f"[Ex1] scatter_add_ counts:\n{counts.int()}")
        print(f"[Ex1] manual recount equal: {torch.equal(counts, manual)}")
        assert torch.equal(counts, manual)

        # Third witness: bincount over the FLATTENED corpus, reshaped
        # per document (each row has its own length here, so compare
        # per row via bincount on that row's ids).
        for doc_id, token_ids in enumerate(self.documents):
            row_bincount = torch.bincount(
                torch.tensor(token_ids), minlength=self.vocab_size
            ).to(torch.float32)
            assert torch.equal(counts[doc_id], row_bincount)
        assert counts.sum().item() == sum(
            len(tokens) for tokens in self.documents
        )
        print("[Ex1] every row equals its torch.bincount; the matrix sums "
              "to the total token count")
        return counts

    def plot(self, counts: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Heatmap of the (docs, vocab) count matrix; returns the path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        heatmap = counts.to(torch.float64).numpy()
        ax.imshow(heatmap, cmap="Greens", aspect="auto", vmin=0.0)
        for doc in range(counts.shape[0]):
            for token in range(counts.shape[1]):
                value = int(counts[doc, token])
                ax.text(token, doc, str(value), ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="white" if value >= 2 else "#1b5e20")
        ax.set_xticks(range(counts.shape[1]))
        ax.set_xticklabels([f"token {t}" for t in range(counts.shape[1])])
        ax.set_yticks(range(counts.shape[0]))
        ax.set_yticklabels([f"doc {d}" for d in range(counts.shape[0])])
        ax.set_xlabel("vocabulary slot (token id)")
        ax.set_ylabel("document")
        ax.set_title("Exercise 1 — bag-of-words via scatter_add_ "
                     "(cell = stacked ones)")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_20_scatter_ops_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — One-hot builder via scatter
# ======================================================================

@dataclass
class Exercise2Solution:
    """Builds one-hot rows with a bare scatter and checks F.one_hot."""

    num_classes: int = 5

    def run(self) -> torch.Tensor:
        """Scatter 1.0 at each id's column; assert against F.one_hot."""
        generator = torch.Generator().manual_seed(SEED)
        ids = torch.randint(0, self.num_classes, (6,), generator=generator)
        # The idiom: zeros grid + the promoted column index + value 1.0.
        built = torch.zeros(ids.numel(), self.num_classes).scatter(
            1, ids[:, None], 1.0
        )
        reference = F.one_hot(ids, self.num_classes).float()
        print(f"[Ex2] seeded ids: {ids.tolist()}")
        print(f"[Ex2] scatter one-hot == F.one_hot: "
              f"{torch.allclose(built, reference)}")
        print(f"[Ex2] row sums all exactly 1.0: "
              f"{bool((built.sum(1) == 1.0).all())}")
        assert torch.allclose(built, reference)
        assert bool((built.sum(1) == 1.0).all())
        # Round trip: the one-hot grid carries the ids — argmax over the
        # columns must return them (card 16's operation as the witness).
        assert torch.equal(built.argmax(dim=1), ids)
        return built


# ======================================================================
# EXERCISE 3 — Gradient bridge
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Shows gather's backward pass IS scatter_add: a duplicate-heavy
    gather produces source.grad equal to the per-row use counts,
    broadcast across every column.
    """

    vocab_size: int = 6
    dim: int = 3

    def run(self) -> torch.Tensor:
        """Gather with duplicates, backward, assert the accumulation."""
        generator = torch.Generator().manual_seed(SEED)
        source = torch.randn(
            self.vocab_size, self.dim, generator=generator
        ).requires_grad_(True)
        ids = torch.tensor([1, 4, 1, 1, 4, 0])  # duplicates: 1 thrice, 4 twice
        gathered = source[ids]
        assert gathered.shape == (6, 3)
        gathered.sum().backward()
        grad = source.grad  # type: ignore[union-attr]

        counts = torch.bincount(ids, minlength=self.vocab_size)
        expected = counts.to(torch.float32)[:, None].expand(
            self.vocab_size, self.dim
        )
        print(f"[Ex3] ids {ids.tolist()} gathered from a seeded "
              f"({self.vocab_size}, {self.dim}) matrix")
        print(f"[Ex3] grad column {grad[:, 0].int().tolist()} == bincount "
              f"{counts.tolist()} — scatter-add accumulation")
        print(f"[Ex3] every column repeats the same counts: "
              f"{torch.equal(grad, expected)}")
        assert torch.equal(grad, expected)
        # The forward values also round-trip: the gathered rows are
        # exactly the source rows the ids name (card 19's guarantee).
        assert torch.equal(gathered[2], source[1])
        assert torch.equal(gathered[4], source[4])
        return grad


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Bag-of-words encoder")
    ex1 = Exercise1Solution()
    counts = ex1.run()
    fig_path = ex1.plot(counts)
    assert fig_path.exists() and fig_path.stat().st_size > 0

    section("EXERCISE 2 — One-hot builder via scatter")
    Exercise2Solution().run()

    section("EXERCISE 3 — Gradient bridge")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_20_scatter_ops_ex1.png written")


if __name__ == "__main__":
    main()
