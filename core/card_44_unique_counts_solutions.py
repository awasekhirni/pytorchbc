"""
====================================================================
 Module Card 44 — Exercise Solutions: Finding unique elements and
 counts
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 44 (card_44_unique_counts_module.py). It imports
UniqueCounter, SEED, FIGURES_DIR, and section() from the module —
never copy-pasting the core — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Round-trip prover: assert that unique_vals[inverse] == x
for a random seeded tensor, an empty (0,) tensor, a single-element
tensor, and an all-identical tensor.

Exercise 2 — Vocabulary builder: turn a Python list of words into ids
via the inverse mechanism, assert the ids are unique, the inverse
maps back to the original positions, and the counts match
collections.Counter.

Exercise 3 — Column inventory: compute per-column unique counts of a
2-D tensor and assert equality against a manual per-column Python
loop.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic self-generated values (CC0) built
with the fixed SEED = 42 imported from the module: the seeded random
battery of the round-trip prover and the seeded integer matrix of the
column inventory. The word list of the vocabulary exercise is
hard-coded so every reader sees the same sentence. No dataset name,
URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; unique with the
  return_inverse / return_counts flags is the exercised API)
- matplotlib >= 3.5 (Exercise 2 figure)
- Standard library otherwise: collections.Counter, dataclasses,
  pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: UniqueCounter, SEED, FIGURES_DIR, and section() come from the
  module via import; the vocabulary exercise cross-checks its result
  against the module's own vocabulary() instead of duplicating it
  twice.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism everywhere: the seed fixes every input, so every
  assertion is exact (torch.equal, ==) rather than tolerance-based.
- Fail fast: the builders validate their inputs (list of str for the
  vocabulary, 2-D tensor for the inventory) before any torch call.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for all four cases — seeded random (500 floats), empty
  (0,) int64, single element [7], and all-identical [7.0 x 6] — the
  reconstruction unique_vals[inverse] equals the input exactly and
  counts.sum() equals numel; every case prints its verdict and every
  verdict is asserted.
- Exercise 2: the vocabulary of the hard-coded sentence is the sorted
  unique words; ids are unique per word; decoding through the inverse
  reproduces the sentence exactly; the torch counts equal
  collections.Counter for every word; the module's own vocabulary()
  agrees word-for-word and count-for-count; the frequency figure is
  saved as figures/fig_card_44_unique_counts_ex2.png (non-blank).
- Exercise 3: the per-column unique counts of the seeded 7x6 integer
  matrix computed with torch.unique equal the manual Python loop over
  sets, column by column, and equal the module's column_unique_counts;
  the count vector's shape equals the matrix's width.
- The file exits 0 only after every assertion above passed.

SECTION 6 — HOW TO RUN

    python card_44_unique_counts_solutions.py

Saves figures/fig_card_44_unique_counts_ex2.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from collections import Counter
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
# seed, the figures directory, and the section printer — importing
# beats duplicating (DRY).
from card_44_unique_counts_module import (
    FIGURES_DIR,
    SEED,
    UniqueCounter,
    section,
)


# ======================================================================
# EXERCISE 1 — Round-trip prover
# ======================================================================

@dataclass
class RoundTripProver:
    """
    Proves the reconstruction identity unique_vals[inverse] == input on
    the four input shapes where indexing bugs hide.
    """

    def cases(self) -> Dict[str, torch.Tensor]:
        """The four battery inputs: random, empty, single, all-same."""
        generator = torch.Generator().manual_seed(SEED)  # reproducible battery
        return {
            "random seeded (500)": torch.randn(500, generator=generator),
            "empty (0,)": torch.empty(0, dtype=torch.int64),
            "single element": torch.tensor([7]),
            "all identical": torch.full((6,), 7.0),
        }

    def run(self) -> Dict[str, bool]:
        """Assert the identity plus the conservation law on every case."""
        verdicts: Dict[str, bool] = {}
        for name, x in self.cases().items():
            values, inverse, counts = torch.unique(
                x, return_inverse=True, return_counts=True
            )
            rebuilt = values[inverse]  # THE identity under test
            ok = bool(
                torch.equal(rebuilt, x) and int(counts.sum()) == x.numel()
            )
            verdicts[name] = ok
            print(
                f"[Ex1] {name:<22}: values[inverse] == x: {ok} "
                f"(values {values.numel()}, sum(counts) == numel: "
                f"{int(counts.sum()) == x.numel()})"
            )
        assert all(verdicts.values()), "round-trip identity failed somewhere"
        return verdicts


# ======================================================================
# EXERCISE 2 — Vocabulary builder
# ======================================================================

@dataclass
class VocabularyBuilder:
    """
    Builds a word -> id vocabulary through the torch inverse mechanism
    and cross-checks it against collections.Counter and the module.
    """

    def build(self, words: List[str]) -> Dict[str, object]:
        """
        Return the full vocabulary bundle for ``words``.

        Keys of the returned dict: words (sorted unique), ids
        (word -> id), encoded (per-position ids), inverse, counts,
        decoded (the sentence rebuilt through the inverse).
        """
        if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
            raise TypeError("words must be a list of str")
        vocab = sorted(set(words))  # the id of a word = its sorted position
        ids = {word: index for index, word in enumerate(vocab)}
        encoded = torch.tensor([ids[word] for word in words], dtype=torch.int64)
        values, inverse, counts = torch.unique(
            encoded, return_inverse=True, return_counts=True
        )
        decoded = [vocab[int(idx)] for idx in inverse.tolist()]
        return {
            "words": vocab,
            "ids": ids,
            "encoded": encoded,
            "inverse": inverse,
            "counts": counts,
            "decoded": decoded,
        }

    def run(self) -> Path:
        """Assert every vocabulary property and save the frequency figure."""
        tokens = ["red", "blue", "red", "green", "blue", "red", "green", "red"]
        bundle = self.build(tokens)
        vocab: List[str] = bundle["words"]  # type: ignore[assignment]
        ids: Dict[str, int] = bundle["ids"]  # type: ignore[assignment]
        counts: torch.Tensor = bundle["counts"]  # type: ignore[assignment]
        decoded: List[str] = bundle["decoded"]  # type: ignore[assignment]

        # Property 1: one id per word, all ids distinct.
        assert len(set(ids.values())) == len(vocab)
        assert sorted(ids.values()) == list(range(len(vocab)))
        # Property 2: the inverse maps back — decoding rebuilds the sentence.
        assert decoded == tokens, "inverse decode failed"
        # Property 3: torch counts equal collections.Counter, word by word.
        counter = Counter(tokens)
        assert counts.tolist() == [counter[word] for word in vocab], \
            "counts disagree with collections.Counter"

        # Cross-check against the module's own builder (DRY comparison).
        module_result = UniqueCounter().vocabulary(tokens)
        assert module_result.words == vocab, "module vocabulary differs"
        assert module_result.counts.tolist() == counts.tolist(), \
            "module counts differ"
        assert module_result.decode() == tokens, "module decode differs"

        print(f"[Ex2] tokens : {tokens}")
        print(f"[Ex2] vocab  : {vocab}")
        print(f"[Ex2] ids    : {ids}")
        print(f"[Ex2] counts : {counts.tolist()}")
        print(f"[Ex2] decode via inverse == original sentence: {decoded == tokens}")
        print(f"[Ex2] counts == collections.Counter: "
              f"{counts.tolist() == [counter[w] for w in vocab]}")

        fig_path = self._plot(vocab, counts, counter)
        print(f"[Ex2] figure saved: {fig_path}")
        return fig_path

    @staticmethod
    def _plot(vocab: List[str], counts: torch.Tensor, counter: Counter) -> Path:
        """Frequency bars with the Counter values overlaid as markers."""
        positions = torch.arange(len(vocab))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        bars = ax.bar(positions.tolist(), counts.tolist(), width=0.55,
                      color="#4c72b0", label="torch.unique counts")
        counter_values = [counter[word] for word in vocab]
        ax.plot(positions.tolist(), counter_values, "o", color="#c44e52",
                ms=9, mfc="none", mew=2.0, ls="none",
                label="collections.Counter")
        for bar, value in zip(bars, counts.tolist()):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    str(value), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")
        ax.set_xticks(positions.tolist())
        ax.set_xticklabels(vocab)
        ax.set_xlabel("vocabulary word (sorted unique)")
        ax.set_ylabel("occurrences")
        ax.set_title("Exercise 2 — vocabulary counts: torch vs Counter")
        ax.set_ylim(0, max(counter_values) + 1.0)
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                  fontsize=8)
        target = FIGURES_DIR / "fig_card_44_unique_counts_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0, "figure missing"
        return target


# ======================================================================
# EXERCISE 3 — Column inventory
# ======================================================================

@dataclass
class ColumnInventory:
    """
    Per-column distinct-value counts of a 2-D tensor, cross-checked
    against a manual Python loop over sets.
    """

    def counts_torch(self, matrix: torch.Tensor) -> List[int]:
        """Distinct count per column using torch.unique."""
        return [int(torch.unique(matrix[:, j]).numel()) for j in range(matrix.shape[1])]

    def counts_manual(self, matrix: torch.Tensor) -> List[int]:
        """Distinct count per column using a plain Python loop over sets."""
        return [
            len({matrix[i, j].item() for i in range(matrix.shape[0])})
            for j in range(matrix.shape[1])
        ]

    def run(self) -> Dict[str, List[int]]:
        """Compare torch, manual loop, and the module on a seeded matrix."""
        matrix = self._matrix()
        if not isinstance(matrix, torch.Tensor):  # pragma: no cover — by construction
            raise TypeError("seeded matrix must be a tensor")
        torch_counts = self.counts_torch(matrix)
        manual_counts = self.counts_manual(matrix)
        module_counts = UniqueCounter().column_unique_counts(matrix).tolist()

        print(f"[Ex3] matrix ({tuple(matrix.shape)}):\n{matrix.tolist()}")
        print(f"[Ex3] torch per-column unique counts : {torch_counts}")
        print(f"[Ex3] manual loop (sets) counts      : {manual_counts}")
        print(f"[Ex3] module column_unique_counts    : {module_counts}")

        assert torch_counts == manual_counts, "torch vs manual loop disagree"
        assert torch_counts == module_counts, "torch vs module disagree"
        assert len(torch_counts) == matrix.shape[1], "wrong inventory width"
        return {"torch": torch_counts, "manual": manual_counts, "module": module_counts}

    @staticmethod
    def _matrix() -> torch.Tensor:
        """A seeded 7x6 integer matrix with varied per-column cardinality."""
        generator = torch.Generator().manual_seed(SEED)
        return torch.randint(0, 4, (7, 6), generator=generator, dtype=torch.int64)


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Round-trip prover")
    RoundTripProver().run()

    section("EXERCISE 2 — Vocabulary builder")
    VocabularyBuilder().run()

    section("EXERCISE 3 — Column inventory")
    ColumnInventory().run()

    section("DONE")
    print("figures/fig_card_44_unique_counts_ex2.png written")


if __name__ == "__main__":
    main()
