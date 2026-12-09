"""
====================================================================
 Module Card 92 — Exercise Solutions: Packing padded sequences
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 92 (card_92_packed_sequences_module.py). It imports
PackedSequencesLab, SEED, FIGURES_DIR, and section() from the module —
never duplicating the core implementation — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Round-trip prover: build a seeded ragged batch, pad it,
pack it, run it through nn.LSTM, unpack it, and assert every row's
outputs equal running that sequence alone through the same weights
(allclose, 1e-6).

Exercise 2 — Zero-pad prover: assert that unpacked positions beyond
each true length are exactly 0.0, that total_length=7 extends rows
with zeros too, and that padding_value=-9 puts -9 where the sentinel
is wanted.

Exercise 3 — Sortedness prover: assert enforce_sorted=False on the
raw batch equals enforce_sorted=True on the pre-sorted batch
(torch.equal on .data and .batch_sizes), that the index fields are
None under True, and that unsorted lengths under True raise the
documented RuntimeError.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: everything is synthetic and
self-generated (CC0 — no license restrictions), drawn from
PackedSequencesLab.make_ragged_sequences — private torch.Generator
objects seeded with the imported SEED = 42, so every sequence is
bit-identical on every run and host. No external dataset name, URL,
or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: pack_padded_sequence,
  pad_packed_sequence, nn.LSTM are the card's named machinery)
- matplotlib >= 3.5 (three exercise figures; Agg backend — headless)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: PackedSequencesLab, SEED, FIGURES_DIR, and section() come from
  the module via import; the lab's own build_lstm() guarantees the
  same weights for pipeline and solo comparisons.
- Dataclasses: every exercise is a @dataclass with its configuration
  as fields, trivially instantiable and inspectable.
- Determinism where possible: every run() asserts real invariants
  under the fixed seed; nothing stochastic is asserted.
- Fail fast: each run() checks its outcomes with assertions instead
  of printing numbers and hoping.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for seeded lengths (4, 2, 7, 1) the round trip
  pad -> pack -> LSTM -> unpack reproduces every row's solo outputs
  at 1e-6 (all four rows asserted True), and the packed h_n equals
  each row's true final hidden state. Saves
  figures/fig_card_92_packed_sequences_ex1.png, non-blank.
- Exercise 2: positions beyond each true length are exactly 0.0;
  total_length=9 pads rows out to 9 steps with zeros again;
  padding_value=-9 writes -9.0 into every pad position; out_lengths
  equal the input lengths in the original batch order. Saves
  figures/fig_card_92_packed_sequences_ex2.png, non-blank.
- Exercise 3: enforce_sorted=False on the raw batch and
  enforce_sorted=True on the pre-sorted batch produce byte-identical
  .data and .batch_sizes (torch.equal); under True both index fields
  are None; unsorted lengths under True raise RuntimeError "must be
  sorted in decreasing order", caught and printed. Saves
  figures/fig_card_92_packed_sequences_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_92_packed_sequences_solutions.py

Saves figures/fig_card_92_packed_sequences_ex1/2/3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core lab, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_92_packed_sequences_module import (
    FIGURES_DIR,
    SEED,
    PackedSequencesLab,
    section,
)
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ======================================================================
# EXERCISE 1 — Round-trip prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the round trip is faithful: the packed pipeline reproduces
    exactly what running each sequence alone produces.
    """

    lengths: Tuple[int, ...] = (4, 2, 7, 1)

    def run(self) -> Dict[str, object]:
        """
        Pad -> pack -> LSTM -> unpack, then compare row by row with
        solo runs through the same weights.
        """
        if not self.lengths or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in self.lengths
        ):
            raise ValueError(f"lengths must be positive ints, got {self.lengths}")
        lab = PackedSequencesLab()
        sequences = lab.make_ragged_sequences(self.lengths)
        result = lab.run_pipeline(sequences)
        unpacked = result["unpacked"]  # type: ignore[index]
        out_lengths = result["out_lengths"]  # type: ignore[index]
        h_n = result["h_n"]  # type: ignore[index]
        lengths = result["lengths"]  # type: ignore[index]
        model = lab.build_lstm()  # same seed -> same weights, fair compare
        per_row: List[bool] = []
        hidden_ok: List[bool] = []
        max_diffs: List[float] = []
        for i, seq in enumerate(sequences):
            solo_out, (solo_h, _c) = model(seq.unsqueeze(0))
            length = int(lengths[i])
            diff = float(
                (unpacked[i, :length] - solo_out[0]).abs().max()
            )
            per_row.append(diff < 1e-6)
            hidden_ok.append(
                bool(torch.allclose(h_n[0, i], solo_h[0, -1], atol=1e-6))
            )
            max_diffs.append(diff)
        assert all(per_row), f"round trip diverged: {max_diffs}"
        assert all(hidden_ok), "packed h_n must match each row's real ending"
        assert out_lengths.tolist() == list(self.lengths)  # original order
        print(f"[Ex1] round trip faithful for lengths {list(self.lengths)}: "
              f"max diffs {[f'{d:.1e}' for d in max_diffs]}")
        return result

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """Heatmap of the unpacked outputs; return the saved path."""
        unpacked = result["unpacked"].detach()  # type: ignore[index]
        lengths = result["lengths"]  # type: ignore[index]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        im = ax.imshow(unpacked[:, :, 0].abs().numpy(), cmap="viridis", aspect="auto",
                       vmin=0.0, vmax=float(unpacked[:, :, 0].abs().max()))
        for i in range(unpacked.shape[0]):
            for t in range(unpacked.shape[1]):
                if t >= int(lengths[i]):
                    ax.text(t, i, "0", ha="center", va="center", fontsize=7,
                            color="#e3f2fd")
        ax.set_xlabel("time step (0 = never computed, exact zero)")
        ax.set_ylabel("sequence row")
        ax.set_title("Exercise 1 — round trip == per-sequence solo runs (1e-6)")
        ax.figure.colorbar(im, ax=ax, shrink=0.85, label="|output hidden 0|")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_92_packed_sequences_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Zero-pad prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the unpack contract: pads are exact zeros, total_length
    extends with zeros, and padding_value chooses the sentinel.
    """

    lengths: Tuple[int, ...] = (3, 5, 1)

    def run(self) -> Dict[str, object]:
        """Assert zeros beyond every length, plus both option flavors."""
        lab = PackedSequencesLab()
        sequences = lab.make_ragged_sequences(self.lengths)
        base = lab.run_pipeline(sequences)
        extended = lab.run_pipeline(sequences, total_length=9)
        sentinel = lab.run_pipeline(sequences, padding_value=-9.0)
        lengths = base["lengths"]  # type: ignore[index]
        for i in range(len(self.lengths)):
            length = int(lengths[i])
            assert (base["unpacked"][i, length:] == 0.0).all(), i  # type: ignore[index]
            assert (extended["unpacked"][i, length:] == 0.0).all(), i  # type: ignore[index]
            assert (sentinel["unpacked"][i, length:] == -9.0).all(), i  # type: ignore[index]
        assert extended["unpacked"].shape[1] == 9  # type: ignore[index]
        assert base["out_lengths"].tolist() == list(self.lengths)  # type: ignore[index]
        assert extended["out_lengths"].tolist() == list(self.lengths)  # type: ignore[index]
        print(f"[Ex2] zeros beyond lengths {list(self.lengths)} verified; "
              "total_length=9 extends with zeros; padding_value=-9 sentinel works")
        return {"base": base, "extended": extended, "sentinel": sentinel}

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """Side-by-side zero-pad vs -9 sentinel; return the saved path."""
        base = result["base"]["unpacked"].detach()  # type: ignore[index]
        sentinel = result["sentinel"]["unpacked"].detach()  # type: ignore[index]
        lengths = result["base"]["lengths"]  # type: ignore[index]
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)
        for ax, tensor, title in (
            (axes[0], base, "padding_value=0.0 (default): pads are exact 0"),
            (axes[1], sentinel, "padding_value=-9.0: pads are the sentinel"),
        ):
            im = ax.imshow(tensor[:, :, 0].numpy(), cmap="coolwarm", aspect="auto",
                           vmin=-9.0, vmax=float(base[:, :, 0].abs().max()))
            for i in range(tensor.shape[0]):
                for t in range(tensor.shape[1]):
                    if t >= int(lengths[i]):
                        value = tensor[i, t, 0].item()
                        ax.text(t, i, f"{value:.0f}", ha="center", va="center",
                                fontsize=7, color="#1b5e20",
                                fontweight="bold")
            ax.set_xlabel("time step")
            ax.set_ylabel("sequence row")
            ax.set_title(title, fontsize=9)
            ax.figure.colorbar(im, ax=ax, shrink=0.85, label="output hidden 0")
        fig.suptitle("Exercise 2 — pad positions after unpack", fontsize=10)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_92_packed_sequences_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Sortedness prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the sortedness contract: False sorts internally and equals
    a pre-sorted True pack; True demands sorted input or raises.
    """

    lengths: Tuple[int, ...] = (3, 5, 1)

    def run(self) -> Dict[str, object]:
        """Assert equivalence, the None index fields, and the error."""
        for value in self.lengths:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"lengths must be positive ints, got {value!r}")
        lab = PackedSequencesLab()
        sequences = lab.make_ragged_sequences(self.lengths)
        padded, lengths = lab.pad_sequences(sequences)
        packed_false = lab.pack(padded, lengths, enforce_sorted=False)
        order = torch.argsort(lengths, descending=True)  # the pre-sort permutation
        packed_true = lab.pack(padded[order], lengths[order], enforce_sorted=True)
        assert torch.equal(packed_false.data, packed_true.data)
        assert torch.equal(packed_false.batch_sizes, packed_true.batch_sizes)
        assert packed_true.sorted_indices is None  # no bookkeeping under True
        assert packed_true.unsorted_indices is None
        assert packed_false.sorted_indices is not None
        try:
            pack_padded_sequence(padded, lengths, batch_first=True)  # True default
            raise AssertionError("unsorted pack under True was accepted")
        except RuntimeError as exc:
            caught = f"RuntimeError: {exc}"
        assert "must be sorted in decreasing order" in caught
        print(f"[Ex3] False == pre-sorted True (torch.equal); unsorted+True "
              f"caught: {caught[:70]}...")
        return {
            "packed_false": packed_false,
            "packed_true": packed_true,
            "caught": caught,
            "order": order,
        }

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """batch_sizes of both packs + the caught error; return the path."""
        fig, ax = plt.subplots(figsize=(8.0, 4.2), constrained_layout=True)
        bs_false = result["packed_false"].batch_sizes.tolist()  # type: ignore[union-attr]
        bs_true = result["packed_true"].batch_sizes.tolist()  # type: ignore[union-attr]
        ax.step(range(1, len(bs_false) + 1), bs_false, where="post",
                linewidth=1.8, label="enforce_sorted=False (raw batch)")
        ax.step(range(1, len(bs_true) + 1), bs_true, where="post",
                linestyle="--", linewidth=1.6, label="True (pre-sorted batch)")
        ax.set_xlabel("time step")
        ax.set_ylabel("active sequences (batch_sizes)")
        ax.set_title("Exercise 3 — both sortedness modes agree exactly")
        ax.set_ylim(0, max(bs_false) + 1.2)
        # Legend outside the axes so the steps are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        ax.text(0.02, 0.97, "unsorted + enforce_sorted=True:\n"
                + result["caught"][:64] + "...",  # type: ignore[index]
                transform=ax.transAxes, va="top", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee",
                          edgecolor="#c62828"))
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_92_packed_sequences_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and a DONE line."""
    section("EXERCISE 1 — Round-trip prover")
    ex1 = Exercise1Solution().run()
    fig1 = Exercise1Solution().plot(ex1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Zero-pad prover")
    ex2 = Exercise2Solution().run()
    fig2 = Exercise2Solution().plot(ex2)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Sortedness prover")
    ex3 = Exercise3Solution().run()
    fig3 = Exercise3Solution().plot(ex3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("3 exercises verified; figures fig_card_92_packed_sequences_ex1/2/3.png written")


if __name__ == "__main__":
    main()
