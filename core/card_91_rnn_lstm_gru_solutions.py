"""
====================================================================
 Module Card 91 — Exercise Solutions: Sequence modeling with RNN, LSTM, and GRU
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 91 (card_91_rnn_lstm_gru_module.py). It imports RNNLab, SEED,
FIGURES_DIR, and section() from the module — never duplicating the
core implementation — so the learning module stays the single source
of truth (DRY).

Exercise 1 — Shape prover: build all three cells with input_size 3,
hidden_size 4 and assert the output and final hidden shapes (plus the
LSTM's cell state) for a (5, 2, 3) input, both with batch_first=False
and batch_first=True.

Exercise 2 — Chunk prover: for each of the three cells, process a
seeded length-8 sequence in two chunks of 5 and 3 with the state
carried over, and assert the outputs and final states equal the whole
pass at 1e-12.

Exercise 3 — Spike classifier: train the LSTM spike-position classifier
with RNNLab.train_classifier and assert training accuracy >= 0.95 and
that the loss fell by at least a factor of ten.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: everything is synthetic and
self-generated (CC0 — no license restrictions). Exercise 2 and the
figures draw seeded random sequences from private torch.Generator
objects built with the imported SEED = 42; Exercise 3 uses
RNNLab.make_spike_dataset (noise 0.15, spike 2.0, 90 sequences of
length 12), whose generator is seeded inside the module. No external
dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; all three cells, the
  linear head, Adam, and cross-entropy are card machinery)
- matplotlib >= 3.5 (three exercise figures; Agg backend — headless)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: RNNLab, SEED, FIGURES_DIR, and section() come from the module
  via import; each exercise is solved once, with the module's own
  builders doing the construction.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  and inspectable, with its configuration as fields.
- Determinism where possible, honest labels where not: every random
  input and weight init is pinned by SEED = 42 so run() asserts real
  invariants; nothing stochastic is asserted beyond the seeded,
  margin-safe bands.
- Fail fast: each run() checks its own outcomes with assertions
  instead of printing numbers and hoping.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the prover asserts, for every cell — output (5, 2, 4)
  and hidden (1, 2, 4) in the default (seq_len, batch, input_size)
  layout; output (2, 5, 4) with the SAME hidden (1, 2, 4) under
  batch_first=True; the LSTM's extra cell state (1, 2, 4) in both
  layouts; and a 2-layer cell's hidden (2, 2, 4). Saves
  figures/fig_card_91_rnn_lstm_gru_ex1.png, non-blank.
- Exercise 2: for all three cells, the two-chunk pass with carried
  state matches the whole pass at 1e-12 (observed max deviation
  0.0 on this build), including the LSTM's carried pair (h, c).
  Saves figures/fig_card_91_rnn_lstm_gru_ex2.png, non-blank.
- Exercise 3: the seeded classifier reaches loss about 1.1241 ->
  0.0038 over 120 full-batch Adam epochs with training accuracy
  1.000 on this build; the asserts use accuracy >= 0.95 and a 10x
  loss drop (observed ~296x) to keep margin on other machines.
  Saves figures/fig_card_91_rnn_lstm_gru_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_91_rnn_lstm_gru_solutions.py

Saves figures/fig_card_91_rnn_lstm_gru_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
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

# The module file is the single source of truth for the core class,
# the seed, and the figures directory — importing beats duplicating.
from card_91_rnn_lstm_gru_module import (
    FIGURES_DIR,
    SEED,
    RNNLab,
    section,
)

_CELLS = ("rnn", "lstm", "gru")


# ======================================================================
# EXERCISE 1 — Shape prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the shape contract of use case 2.5 for all three cells and
    both batch layouts — every claim an assert, none a comment.
    """

    input_size: int = 3
    hidden_size: int = 4
    seq_len: int = 5
    batch: int = 2

    def run(self) -> Dict[str, Dict[str, Tuple[int, ...]]]:
        """
        Build the three cells in both layouts and assert every shape.

        Returns
        -------
        dict
            cell name -> {"default": shapes, "batch_first": shapes}
            exactly like RNNLab.shapes() produced them.
        """
        collected: Dict[str, Dict[str, Tuple[int, ...]]] = {}
        for cell in _CELLS:
            default = RNNLab(
                input_size=self.input_size, hidden_size=self.hidden_size,
                cell=cell, batch_first=False,
            ).shapes(self.seq_len, self.batch)
            batch_first = RNNLab(
                input_size=self.input_size, hidden_size=self.hidden_size,
                cell=cell, batch_first=True,
            ).shapes(self.seq_len, self.batch)
            collected[cell] = {"default": default, "batch_first": batch_first}

            # --- the contract, asserted for this cell ------------------
            assert default["input"] == (self.seq_len, self.batch, self.input_size)
            assert default["output"] == (self.seq_len, self.batch, self.hidden_size)
            assert default["hidden"] == (1, self.batch, self.hidden_size)
            assert batch_first["input"] == (self.batch, self.seq_len, self.input_size)
            assert batch_first["output"] == (self.batch, self.seq_len, self.hidden_size)
            # The trap of use case 2.5: h_n keeps (num_layers, B, H) in
            # BOTH layouts — only input/output shapes change.
            assert batch_first["hidden"] == default["hidden"]
            if cell == "lstm":
                # The LSTM's tuple difference: a cell state of h_n's shape.
                assert default["cell_state"] == (1, self.batch, self.hidden_size)
                assert batch_first["cell_state"] == default["cell_state"]
            else:
                # RNN and GRU return a single state tensor: no cell_state.
                assert "cell_state" not in default
                assert "cell_state" not in batch_first
        # A 2-layer cell grows the leading axis of h_n only.
        stacked = RNNLab(
            input_size=self.input_size, hidden_size=self.hidden_size,
            num_layers=2, cell="rnn", batch_first=True,
        ).shapes(self.seq_len, self.batch)
        assert stacked["hidden"] == (2, self.batch, self.hidden_size)
        assert stacked["output"][-1] == self.hidden_size  # H stays last
        # The GRU unpack trap: its single state does not unpack as a pair.
        gru = RNNLab(cell="gru", input_size=self.input_size,
                     hidden_size=self.hidden_size).build()
        x = RNNLab(cell="gru").make_input(self.seq_len, self.batch)
        try:
            _out, (_h, _c) = gru(x)  # type: ignore[misc]
            raise AssertionError("GRU returned a pair (unexpected)")
        except ValueError:
            pass  # verified on this build: "not enough values to unpack"
        print(f"[Ex1] proved shapes for {len(collected)} cells x 2 layouts "
              f"+ 2-layer hidden {stacked['hidden']}")
        return collected

    def plot(self, collected: Dict[str, Dict[str, Tuple[int, ...]]],
             save_to: Optional[Path] = None) -> Path:
        """Draw the shape map as a table-style figure; return the path."""
        fig, ax = plt.subplots(figsize=(9.5, 4.2), constrained_layout=True)
        ax.set_title("Exercise 1 — the shape contract, all cells, both layouts")
        rows: List[str] = []
        for cell in _CELLS:
            d, b = collected[cell]["default"], collected[cell]["batch_first"]
            rows.append(f"{cell:>4} | default    input {d['input']} -> out "
                        f"{d['output']}, h_n {d['hidden']}")
            extra = f", c_n {d['cell_state']}" if "cell_state" in d else ""
            rows.append(f"     | batch_first input {b['input']} -> out "
                        f"{b['output']}, h_n {b['hidden']}{extra}")
        rows.append("2-layer RNN, batch_first=True -> h_n (2, 2, 4)")
        rows.append("GRU state is a single tensor: 2-unpack = ValueError")
        ax.text(0.01, 0.97, "\n".join(rows), transform=ax.transAxes,
                va="top", ha="left", fontsize=9, family="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#e3f2fd",
                          edgecolor="#455a64"))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_91_rnn_lstm_gru_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Chunk prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves a 2-chunk pass with carried state equals one whole pass for
    every cell, in float64, at 1e-12 — the streaming property of use
    case 2.6.
    """

    seq_len: int = 8
    batch: int = 2
    split: int = 5

    def run(self) -> Dict[str, Dict[str, object]]:
        """Prove chunk equality for all three cells; return the reports."""
        if not 1 <= self.split < self.seq_len:
            raise ValueError(
                f"split must be within 1..{self.seq_len - 1}, got {self.split}"
            )
        reports: Dict[str, Dict[str, object]] = {}
        for cell in _CELLS:
            lab = RNNLab(input_size=3, hidden_size=4, cell=cell)
            carry = lab.chunked_vs_whole(
                seq_len=self.seq_len, batch=self.batch, split=self.split
            )
            # The deterministic invariant: outputs AND final states match.
            assert carry["out_allclose"], f"{cell} outputs diverged"
            assert carry["state_allclose"], f"{cell} state diverged"
            assert carry["max_diff"] < 1e-12, f"{cell} diff {carry['max_diff']}"
            reports[cell] = carry
            note = " (LSTM carries the pair (h, c))" if cell == "lstm" else ""
            print(f"[Ex2] {cell:>4}: chunks {self.split}+{self.seq_len - self.split} "
                  f"== whole, max diff {carry['max_diff']:.1e}{note}")
        return reports

    def plot(self, reports: Dict[str, Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Overlay the whole-pass and chunk-2 outputs; return the path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        report = reports["lstm"]
        whole = report["whole_out"]  # type: ignore[index]
        tail = report["tail_out"]  # type: ignore[index]
        dim = whole[:, 0, 0].detach()
        tail_dim = tail[:, 0, 0].detach()
        start = self.split
        ax.plot(range(self.seq_len), dim, marker="o", linewidth=1.6,
                label="whole pass (8 steps)")
        ax.plot(range(start, self.seq_len), tail_dim, marker="x", markersize=9,
                linestyle="none", color="#c62828",
                label="chunk 2 with carried (h, c)")
        ax.axvline(self.split - 0.5, color="#9e9e9e", linestyle="--",
                   linewidth=1.0, label="chunk boundary")
        ax.set_xlabel("time step")
        ax.set_ylabel("LSTM output [b=0, h=0] (float64)")
        ax.set_title("Exercise 2 — carried state reproduces the whole pass")
        # Legend outside the axes so the markers are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_91_rnn_lstm_gru_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Spike classifier
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Trains the seeded spike-position classifier and asserts the card's
    benchmark metric (sequence prediction accuracy) with margin.
    """

    cell: str = "lstm"
    epochs: int = 120
    lr: float = 0.01

    def run(self) -> Dict[str, object]:
        """Train, assert accuracy >= 0.95 and a >= 10x loss drop."""
        result = RNNLab.train_classifier(
            cell=self.cell, epochs=self.epochs, lr=self.lr, seed=SEED
        )
        history = result["loss_history"]  # type: ignore[index]
        assert isinstance(history, list) and len(history) == self.epochs
        # Deterministic under the seed; margins keep other hosts safe.
        assert result["accuracy"] >= 0.95, f"accuracy {result['accuracy']}"
        assert result["first_loss"] > 1.0, "initial CE should be near ln(3)"
        assert result["final_loss"] < result["first_loss"] / 10.0, \
            "loss should fall by at least a factor of ten"
        print(f"[Ex3] {self.cell} classifier: loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} ({result['first_loss'] / result['final_loss']:.0f}x "
              f"drop), accuracy {result['accuracy']:.3f}")
        return result

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """Plot the training curve; return the saved path."""
        history = result["loss_history"]  # type: ignore[index]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.plot(range(len(history)), history, color="#1f77b4", linewidth=1.6,
                label="CE loss per epoch (full-batch Adam, lr 0.01)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title(f"Exercise 3 — {self.cell} spike-position classifier "
                     "(accuracy %.3f)" % result["accuracy"])
        ax.set_ylim(bottom=0.0)
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_91_rnn_lstm_gru_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and a DONE line."""
    section("EXERCISE 1 — Shape prover")
    ex1 = Exercise1Solution().run()
    fig1 = Exercise1Solution().plot(ex1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Chunk prover")
    ex2 = Exercise2Solution().run()
    fig2 = Exercise2Solution().plot(ex2)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Spike classifier")
    ex3 = Exercise3Solution().run()
    fig3 = Exercise3Solution().plot(ex3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("3 exercises verified; figures fig_card_91_rnn_lstm_gru_ex1/2/3.png written")


if __name__ == "__main__":
    main()
