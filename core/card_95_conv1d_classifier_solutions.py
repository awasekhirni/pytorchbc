"""
====================================================================
 Module Card 95 — Exercise Solutions: Building a 1D CNN for
 time-series or text classification
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 95 (card_95_conv1d_classifier_module.py). It imports the core
class Conv1DClassifierLab from the module — never copy-pasting it —
so the learning module stays the single source of truth (DRY).

Exercise 1 — Length prover: write conv_out_size(L, k, p, s) and
assert it equals the real nn.Conv1d output length over a battery of
at least ten (L, k, p, s) combinations.

Exercise 2 — Conv prover: compute one output value by hand as a dot
product between the raw (unflipped) window and the kernel, plus
bias, and assert allclose against F.conv1d at several positions;
then scan every position manually and assert the whole output
matches.

Exercise 3 — Classifier: build and train the seeded Conv1d stack on
make_signal_dataset() and assert the final train accuracy is at
least 0.95 and the loss fell by a wide margin.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions) and built by the module's own
seeded factory Conv1DClassifierLab.make_signal_dataset() with SEED =
42: three frequency classes (1.5, 4, and 12 cycles per 64-sample
window) with random phase and gaussian noise. Exercise 2 draws its
teaching signal and kernel from a private torch.Generator seeded
with the same SEED. No external dataset name, URL, or license is
claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; Conv1d and F.conv1d are
  the card's named machinery)
- matplotlib >= 3.5 (Exercise 2 and Exercise 3 figures; Agg backend
  — headless-safe)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: conv_out_size, manual_conv_value, build, the dataset factory,
  and train_classifier all come from the module via import; each
  exercise is a thin, assert-heavy driver around one of them.
- Dataclasses: every exercise is a @dataclass, trivially
  instantiable with its own configuration.
- Determinism everywhere: every stochastic input flows from SEED =
  42 through private generators, so every assert below is stable on
  every run and host.
- Assert, do not print: deterministic branches end in assertions;
  the printed loss curve is decoration, the asserted thresholds are
  the contract.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: twelve (L, k, p, s) configurations — including the
  floor case L=15, k=3, p=1, s=2 -> 8 — all match the real
  nn.Conv1d output length; the battery asserts every row.
- Exercise 2: the manual unflipped dot matches F.conv1d to allclose
  at five probed positions AND over the whole scanned output; the
  flipped dot is shown to differ (this build computes a
  cross-correlation); figure figures/fig_card_95_conv1d_classifier_
  ex2.png is saved, non-blank.
- Exercise 3: the seeded stack trains with full-batch Adam (150
  epochs, lr 0.02) to train accuracy 1.000 (asserted >= 0.95) and
  loss below 0.05 (asserted); figure figures/fig_card_95_conv1d_
  classifier_ex3.png is saved, non-blank.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_95_conv1d_classifier_solutions.py

Saves figures/fig_card_95_conv1d_classifier_ex2.png and
figures/fig_card_95_conv1d_classifier_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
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
import torch.nn as nn
import torch.nn.functional as F

# The module file is the single source of truth for the core class,
# the seed, and the figures directory — importing beats duplicating (DRY).
from card_95_conv1d_classifier_module import (
    CLASS_NAMES,
    FIGURES_DIR,
    SEED,
    Conv1DClassifierLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Length prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the 1D conv output-length formula against a real Conv1d.

    The battery deliberately includes floor cases (the division
    truncates, it does not round) and a length-equals-kernel edge,
    because those are the rows people compute wrong in their heads.
    """

    cases: Sequence[Tuple[int, int, int, int]] = (
        (64, 5, 2, 1), (64, 5, 0, 1), (64, 3, 1, 2), (15, 3, 1, 2),
        (63, 4, 2, 3), (10, 2, 0, 2), (7, 7, 3, 1), (50, 6, 0, 5),
        (64, 1, 0, 1), (33, 5, 2, 2), (100, 13, 6, 4), (9, 3, 0, 1),
    )

    def run(self) -> List[Tuple[int, int, int, int, int, int]]:
        """Assert every battery row against a real forward pass."""
        rows: List[Tuple[int, int, int, int, int, int]] = []
        for L, k, p, s in self.cases:
            out = nn.Conv1d(1, 1, kernel_size=k, padding=p, stride=s)(
                torch.zeros(1, 1, L)
            )
            predicted = Conv1DClassifierLab.conv_out_size(L, k, p, s)
            rows.append((L, k, p, s, out.shape[-1], predicted))
            assert out.shape[-1] == predicted, (L, k, p, s)
        assert len(rows) == len(self.cases) >= 10
        assert Conv1DClassifierLab.conv_out_size(15, 3, 1, 2) == 8  # floor!
        print(f"[Ex1] {len(rows)} cases match floor((L + 2p - k)/s) + 1, "
              "including the floor case L=15 k=3 p=1 s=2 -> 8")
        for L, k, p, s, real, predicted in rows:
            print(f"      L={L:<3} k={k:<2} p={p} s={s} -> real {real:<3} "
                  f"formula {predicted}")
        return rows


# ======================================================================
# EXERCISE 2 — Conv prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the kernel is a sliding dot product — with no flip.

    This build computes a cross-correlation, so the raw window dotted
    with the raw kernel must match F.conv1d; the flipped
    signal-processing-textbook dot must not.
    """

    length: int = 32
    kernel: int = 5
    positions: Sequence[int] = (0, 6, 13, 20, 27)

    def run(self) -> Dict[str, float]:
        """Assert the manual dot equals the real conv, position by position."""
        g = torch.Generator().manual_seed(SEED)  # same inputs every run
        signal = torch.randn(1, 1, self.length, generator=g)
        weight = torch.randn(1, 1, self.kernel, generator=g)
        bias = torch.randn(1, generator=g)
        real = F.conv1d(signal, weight, bias)

        # Single-position proof at every probed position.
        for pos in self.positions:
            manual = Conv1DClassifierLab.manual_conv_value(
                signal, weight, bias, pos
            )
            assert torch.allclose(manual, real[0, 0, pos]), pos

        # Full-scan proof: EVERY position, one dot product each.
        manual_all = torch.stack([
            Conv1DClassifierLab.manual_conv_value(signal, weight, bias, pos)
            for pos in range(self.length - self.kernel + 1)
        ])
        assert torch.allclose(manual_all, real[0, 0]), "full scan mismatch"

        # The flipped (textbook) dot must differ — no flip on this build.
        window = signal[0, 0, 13:13 + self.kernel]
        flipped = (torch.dot(window.flip(dims=[0]), weight[0, 0]) + bias[0]).item()
        honest = (torch.dot(window, weight[0, 0]) + bias[0]).item()
        assert not torch.allclose(
            torch.tensor(flipped), torch.tensor(honest)
        ), "flip should matter for a random kernel"

        print(f"[Ex2] unflipped sliding dot matches F.conv1d at "
              f"{len(self.positions)} probed positions AND over all "
              f"{manual_all.numel()} positions (allclose)")
        print(f"[Ex2] flipped dot at position 13: {flipped:.4f} vs honest "
              f"{honest:.4f} — this build does NOT flip the kernel")
        return {"flipped": flipped, "honest": honest}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Overlay the manual scan on the real conv output, with the
        signal and its sliding windows drawn above for context."""
        g = torch.Generator().manual_seed(SEED)
        signal = torch.randn(1, 1, self.length, generator=g)
        weight = torch.randn(1, 1, self.kernel, generator=g)
        bias = torch.randn(1, generator=g)
        real = F.conv1d(signal, weight, bias)[0, 0]
        manual = torch.stack([
            Conv1DClassifierLab.manual_conv_value(signal, weight, bias, pos)
            for pos in range(self.length - self.kernel + 1)
        ])
        fig, (ax_sig, ax_out) = plt.subplots(
            2, 1, figsize=(7.5, 5.6), constrained_layout=True
        )
        # Top: the signal with a few shaded windows the kernel visits.
        ax_sig.plot(range(self.length), signal[0, 0].numpy(), color="#455a64",
                    linewidth=1.4, marker="o", markersize=2.5,
                    label="input signal (1 x 32)")
        for pos in (2, 12, 23):
            ax_sig.axvspan(pos, pos + self.kernel - 1, color="#ffe082",
                           alpha=0.6, zorder=0)
            ax_sig.annotate(f"window @{pos}", (pos + 1, 1.8), fontsize=7.5,
                            ha="center", color="#e65100")
        ax_sig.set_ylabel("signal value")
        ax_sig.set_title("Exercise 2 — the kernel slides: dot product per stop")
        ax_sig.grid(True, alpha=0.3)
        ax_sig.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                      fontsize=8, ncol=2)
        # Bottom: the manual scan overlaid on the real conv output.
        xs = range(real.numel())
        ax_out.plot(xs, real.numpy(), "o", markersize=5, color="#1f77b4",
                    label="F.conv1d output (real)")
        ax_out.plot(xs, manual.numpy(), color="#e65100", linewidth=1.6,
                    linestyle="--", label="manual sliding dot (all positions)")
        ax_out.set_xlabel(f"output position (window of k={self.kernel})")
        ax_out.set_ylabel("conv output value")
        ax_out.grid(True, alpha=0.3)
        ax_out.axhline(0.0, color="#9e9e9e", linewidth=0.6)
        # Legend outside the axes so the data is never covered.
        ax_out.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                      fontsize=8, ncol=2)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_95_conv1d_classifier_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Classifier
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Trains the seeded Conv1d stack to near-perfect accuracy, asserted
    with margin rather than printed with a shrug.
    """

    epochs: int = 150
    lr: float = 0.02

    def run(self) -> Dict[str, object]:
        """Build, train, and assert the card's classification promise."""
        X, y = Conv1DClassifierLab.make_signal_dataset()
        model = Conv1DClassifierLab().build()
        result = Conv1DClassifierLab.train_classifier(
            model, X, y, epochs=self.epochs, lr=self.lr
        )
        assert result["accuracy"] >= 0.95, result["accuracy"]
        assert result["final_loss"] < 0.05, result["final_loss"]
        assert result["first_loss"] > 0.9, "initial CE should be near ln(3)"
        assert result["first_loss"] > result["final_loss"]
        print(f"[Ex3] loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over {self.epochs} full-batch "
              "Adam epochs")
        print(f"[Ex3] train accuracy {result['accuracy']:.3f} "
              "(assert >= 0.95)")
        return result

    def plot(self, result: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """Plot the training loss curve on a log scale plus the pass
        markers; return the saved path."""
        history = result["loss_history"]  # type: ignore[index]
        epochs = list(range(len(history)))
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        # Log scale: the loss collapses toward zero fast, and a linear
        # axis would hide most of the curve's structure in white space.
        ax.semilogy(epochs, [max(float(h), 1e-6) for h in history],
                    color="#1f77b4", linewidth=1.6, label="CE loss per epoch")
        ax.axhline(0.05, color="#2e7d32", linewidth=1.2, linestyle="--",
                   label="assert threshold: final loss < 0.05")
        ax.axhline(1.0, color="#9e9e9e", linewidth=0.8, linestyle=":",
                   label="chance level ln(3) = 1.099")
        ax.scatter([epochs[-1]], [max(float(history[-1]), 1e-6)], s=60,
                   color="#d62728", zorder=5, label="final epoch")
        ax.set_xlabel(f"epoch (full-batch Adam, lr {self.lr})")
        ax.set_ylabel("cross-entropy loss (log scale)")
        ax.set_title(
            "Exercise 3 — 1D CNN on the seeded frequency classes"
        )
        ax.grid(True, which="both", alpha=0.3)
        ax.text(0.02, 0.95,
                "train accuracy: %.3f (assert >= 0.95)"
                % result["accuracy"],
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24"))
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_95_conv1d_classifier_ex3.png"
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
    section("EXERCISE 1 — Length prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Conv prover")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Classifier")
    ex3 = Exercise3Solution()
    result = ex3.run()
    fig3 = ex3.plot(result)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    assert fig2.exists() and fig2.stat().st_size > 0
    assert fig3.exists() and fig3.stat().st_size > 0
    print("ALL EXERCISE SOLUTIONS COMPLETED — card 95 exercises verified")


if __name__ == "__main__":
    main()
