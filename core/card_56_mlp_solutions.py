"""
====================================================================
 Module Card 56 — Exercise Solutions: Implementing a Multi-Layer
 Perceptron (MLP)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 56 (card_56_mlp_module.py). It imports MLPBuilder, the dataset
generators, SEED, FIGURES_DIR and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — MLP trainer: train the 2 -> 16 -> 2 tanh MLP on the blob
dataset under SEED = 42 and assert the loss decreases and the final
train accuracy is at least 0.95.

Exercise 2 — Linear-limit prover: with the same seed, epochs, and
optimizer for both, train hidden_sizes=() and hidden_sizes=(16,) on
the circles and assert the linear model stays below 0.7 while the gap
to the MLP is at least 0.2.

Exercise 3 — Width survey: train hidden widths [4, 8, 16] on the
circles for 150 epochs each and assert only what is stable (each
run's final loss is far below its first loss); record the results
table and report honestly whether each run's loss decreased
monotonically.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic and
self-generated (CC0 — no license restrictions) by the module's seeded
generators make_gaussian_blobs and make_circles, both fixed by
SEED = 42 and identical on every run. No external dataset name, URL,
or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: every model comes from the module's MLPBuilder and every run
  from its train_classifier(); the exercises add only configuration
  and assertions.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own settings.
- Controlled comparison: Exercise 2 changes ONLY the hidden layer
  between its two runs (same seed, epochs, optimizer), so the accuracy
  gap is attributable to the hidden layer alone.
- Honesty about stability: Exercise 3 asserts only the big, robust
  drop in loss and reports the monotone fraction as an observation,
  because exact loss paths can show tiny non-monotone wiggles on
  other seeds or builds.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the blobs MLP's loss falls from about 0.59 to about
  0.00 with accuracy 1.00 (asserted: final loss far below the first,
  accuracy >= 0.95); saves figures/fig_card_56_mlp_ex1.png.
- Exercise 2: on the circles the linear model scores about 0.52
  (asserted < 0.7) and the MLP about 1.00, with the gap asserted >=
  0.2; saves figures/fig_card_56_mlp_ex2.png with both boundaries.
- Exercise 3: for every width in [4, 8, 16] the final loss is
  asserted to be at least 0.5 below the first; the results table
  (width, first loss, final loss, accuracy, monotone fraction) is
  printed and the exact ranking is reported as observed.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_56_mlp_solutions.py

Saves figures/fig_card_56_mlp_ex1.png, _ex2.png and _ex3.png (Agg
backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the builder, the
# datasets, the seed, and the figures directory (DRY).
from card_56_mlp_module import (
    FIGURES_DIR,
    SEED,
    MLPBuilder,
    make_circles,
    make_gaussian_blobs,
    section,
)


# ======================================================================
# EXERCISE 1 — MLP trainer
# ======================================================================

@dataclass
class Exercise1Solution:
    """Train the 2 -> 16 -> 2 tanh MLP on the blobs and prove it works."""

    epochs: int = 200
    lr: float = 0.05

    def run(self) -> Dict[str, object]:
        """Train on the blob dataset and assert the two stable outcomes."""
        X, y = make_gaussian_blobs()
        model = MLPBuilder(2, (16,), 2, activation="tanh").build()
        result = MLPBuilder.train_classifier(model, X, y, epochs=self.epochs,
                                             lr=self.lr)
        print(f"[Ex1] loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f}, accuracy {result['accuracy']:.2f}")
        # Assert only what is stable, with margin (observed: 0.59 -> 0.00,
        # accuracy 1.00 on this build).
        assert result["final_loss"] < result["first_loss"] - 0.3, "loss must fall"
        assert result["accuracy"] >= 0.95, "separable blobs should be solved"
        return result

    def plot(self, result: Dict[str, object],
             save_to: Path | None = None) -> Path:
        """Two mini-panels: the dataset, and the loss curve."""
        X, y = make_gaussian_blobs()
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0),
                                 constrained_layout=True)
        mask = y == 0
        axes[0].scatter(X[mask, 0], X[mask, 1], s=14, c="#1f77b4", label="class 0")
        axes[0].scatter(X[~mask, 0], X[~mask, 1], s=14, c="#d62728", label="class 1")
        axes[0].set_title("(a) gaussian blobs (separable)")
        axes[0].set_xlabel("x0")
        axes[0].set_ylabel("x1")
        axes[0].set_aspect("equal")
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                       fontsize=8)
        history = result["loss_history"]
        axes[1].plot(history, color="#1f77b4")
        axes[1].set_title(f"(b) training loss: {history[0]:.3f} -> "
                          f"{history[-1]:.4f}")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("cross-entropy loss")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_56_mlp_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Linear-limit prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the linear model's ceiling on the circles, controlled.

    Both runs use the same seed, epochs, and optimizer; the ONLY
    difference is the hidden layer, so the accuracy gap is the hidden
    layer's contribution.
    """

    epochs: int = 300
    lr: float = 0.05

    def run(self) -> Dict[str, object]:
        """Train both models and assert the gap with honest margins."""
        X, y = make_circles()
        # hidden_sizes=() builds the pure linear model (card 36).
        linear = MLPBuilder(2, (), 2, activation="tanh").build()
        mlp = MLPBuilder(2, (16,), 2, activation="tanh").build()
        lin = MLPBuilder.train_classifier(linear, X, y, epochs=self.epochs,
                                          lr=self.lr)
        mlp_res = MLPBuilder.train_classifier(mlp, X, y, epochs=self.epochs,
                                              lr=self.lr)
        gap = mlp_res["accuracy"] - lin["accuracy"]
        print(f"[Ex2] linear acc {lin['accuracy']:.2f} vs MLP acc "
              f"{mlp_res['accuracy']:.2f} (gap {gap:.2f})")
        # Honest thresholds, verified with margin on this build
        # (observed: linear 0.52, MLP 1.00).
        assert lin["accuracy"] < 0.7, "linear model must stay below 0.7"
        assert gap >= 0.2, "the hidden layer must earn a >= 0.2 gap"
        return {"linear": lin, "mlp": mlp_res, "gap": gap, "X": X, "y": y}

    def plot(self, data: Dict[str, object],
             save_to: Path | None = None) -> Path:
        """Decision boundaries of both models, side by side."""
        X = data["X"]
        y = data["y"]
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2),
                                 constrained_layout=True)
        grid = torch.linspace(-3.0, 3.0, 200)
        xx, yy = torch.meshgrid(grid, grid, indexing="xy")
        points = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        for ax, key, title in (
            (axes[0], "linear", "linear (0 hidden) — plateaus near chance"),
            (axes[1], "mlp", "MLP (1 hidden x16) — boundary bends"),
        ):
            model = data[key]["model"]
            with torch.no_grad():
                zz = model(points)[:, 1].reshape(xx.shape)
            ax.contourf(xx, yy, zz, levels=21, cmap="RdBu", alpha=0.55)
            mask = y == 0
            ax.scatter(X[mask, 0], X[mask, 1], s=10, c="#1f77b4",
                       edgecolors="white", linewidths=0.3)
            ax.scatter(X[~mask, 0], X[~mask, 1], s=10, c="#d62728",
                       edgecolors="white", linewidths=0.3)
            ax.set_title(f"{title}\naccuracy {data[key]['accuracy']:.2f}")
            ax.set_xlabel("x0")
            ax.set_ylabel("x1")
            ax.set_aspect("equal")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_56_mlp_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Width survey
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Survey hidden widths [4, 8, 16] on the circles and report honestly.

    The assertion is only the robust one (each run's loss falls far);
    the monotone fraction is reported as an observation because exact
    loss paths can wiggle.
    """

    widths: Tuple[int, ...] = (4, 8, 16)
    epochs: int = 150
    lr: float = 0.05

    def run(self) -> List[Dict[str, object]]:
        """Train one model per width; return the results table."""
        X, y = make_circles()
        table: List[Dict[str, object]] = []
        for w in self.widths:
            model = MLPBuilder(2, (w,), 2, activation="tanh").build()
            res = MLPBuilder.train_classifier(model, X, y, epochs=self.epochs,
                                              lr=self.lr)
            history = res["loss_history"]
            # Monotone fraction: share of steps that did not increase
            # (within a tiny tolerance). Reported, never asserted.
            mono = sum(
                1 for a, b in zip(history, history[1:]) if b <= a + 1e-6
            ) / (len(history) - 1)
            row = {
                "width": w,
                "first_loss": res["first_loss"],
                "final_loss": res["final_loss"],
                "accuracy": res["accuracy"],
                "monotone_fraction": mono,
            }
            table.append(row)
            print(f"[Ex3] width {w:>2}: loss {row['first_loss']:.4f} -> "
                  f"{row['final_loss']:.4f}, acc {row['accuracy']:.2f}, "
                  f"monotone steps {mono:.0%}")
            # Assert only the stable, high-margin fact.
            assert res["final_loss"] < res["first_loss"] - 0.5, (
                f"width {w}: loss must fall by a wide margin"
            )
        return table

    def plot(self, table: List[Dict[str, object]],
             save_to: Path | None = None) -> Path:
        """Final loss and accuracy against width."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        widths = [r["width"] for r in table]
        losses = [r["final_loss"] for r in table]
        accs = [r["accuracy"] for r in table]
        ax.bar(widths, losses, width=1.6, color="#1f77b4", label="final loss")
        for w, l in zip(widths, losses):
            ax.text(w, l + 0.02, f"{l:.3f}", ha="center", fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(widths, accs, marker="o", color="#2e7d32", label="accuracy")
        for w, a in zip(widths, accs):
            ax2.annotate(f"{a:.2f}", (w, a), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=9, color="#2e7d32")
        ax.set_xlabel("hidden width")
        ax.set_ylabel("final cross-entropy loss", color="#1f77b4")
        ax2.set_ylabel("train accuracy", color="#2e7d32")
        ax2.set_ylim(0.0, 1.15)
        ax.set_title("Exercise 3 — width survey on the circles (150 epochs)")
        # Combined legend outside the axes so nothing is covered.
        handles = [ax.patches[0], ax2.lines[0]]
        labels = ["final loss (bars)", "accuracy (line)"]
        ax.legend(handles, labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_56_mlp_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — MLP trainer")
    ex1 = Exercise1Solution()
    res1 = ex1.run()
    fig1 = ex1.plot(res1)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Linear-limit prover")
    ex2 = Exercise2Solution()
    data2 = ex2.run()
    fig2 = ex2.plot(data2)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Width survey")
    ex3 = Exercise3Solution()
    table = ex3.run()
    fig3 = ex3.plot(table)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_56_mlp_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
