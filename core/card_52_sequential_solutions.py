"""
====================================================================
 Module Card 52 — Exercise Solutions: Using nn.Sequential for linear
 layer stacks
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 52 (card_52_sequential_module.py). It imports the core class
SequentialStacker, RegressionTwin, SEED, FIGURES_DIR and section()
from the module — never copy-pasting them — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Sequential-vs-custom parity: build the named stack, copy
its state_dict into a hand-written module with the same child names,
and assert the two produce identical outputs before and after
training.

Exercise 2 — Shape tracer: write a function that feeds one batch
through every named child of a stack and returns a table of (layer,
in_shape, out_shape), and assert the rows against the stack's
definition.

Exercise 3 — Name auditor: build the same stack positionally and via
OrderedDict, and assert the state_dict key lists of both, including
that renaming a layer changes its keys but not the tensors' shapes.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0 — no
license restrictions): the regression curve comes from
SequentialStacker.make_data() (the deterministic y = sin(2x) grid),
and the layer initialisation flows from the fixed SEED = 42
imported from the module, so every printed number reappears on every
run. No dataset name, URL, or license is claimed, because none is
used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, pathlib, typing).
- torch >= 2.0 — the card mandates PyTorch: nn.Sequential,
  nn.Linear, OrderedDict naming, state_dict / load_state_dict,
  optim.SGD.
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Standard library otherwise; nothing else is imported.

SECTION 4 — DESIGN PRINCIPLES

- DRY: SequentialStacker, RegressionTwin, SEED and section() come
  from the module via import; the shape table and the parity check
  each exist exactly once.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration and reusable in tests.
- Determinism: every random draw flows from SEED, so parity is
  proven with torch.equal — exact identity, not a tolerance.
- Single responsibility: build, prove, and plot are separate
  methods; no exercise mutates another exercise's stack.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the named stack and the hand-written twin produce
  identical outputs after the state_dict transfer, both before
  training (fresh weights) and after two hundred seeded training
  steps (final loss about 0.017 on this build, asserted < 0.05);
  the maximum output difference is exactly 0.0 (torch.equal,
  asserted). Figure figures/fig_card_52_sequential_ex1.png overlays
  the data, the stack's fit and the twin's fit.
- Exercise 2: the trace of a (25, 1) batch through the three-bead
  stack returns exactly three rows — hidden (25, 1) -> (25, 8),
  act (25, 8) -> (25, 8), out (25, 8) -> (25, 1) — all asserted;
  a wrong feature count raises the tracer's ValueError, not a late
  matmul error. Figure figures/fig_card_52_sequential_ex2.png plots
  the per-bead feature widths.
- Exercise 3: the positional stack's keys are exactly
  ["0.weight", "0.bias", "2.weight", "2.bias"] and the OrderedDict
  stack's keys are exactly ["hidden.weight", "hidden.bias",
  "out.weight", "out.bias"] (both asserted); renaming a bead
  changes its keys while every tensor shape stays the same
  (asserted), and the card snippet's model.keys() is demonstrated
  to fail on this build with the two working alternatives printed.
  Figure figures/fig_card_52_sequential_ex3.png draws the two key
  lists side by side.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_52_sequential_solutions.py

Saves figures/fig_card_52_sequential_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the twin model, the seed and the section header — import, never
# duplicate (DRY).
from card_52_sequential_module import (
    FIGURES_DIR,
    SEED,
    RegressionTwin,
    SequentialStacker,
    section,
)


# ======================================================================
# EXERCISE 1 — Sequential-vs-custom parity
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove the stack and its hand-written twin compute identically."""

    iterations: int = 200

    def run(self) -> Tuple[nn.Sequential, RegressionTwin, float]:
        """Transfer the stack's state into the twin, train, compare."""
        core = SequentialStacker(iterations=self.iterations)
        stack = core.build_named()
        X, y = core.make_data(40)

        # BEFORE training: identical weights must mean identical outputs.
        twin, identical_before = core.parity(stack, X)

        # Train the STACK only; the twin's weights stay behind.
        losses = core.fit(stack, X, y)

        # AFTER training the weights differ — copy them over again and
        # the outputs must coincide once more: the checkpoint is the
        # only thing that separates the two models.
        twin.load_state_dict(stack.state_dict())
        max_diff = (twin(X) - stack(X)).abs().max().item()

        assert identical_before is True, "parity must hold before training"
        assert max_diff == 0.0, "outputs must be identical after re-transfer"
        assert torch.equal(twin(X), stack(X)), "torch.equal parity"
        assert losses[-1].item() < 0.05, "trained stack must fit the curve"

        print(f"[Ex1] identical before training: {identical_before} "
              f"(torch.equal)")
        print(f"[Ex1] after training + re-transfer: max |diff| = {max_diff}")
        print(f"[Ex1] stack loss: {losses[0].item():.4f} -> "
              f"{losses[-1].item():.4f} over {len(losses)} steps")
        return stack, twin, max_diff

    def plot(self, stack: nn.Sequential, twin: RegressionTwin,
             save_to: Optional[Path] = None) -> Path:
        """Overlay the two fits and draw the training loss behind them."""
        core = SequentialStacker()
        X, y = core.make_data(40)
        # A FRESH stack for the loss panel: retraining the transferred
        # stack would desynchronise it from the twin, and the seeded
        # build reproduces the exact same curve anyway (verified).
        twin_stack = core.build_named()
        losses = core.fit(twin_stack, X, y)
        fig, (ax_fit, ax_loss) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        ax_fit.scatter(X[:, 0], y[:, 0], s=16, color="#90a4ae", alpha=0.9,
                       label="y = sin(2x)")
        with torch.no_grad():  # plotting is inference work (card 31)
            ax_fit.plot(X[:, 0], stack(X)[:, 0], color="#c62828", linewidth=2.4,
                        label="nn.Sequential stack")
            ax_fit.plot(X[:, 0], twin(X)[:, 0], color="#2e7d32", linewidth=2.0,
                        linestyle="--", label="hand-written twin")
        ax_fit.grid(True, alpha=0.3)
        ax_fit.set_xlabel("input x")
        ax_fit.set_ylabel("target y")
        ax_fit.set_title("the two models coincide exactly")
        ax_loss.plot(range(len(losses)), losses.tolist(), color="#6a1b9a",
                     linewidth=2.0, label="stack training loss")
        ax_loss.grid(True, alpha=0.3)
        ax_loss.set_xlabel("training step")
        ax_loss.set_ylabel("mean squared error")
        ax_loss.set_title("the training behind the transfer")
        ax_loss.text(
            0.97, 0.95,
            f"loss {losses[0].item():.3f} -> {losses[-1].item():.4f}\n"
            f"max |twin - stack| = 0.0 (torch.equal)",
            transform=ax_loss.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="#f3e5f5",
                      edgecolor="#6a1b9a"),
        )
        # Legends stay outside the axes so the curves stay readable.
        ax_fit.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                      fontsize=8, ncol=3)
        ax_loss.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_52_sequential_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Shape tracer
# ======================================================================

@dataclass
class Exercise2Solution:
    """Trace one batch through every bead; assert the shape table."""

    n_points: int = 25

    def run(self) -> List[Tuple[str, str, Tuple[int, ...], Tuple[int, ...]]]:
        """Trace the seeded batch and assert every row."""
        core = SequentialStacker()
        stack = core.build_named()
        torch.manual_seed(SEED)
        batch = torch.randn(self.n_points, core.dims[0])

        rows = core.shape_trace(stack, batch)
        expected = [
            ("hidden", "Linear", (self.n_points, 1), (self.n_points, 8)),
            ("act", "Tanh", (self.n_points, 8), (self.n_points, 8)),
            ("out", "Linear", (self.n_points, 8), (self.n_points, 1)),
        ]
        assert rows == expected, "the trace must match the definition"

        # A wrong feature count must fail at the tracer's own guard,
        # with the expected shape named — never as a late matmul error.
        try:
            core.shape_trace(stack, torch.randn(4, 99))  # type: ignore[arg-type]
            raise AssertionError("wrong batch must be rejected")  # pragma: no cover
        except ValueError as exc:
            guard_msg = f"caught ValueError: {exc}"

        for name, kind, in_s, out_s in rows:
            print(f"[Ex2] {name:<7} {kind:<7} {in_s} -> {out_s}")
        print(f"[Ex2] wrong batch: {guard_msg}")
        return rows

    def plot(self, rows, save_to: Optional[Path] = None) -> Path:
        """Draw each bead's feature width flowing through the stack."""
        names = [f"{r[0]}\n({r[1]})" for r in rows]
        in_widths = [r[2][1] for r in rows]
        out_widths = [r[3][1] for r in rows]
        positions = range(len(rows))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.bar([p - 0.2 for p in positions], in_widths, width=0.4,
               color="#1565c0", label="in_features")
        ax.bar([p + 0.2 for p in positions], out_widths, width=0.4,
               color="#ef6c00", label="out_features")
        ax.set_xticks(list(positions))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylabel("feature width (last dim of the batch)")
        ax.set_title("Exercise 2 — the shape table of one batch")
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=9, ncol=2)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_52_sequential_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Name auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """Audit the checkpoint keys of positional vs named construction."""

    def run(self) -> dict:
        """Assert both key lists and the rename behaviour."""
        core = SequentialStacker()
        positional = core.build_positional()
        named = core.build_named()

        pos_keys = core.named_keys(positional)
        named_keys = core.named_keys(named)
        assert pos_keys == ["0.weight", "0.bias", "2.weight", "2.bias"], (
            "positional keys must auto-number, skipping tensor-free beads"
        )
        assert named_keys == [
            "hidden.weight", "hidden.bias", "out.weight", "out.bias"
        ], "named keys must follow the OrderedDict names"

        # Renaming a bead changes its keys; the tensor SHAPES stay put.
        renamed = nn.Sequential(OrderedDict([
            ("encoder", nn.Linear(1, 8)),
            ("act", nn.Tanh()),
            ("head", nn.Linear(8, 1)),
        ]))
        renamed_keys = core.named_keys(renamed)
        assert renamed_keys == [
            "encoder.weight", "encoder.bias", "head.weight", "head.bias"
        ], "renaming must change the keys"
        assert [tuple(p.shape) for _, p in renamed.named_parameters()] == [
            (8, 1), (8,), (1, 8), (1,)
        ], "tensor shapes must be unchanged by renaming"

        # The card snippet's keys() does not exist on this build —
        # verified in the module's edge cases; the working forms are:
        working = list(named.state_dict().keys())
        working_children = [n for n, _ in named.named_children()]

        print(f"[Ex3] positional keys: {pos_keys}")
        print(f"[Ex3] OrderedDict keys: {named_keys}")
        print(f"[Ex3] renamed keys    : {renamed_keys}")
        print(f"[Ex3] model.keys() of the card snippet does not exist on this "
              f"build; state_dict().keys() -> {working}, named_children -> "
              f"{working_children}")
        return {
            "positional": pos_keys,
            "named": named_keys,
            "renamed": renamed_keys,
            "working": working,
            "children": working_children,
        }

    def plot(self, audit: dict, save_to: Optional[Path] = None) -> Path:
        """Draw the two key lists side by side, bead by bead."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_title("Exercise 3 — checkpoint keys: positional vs named",
                     fontsize=11)
        # Left column: the positional auto-numbered stack.
        ax.text(2.5, 8.9, "positional", ha="center", fontsize=10,
                fontweight="bold")
        for i, key in enumerate(audit["positional"]):
            y_pos = 7.9 - i * 1.0
            ax.add_patch(plt.Rectangle((0.6, y_pos - 0.35), 3.8, 0.7,
                                       facecolor="#e3f2fd", edgecolor="#1565c0"))
            ax.text(2.5, y_pos, key, ha="center", va="center", fontsize=9,
                    family="monospace")
        # Right column: the OrderedDict-named stack.
        ax.text(7.5, 8.9, "OrderedDict names", ha="center", fontsize=10,
                fontweight="bold")
        for i, key in enumerate(audit["named"]):
            y_pos = 7.9 - i * 1.0
            ax.add_patch(plt.Rectangle((5.6, y_pos - 0.35), 3.8, 0.7,
                                       facecolor="#e8f5e9", edgecolor="#2e7d32"))
            ax.text(7.5, y_pos, key, ha="center", va="center", fontsize=9,
                    family="monospace")
        ax.text(5.0, 0.4, "rename a bead and only its keys move; "
                          "the tensor shapes stay identical",
                ha="center", fontsize=8, style="italic")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_52_sequential_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Sequential-vs-custom parity")
    ex1 = Exercise1Solution()
    stack, twin, diff = ex1.run()
    fig1 = ex1.plot(stack, twin)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Shape tracer")
    ex2 = Exercise2Solution()
    rows = ex2.run()
    fig2 = ex2.plot(rows)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Name auditor")
    ex3 = Exercise3Solution()
    audit = ex3.run()
    fig3 = ex3.plot(audit)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("all three exercise solutions passed their self-checks")
    print("figures: fig_card_52_sequential_ex1.png, _ex2.png, _ex3.png")


if __name__ == "__main__":
    main()
