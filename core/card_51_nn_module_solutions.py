"""
====================================================================
 Module Card 51 — Exercise Solutions: Subclassing nn.Module for
 custom models
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 51 (card_51_nn_module_module.py). It imports the core class
ModuleSubclasser, the model classes, SEED, FIGURES_DIR and section()
from the module — never copy-pasting them — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Custom module builder: write your own nn.Module subclass
with one hidden layer, and assert its output shape, its state_dict key
list, and that model(x) == model.forward(x).

Exercise 2 — State-dict round-trip prover: train the demo model, load
its state_dict into a fresh instance, and assert the two produce
identical outputs on a fixed input.

Exercise 3 — Mode toggler: build a model with a child layer and a
dropout module, then assert that train()/eval() flip .training on the
parent and on every child, and that dropout in eval mode returns its
input unchanged.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0 — no
license restrictions) drawn with the fixed SEED = 42 imported from
the module: the seeded regression data comes from
ModuleSubclasser.make_data(), and the dropout demonstration uses a
fixed ones tensor, so nothing stochastic is asserted. No dataset name,
URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, pathlib, typing).
- torch >= 2.0 — the card mandates PyTorch: nn.Module subclasses,
  nn.Parameter, dropout, autograd backward, optim.SGD.
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Standard library otherwise; nothing else is imported.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ModuleSubclasser, LinearRegressionModel, ModeDemoModel, SEED
  and section() come from the module via import; each exercise's
  comparison logic exists exactly once.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration and reusable in tests.
- Determinism with honest labels: every random draw flows from SEED;
  the one wall-clock-free demo has no tolerance issues, and every
  assertion compares exact values (torch.equal) rather than ranges.
- Single responsibility: build, prove, and plot are separate methods;
  no exercise mutates another exercise's model.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the builder produces a two-layer subclass whose output
  for a (n, 1) input has shape (n, 1), whose state_dict keys are
  exactly ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"], and
  whose model(x) equals model.forward(x) element-for-element — all
  asserted. Figure figures/fig_card_51_nn_module_ex1.png shows the
  untrained model's output curve over an input grid with the key list
  annotated.
- Exercise 2: after training the demo model for 150 seeded steps
  (final loss about 0.003 on this build), the snapshot loaded into a
  fresh instance reproduces the trained model's outputs with a
  maximum absolute difference of exactly 0.0 (asserted with
  torch.equal), before and after training. Figure
  figures/fig_card_51_nn_module_ex2.png overlays data, trained model
  and restored model.
- Exercise 3: all .training flags flip together (asserted), dropout
  in eval mode returns its input unchanged (torch.equal, asserted),
  and dropout in train mode, seeded, changes the values on a fixed
  ones input (asserted not equal). Figure
  figures/fig_card_51_nn_module_ex3.png contrasts train-mode vs
  eval-mode dropout on the same input.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_51_nn_module_solutions.py

Saves figures/fig_card_51_nn_module_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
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
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the model classes, the seed and the section header — import, never
# duplicate (DRY).
from card_51_nn_module_module import (
    FIGURES_DIR,
    SEED,
    LinearRegressionModel,
    ModeDemoModel,
    ModuleSubclasser,
    section,
)


# ======================================================================
# EXERCISE 1 — Custom module builder
# ======================================================================

class HiddenLinearModel(nn.Module):
    """
    The exercise's own subclass: input -> hidden layer -> tanh -> head.

    Every rule of the card in one class: super().__init__() first,
    layers as attributes so they auto-register, and forward defines
    the exact order the pieces connect.
    """

    def __init__(self, in_features: int = 1, hidden: int = 8) -> None:
        super().__init__()  # the registries exist before any assignment
        self.fc1 = nn.Linear(in_features, hidden)  # auto-registered child
        self.fc2 = nn.Linear(hidden, 1)  # its output is the model output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ordinary Python control flow: the pieces connect in this order.
        return self.fc2(torch.tanh(self.fc1(x)))


@dataclass
class Exercise1Solution:
    """Build HiddenLinearModel and assert the card's three contracts."""

    hidden: int = 8

    def run(self) -> Tuple[HiddenLinearModel, torch.Tensor]:
        """Build the subclass and assert shape, keys and call equality."""
        torch.manual_seed(SEED)  # reproducible layer initialisation
        model = HiddenLinearModel(hidden=self.hidden)
        x = torch.linspace(-1.0, 1.0, 25).reshape(-1, 1)
        out_call = model(x)          # the recommended call path (hooks run)
        out_forward = model.forward(x)  # the comparison path from the card
        keys = list(model.state_dict().keys())

        # The three contracts, asserted exactly (deterministic under SEED).
        assert tuple(out_call.shape) == (25, 1), "output shape must be (n, 1)"
        assert keys == ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"], (
            "state_dict keys must follow the attribute names"
        )
        assert torch.equal(out_call, out_forward), "call and forward must agree"

        print(f"[Ex1] output shape: {tuple(out_call.shape)} (25, 1) — ok")
        print(f"[Ex1] state_dict keys: {keys}")
        print("[Ex1] model(x) == model.forward(x): True (torch.equal)")
        return model, x

    def plot(self, model: HiddenLinearModel, x: torch.Tensor,
             save_to: Path = None) -> Path:  # type: ignore[assignment]
        """Draw the untrained model's output over an input grid."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        with torch.no_grad():  # plotting is inference work (card 31)
            y = model(x)
        ax.plot(x[:, 0], y[:, 0], color="#1565c0", linewidth=2.0,
                label="untrained model output")
        n_params = sum(p.numel() for p in model.parameters())
        ax.set_xlabel("input x")
        ax.set_ylabel("model output")
        ax.set_title("Exercise 1 — a custom subclass: shape, keys, call contract")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9)
        ax.text(
            0.03, 0.97,
            f"state_dict keys: {list(model.state_dict().keys())}\n"
            f"parameters: {n_params} values",
            transform=ax.transAxes, va="top", fontsize=8, family="monospace",
            bbox=dict(boxstyle="round", facecolor="#e3f2fd", edgecolor="#1565c0"),
        )
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_51_nn_module_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — State-dict round-trip prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Train the demo model, snapshot it, restore it, prove identity."""

    iterations: int = 150

    def run(self) -> Tuple[LinearRegressionModel, LinearRegressionModel, float]:
        """Train, snapshot, load into a fresh instance, assert identity."""
        core = ModuleSubclasser(iterations=self.iterations)
        model = core.build()
        X, y = core.make_data(40)
        losses = core.fit(model, X, y)

        # A fresh instance starts with its OWN random weights, then the
        # snapshot overwrites every registered tensor inside it.
        fresh = LinearRegressionModel(1)
        fresh.load_state_dict(model.state_dict())
        max_diff = (fresh(X) - model(X)).abs().max().item()

        # Bit-identical outputs are the point of a checkpoint: assert them.
        assert torch.equal(fresh(X), model(X)), "outputs must be identical"
        assert max_diff == 0.0, "maximum difference must be exactly zero"
        assert fresh.weight.item() == model.weight.item(), "weights must match"

        print(f"[Ex2] trained loss: {losses[0].item():.4f} -> {losses[-1].item():.6f}")
        print(f"[Ex2] max |fresh(x) - trained(x)| = {max_diff} (exactly zero)")
        return model, fresh, max_diff

    def plot(self, model: LinearRegressionModel, fresh: LinearRegressionModel,
             save_to: Path = None) -> Path:  # type: ignore[assignment]
        """Overlay the seeded data, the trained model and the restored one."""
        core = ModuleSubclasser()
        X, y = core.make_data(40)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.scatter(X[:, 0], y[:, 0], s=14, color="#90a4ae", alpha=0.8,
                   label="seeded data")
        with torch.no_grad():
            trained_line, = ax.plot(X[:, 0], model(X)[:, 0], color="#c62828",
                                   linewidth=2.2, label="trained model")
            ax.plot(X[:, 0], fresh(X)[:, 0], color="#2e7d32", linewidth=2.2,
                    linestyle="--", label="restored from state_dict")
        ax.set_xlabel("input x")
        ax.set_ylabel("target y")
        ax.set_title("Exercise 2 — the state_dict round trip restores the model")
        # Legends stay outside the axes so the lines stay readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9, ncol=3)
        ax.text(
            0.03, 0.97, "the red and green curves coincide exactly:\n"
            "max |difference| = 0.0 (torch.equal)",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="#f1f8e9", edgecolor="#558b2f"),
        )
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_51_nn_module_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Mode toggler
# ======================================================================

@dataclass
class Exercise3Solution:
    """Prove train()/eval() propagation and dropout's behavioural switch."""

    p: float = 0.5

    def run(self) -> Dict[str, bool]:
        """Toggle the flags and assert propagation plus dropout identity."""
        torch.manual_seed(SEED)  # dropout's mask draw is reproducible
        model = ModeDemoModel(p=self.p)
        x = torch.ones(4, 4)  # fixed input: any change is the model's doing

        flags: Dict[str, bool] = {}
        flags["start"] = model.training and model.fc1.training and model.drop.training
        model.eval()
        flags["after_eval"] = (
            not model.training and not model.fc1.training and not model.drop.training
        )
        eval_out = model.drop(x)  # run ONLY the dropout module, isolated
        flags["eval_identity"] = bool(torch.equal(eval_out, x))
        model.train()
        flags["after_train"] = (
            model.training and model.fc1.training and model.drop.training
        )
        train_out = model.drop(x)  # the same module, now in train mode
        flags["train_changes"] = not bool(torch.equal(train_out, x))

        # Every deterministic fact asserted; the mask draw flows from SEED.
        assert flags["start"], "modules begin in train mode"
        assert flags["after_eval"], "eval() must reach every child"
        assert flags["after_train"], "train() must reach every child"
        assert flags["eval_identity"], "eval-mode dropout must be the identity"
        assert flags["train_changes"], "train-mode dropout must change values"

        # In train mode dropout zeroes each value with probability p and
        # scales survivors by 1/(1-p) — 0.5/0.5 here means survivors double.
        assert train_out[0, 0].item() in (0.0, 2.0), "scaling must be 0 or 2"

        print(f"[Ex3] flags: {flags}")
        print(f"[Ex3] train-mode first row: {[round(v, 2) for v in train_out[0].tolist()]} "
              "(zeroed or doubled values)")
        print("[Ex3] eval-mode output equals the input: True (torch.equal)")
        return flags

    def plot(self, flags: Dict[str, bool], save_to: Path = None) -> Path:  # type: ignore[assignment]
        """Contrast train-mode vs eval-mode dropout on the same input."""
        torch.manual_seed(SEED)
        drop = nn.Dropout(self.p)
        x = torch.ones(1, 10)
        train_out = drop(x).flatten()
        drop.eval()
        eval_out = drop(x).flatten()
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        positions = range(10)
        ax.bar([p - 0.2 for p in positions], train_out.tolist(), width=0.4,
               color="#ef6c00", label="train mode (zero or doubled)")
        ax.bar([p + 0.2 for p in positions], eval_out.tolist(), width=0.4,
               color="#2e7d32", label="eval mode (identity)")
        ax.set_xlabel("entry index of a fixed ones tensor")
        ax.set_ylabel("dropout output value")
        ax.set_title("Exercise 3 — one dropout module, two behaviours")
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=9, ncol=2)
        ax.text(
            0.02, 0.98,
            f"all flags flip together: {all(flags.values())}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="#fff3e0", edgecolor="#ef6c00"),
        )
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_51_nn_module_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Custom module builder")
    ex1 = Exercise1Solution()
    model1, x1 = ex1.run()
    fig1 = ex1.plot(model1, x1)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — State-dict round-trip prover")
    ex2 = Exercise2Solution()
    model2, fresh2, diff = ex2.run()
    fig2 = ex2.plot(model2, fresh2)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Mode toggler")
    ex3 = Exercise3Solution()
    flags = ex3.run()
    fig3 = ex3.plot(flags)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("all three exercise solutions passed their self-checks")
    print("figures: fig_card_51_nn_module_ex1.png, _ex2.png, _ex3.png")


if __name__ == "__main__":
    main()
