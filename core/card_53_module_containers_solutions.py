"""
====================================================================
 Module Card 53 — Exercise Solutions: Using nn.ModuleList and
 nn.ModuleDict
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 53 (card_53_module_containers_module.py). It imports the core
class ModuleContainers, the model classes, SEED, FIGURES_DIR and
section() from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Container prover: build the same two-bead network once
with a plain Python list and once with nn.ModuleList, assert the
parameter counts (0 vs 4), then copy the weights by hand and assert
the two produce identical outputs.

Exercise 2 — Dict dispatch: build a ModuleDict of activations (relu,
tanh, sigmoid) and a forward that selects by name; assert each path
computes the right function on a fixed input.

Exercise 3 — Nesting auditor: build a three-level nested model and
assert that the deduplicating parameter walk equals a manual walk
over unique tensor identities, and that every named parameter path
encodes the nesting (container.child.layer).

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0 — no
license restrictions): the parabola comes from
ModuleContainers.make_data() (the deterministic y = x^2 grid), the
dispatch input is a fixed grid, and the layer initialisation flows
from the fixed SEED = 42 imported from the module, so every printed
number reappears on every run. No dataset name, URL, or license is
claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, pathlib, typing).
- torch >= 2.0 — the card mandates PyTorch: nn.ModuleList,
  nn.ModuleDict, nn.Linear, parameters(), state_dict().
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Standard library otherwise; nothing else is imported.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ModuleContainers, DeepStack, PlainListNet, Top, SEED and
  section() come from the module via import; the weight-copy and the
  audit logic each exist exactly once.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration and reusable in tests.
- Determinism: every random draw flows from SEED; parity is proven
  with torch.equal — exact identity, not a tolerance.
- Single responsibility: build, prove, and plot are separate
  methods; no exercise mutates another exercise's model.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the plain-list network reports exactly 0 parameter
  tensors and the ModuleList twin exactly 4 (both asserted); after
  the manual weight copy the two networks produce bit-identical
  outputs on a seeded batch (torch.equal, asserted); the plain list's
  state_dict stays empty while the twin's holds 4 entries (asserted).
  Figure figures/fig_card_53_module_containers_ex1.png shows the
  parameter bars and the coinciding outputs.
- Exercise 2: each of the three named activation paths computes the
  same values as the direct torch call on a fixed grid (allclose,
  asserted), the missing key raises the real KeyError (caught), and
  the "in" membership check replaces this build's absent .get()
  (printed). Figure figures/fig_card_53_module_containers_ex2.png
  draws the three dispatchable curves.
- Exercise 3: the tower's direct walk, deduplicating walk and manual
  unique-identity walk all count 12 (asserted); every named parameter
  path encodes the nesting (container.child.layer, asserted with a
  dot-count check). Figure
  figures/fig_card_53_module_containers_ex3.png draws the parameter
  counts per nesting level.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_53_module_containers_solutions.py

Saves figures/fig_card_53_module_containers_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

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
from card_53_module_containers_module import (
    FIGURES_DIR,
    SEED,
    DeepStack,
    ModuleContainers,
    PlainListNet,
    Top,
    section,
)


# ======================================================================
# EXERCISE 1 — Container prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove the trap (0 params) and the toolbox (4 params) compute alike."""

    def run(self) -> Dict[str, int]:
        """Count both networks, copy the weights, assert identity."""
        core = ModuleContainers()
        plain = core.build_plain_list()      # beads on the floor
        registered = DeepStack((2, 2, 2))    # the same beads, in the toolbox
        plain_count = core.param_count(plain)
        reg_count = core.param_count(registered)

        # The manual weight copy: the only thing the plain list lacks
        # is registration — computation is intact.
        torch.manual_seed(SEED)
        x = torch.randn(6, 2)
        with torch.no_grad():  # copying weights is bookkeeping, not autograd
            for src, dst in zip(plain.layers, registered.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        identical = bool(torch.equal(plain(x), registered(x)))

        assert plain_count == 0, "the plain list must register nothing"
        assert reg_count == 4, "the ModuleList must register every bead"
        assert identical, "copied weights must produce identical outputs"
        assert list(plain.state_dict().keys()) == [], "empty trap checkpoint"
        assert len(registered.state_dict().keys()) == 4, "twin checkpoint"

        print(f"[Ex1] plain list: {plain_count} parameter tensors "
              f"(state_dict: {list(plain.state_dict().keys())})")
        print(f"[Ex1] ModuleList: {reg_count} parameter tensors — the "
              f"optimizer's view")
        print(f"[Ex1] after the manual weight copy: identical outputs = "
              f"{identical} (torch.equal)")
        return {"plain": plain_count, "registered": reg_count}

    def plot(self, counts: Dict[str, int], save_to: Optional[Path] = None) -> Path:
        """Parameter bars plus the coinciding outputs of the two networks."""
        core = ModuleContainers()
        plain = core.build_plain_list()
        registered = DeepStack((2, 2, 2))
        with torch.no_grad():
            for src, dst in zip(plain.layers, registered.layers):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        torch.manual_seed(SEED)
        x = torch.linspace(-1.0, 1.0, 20).reshape(-1, 2)
        with torch.no_grad():
            y_plain = plain(x)[:, 0]
            y_reg = registered(x)[:, 0]
        fig, (ax_bar, ax_out) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        labels = ["plain list", "ModuleList"]
        bars = ax_bar.bar(labels, [counts["plain"], counts["registered"]],
                          width=0.5, color=["#c62828", "#2e7d32"])
        for bar, count in zip(bars, [counts["plain"], counts["registered"]]):
            ax_bar.text(bar.get_x() + bar.get_width() / 2, count + 0.1,
                        str(count), ha="center", va="bottom", fontsize=11,
                        fontweight="bold")
        ax_bar.set_ylabel("registered parameter tensors")
        ax_bar.set_title("the floor vs the toolbox")
        ax_bar.set_ylim(0, 5)
        ax_out.plot(x[:, 0], y_plain, color="#c62828", linewidth=2.2, marker="o",
                    markersize=3, label="plain list")
        ax_out.plot(x[:, 0], y_reg, color="#2e7d32", linewidth=2.0,
                    linestyle="--", label="ModuleList (weights copied)")
        ax_out.grid(True, alpha=0.3)
        ax_out.set_xlabel("input x")
        ax_out.set_ylabel("network output")
        ax_out.set_title("identical function, identical outputs")
        # Legends stay outside the axes so the lines stay readable.
        ax_out.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                      fontsize=8, ncol=2)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_53_module_containers_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Dict dispatch
# ======================================================================

class ActivationSwitcher(nn.Module):
    """
    A ModuleDict of activations selected by name in forward.

    The container registers nothing trainable (activations own no
    tensors) — it exists purely for the dispatch pattern: one key
    string in, one activation function out.
    """

    def __init__(self) -> None:
        super().__init__()
        self.acts = nn.ModuleDict({
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
        })

    def forward(self, x: torch.Tensor, name: str) -> torch.Tensor:
        if name not in self.acts:  # ModuleDict has no .get() on this build
            raise KeyError(name)
        return self.acts[name](x)


@dataclass
class Exercise2Solution:
    """Dispatch by name and prove each path computes the right function."""

    def run(self) -> Dict[str, bool]:
        """Run every path against its direct torch call; assert equality."""
        switcher = ActivationSwitcher()
        x = torch.linspace(-2.0, 2.0, 21)

        references = {
            "relu": torch.relu(x),
            "tanh": torch.tanh(x),
            "sigmoid": torch.sigmoid(x),
        }
        checks = {
            name: bool(torch.allclose(switcher(x, name), reference, atol=1e-6))
            for name, reference in references.items()
        }
        try:
            switcher(x, "gelu")
            missing_caught = False  # pragma: no cover — must raise
        except KeyError as exc:
            missing_caught = True
            missing_msg = f"caught KeyError: {exc}"

        assert all(checks.values()), "every path must match its torch call"
        assert missing_caught, "a missing key must raise KeyError"
        assert "gelu" not in switcher.acts, "membership check works"

        for name, ok in checks.items():
            print(f"[Ex2] path {name!r} matches the direct torch call: {ok}")
        print(f"[Ex2] switcher(x, 'gelu') -> {missing_msg}; safe check: "
              f"'gelu' in acts -> {'gelu' in switcher.acts}")
        return checks

    def plot(self, switcher: ActivationSwitcher,
             save_to: Optional[Path] = None) -> Path:
        """Draw the three dispatchable activation curves."""
        x = torch.linspace(-3.0, 3.0, 61)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        styles = {"relu": "#c62828", "tanh": "#2e7d32", "sigmoid": "#1565c0"}
        for name, color in styles.items():
            with torch.no_grad():
                y = switcher(x, name)
            ax.plot(x, y, color=color, linewidth=2.0,
                    label=f'forward(x, "{name}")')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("input x")
        ax.set_ylabel("activation output")
        ax.set_title("Exercise 2 — one ModuleDict, three dispatchable paths")
        # Legend outside the plot area so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=9, ncol=3)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_53_module_containers_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Nesting auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """Audit the three-level tower: dedup walk equals manual walk."""

    def run(self) -> Dict[str, int]:
        """Count every way and assert they agree; check the name paths."""
        core = ModuleContainers()
        tower = Top()

        direct = len(list(tower.parameters()))
        dedup = len(list(tower.named_parameters()))  # remove_duplicate=True
        manual_unique = len({id(p) for p in tower.parameters()})
        names = [name for name, _ in tower.named_parameters()]

        # Dot-count check: nesting paths are container.child[.child...].tensor
        # — at least two hops below the root, and the tower's first leaf sits
        # exactly three levels deep (mid.inner.fc.weight).
        depth_ok = all(name.count(".") >= 2 for name in names)

        assert direct == dedup == manual_unique == 12, (
            "all three walks must count 12 unique tensors"
        )
        assert depth_ok, "every name must encode the nesting path"
        assert names[0] == "mid.inner.fc.weight", "nesting prefixes compose"

        print(f"[Ex3] direct walk: {direct}, dedup walk: {dedup}, "
              f"manual unique-identity walk: {manual_unique} (all equal)")
        print(f"[Ex3] sample names: {names[:3]}")
        return {"direct": direct, "dedup": dedup, "unique": manual_unique}

    def plot(self, audit: Dict[str, int], save_to: Optional[Path] = None) -> Path:
        """Bar chart of the three counting walks over the tower."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = ["direct walk", "dedup walk", "manual unique-id walk"]
        values = [audit["direct"], audit["dedup"], audit["unique"]]
        bars = ax.bar(labels, values, width=0.5,
                      color=["#1565c0", "#2e7d32", "#ef6c00"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.15,
                    str(value), ha="center", va="bottom", fontsize=11,
                    fontweight="bold")
        ax.set_ylabel("parameter tensors found")
        ax.set_ylim(0, 14)
        ax.set_title("Exercise 3 — three walks, one count: the nesting audit")
        ax.text(
            0.02, 0.98, "12 tensors, every one found exactly once:\n"
            "nesting does not duplicate or hide parameters",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", facecolor="#e8f5e9",
                      edgecolor="#2e7d32"),
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_53_module_containers_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Container prover")
    ex1 = Exercise1Solution()
    counts = ex1.run()
    fig1 = ex1.plot(counts)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Dict dispatch")
    ex2 = Exercise2Solution()
    checks = ex2.run()
    fig2 = ex2.plot(ActivationSwitcher())
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Nesting auditor")
    ex3 = Exercise3Solution()
    audit = ex3.run()
    fig3 = ex3.plot(audit)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("all three exercise solutions passed their self-checks")
    print("figures: fig_card_53_module_containers_ex1.png, _ex2.png, _ex3.png")


if __name__ == "__main__":
    main()
