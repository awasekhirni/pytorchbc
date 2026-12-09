"""
====================================================================
 Module Card 64 — Exercise Solutions: Warmup + cosine decay
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 64
(card_64_warmup_cosine_module.py). WarmupCosineLab, SEED, FIGURES_DIR,
and section() are imported from the module — never duplicated — so
the learning module stays the single source of truth (DRY).

Exercise 1 — Formula prover: assert that every step's scheduled rate
equals the manual warmup/cosine formula for a battery of
configurations.

Exercise 2 — Pure-cosine prover: show that warmup_steps = 0 reduces
the schedule to the plain cosine closed form and assert it.

Exercise 3 — Step-mode auditor: run 2 epochs x 5 steps with one
scheduler.step() per batch and assert the measured sequence equals
the per-step formula with the counter continuing across epochs.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is self-generated synthetic state (CC0): fresh
single-parameter optimizers created in this file; the SEED = 42
formality is imported from the module. No dataset name, URL, or
license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card's subject is torch.optim.lr_scheduler.LambdaLR)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the multiplier/lr_formula and the _pot() factory come from the
  module; each solution only arranges calls and asserts.
- Dataclasses: each exercise is a @dataclass carrying its own
  configuration (battery entries, pure-cosine lab, audit geometry).
- Fail-fast assertion-first: every deterministic claim ends in an
  assert that fails loudly if this build ever changes behavior.
- Honest labels: everything here is deterministic float arithmetic;
  no stochastic values are printed or asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: every battery configuration (short warmup, long warmup,
  tiny floor, big run) satisfies the manual formula at 1e-12 for every
  t = 0..total_steps; a PASS line prints per configuration; saves
  figures/fig_card_64_warmup_cosine_ex1.png (measured vs overlay).
- Exercise 2: with warmup_steps = 0 the schedule starts at base_lr at
  t = 0, matches the pure-cosine closed form at every step, and lands
  on eta_min exactly at total_steps; saves
  figures/fig_card_64_warmup_cosine_ex2.png.
- Exercise 3: the 2 epochs x 5 steps sequence equals the formula
  evaluated at the GLOBAL t = 0..10 (the counter does not reset at the
  epoch boundary); the audit table prints measured vs formula; saves
  figures/fig_card_64_warmup_cosine_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_64_warmup_cosine_solutions.py

Saves figures/fig_card_64_warmup_cosine_ex1.png, ..._ex2.png, and
..._ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module is the single source of truth for the class, the formula,
# the seed, and the figures directory (DRY).
from card_64_warmup_cosine_module import (
    FIGURES_DIR,
    SEED,
    WarmupCosineLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Formula prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the warmup+cosine formula over a battery of configurations.

    Attributes
    ----------
    battery : list of dict
        Each entry: base_lr, warmup_steps, total_steps, eta_min —
        spanning a short ramp, a long ramp, a tiny floor, a big run.
    """

    battery: List[Dict[str, float]] = field(default_factory=lambda: [
        {"base_lr": 0.1, "warmup_steps": 4, "total_steps": 16, "eta_min": 0.005},
        {"base_lr": 0.2, "warmup_steps": 2, "total_steps": 8, "eta_min": 0.001},
        {"base_lr": 0.05, "warmup_steps": 6, "total_steps": 12, "eta_min": 0.0},
        {"base_lr": 3e-4, "warmup_steps": 5, "total_steps": 40, "eta_min": 1e-6},
    ])

    def run(self) -> List[Dict[str, object]]:
        """Assert every measured rate equals the manual formula, per config."""
        results: List[Dict[str, object]] = []
        for cfg in self.battery:
            lab = WarmupCosineLab(**cfg)
            measured = lab.scheduled_lrs()
            ok = all(
                math.isclose(measured[t], lab.lr_formula(t), rel_tol=1e-12, abs_tol=1e-15)
                for t in range(len(measured))
            )
            assert ok, f"formula mismatch for {cfg}: {measured[:4]}..."
            results.append({"config": cfg, "pass": ok})
            print(f"[Ex1] {cfg} -> formula proven over t=0..{len(measured) - 1}: "
                  f"{'PASS' if ok else 'FAIL'}")
        return results

    def plot(self, save_to: Path = None) -> Path:
        """Overlay measured schedules against the formula for two configs."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        colors = ["#1f77b4", "#d62728"]
        for cfg, color in zip(self.battery[:2], colors):
            lab = WarmupCosineLab(**cfg)
            measured = lab.scheduled_lrs()
            ts = list(range(len(measured)))
            ax.plot(ts, measured, "o-", markersize=4, linewidth=2.0, color=color,
                    label=f"measured warm={cfg['warmup_steps']} total={cfg['total_steps']}")
            ax.plot(ts, [lab.lr_formula(t) for t in ts], "x", markersize=6,
                    color=color, linestyle="None", label="manual formula overlay")
        ax.grid(True, alpha=0.35)
        ax.set_xlabel("training step t")
        ax.set_ylabel("learning rate")
        ax.set_title("Exercise 1 — warmup+cosine measured vs manual formula")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)
        target = save_to or FIGURES_DIR / "fig_card_64_warmup_cosine_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Pure-cosine prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves warmup_steps = 0 collapses the schedule to a pure cosine."""

    base_lr: float = 0.1
    total_steps: int = 12
    eta_min: float = 0.002

    def run(self) -> Dict[str, float]:
        """Assert the pure-cosine closed form at every step (incl. anchors)."""
        lab = WarmupCosineLab(base_lr=self.base_lr, warmup_steps=0,
                              total_steps=self.total_steps, eta_min=self.eta_min)
        measured = lab.scheduled_lrs()
        for t, lr in enumerate(measured):
            expected = self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
                1 + math.cos(math.pi * t / self.total_steps)
            )
            assert math.isclose(lr, expected, rel_tol=1e-12, abs_tol=1e-15), \
                f"pure-cosine closed form failed at t={t}"
        # The two anchors: no ramp means base_lr from the very first step.
        assert math.isclose(measured[0], self.base_lr, rel_tol=1e-12), \
            "with warmup=0 the schedule must start at base_lr immediately"
        assert math.isclose(measured[-1], self.eta_min, abs_tol=1e-15), \
            "the pure cosine must land exactly on eta_min"
        print(f"[Ex2] warmup=0: rate starts at {measured[0]:g} (base_lr "
              f"immediately, no ramp), lands on {measured[-1]:g} == eta_min")
        return {"start": measured[0], "end": measured[-1]}

    def plot(self, save_to: Path = None) -> Path:
        """Plot the pure-cosine schedule with anchors and the closed form."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        lab = WarmupCosineLab(base_lr=self.base_lr, warmup_steps=0,
                              total_steps=self.total_steps, eta_min=self.eta_min)
        measured = lab.scheduled_lrs()
        ts = list(range(len(measured)))
        ax.plot(ts, measured, "o-", markersize=4, linewidth=2.0, color="#2ca02c",
                label="warmup_steps=0 (measured)")
        ax.fill_between(ts, self.eta_min, measured, color="#2ca02c", alpha=0.12)
        ax.plot(ts, [lab.lr_formula(t) for t in ts], "x", markersize=6,
                color="#1f77b4", linestyle="None", label="cosine closed form")
        ax.axhline(self.eta_min, color="#7f7f7f", linestyle=":", linewidth=1.2,
                   label=f"eta_min = {self.eta_min:g}")
        ax.grid(True, alpha=0.35)
        ax.set_xlabel("training step t")
        ax.set_ylabel("learning rate")
        ax.set_title("Exercise 2 — warmup_steps=0 reduces to a pure cosine")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = save_to or FIGURES_DIR / "fig_card_64_warmup_cosine_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Step-mode auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Audits per-step stepping across epoch boundaries: 2 epochs x 5
    steps on a lab whose warmup (2) is crossed mid-epoch, proving the
    counter is global and never resets at the epoch boundary.
    """

    epochs: int = 2
    steps_per_epoch: int = 5
    warmup_steps: int = 2
    total_steps: int = 10
    base_lr: float = 0.1
    eta_min: float = 0.004

    def run(self) -> Dict[str, List[float]]:
        """Print the audit table and assert measured == formula at global t."""
        lab = WarmupCosineLab(base_lr=self.base_lr, warmup_steps=self.warmup_steps,
                              total_steps=self.total_steps, eta_min=self.eta_min)
        audit = lab.per_step_audit(epochs=self.epochs, steps_per_epoch=self.steps_per_epoch)
        measured, formula = audit["measured"], audit["formula"]
        assert len(measured) == self.epochs * self.steps_per_epoch + 1, \
            "the audit must cover the global t = 0..epochs*steps"
        for t, (m, f) in enumerate(zip(measured, formula)):
            assert math.isclose(m, f, rel_tol=1e-12), \
                f"per-step audit deviates at global t={t} (counter reset?)"
            print(f"[Ex3] t={t:>2}  measured={m:.6f}  formula={f:.6f}  ok")
        # The epoch boundary (t=5) shows NO counter reset: the formula
        # holds with the global t, warmup and decay included.
        print(f"[Ex3] the counter crossed the epoch boundary (t=5) without "
              f"resetting — the sequence follows the global-t formula")
        return audit

    def plot(self, save_to: Path = None) -> Path:
        """Plot the per-step sequence with the epoch boundary marked."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        lab = WarmupCosineLab(base_lr=self.base_lr, warmup_steps=self.warmup_steps,
                              total_steps=self.total_steps, eta_min=self.eta_min)
        audit = lab.per_step_audit(epochs=self.epochs, steps_per_epoch=self.steps_per_epoch)
        measured, formula = audit["measured"], audit["formula"]
        ts = list(range(len(measured)))
        ax.plot(ts, measured, "o-", markersize=5, linewidth=2.0, color="#1f77b4",
                label="measured (per-batch scheduler.step())")
        ax.plot(ts, formula, "x", markersize=7, color="#d62728", linestyle="None",
                label="formula at global t")
        # Shade the two epochs to show the boundary does not reset the counter.
        ax.axvspan(0, self.steps_per_epoch, color="#1f77b4", alpha=0.06)
        ax.axvspan(self.steps_per_epoch, len(measured) - 1, color="#d62728", alpha=0.06)
        ax.axvline(self.steps_per_epoch, color="#7f7f7f", linestyle=":",
                   linewidth=1.4, label="epoch boundary (counter NOT reset)")
        ax.grid(True, alpha=0.35)
        ax.set_xlabel("global step t (2 epochs x 5 steps)")
        ax.set_ylabel("learning rate")
        ax.set_title("Exercise 3 — per-step audit across epoch boundaries")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = save_to or FIGURES_DIR / "fig_card_64_warmup_cosine_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    torch.manual_seed(SEED)  # formality: pure float arithmetic follows
    section("EXERCISE 1 — Formula prover")
    ex1 = Exercise1Solution()
    ex1.run()
    print(f"[Ex1] figure saved: {ex1.plot()}")

    section("EXERCISE 2 — Pure-cosine prover")
    ex2 = Exercise2Solution()
    ex2.run()
    print(f"[Ex2] figure saved: {ex2.plot()}")

    section("EXERCISE 3 — Step-mode auditor")
    ex3 = Exercise3Solution()
    ex3.run()
    print(f"[Ex3] figure saved: {ex3.plot()}")

    section("DONE")
    print("all three exercises verified; figures written under build/figures/")


if __name__ == "__main__":
    main()
