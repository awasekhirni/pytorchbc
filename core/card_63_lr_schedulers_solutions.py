"""
====================================================================
 Module Card 63 — Exercise Solutions: Learning rate schedulers
 (StepLR, CosineAnnealingLR)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 63
(card_63_lr_schedulers_module.py). The core class SchedulerLab, SEED,
FIGURES_DIR, and section() are imported from the module — never
duplicated — so the learning module stays the single source of truth.

Exercise 1 — Step prover: assert lr(k) == base_lr * gamma**floor(k /
step_size) for a battery of configurations, including gamma > 1.

Exercise 2 — Cosine prover: assert the closed form lr(t) = eta_min +
0.5 * (base_lr - eta_min) * (1 + cos(pi * t / T_max)) for t = 0..T_max,
including the exact landing on eta_min at t = T_max, then verify the
mirror restart past T_max.

Exercise 3 — Round-trip prover: save scheduler.state_dict() AND the
optimizer's current lr mid-schedule, restore both, and assert the
continued sequence equals the uninterrupted run's; also demonstrate
the one-period-behind failure of a scheduler-only restore.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is self-generated synthetic state (CC0): fresh
single-parameter optimizers created in this file with the module's
fixed SEED = 42 formality. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates torch.optim.lr_scheduler classes)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the closed forms and the _pot() factory come from the module;
  each solution only arranges calls and asserts — no formula is retyped.
- Dataclasses: each exercise is a @dataclass with its own configuration
  (a battery of settings for Exercise 1, one cosine lab for Exercise 2,
  checkpoint positions for Exercise 3).
- Fail-fast assertion-first: every deterministic claim ends in an
  assert that would fail loudly if this build ever changed behavior.
- Honest labels: everything demonstrated here is deterministic float
  arithmetic; no stochastic values are printed or asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: every configuration in the battery (including gamma=1.5
  growth) satisfies the closed form to rel_tol=1e-12; the battery table
  prints PASS per configuration; saves figures/fig_card_63_lr_schedulers_ex1.png
  (measured steps vs formula overlay for two contrasting configs).
- Exercise 2: the closed form matches for t = 0..T_max, lr at t = T_max
  equals eta_min to abs_tol=1e-15, and the mirror property
  lr(T_max + k) == lr(T_max - k) holds past T_max (this build's SGDR
  restart); saves figures/fig_card_63_lr_schedulers_ex2.png.
- Exercise 3: with both scheduler state and optimizer lr restored, the
  continued sequence equals the uninterrupted one value-for-value
  (exact list equality); the scheduler-only restore is demonstrated to
  land one period behind; saves figures/fig_card_63_lr_schedulers_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_63_lr_schedulers_solutions.py

Saves figures/fig_card_63_lr_schedulers_ex1.png, ..._ex2.png, and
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
from torch.optim.lr_scheduler import StepLR

# The module is the single source of truth for the class, the closed
# forms, the seed, and the figures directory (DRY).
from card_63_lr_schedulers_module import (
    FIGURES_DIR,
    SEED,
    SchedulerLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Step prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the StepLR closed form over a battery of configurations.

    Attributes
    ----------
    battery : list of dict
        Each entry: base_lr, step_size, gamma, epochs. Includes decay
        (gamma < 1), a sharp drop (gamma = 0.1), and growth (gamma > 1).
    """

    battery: List[Dict[str, float]] = field(default_factory=lambda: [
        {"base_lr": 0.2, "step_size": 3, "gamma": 0.5, "epochs": 12},
        {"base_lr": 0.1, "step_size": 2, "gamma": 0.1, "epochs": 10},
        {"base_lr": 1.0, "step_size": 1, "gamma": 0.5, "epochs": 8},
        {"base_lr": 0.1, "step_size": 2, "gamma": 1.5, "epochs": 6},  # growth
        {"base_lr": 0.05, "step_size": 4, "gamma": 0.9, "epochs": 12},
    ])

    def run(self) -> List[Dict[str, object]]:
        """Assert the closed form for every configuration, print a table."""
        results: List[Dict[str, object]] = []
        for cfg in self.battery:
            lab = SchedulerLab(**cfg)
            measured = lab.step_trajectory()
            # The whole trajectory must equal the closed form, epoch by epoch.
            ok = all(
                math.isclose(measured[k], lab.step_formula(k), rel_tol=1e-12)
                for k in range(len(measured))
            )
            assert ok, (
                f"StepLR formula failed for {cfg}: "
                f"measured {measured[:4]}..."
            )
            results.append({"config": cfg, "pass": ok, "final_lr": measured[-1]})
            print(f"[Ex1] {cfg} -> final lr {measured[-1]:g}  "
                  f"formula proven over k=0..{len(measured) - 1}: {'PASS' if ok else 'FAIL'}")
        return results

    def plot(self, save_to: Path = None) -> Path:
        """Overlay the measured staircase against the formula for two configs."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        colors = ["#1f77b4", "#d62728"]
        for cfg, color in zip(self.battery[:2], colors):
            lab = SchedulerLab(**cfg)
            measured = lab.step_trajectory()
            ks = list(range(len(measured)))
            formula = [lab.step_formula(k) for k in ks]
            ax.step(ks, measured, where="post", color=color, linewidth=2.2,
                    label=f"measured step_size={cfg['step_size']} gamma={cfg['gamma']}")
            ax.fill_between(ks, 0, measured, step="post", color=color, alpha=0.10)
            ax.plot(ks, formula, "o", markersize=4, color=color, linestyle="None",
                    label=f"formula x gamma**floor(k/{cfg['step_size']})")
        ax.grid(True, alpha=0.35)
        ax.set_xlabel("epoch k")
        ax.set_ylabel("learning rate")
        ax.set_title("Exercise 1 — StepLR measured vs closed form")
        # Legend outside the axes so it never covers the staircase.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)
        target = save_to or FIGURES_DIR / "fig_card_63_lr_schedulers_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Cosine prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the cosine closed form on [0, T_max] (including the exact
    eta_min landing) and the mirror restart this build produces after
    T_max.
    """

    base_lr: float = 0.1
    t_max: int = 10
    eta_min: float = 0.001

    def run(self) -> Dict[str, float]:
        """Assert the closed form, the landing, and the mirror restart."""
        lab = SchedulerLab(base_lr=self.base_lr, t_max=self.t_max, eta_min=self.eta_min)
        measured = lab.cosine_trajectory()
        # 1. Closed form over the whole designed range t = 0..T_max.
        for t in range(len(measured)):
            assert math.isclose(
                measured[t], lab.cosine_formula(t), rel_tol=1e-12, abs_tol=1e-15
            ), f"cosine closed form failed at t={t}"
        # 2. The exact landing: lr(T_max) == eta_min.
        assert math.isclose(measured[self.t_max], self.eta_min, abs_tol=1e-15), \
            "lr must land exactly on eta_min at t = T_max"
        # 3. This build's real past-T_max behavior: the mirror restart.
        extended = lab.cosine_trajectory(extra=self.t_max)
        for k in range(1, self.t_max):
            assert math.isclose(
                extended[self.t_max + k], extended[self.t_max - k],
                rel_tol=1e-12, abs_tol=1e-15,
            ), f"mirror property failed at k={k}"
        print(f"[Ex2] closed form proven for t=0..{self.t_max}; "
              f"lr(T_max) = {measured[-1]:g} == eta_min")
        print(f"[Ex2] mirror restart verified: lr(T_max + k) == lr(T_max - k), "
              f"lr(2*T_max) = {extended[2 * self.t_max]:g} (== base_lr again)")
        return {"landed_lr": measured[-1], "restarted_lr": extended[2 * self.t_max]}

    def plot(self, save_to: Path = None) -> Path:
        """Show the cosine curve with the landing and the restart marked."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        lab = SchedulerLab(base_lr=self.base_lr, t_max=self.t_max, eta_min=self.eta_min)
        extended = lab.cosine_trajectory(extra=self.t_max)
        ax.plot(range(len(extended)), extended, "s-", markersize=4, color="#d62728",
                linewidth=2.2, label="CosineAnnealingLR (measured)")
        ax.fill_between(range(len(extended)), self.eta_min, extended, color="#d62728", alpha=0.10)
        ks = list(range(len(extended)))
        ax.plot(ks, [lab.cosine_formula(min(k, self.t_max)) for k in ks], "--",
                color="#1f77b4", linewidth=1.8,
                label="closed form (valid on 0..T_max only)")
        ax.axvline(self.t_max, color="#7f7f7f", linestyle=":",
                   label=f"T_max = {self.t_max}: lands on eta_min")
        ax.grid(True, alpha=0.35)
        ax.annotate("restart region\n(mirror, SGDR)", xy=(self.t_max + 4, extended[self.t_max + 4]),
                    xytext=(self.t_max + 2, self.base_lr * 0.75), fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="#333333"))
        ax.set_xlabel("epoch t")
        ax.set_ylabel("learning rate")
        ax.set_title("Exercise 2 — cosine closed form, landing, and restart")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = save_to or FIGURES_DIR / "fig_card_63_lr_schedulers_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Round-trip prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the mid-schedule checkpoint round-trip: save BOTH the
    scheduler state and the optimizer's current lr, restore both, and
    the continued sequence equals the uninterrupted run's — then
    demonstrates the one-period-behind failure of a scheduler-only
    restore (this build stores no optimizer lr in state_dict()).
    """

    save_at: int = 3
    continue_for: int = 4

    def run(self) -> Dict[str, List[float]]:
        """Run the round-trip and the failing scheduler-only restore."""
        lab = SchedulerLab()
        rt = lab.round_trip(save_at=self.save_at, continue_for=self.continue_for)
        assert rt["restored"] == rt["uninterrupted"], \
            "restored schedule diverged from the uninterrupted run"

        # The failure mode: restore the scheduler state but NOT the lr.
        opt = SchedulerLab._pot(0.1)
        sch = StepLR(opt, step_size=2, gamma=0.3)
        for _ in range(self.save_at):
            opt.step()
            sch.step()
        state = sch.state_dict()
        saved_lr = opt.param_groups[0]["lr"]
        opt2 = SchedulerLab._pot(0.1)
        sch2 = StepLR(opt2, step_size=2, gamma=0.3)
        sch2.load_state_dict(state)  # optimizer lr deliberately NOT restored
        sch2.step()
        one_period_behind = opt2.param_groups[0]["lr"]
        assert math.isclose(one_period_behind, 0.1 * 0.3) and not math.isclose(
            one_period_behind, saved_lr * 0.3
        ), "scheduler-only restore should resume from the base lr"
        print(f"[Ex3] full checkpoint (scheduler + optimizer lr) round-trip: "
              f"{rt['restored']} == uninterrupted")
        print(f"[Ex3] scheduler-only restore resumes at {one_period_behind:g} "
              f"(base lr * gamma) instead of {saved_lr * 0.3:g}: one period behind")
        return rt

    def plot(self, save_to: Path = None) -> Path:
        """Plot uninterrupted vs restored vs scheduler-only sequences."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        lab = SchedulerLab()
        rt = lab.round_trip(save_at=self.save_at, continue_for=self.continue_for)
        ks = list(range(self.save_at, self.save_at + self.continue_for))
        ax.plot(ks, rt["uninterrupted"], "o-", color="#2e7d32",
                label="uninterrupted run")
        ax.plot(ks, rt["restored"], "s--", color="#1f77b4", markersize=5,
                label="restored (scheduler + optimizer lr)")
        # Rebuild the scheduler-only sequence for the contrast curve.
        opt = SchedulerLab._pot(0.1)
        sch = StepLR(opt, step_size=2, gamma=0.3)
        for _ in range(self.save_at):
            opt.step()
            sch.step()
        state, saved_lr = sch.state_dict(), opt.param_groups[0]["lr"]
        opt2 = SchedulerLab._pot(0.1)
        sch2 = StepLR(opt2, step_size=2, gamma=0.3)
        sch2.load_state_dict(state)  # lr not restored -> base lr 0.1 resumes
        partial = []
        for _ in range(self.continue_for):
            opt2.step()
            sch2.step()
            partial.append(opt2.param_groups[0]["lr"])
        ax.plot(ks, partial, "^:", color="#d62728", markersize=6, linewidth=2.0,
                label="scheduler-only restore (one period behind)")
        ax.fill_between(ks, rt["uninterrupted"], partial, color="#d62728", alpha=0.12,
                        label="divergence band (the resume bug)")
        ax.grid(True, alpha=0.35)
        ax.set_xlabel("epoch (continuation after the checkpoint)")
        ax.set_ylabel("learning rate")
        ax.set_title("Exercise 3 — mid-schedule checkpoint round-trip")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = save_to or FIGURES_DIR / "fig_card_63_lr_schedulers_ex3.png"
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
    section("EXERCISE 1 — Step prover")
    ex1 = Exercise1Solution()
    ex1.run()
    p1 = ex1.plot()
    print(f"[Ex1] figure saved: {p1}")

    section("EXERCISE 2 — Cosine prover")
    ex2 = Exercise2Solution()
    ex2.run()
    p2 = ex2.plot()
    print(f"[Ex2] figure saved: {p2}")

    section("EXERCISE 3 — Round-trip prover")
    ex3 = Exercise3Solution()
    ex3.run()
    p3 = ex3.plot()
    print(f"[Ex3] figure saved: {p3}")

    section("DONE")
    print("all three exercises verified; figures written under build/figures/")


if __name__ == "__main__":
    main()
