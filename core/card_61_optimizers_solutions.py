"""
====================================================================
 Module Card 61 — Exercise Solutions: Configuring optimizers
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 61
(card_61_optimizers_module.py). The core class OptimizerLab, SEED,
FIGURES_DIR and section() are imported from the module — the
learning module stays the single source of truth (DRY).

Exercise 1 — Momentum prover: feed a 1-parameter model a fixed
sequence of identical gradients and assert torch's SGD-with-momentum
trajectory equals the manual loop v = mu*v + g; w -= lr*v at every
step; also show the dampened variant does NOT match.

Exercise 2 — Adam-vs-AdamW prover: from the same start with the same
gradient sequence, assert the two trajectories differ AND each
matches its own manual formula (coupled vs decoupled weight decay).

Exercise 3 — State-dict round-trip: run 10 uninterrupted Adam steps,
then run 4, save opt.state_dict() AND the parameter value, restore
both, run 6 more, and assert the continued trajectory equals the
uninterrupted one.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. The "data" is fixed gradient sequences assigned directly to
p.grad (deterministic, identical on every run and host). No dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the exercise figures; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab's verified torch-trajectory and manual-loop helpers
  are imported from the module; each solution only adds its own
  assertion battery and plot.
- Dataclasses: every exercise is a @dataclass holding its own
  configuration (grads, lr, wd, tolerances).
- float64 exactness: all trajectory comparisons run in float64 with
  atol=1e-12, so a match is a convention proof, not a tolerance
  shrug.
- Fail fast: each run() asserts its deterministic outcomes.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: torch's trajectory equals the manual v = mu*v + g;
  w -= lr*v loop to 1e-12, and the dampened v = mu*v + (1-mu)*g
  variant is shown NOT to match. Figure
  figures/fig_card_61_optimizers_ex1.png saved, non-blank.
- Exercise 2: with weight_decay = 0.05, Adam matches the coupled
  manual loop and AdamW matches the decoupled manual loop (1e-12),
  and the two trajectories differ (verified difference asserted).
  Figure figures/fig_card_61_optimizers_ex2.png saved, non-blank.
- Exercise 3: the resumed run (optimizer state + parameter value
  restored) reproduces the uninterrupted 10-step trajectory to
  1e-12; resetting the parameter without the state does NOT.
  Figure figures/fig_card_61_optimizers_ex3.png saved, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_61_optimizers_solutions.py

Saves figures/fig_card_61_optimizers_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, not screens
import matplotlib.pyplot as plt

import torch

from card_61_optimizers_module import (
    FIGURES_DIR,
    SEED,
    OptimizerLab,
    section,
)

GRADS: Sequence[float] = (0.3, 0.3, 0.3, 0.3, 0.3, 0.3)


# ======================================================================
# EXERCISE 1 — Momentum prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves torch's momentum convention is v = mu*v + g; w -= lr*v."""

    w0: float = 1.5
    lr: float = 0.1
    momentum: float = 0.9
    atol: float = 1e-12

    def run(self) -> Dict[str, List[float]]:
        """Assert the exact match and refute the dampened variant."""
        lab = OptimizerLab(lr=self.lr, momentum=self.momentum)
        torch_traj = lab.torch_sgd_momentum(
            self.w0, GRADS, self.lr, self.momentum
        )
        manual = lab.manual_sgd_momentum(
            self.w0, GRADS, self.lr, self.momentum
        )
        # The dampened rival: v = mu*v + (1-mu)*g (does NOT match here).
        w, v, dampened = self.w0, 0.0, []
        for g in GRADS:
            v = self.momentum * v + (1 - self.momentum) * g
            w = w - self.lr * v
            dampened.append(w)
        matches = all(abs(a - b) < self.atol
                      for a, b in zip(torch_traj, manual))
        differs = any(abs(a - b) > 1e-6
                       for a, b in zip(torch_traj, dampened))
        assert matches, "torch must match v = mu*v + g; w -= lr*v (float64)"
        assert differs, "the dampened variant must NOT match on this build"
        print(f"[Ex1] torch   : {[round(x, 10) for x in torch_traj]}")
        print(f"[Ex1] manual  : {[round(x, 10) for x in manual]} (match)")
        print(f"[Ex1] dampened: {[round(x, 10) for x in dampened]} "
              f"(does NOT match)")
        return {"torch": torch_traj, "manual": manual, "dampened": dampened}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Three trajectories: torch, manual (identical), dampened."""
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        runs = self.run()
        xs = range(1, len(GRADS) + 1)
        ax.plot(xs, runs["torch"], "o-", color="#1565c0", lw=2.2, ms=7,
                label="torch SGD(momentum=0.9)")
        ax.plot(xs, runs["manual"], "x", color="#2e7d32", ms=9,
                label="manual v = 0.9v + g; w -= lr*v (matches)")
        ax.plot(xs, runs["dampened"], "s--", color="#c62828", lw=1.8, ms=5,
                label="dampened v = 0.9v + 0.1g (does NOT match)")
        ax.set_xlabel("step (fixed grad g = 0.3)")
        ax.set_ylabel("parameter w")
        ax.set_title("Exercise 1 — momentum convention prover "
                     "(w0 = 1.5, lr = 0.1)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_61_optimizers_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Adam-vs-AdamW prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves the coupled and decoupled decay rules are both exact
    and genuinely different from each other."""

    w0: float = 1.5
    lr: float = 0.1
    weight_decay: float = 0.05
    atol: float = 1e-12

    def run(self) -> Dict[str, List[float]]:
        """Assert each matches its own manual rule and they differ."""
        lab = OptimizerLab(lr=self.lr)
        adam_t = lab.torch_adam(self.w0, GRADS, weight_decay=self.weight_decay)
        adam_m = lab.manual_adam(self.w0, GRADS,
                                 weight_decay=self.weight_decay)
        adamw_t = lab.torch_adamw(self.w0, GRADS,
                                  weight_decay=self.weight_decay)
        adamw_m = lab.manual_adamw(self.w0, GRADS,
                                   weight_decay=self.weight_decay)
        assert all(abs(a - b) < self.atol
                   for a, b in zip(adam_t, adam_m)), \
            "Adam must match the coupled manual rule (g + wd*w inside)"
        assert all(abs(a - b) < self.atol
                   for a, b in zip(adamw_t, adamw_m)), \
            "AdamW must match the decoupled manual rule (clean grad + shrink)"
        assert any(abs(a - b) > 1e-6 for a, b in zip(adam_t, adamw_t)), \
            "Adam+wd and AdamW must produce different trajectories"
        print(f"[Ex2] Adam+wd torch : {[round(x, 8) for x in adam_t]}")
        print(f"[Ex2] coupled manual matches (atol {self.atol})")
        print(f"[Ex2] AdamW  torch : {[round(x, 8) for x in adamw_t]}")
        print(f"[Ex2] decoupled manual matches (atol {self.atol})")
        print(f"[Ex2] the two trajectories DIFFER (wd = {self.weight_decay})")
        return {"adam": adam_t, "adamw": adamw_t}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Both trajectories and their per-step gap."""
        runs = self.run()
        xs = list(range(1, len(GRADS) + 1))
        gap = [a - b for a, b in zip(runs["adam"], runs["adamw"])]
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11.0, 4.4), constrained_layout=True
        )
        ax1.plot(xs, runs["adam"], "o-", color="#ef6c00", lw=2.2,
                 label="Adam + wd (coupled: g + wd*w inside)")
        ax1.plot(xs, runs["adamw"], "s-", color="#2e7d32", lw=2.2,
                 label="AdamW (decoupled: w *= (1 - lr*wd))")
        ax1.set_xlabel("step (fixed grads)")
        ax1.set_ylabel("parameter w")
        ax1.set_title(f"two rules, one gradient history (wd = "
                      f"{self.weight_decay})")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                   fontsize=8)
        ax2.bar(xs, gap, color="#6a1b9a", width=0.6)
        ax2.set_xlabel("step")
        ax2.set_ylabel("Adam value - AdamW value")
        ax2.set_title("per-step difference (asserted non-zero)")
        ax2.grid(True, alpha=0.3)
        fig.suptitle("Exercise 2 — Adam vs AdamW prover")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_61_optimizers_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — State-dict round-trip
# ======================================================================

@dataclass
class Exercise3Solution:
    """Proves an optimizer checkpoint reproduces the run exactly —
    when the parameter values are saved alongside the state."""

    w0: float = 3.0
    lr: float = 0.1
    total_steps: int = 10
    split_at: int = 4
    atol: float = 1e-12

    def _run(self, p, opt, steps) -> List[float]:
        trajectory = []
        for _ in range(steps):
            opt.zero_grad()
            ((p - 2.0) ** 2).backward()
            opt.step()
            trajectory.append(p.item())
        return trajectory

    def run(self) -> Dict[str, object]:
        """Assert the resumed tail reproduces the uninterrupted run."""
        lab = OptimizerLab(lr=self.lr)
        full = lab.round_trip_demo(self.w0, self.total_steps, self.split_at)
        assert full["reproduces"], \
            "restored (state + params) must reproduce the uninterrupted run"
        # The counterfactual: restoring state but RESETTING the parameter
        # does NOT reproduce the trajectory (state holds moments, not w).
        p_bad = torch.tensor([self.w0], dtype=torch.float64,
                             requires_grad=True)
        opt_bad = torch.optim.Adam([p_bad], lr=self.lr)
        p_part = torch.tensor([self.w0], dtype=torch.float64,
                              requires_grad=True)
        opt_part = torch.optim.Adam([p_part], lr=self.lr)
        self._run(p_part, opt_part, self.split_at)
        opt_bad.load_state_dict(opt_part.state_dict())
        bad_tail = self._run(p_bad, opt_bad,
                             self.total_steps - self.split_at)
        bad_ok = all(abs(a - b) < self.atol for a, b in zip(
            full["uninterrupted"][self.split_at:], bad_tail))
        assert not bad_ok, "resetting the parameter must break the replay"
        print(f"[Ex3] uninterrupted final: "
              f"{full['uninterrupted'][-1]:.12f}")
        print(f"[Ex3] resumed final      : "
              f"{(full['uninterrupted'][self.split_at] + 0.0):.12f} -> "
              f"tail last = {full['resumed_tail'][-1]:.12f} "
              f"(equal: {full['reproduces']})")
        print(f"[Ex3] state keys held  : {full['state_keys']}")
        print("[Ex3] resetting the parameter while loading state does "
              "NOT reproduce the run (state holds moments, not weights)")
        return full

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Uninterrupted vs resumed trajectories on the quadratic."""
        full = OptimizerLab(lr=self.lr).round_trip_demo(
            self.w0, self.total_steps, self.split_at
        )
        xs_full = list(range(1, self.total_steps + 1))
        xs_tail = list(range(self.split_at + 1, self.total_steps + 1))
        losses_full = [(w - 2.0) ** 2 for w in full["uninterrupted"]]
        losses_tail = [(w - 2.0) ** 2 for w in full["resumed_tail"]]
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        ax.plot(xs_full, losses_full, "o-", color="#1565c0", lw=2.2,
                label="uninterrupted 10 steps")
        ax.plot(xs_tail, losses_tail, "s--", color="#c62828", lw=1.8, ms=5,
                label=f"restored at step {self.split_at}, continued")
        ax.axvline(self.split_at, color="#6a1b9a", ls=":", lw=1.5)
        ax.text(self.split_at + 0.15, max(losses_full) * 0.86,
                "checkpoint here\n(state + parameter value)",
                fontsize=8, color="#6a1b9a")
        ax.set_xlabel("Adam step on (w - 2)^2")
        ax.set_ylabel("loss")
        ax.set_title("Exercise 3 — state_dict round-trip "
                     "(trajectories coincide exactly)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_61_optimizers_ex3.png"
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
    section("EXERCISE 1 — Momentum prover")
    ex1 = Exercise1Solution()
    ex1_path = ex1.plot()
    print(f"[Ex1] figure saved: {ex1_path}")

    section("EXERCISE 2 — Adam-vs-AdamW prover")
    ex2 = Exercise2Solution()
    ex2_path = ex2.plot()
    print(f"[Ex2] figure saved: {ex2_path}")

    section("EXERCISE 3 — State-dict round-trip")
    ex3 = Exercise3Solution()
    ex3.run()
    ex3_path = ex3.plot()
    print(f"[Ex3] figure saved: {ex3_path}")

    for path in (ex1_path, ex2_path, ex3_path):
        assert path.exists() and path.stat().st_size > 0, f"figure missing: {path}"
    section("DONE")
    print("figures/fig_card_61_optimizers_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
