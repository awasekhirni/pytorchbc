"""
====================================================================
 Module Card 10 — Exercise Solutions: Clone vs. detach tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 10
(card_10_clone_detach_module.py). The core class CloneDetachLab,
SEED, and section() are imported from the module — the module
stays the single source of truth (DRY).

Exercise 1 — EMA weight updater: maintain an exponential-moving-
average copy of weights with clone().detach() plus in-place lerp_
updates, and verify the EMA has requires_grad=False and never
appears in autograd.

Exercise 2 — RL target freeze: compute target =
policy(state).detach() and prove with gradient sums that backward
on the critic loss leaves every policy parameter's gradient at
zero — then show the non-detached version leaking gradients.

Exercise 3 — Storage-alias auditor: group a list of tensors by
data_ptr to find which ones secretly alias the same memory, and
prove clone().detach() breaks the aliasing.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. Every input is self-generated synthetic data (CC0) built
from the fixed SEED = 42: a seeded weight vector and seeded
perturbation schedule for Exercise 1's EMA trajectory, two seeded
nn.Linear modules plus a seeded state vector for Exercise 2's
actor-critic scene, and one arange tensor with its views, clones
and snapshots for Exercise 3's alias audit. All generation code
lives in this file, so every run is byte-identical.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; lerp_ and the autograd
  machinery come with it)
- matplotlib >= 3.5 (Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the snapshot pattern, the storage identity, and the seed come
  from the module via import; the EMA update exists once, in one
  place, and the manual check recomputes the same arithmetic
  independently instead of copying it.
- Dataclasses: every exercise is a @dataclass with its own
  configuration (decay, steps, dims), trivially instantiable and
  inspectable.
- Prove, do not narrate: each exercise ends in assertions over the
  structural invariants (requires_grad flags, gradient sums, storage
  identities) rather than printed claims.
- Determinism: the module itself is fully deterministic; this file
  adds the fixed SEED = 42 to every random input, so runs are
  byte-identical and nothing stochastic is printed at all.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the EMA is created once via clone().detach()
  (requires_grad=False, different storage from the weights); five
  seeded updates leave it equal to the manually recomputed
  recursion to better than 1e-6; after a backward through the
  weights the EMA's .grad stays None while the weights' .grad is
  populated; figures/fig_card_10_clone_detach_ex1.png is saved,
  non-blank.
- Exercise 2: on the detached path every policy parameter's
  gradient stays absent (gradient sum exactly 0.0) while the
  critic's gradient sum is positive; on the careless path the
  policy's gradient sum is strictly positive — the silent bug,
  measured — and the printout names the card's warning.
- Exercise 3: x, x.detach(), and x.view(-1) land in one shared
  storage group; x.clone() and x.clone().detach() each get their
  own group, proving the snapshot breaks aliasing;
  figures/fig_card_10_clone_detach_ex3.png is saved, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_10_clone_detach_solutions.py

Saves figures/fig_card_10_clone_detach_ex1.png and
figures/fig_card_10_clone_detach_ex3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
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
from card_10_clone_detach_module import (
    FIGURES_DIR,
    SEED,
    CloneDetachLab,
    section,
)


# ======================================================================
# EXERCISE 1 — EMA weight updater
# ======================================================================

@dataclass
class EMAUpdater:
    """
    A detached exponential moving average of a trainable weight.

    Attributes
    ----------
    decay : float
        EMA decay: ema <- ema + decay * (weights - ema).
    steps : int
        Number of simulated training steps.
    size : int
        Element count of the weight vector.
    """

    decay: float = 0.9
    steps: int = 5
    size: int = 4

    def initial_weights(self) -> torch.Tensor:
        """Seeded trainable weights (a leaf with requires_grad=True)."""
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        return torch.randn((self.size,), generator=generator).requires_grad_(True)

    def perturbations(self) -> List[torch.Tensor]:
        """Seeded 'training' updates applied to the weights each step."""
        generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
        return [
            0.05 * torch.randn((self.size,), generator=generator)
            for _ in range(self.steps)
        ]

    @staticmethod
    def initialize(weights: torch.Tensor) -> torch.Tensor:
        """The canonical snapshot: clone().detach(), fresh storage, no graph."""
        return weights.clone().detach()

    def run(self) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Simulate the training loop; return (weights, ema, weight
        trajectory, ema trajectory) so the caller can plot both.

        The updates run inside torch.no_grad() (parameter bookkeeping
        must not join the training graph), and lerp_ receives
        weights.detach() because an in-place op on a gradient-free
        accumulator should not record anything either.
        """
        weights = self.initial_weights()
        ema = self.initialize(weights)
        weight_traj: List[torch.Tensor] = [weights.detach().clone()]
        ema_traj: List[torch.Tensor] = [ema.clone()]
        with torch.no_grad():
            for perturbation in self.perturbations():
                weights.copy_(weights + perturbation)  # the training step
                ema.lerp_(weights.detach(), self.decay)  # the EMA step
                weight_traj.append(weights.detach().clone())
                ema_traj.append(ema.clone())
        return weights, ema, weight_traj, ema_traj

    def manual_ema(self) -> torch.Tensor:
        """The same EMA recomputed by the plain recursion, no lerp_."""
        weights = self.initial_weights().detach()
        manual = weights.clone()
        with torch.no_grad():
            for perturbation in self.perturbations():
                weights = weights + perturbation
                manual = manual + self.decay * (weights - manual)
        return manual

    def plot(
        self,
        weight_traj: List[torch.Tensor],
        ema_traj: List[torch.Tensor],
        save_to: Optional[Path] = None,
    ) -> Path:
        """Trajectory of the weights versus the EMA across the steps."""
        steps = list(range(len(weight_traj)))
        w_mean = [float(t.mean().item()) for t in weight_traj]
        w_lo = [float(t.min().item()) for t in weight_traj]
        w_hi = [float(t.max().item()) for t in weight_traj]
        e_mean = [float(t.mean().item()) for t in ema_traj]
        e_lo = [float(t.min().item()) for t in ema_traj]
        e_hi = [float(t.max().item()) for t in ema_traj]

        fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
        ax.plot(steps, w_mean, marker="o", markersize=7, linewidth=2.2,
                color="#1565c0", label="weights (mean)")
        ax.fill_between(steps, w_lo, w_hi, color="#1565c0", alpha=0.15,
                        label="weights (element range)")
        ax.plot(steps, e_mean, marker="s", markersize=7, linewidth=2.2,
                color="#ef6c00",
                label=f"EMA (decay {self.decay}, clone().detach())")
        ax.fill_between(steps, e_lo, e_hi, color="#ef6c00", alpha=0.15,
                        label="EMA (element range)")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("training step")
        ax.set_ylabel("weight value")
        ax.set_title("Exercise 1 — a detached EMA shadowing the weights")
        # Legend outside the plot area so no line is covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, ncol=2)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_10_clone_detach_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: run the EMA and verify every guarantee."""

    def run(self) -> Path:
        """Simulate, verify, and plot the EMA updater."""
        updater = EMAUpdater()
        weights, ema, weight_traj, ema_traj = updater.run()
        weight_means = [float(t.mean().item()) for t in weight_traj]
        ema_means = [float(t.mean().item()) for t in ema_traj]
        print(f"[Ex1] weights requires_grad={weights.requires_grad}; "
              f"EMA requires_grad={ema.requires_grad}")
        print(f"[Ex1] separate storage: ema.data_ptr() != weights.data_ptr() -> "
              f"{ema.data_ptr() != weights.data_ptr()}")
        print(f"[Ex1] lerp_ EMA vs manual recursion equal: "
              f"{torch.allclose(ema, updater.manual_ema(), atol=1e-6)}")

        # The EMA never appears in autograd: backward through the weights
        # populates the weights' .grad and leaves the EMA untouched.
        (weights * 2.0).sum().backward()
        print(f"[Ex1] after backward on the weights: weights.grad "
              f"{weights.grad.tolist()}; ema.grad {ema.grad} (never tracked)")

        # Deterministic invariants, asserted.
        assert ema.requires_grad is False
        assert ema.grad is None
        assert weights.grad is not None
        assert ema.data_ptr() != weights.data_ptr()  # aliasing broken
        assert torch.allclose(ema, updater.manual_ema(), atol=1e-6)
        # The EMA lags the weights on a drifting trajectory (decay < 1).
        assert abs(ema_means[-1] - weight_means[-1]) > 1e-6

        fig_path = updater.plot(weight_traj, ema_traj)
        print(f"[Ex1] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# EXERCISE 2 — RL target freeze
# ======================================================================

@dataclass
class RLTargetFreeze:
    """
    The actor-critic scene from the card: a policy whose output is a
    regression TARGET for the critic, frozen with detach().

    Attributes
    ----------
    state_dim, action_dim : int
        Shapes of the tiny linear modules.
    """

    state_dim: int = 4
    action_dim: int = 3

    def build(self) -> Tuple[torch.nn.Linear, torch.nn.Linear, torch.Tensor]:
        """Seeded policy, critic, and state (identical on every run)."""
        torch.manual_seed(SEED)
        policy = torch.nn.Linear(self.state_dim, self.action_dim)
        critic = torch.nn.Linear(self.state_dim, self.action_dim)
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        state = torch.randn((self.state_dim,), generator=generator)
        return policy, critic, state

    @staticmethod
    def grad_sum(model: torch.nn.Module) -> float:
        """Sum of absolute gradient values across a model's parameters."""
        total = 0.0
        for parameter in model.parameters():
            if parameter.grad is not None:
                total += float(parameter.grad.abs().sum().item())
        return total

    def run(self) -> Tuple[float, float]:
        """
        Run both paths and return (detached-path policy grad sum,
        careless-path policy grad sum).

        The detached path must leave the policy's gradients exactly
        zero; the careless path leaks gradients into the policy — the
        card's claude_specific_notes scenario, measured.
        """
        policy, critic, state = self.build()

        # GOOD path: the target is frozen with detach().
        target = policy(state).detach()
        good_loss = torch.nn.functional.mse_loss(critic(state), target)
        policy.zero_grad()
        critic.zero_grad()
        good_loss.backward()
        good_sum = self.grad_sum(policy)
        critic_sum = self.grad_sum(critic)
        print(f"[Ex2] detached target : target.requires_grad={target.requires_grad}, "
              f"policy grad sum={good_sum}, critic grad sum={critic_sum}")

        # BAD path: the forgotten detach — the silent training bug.
        attached_target = policy(state)
        bad_loss = torch.nn.functional.mse_loss(critic(state), attached_target)
        policy.zero_grad()
        critic.zero_grad()
        bad_loss.backward()
        bad_sum = self.grad_sum(policy)
        print(f"[Ex2] attached target : target.requires_grad={attached_target.requires_grad}, "
              f"policy grad sum={bad_sum} (the silent leak)")

        print("[Ex2] the card's warning: without detach the critic loss "
              "backprops into the policy and quietly breaks training")

        # Deterministic invariants, asserted.
        assert good_sum == 0.0  # not one gradient reached the policy
        assert critic_sum > 0.0  # the critic itself did learn
        assert bad_sum > 0.0  # the careless path leaks, measurably
        return good_sum, bad_sum


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: prove the freeze with gradient sums."""

    def run(self) -> Tuple[float, float]:
        return RLTargetFreeze().run()


# ======================================================================
# EXERCISE 3 — Storage-alias auditor
# ======================================================================

@dataclass
class StorageAliasAuditor:
    """
    Groups tensors by data_ptr to expose which ones secretly share
    memory — the forensic tool for the detach-aliasing trap. The
    storage identity comes from the module's lab (DRY: storage_id()
    is the single definition of "same bytes").
    """

    lab: CloneDetachLab = field(default_factory=CloneDetachLab)

    def tensors(self) -> Dict[str, torch.Tensor]:
        """The suspects: the original, its views, and its copies."""
        x = torch.arange(6, dtype=torch.float32)
        return {
            "x": x,
            "x.detach()": x.detach(),
            "x.view(-1)": x.view(-1),
            "x.clone()": x.clone(),
            "x.clone().detach()": x.clone().detach(),
        }

    def audit(self, tensors: Dict[str, torch.Tensor]) -> Dict[int, List[str]]:
        """Group tensor names by storage identity (the lab's storage_id)."""
        groups: Dict[int, List[str]] = {}
        for name, tensor in tensors.items():
            groups.setdefault(self.lab.storage_id(tensor), []).append(name)
        return groups

    def run(self) -> Dict[int, List[str]]:
        """Print and verify the alias groups."""
        tensors = self.tensors()
        groups = self.audit(tensors)
        for ptr, names in sorted(groups.items(), key=lambda item: item[1][0]):
            shared = " (SHARED)" if len(names) > 1 else ""
            print(f"[Ex3] storage {ptr}: {names}{shared}")
        x = tensors["x"]
        snapshot = tensors["x.clone().detach()"]
        print(f"[Ex3] snapshot breaks aliasing: storage_id(x) != "
              f"storage_id(snapshot) -> "
              f"{self.lab.storage_id(x) != self.lab.storage_id(snapshot)}")

        # Deterministic invariants, asserted.
        x_group = groups[self.lab.storage_id(x)]
        assert set(x_group) == {"x", "x.detach()", "x.view(-1)"}
        assert len(groups) == 3  # shared + clone + snapshot
        assert sorted(len(names) for names in groups.values()) == [1, 1, 3]
        assert self.lab.storage_id(snapshot) != self.lab.storage_id(x)
        assert self.lab.storage_id(tensors["x.clone()"]) != self.lab.storage_id(x)
        # Values all equal: the copies are faithful, only storage differs.
        for name, tensor in tensors.items():
            assert torch.equal(tensor, x), name
        return groups

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Heatmap of pairwise storage identity: True means shared bytes."""
        tensors = self.tensors()
        names = list(tensors)
        matrix = [
            [1 if tensors[a].data_ptr() == tensors[b].data_ptr() else 0
             for b in names]
            for a in names
        ]
        fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
        ax.imshow(matrix, cmap="RdYlGn_r", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, "same" if value else "diff",
                        ha="center", va="center", fontsize=8,
                        color="white" if value else "#37474f")
        ax.set_title("Exercise 3 — storage-alias audit (data_ptr equality)")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_10_clone_detach_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: audit the aliases and plot the heatmap."""

    def run(self) -> Path:
        auditor = StorageAliasAuditor()
        auditor.run()
        fig_path = auditor.plot()
        print(f"[Ex3] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — EMA weight updater")
    Exercise1Solution().run()

    section("EXERCISE 2 — RL target freeze")
    Exercise2Solution().run()

    section("EXERCISE 3 — Storage-alias auditor")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_10_clone_detach_ex1.png + _ex3.png written")


if __name__ == "__main__":
    main()
