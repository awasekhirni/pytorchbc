"""
====================================================================
 Module Card 32 — Exercise Solutions: Accumulating vs. zeroing
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 32 (card_32_grad_zeroing_module.py). It imports the core
class GradAccumulator, SEED, FIGURES_DIR and section() from the
module — never copy-pasting them — so the learning module stays the
single source of truth (DRY).

Exercise 1 — Micro-batch accumulator: simulate 4 micro-batches by
recomputing each loss from the same leaf, and assert the accumulated
.grad equals the sum of the 4 individual gradients (allclose).

Exercise 2 — Safe-zero tool: implement safe_zero(t) that clears
t.grad whether it is None (nothing to do) or a tensor (zero_() it),
and verify that backward -> safe_zero -> backward yields exactly the
fresh gradient.

Exercise 3 — Weighted accumulation prover: run N passes where pass i
scales its loss by w_i, and assert the accumulated .grad equals
sum(w_i * g_i) against a closed-form reference.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module: one random leaf
vector and a random 4-row micro-batch data matrix (plus a random
weight vector for Exercise 3). No dataset name, URL, or license is
claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card mandates PyTorch.
- matplotlib >= 3.5 — the Exercise 1 and Exercise 3 figures.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the micro-batch loss, the closed forms and the seed come from
  the module via import (GradAccumulator, SEED); the accumulation
  recipe is never duplicated between exercises.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration (row count, weights).
- Fresh registers per proof: each solution accumulates on a fresh
  clone of the leaf so one exercise's register cannot pollute the
  next — the same discipline the module's verify_accumulation uses.
- Determinism where possible: every number asserted has a closed
  form; nothing stochastic is asserted anywhere in this file.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: four micro-batches accumulate into .grad; the
  accumulated vector matches the sum of the four individual
  gradients (computed in isolation on fresh clones) and the
  closed-form sum of the data rows — both asserted with
  torch.allclose; saves figures/fig_card_32_grad_zeroing_ex1.png,
  non-blank.
- Exercise 2: safe_zero on a None .grad is a no-op report (no
  AttributeError); the sequence backward -> safe_zero -> backward
  ends with exactly the fresh single gradient (asserted with
  torch.equal against the closed form), not a multiple.
- Exercise 3: with random weights w_i the accumulated gradient
  equals the closed-form matrix-vector product data.T @ w
  (asserted allclose) and equals sum(w_i * g_i) built from isolated
  per-pass gradients; saves
  figures/fig_card_32_grad_zeroing_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_32_grad_zeroing_solutions.py

Saves figures/fig_card_32_grad_zeroing_ex1.png and
fig_card_32_grad_zeroing_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts
alike.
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

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, and the figures directory (DRY).
from card_32_grad_zeroing_module import (
    FIGURES_DIR,
    SEED,
    GradAccumulator,
    section,
)


def _fresh_register(n_rows: int = 4,
                    n_features: int = 3) -> GradAccumulator:
    """A seeded register on a fresh leaf, so exercises never share state."""
    generator = torch.Generator().manual_seed(SEED)
    leaf = torch.rand(n_features, generator=generator).requires_grad_(True)
    data = torch.rand(n_rows, n_features, generator=generator)
    return GradAccumulator(leaf, data)


# ======================================================================
# EXERCISE 1 — Micro-batch accumulator
# ======================================================================

@dataclass
class MicroBatchAccumulator:
    """
    Runs N micro-batches on one register and proves the accumulated
    .grad equals the sum of the N individual gradients.

    Individual references are computed on fresh clones (isolated),
    the accumulated value on the register's own leaf — the two sides
    of the proof must come from independent runs or it is circular.
    """

    n_rows: int = 4

    def run(self) -> Dict[str, torch.Tensor]:
        """Accumulate, compare, and return the evidence."""
        register = _fresh_register(self.n_rows)
        assert register.leaf.grad is None  # pristine before the loop
        accumulated = register.accumulate()  # N backwards, no zeroing

        # Side 1: the sum of the individual (isolated) gradients.
        individuals = [register.individual_grad(i)
                      for i in range(register.n_micro)]
        sum_of_individuals = torch.stack(individuals).sum(0)
        # Side 2: the closed form — the sum of the data rows.
        closed_form = register.closed_form_sum()

        assert torch.allclose(accumulated, sum_of_individuals,
                              rtol=1e-5, atol=1e-5)
        assert torch.allclose(accumulated, closed_form,
                              rtol=1e-5, atol=1e-5)
        print(f"[Ex1] {self.n_rows} micro-batches: accumulated "
              f"{accumulated.tolist()}")
        print(f"[Ex1] sum of individual grads {sum_of_individuals.tolist()}")
        print(f"[Ex1] closed form (row sum)  {closed_form.tolist()} "
              "-> allclose to both: True")
        return {"accumulated": accumulated,
                "individuals": torch.stack(individuals),
                "closed_form": closed_form}

    def plot(self, evidence: Dict[str, torch.Tensor],
             save_to: Optional[Path] = None) -> Path:
        """Stacked bars of the individual contributions + the total."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        individuals = evidence["individuals"]  # (N, n) per-feature columns
        n_feat = individuals.shape[1]
        bottom = torch.zeros(n_feat)
        colors = ["#1565c0", "#ef6c00", "#2e7d32", "#6a1b9a"]
        for i in range(individuals.shape[0]):
            contribution = individuals[i]
            bars = ax.bar(range(n_feat), contribution.tolist(),
                          bottom=bottom.tolist(), width=0.55,
                          color=colors[i % len(colors)],
                          label=f"micro-batch {i}")
            bottom = bottom + contribution
        # The accumulated register value drawn as a marker per feature.
        totals = evidence["accumulated"]
        ax.scatter(range(n_feat), totals.tolist(), marker="D", s=70,
                   color="#c62828", zorder=3,
                   label="accumulated .grad (live register)")
        ax.set_xticks(range(n_feat))
        ax.set_xticklabels([f"feature {j}" for j in range(n_feat)])
        ax.set_ylabel("gradient contribution")
        ax.set_title("Exercise 1 — individual contributions sum to the "
                     "accumulated .grad")
        # Legend outside the axes so no bar is ever covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  fontsize=8, ncol=2)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_32_grad_zeroing_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: accumulate, prove, plot."""

    def run(self) -> Path:
        """Run the accumulator and save its figure."""
        accumulator = MicroBatchAccumulator(n_rows=4)
        evidence = accumulator.run()
        fig_path = accumulator.plot(evidence)
        print(f"[Ex1] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# EXERCISE 2 — Safe-zero tool
# ======================================================================

@dataclass
class SafeZeroTool:
    """
    safe_zero(t): clears t.grad without ever crashing on the None
    state — the guard pattern from the module's missing-value
    scenario, expressed as a reusable tool.
    """

    @staticmethod
    def safe_zero(t: torch.Tensor) -> str:
        """
        Clear t.grad if it exists; report either way.

        Parameters
        ----------
        t : torch.Tensor
            A tracked leaf whose .grad may be None or a tensor.
        """
        if t.grad is None:
            return ".grad was None — pristine, nothing to clear"
        t.grad.zero_()
        return ".grad zeroed in place (tensor kept, values 0)"

    def run(self) -> Dict[str, object]:
        """Verify backward -> safe_zero -> backward gives the fresh grad."""
        generator = torch.Generator().manual_seed(SEED)
        leaf = torch.rand(3, generator=generator).requires_grad_(True)
        data = torch.rand(2, 3, generator=generator)
        register = GradAccumulator(leaf, data)

        # safe_zero must be safe on the pristine None state first.
        none_report = self.safe_zero(register.leaf)
        assert "None" in none_report and register.leaf.grad is None

        register.accumulate()  # two contributions: [g0, g1]
        before = register.leaf.grad.clone()
        zero_report = self.safe_zero(register.leaf)
        assert "zeroed" in zero_report
        assert torch.equal(register.leaf.grad, torch.zeros(3))
        assert not torch.equal(register.leaf.grad, before)

        # One more backward after the safe zero: exactly the fresh row.
        register.micro_step(0)
        fresh = register.leaf.grad.clone()
        assert torch.equal(fresh, data[0])  # fresh single, not a multiple
        print(f"[Ex2] safe_zero on None: '{none_report}'")
        print(f"[Ex2] safe_zero on tensor: '{zero_report}'")
        print(f"[Ex2] backward -> safe_zero -> backward: .grad = "
              f"{fresh.tolist()} (= the fresh row alone, torch.equal "
              "against the closed form)")
        return {"none_report": none_report, "zero_report": zero_report,
                "fresh": fresh}


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: prove the safe zero's full sequence."""

    def run(self) -> None:
        """Run the tool; its asserts ARE the exercise."""
        SafeZeroTool().run()


# ======================================================================
# EXERCISE 3 — Weighted accumulation prover
# ======================================================================

@dataclass
class WeightedAccumulationProver:
    """
    N passes where pass i scales its loss by w_i; the accumulated
    gradient must equal sum(w_i * g_i), checked against the
    closed-form matrix-vector product data.T @ w.
    """

    n_rows: int = 4

    def run(self) -> Dict[str, torch.Tensor]:
        """Accumulate the weighted passes and prove the closed form."""
        register = _fresh_register(self.n_rows)
        generator = torch.Generator().manual_seed(SEED)
        weights = torch.rand(self.n_rows, generator=generator)

        # Run the N weighted passes on the register's own leaf.
        for i in range(register.n_micro):
            register.micro_step(i, scale=float(weights[i]))
        accumulated = register.leaf.grad.clone()

        # Side 1: isolated weighted individual gradients, summed.
        weighted_individuals = [float(weights[i])
                                * register.individual_grad(i)
                                for i in range(register.n_micro)]
        sum_side = torch.stack(weighted_individuals).sum(0)
        # Side 2: the closed form — data.T @ w.
        closed_form = register.data.T @ weights

        assert torch.allclose(accumulated, sum_side, rtol=1e-5, atol=1e-5)
        assert torch.allclose(accumulated, closed_form, rtol=1e-5,
                              atol=1e-5)
        print(f"[Ex3] weights {weights.tolist()}")
        print(f"[Ex3] accumulated {accumulated.tolist()}")
        print(f"[Ex3] sum(w_i * g_i) {sum_side.tolist()}")
        print(f"[Ex3] closed form data.T @ w {closed_form.tolist()} "
              "-> allclose to both: True")
        return {"accumulated": accumulated, "weights": weights,
                "individuals": torch.stack(weighted_individuals),
                "closed_form": closed_form}

    def plot(self, evidence: Dict[str, torch.Tensor],
             save_to: Optional[Path] = None) -> Path:
        """Bars of the weighted contributions + the accumulated total."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        individuals = evidence["individuals"]  # (N, n)
        n_feat = individuals.shape[1]
        bottom = torch.zeros(n_feat)
        colors = ["#1565c0", "#ef6c00", "#2e7d32", "#6a1b9a"]
        for i in range(individuals.shape[0]):
            ax.bar(range(n_feat), individuals[i].tolist(),
                   bottom=bottom.tolist(), width=0.55,
                   color=colors[i % len(colors)],
                   label=f"pass {i} (w={evidence['weights'][i]:.2f})")
            bottom = bottom + individuals[i]
        ax.scatter(range(n_feat), evidence["accumulated"].tolist(),
                   marker="D", s=70, color="#c62828", zorder=3,
                   label="accumulated .grad")
        ax.set_xticks(range(n_feat))
        ax.set_xticklabels([f"feature {j}" for j in range(n_feat)])
        ax.set_ylabel("weighted gradient contribution")
        ax.set_title("Exercise 3 — weighted passes accumulate to "
                     "sum(w_i * g_i)")
        # Legend outside the axes so no bar is ever covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  fontsize=7.5, ncol=2)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_32_grad_zeroing_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: prove the weighted accumulation, plot it."""

    def run(self) -> Path:
        """Run the prover and save its figure."""
        prover = WeightedAccumulationProver(n_rows=4)
        evidence = prover.run()
        fig_path = prover.plot(evidence)
        print(f"[Ex3] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Micro-batch accumulator")
    Exercise1Solution().run()

    section("EXERCISE 2 — Safe-zero tool")
    Exercise2Solution().run()

    section("EXERCISE 3 — Weighted accumulation prover")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_32_grad_zeroing_ex1.png + "
          "fig_card_32_grad_zeroing_ex3.png written")


if __name__ == "__main__":
    main()
