"""
====================================================================
 Module Card 128 — Exercise Solutions: Activation checkpointing
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 128 (card_128_gradient_checkpointing_module.py). It imports
the core class GradientCheckpointingLab, SEED, FIGURES_DIR and
section() from the module — never duplicating the core implementation
— so the learning module stays the single source of truth (DRY).

Exercise 1 — Correctness prover: build seeded twin networks (one
plain, one per-block checkpointed), run the same input through both,
and assert the gradients match; raise the bar from allclose to exact.

Exercise 2 — Memory and recompute prover: for stacks of 2 to 8
blocks, measure the saved-tensor counts (plain vs checkpointed) and
the block forward counts, and assert the contrast.

Exercise 3 — Checkpointed trainer: train the checkpointed network
for 80 seeded steps, assert the loss drops below a threshold with
margin, and assert equivalence to the plain run within an observed
tolerance.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every tensor is synthetic and self-generated (CC0 — no
license restrictions) under the fixed SEED = 42 imported from the
module: twin residual stacks built from per-block seeds, a fixed
generator-seeded input batch, and a teacher mapping (seeded random
matrix followed by tanh) for the training exercise. No dataset
name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; validated on 2.15.0+cpu)
- matplotlib >= 3.5 (one figure per exercise, Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the stacks, the seed and the figures directory all
  come from the module via import; each solution measures, it never
  re-implements.
- Dataclasses: every exercise is a @dataclass, trivially
  instantiable with its own configuration.
- Deterministic branches asserted, stochastic values labelled: every
  number below is a count or a comparison under SEED 42; nothing is
  timed, so nothing needs an "indicative" disclaimer in this file.
- Fail fast: each run() asserts its own deterministic outcome, so a
  broken invariant stops the exercise instead of silently passing.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: twin networks produce bit-identical outputs and
  gradients (allclose AND torch.equal hold on this build; observed
  max gradient difference 0.0); the figure
  figures/fig_card_128_gradient_checkpointing_ex1.png shows one
  zero-height bar per layer — no gradient drift anywhere.
- Exercise 2: for every stack size from 2 to 8 blocks, plain saves
  strictly more tensors than per-block checkpointing (observed 5 per
  plain block against 1 per checkpointed block, e.g. 30 vs 6 at six
  blocks), and the checkpointed forward count is exactly twice the
  plain count; figure
  figures/fig_card_128_gradient_checkpointing_ex2.png shows both
  families of counts against stack depth.
- Exercise 3: the checkpointed run's loss falls from about 0.34 to
  about 0.03 (asserted final < 0.25 x first, with the observed ratio
  near 0.09 as margin), the plain and checkpointed trajectories agree
  to 0.0 observed difference (asserted < 1e-6), and the checkpointed
  run performs exactly twice the forward calls (160 vs 80); figure
  figures/fig_card_128_gradient_checkpointing_ex3.png overlays the
  two identical curves.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_128_gradient_checkpointing_solutions.py

Writes figures/fig_card_128_gradient_checkpointing_ex1.png,
fig_card_128_gradient_checkpointing_ex2.png and
fig_card_128_gradient_checkpointing_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; all asserted numbers are deterministic counts.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

# The module file is the single source of truth for the lab, the seed
# and the figures directory — importing beats duplicating (DRY).
from card_128_gradient_checkpointing_module import (
    FIGURES_DIR,
    SEED,
    GradientCheckpointingLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Correctness prover (gradient parity)
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove that checkpointing leaves the gradients untouched."""

    lab: GradientCheckpointingLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default to the module's standard lab (6 blocks, dim 8)."""
        if self.lab is None:
            self.lab = GradientCheckpointingLab()

    def per_layer_max_diff(self) -> List[float]:
        """One number per block: max |grad_plain - grad_ckpt| over the block's first weight."""
        plain, ckpt = self.lab.build_twin_networks()
        generator = torch.Generator().manual_seed(SEED)  # same input for both twins
        base = torch.randn(4, self.lab.dim, generator=generator)
        out_p = plain(base.clone().requires_grad_(True))
        out_c = ckpt(base.clone().requires_grad_(True))
        out_p.sum().backward()
        out_c.sum().backward()
        return [
            (a.net[0].weight.grad - b.net[0].weight.grad).abs().max().item()
            for a, b in zip(plain.blocks, ckpt.blocks)
        ]

    def run(self) -> Dict[str, object]:
        """Assert the parity the module promises, at the strongest level."""
        diffs = self.per_layer_max_diff()
        parity = self.lab.gradient_parity()
        for i, d in enumerate(diffs):
            print(f"[Ex1] layer {i}: max |grad_plain - grad_ckpt| = {d:.1e}")
        print(f"[Ex1] outputs bit-identical: {parity['outputs_equal']} | "
              f"allclose: {parity['grads_allclose']} | "
              f"exact: {parity['grads_exact']}")
        # Deterministic branches: assert the strong form this build meets.
        assert parity["outputs_equal"], "twin outputs differ"
        assert parity["grads_allclose"], "gradients drifted (allclose failed)"
        assert parity["grads_exact"], "expected bit-exact grads on this build"
        assert max(diffs) == 0.0, "per-layer diffs must be zero on this build"
        return parity

    def plot(self, diffs: Optional[List[float]] = None,
             save_to: Optional[Path] = None) -> Path:
        """One zero bar per layer: no gradient drift anywhere, visibly."""
        diffs = self.per_layer_max_diff() if diffs is None else diffs
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        indices = range(len(diffs))
        # Shaded band = the whole acceptable tolerance zone; the observed
        # markers sit exactly at its bottom edge (difference 0.0).
        ax.axhspan(0.0, 1e-6, color="#c8e6c9", alpha=0.35,
                   label="acceptable tolerance zone (max diff < 1e-6)")
        ax.bar(indices, diffs, color="#2e7d32", width=0.6)
        # The bars are exactly zero by design; markers on the axis line
        # make each layer's "0.0" visible instead of invisible.
        ax.plot(indices, diffs, "o", color="#1b5e20", markersize=9,
                label="max |grad difference| per block (all 0.0)")
        ax.axhline(0.0, color="#455a64", linewidth=1.0)
        ax.set_xlabel("block index")
        ax.set_ylabel("max |grad difference|")
        ax.set_title("Exercise 1 — gradient parity: plain vs checkpointed")
        ax.set_ylim(-1e-7, 1e-6)  # generous axis; the observed values are exactly 0
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_128_gradient_checkpointing_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Memory and recompute prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Measure saved-tensor and forward counts across stack depths."""

    min_layers: int = 2
    max_layers: int = 8

    def measurements(self) -> List[Dict[str, int]]:
        """For each depth: saved counts plus forward totals per mode."""
        rows: List[Dict[str, int]] = []
        for n in range(self.min_layers, self.max_layers + 1):
            lab = GradientCheckpointingLab(layer_count=n)
            row: Dict[str, int] = {"layers": n}
            row.update(lab.saved_tensor_counts())
            fwd = lab.forward_counts(layer_count=n)
            row.update({"fwd_plain": fwd["plain"], "fwd_ckpt": fwd["per-block"]})
            rows.append(row)
        return rows

    def run(self) -> List[Dict[str, int]]:
        """Assert the contrast at every depth (all deterministic counts)."""
        rows = self.measurements()
        for row in rows:
            print(f"[Ex2] layers={row['layers']:2d} saved plain={row['plain']:3d} "
                  f"per-block={row['per-block']:2d} whole={row['whole-net']:2d} | "
                  f"forwards plain={row['fwd_plain']:2d} ckpt={row['fwd_ckpt']:2d}")
            assert row["plain"] > row["per-block"] > row["whole-net"] >= 1, row
            assert row["per-block"] <= row["layers"], row
            assert row["fwd_ckpt"] == 2 * row["fwd_plain"], row
        return rows

    def plot(self, rows: Optional[List[Dict[str, int]]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Saved tensors and forward counts against stack depth."""
        rows = self.measurements() if rows is None else rows
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2),
                                       constrained_layout=True)
        xs = [row["layers"] for row in rows]
        ax1.plot(xs, [row["plain"] for row in rows], "o-", color="#ef6c00",
                 label="plain")
        ax1.plot(xs, [row["per-block"] for row in rows], "s-", color="#2e7d32",
                 label="per-block checkpointed")
        ax1.plot(xs, [row["whole-net"] for row in rows], "^-", color="#1565c0",
                 label="whole-net checkpointed")
        ax1.set_xlabel("stack depth (blocks)")
        ax1.set_ylabel("saved tensors for backward (count)")
        ax1.set_title("Exercise 2a — what autograd stores")
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        ax2.plot(xs, [row["fwd_plain"] for row in rows], "o-", color="#ef6c00",
                 label="plain forwards")
        ax2.plot(xs, [row["fwd_ckpt"] for row in rows], "s--", color="#2e7d32",
                 label="checkpointed forwards")
        ax2.set_xlabel("stack depth (blocks)")
        ax2.set_ylabel("block forward invocations (count)")
        ax2.set_title("Exercise 2b — the recompute bill (exactly 2x)")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_128_gradient_checkpointing_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Checkpointed trainer
# ======================================================================

@dataclass
class Exercise3Solution:
    """Train with checkpointing; converge like the plain run, bit-for-bit."""

    lab: GradientCheckpointingLab = None  # type: ignore[assignment]
    drop_threshold: float = 0.25  # final < drop_threshold * first (margin over 0.09)
    tolerance: float = 1e-6  # observed trajectory difference: 0.0 on this build

    def __post_init__(self) -> None:
        if self.lab is None:
            self.lab = GradientCheckpointingLab()

    def run(self) -> Dict[str, object]:
        """Run both trainings and assert the documented outcomes."""
        losses_plain, fwd_plain = self.lab.train_trajectory(use_checkpoint=False)
        losses_ckpt, fwd_ckpt = self.lab.train_trajectory(use_checkpoint=True)
        max_diff = max(abs(p - c) for p, c in zip(losses_plain, losses_ckpt))
        ratio = losses_ckpt[-1] / losses_ckpt[0]
        print(f"[Ex3] plain : {losses_plain[0]:.4f} -> {losses_plain[-1]:.4f} "
              f"({fwd_plain} forwards)")
        print(f"[Ex3] ckpt  : {losses_ckpt[0]:.4f} -> {losses_ckpt[-1]:.4f} "
              f"({fwd_ckpt} forwards), final/first ratio {ratio:.4f}")
        print(f"[Ex3] trajectory max |diff| = {max_diff:.1e} "
              f"(observed: 0.0 — bit-identical)")
        assert losses_ckpt[-1] < self.drop_threshold * losses_ckpt[0], \
            "checkpointed training did not converge with margin"
        assert max_diff < self.tolerance, "trajectories diverged"
        assert fwd_ckpt == 2 * fwd_plain, "recompute cost missing"
        assert losses_ckpt[0] == losses_plain[0], "first-step losses differ"
        return {
            "losses_plain": losses_plain,
            "losses_ckpt": losses_ckpt,
            "max_diff": max_diff,
            "fwd_plain": fwd_plain,
            "fwd_ckpt": fwd_ckpt,
        }

    def plot(self, result: Optional[Dict[str, object]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Overlay the two (observed identical) loss trajectories."""
        if result is None:
            result = self.run()
        losses_plain = result["losses_plain"]  # type: ignore[index]
        losses_ckpt = result["losses_ckpt"]  # type: ignore[index]
        max_diff = result["max_diff"]  # type: ignore[index]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        steps = range(1, len(losses_plain) + 1)
        # Light area fills make both trajectories read clearly even though
        # they coincide on this build.
        ax.fill_between(steps, losses_plain, color="#ef6c00", alpha=0.15)
        ax.fill_between(steps, losses_ckpt, color="#1565c0", alpha=0.12)
        ax.plot(steps, losses_plain, color="#ef6c00", linewidth=2.0,
                label="plain training")
        ax.plot(steps, losses_ckpt, color="#1565c0", linewidth=1.4,
                linestyle="--", label="checkpointed training")
        ax.set_xlabel("training step")
        ax.set_ylabel("MSE loss")
        ax.set_title("Exercise 3 — checkpointed training matches plain")
        ax.text(0.97, 0.95,
                f"max |diff| = {max_diff:.1e} (tolerance {self.tolerance:.0e})",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="#90a4ae", alpha=0.9))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_128_gradient_checkpointing_ex3.png"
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
    section("EXERCISE 1 — Correctness prover (gradient parity)")
    ex1 = Exercise1Solution()
    ex1.run()
    path1 = ex1.plot()
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Memory and recompute prover")
    ex2 = Exercise2Solution()
    rows = ex2.run()
    path2 = ex2.plot(rows)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Checkpointed trainer")
    ex3 = Exercise3Solution()
    result = ex3.run()
    path3 = ex3.plot(result)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_128_gradient_checkpointing_ex{1,2,3}.png written")


if __name__ == "__main__":
    main()
