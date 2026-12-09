"""
====================================================================
 Module Card 82 — Exercise Solutions: Freezing backbone layers
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 82 (card_82_freeze_backbone_module.py). It imports the core
class BackboneFreezer, SEED, FIGURES_DIR, and section() from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Freeze prover: freeze a head-replaced ResNet18 and assert
every requires_grad flag: all backbone tensors False, the head's
tensors True.

Exercise 2 — Param-count prover: prove the trainable count equals the
head's parameter count exactly (Linear arithmetic, card 55), and that
frozen = total - trainable.

Exercise 3 — Grad-flow prover: run one backward on the frozen model
and assert every backbone .grad is None while the head's are not, and
that an optimizer step leaves the frozen backbone untouched.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. The backbone is torchvision's ResNet18 built with
weights=None (fully offline, no checkpoint file), and the training
inputs are seeded synthetic tensors (torch.Generator().manual_seed
(SEED) and torch.manual_seed(SEED), card 37). All values are CC0
self-generated and reproducible by re-running this file.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (freezing, autograd, optimizer semantics verified on
  2.15.0+cpu)
- torchvision >= 0.13 (models.resnet18; verified on 0.29.2+cpu)
- matplotlib >= 3.5 (Exercise 1 and Exercise 2 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the freezer, SEED, and section() come from the module via
  import; every assertion reuses the module's own counting tools
  instead of re-implementing them.
- Dataclasses: each exercise is a @dataclass, trivially instantiable
  with its own configuration.
- Determinism by construction: seeded builds and seeded inputs make
  every asserted value identical on every run of this build.
- Honesty: the stale-gradient trap and the empty-optimizer error are
  demonstrated with their real, verified behavior, never narrated
  away.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: after freezing, all 60 backbone tensors read
  requires_grad=False and the head's 2 tensors True (asserted, both by
  flag and by count); the per-layer flag matrix is saved to
  figures/fig_card_82_freeze_backbone_ex1.png.
- Exercise 2: the trainable count is exactly 5,130 = 512*10 + 10
  (asserted against the Linear arithmetic), frozen is exactly total
  minus trainable (asserted); before/after bars are saved to
  figures/fig_card_82_freeze_backbone_ex2.png.
- Exercise 3: one backward leaves every frozen .grad None and both
  head tensors with gradients (asserted); optimizer.step() leaves the
  backbone weights bit-identical (asserted with torch.equal).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_82_freeze_backbone_solutions.py

Saves figures/fig_card_82_freeze_backbone_ex1.png and
figures/fig_card_82_freeze_backbone_ex2.png (Agg backend —
headless-safe, nothing is displayed). Runs fully offline.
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
from torchvision import models

# The module file is the single source of truth for the core class,
# the seed, and the section printer — importing beats duplicating.
from card_82_freeze_backbone_module import (
    FIGURES_DIR,
    SEED,
    BackboneFreezer,
    section,
)


def _frozen_resnet18() -> Tuple[nn.Module, BackboneFreezer]:
    """Build the seeded head-replaced ResNet18 and freeze its backbone."""
    torch.manual_seed(SEED)  # identical backbone and head every run
    model = models.resnet18(weights=None)  # offline build (card 81)
    torch.manual_seed(SEED)
    model.fc = nn.Linear(512, 10)  # the new 10-class head
    freezer = BackboneFreezer()
    freezer.freeze_backbone(model)
    return model, freezer


# ======================================================================
# EXERCISE 1 — Freeze prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Freeze the backbone and assert every requires_grad flag."""

    def run(self) -> Dict[str, int]:
        """Assert backbone False / head True, by flag and by count."""
        model, freezer = _frozen_resnet18()
        backbone_false = [
            name
            for name, p in model.named_parameters()
            if not name.startswith("fc.") and p.requires_grad
        ]
        head_true = [
            name
            for name, p in model.named_parameters()
            if name.startswith("fc.") and not p.requires_grad
        ]
        assert not backbone_false, f"unfrozen backbone tensors: {backbone_false}"
        assert not head_true, f"frozen head tensors: {head_true}"
        summary = freezer.summary(model)
        assert summary["trainable_tensors"] == 2, "head = weight + bias"
        assert summary["frozen_tensors"] == 60, "ResNet18 backbone tensors"
        print(
            f"[Ex1] flags proven: {summary['frozen_tensors']} backbone "
            f"tensors requires_grad=False, {summary['trainable_tensors']} "
            f"head tensors requires_grad=True"
        )
        return summary

    def plot(self, summary: Dict[str, int], save_to: Path | None = None) -> Path:
        """Per-layer flag matrix (0 = frozen, 1 = trainable) as an image."""
        model, _ = _frozen_resnet18()
        rows = []
        labels = []
        for name, child in model.named_children():
            tensors = list(child.parameters())
            if not tensors:
                continue  # relu / maxpool / avgpool hold no parameters
            flags = [1 if p.requires_grad else 0 for p in tensors]
            rows.append(flags)
            labels.append(name)
        width = max(len(r) for r in rows)
        grid = [
            [0] * (width - len(r)) + r for r in rows
        ]  # left-pad so rows align
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.imshow(grid, cmap="cool", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("parameter tensors within the layer")
        ax.set_title(
            f"Exercise 1 — requires_grad flags "
            f"({summary['trainable_tensors']} trainable tensors in blue)"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_82_freeze_backbone_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Param-count prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Prove trainable == head parameters, frozen == total - trainable."""

    def run(self) -> Dict[str, int]:
        """Count from the live model and assert the Linear arithmetic."""
        model, freezer = _frozen_resnet18()
        summary = freezer.summary(model)
        head_expected = 512 * 10 + 10  # card 55's Linear arithmetic
        assert summary["trainable_params"] == head_expected, (
            f"trainable {summary['trainable_params']} != {head_expected}"
        )
        assert summary["frozen_params"] == (
            summary["total_params"] - summary["trainable_params"]
        ), "frozen must be exactly total minus trainable"
        print(
            f"[Ex2] trainable {summary['trainable_params']:,} == head "
            f"512*10+10; frozen {summary['frozen_params']:,} == total "
            f"{summary['total_params']:,} - trainable"
        )
        return summary

    def plot(self, summary: Dict[str, int], save_to: Path | None = None) -> Path:
        """Before/after bars of the trainable-parameter budget."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        names = ["total", "frozen", "trainable"]
        values = [
            summary["total_params"], summary["frozen_params"],
            summary["trainable_params"],
        ]
        bars = ax.bar(names, values, color=["#90a4ae", "#455a64", "#e65100"])
        ax.set_yscale("log")
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value * 1.35,
                f"{value:,}", ha="center", va="bottom", fontsize=9,
            )
        ax.set_ylabel("parameter count (log scale)")
        ax.set_ylim(1e3, 3e8)
        ax.set_title("Exercise 2 — the trainable budget drops to the head")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_82_freeze_backbone_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Grad-flow prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    One backward on the frozen model: frozen .grad None, head .grad
    present, and the optimizer step leaves the engine untouched.
    """

    def run(self) -> Dict[str, int]:
        """Run the step and assert every gradient outcome."""
        model, freezer = _frozen_resnet18()
        optimizer = freezer.make_optimizer(model, lr=0.01)
        engine_before = model.conv1.weight.detach().clone()

        generator = torch.Generator().manual_seed(SEED)
        inputs = torch.rand(8, 3, 32, 32, generator=generator)
        targets = torch.randint(0, 10, (8,), generator=generator)
        report = freezer.grad_report(model, inputs, targets)

        assert report["frozen_with_grad"] == 0, (
            "freshly frozen parameters must have .grad None (card 30)"
        )
        assert report["trainable_with_grad"] == 2, "head grads must flow"
        assert model.conv1.weight.grad is None, "conv1 must have no grad"
        assert model.fc.weight.grad is not None, "fc must carry a grad"

        optimizer.step()
        assert torch.equal(engine_before, model.conv1.weight.detach()), (
            "optimizer.step() must not move frozen weights (no stale grads)"
        )
        print(
            f"[Ex2->Ex3] frozen with grad: {report['frozen_with_grad']}, "
            f"head with grad: {report['trainable_with_grad']}, engine "
            f"unchanged after step: True, loss {report['loss']:.3f}"
        )
        return report


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and assert outcomes."""
    section("EXERCISE 1 — Freeze prover")
    ex1 = Exercise1Solution()
    summary1 = ex1.run()
    fig1 = ex1.plot(summary1)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Param-count prover")
    ex2 = Exercise2Solution()
    summary2 = ex2.run()
    fig2 = ex2.plot(summary2)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Grad-flow prover")
    Exercise3Solution().run()

    section("DONE")
    print(
        "figures/fig_card_82_freeze_backbone_ex1.png + "
        "figures/fig_card_82_freeze_backbone_ex2.png written"
    )


if __name__ == "__main__":
    main()
