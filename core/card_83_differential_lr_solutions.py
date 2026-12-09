"""
====================================================================
 Module Card 83 — Exercise Solutions: Fine-tuning with differential
 learning rates
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 83 (card_83_differential_lr_module.py). It imports the core
class DifferentialLRLab, SEED, FIGURES_DIR and section() from the
module — never copy-pasting them — so the learning module stays the
single source of truth (DRY).

Exercise 1 — Group prover: build the two-group optimizer for the
pretrained student and assert both the lrs and the per-group
parameter counts that param_groups reports.

Exercise 2 — Delta prover: in float64, take one step from identical
initial state with a differential optimizer and with a single-lr
baseline, and assert that the backbone deltas differ by exactly the
lr ratio while the head deltas are bit-identical.

Exercise 3 — Ladder builder: implement layerwise_ladder(base_lr,
gamma, n_layers) returning earlier layers smaller, and assert the
four-layer gamma-0.5 ladder plus the rates the grouped optimizer
actually carries.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) pinned
by the fixed seeds imported and re-used from the module — the
pretrained student and its task come from DifferentialLRLab's own
seeded builders, and the float64 delta battery is built from fixed
generators. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, SEED and section() come from the module via import;
  each solution reuses the lab's seeded builders instead of
  rebuilding them.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism where possible, honest labels where not: every number
  in these solutions is pinned by a fixed seed and asserted; nothing
  stochastic is printed as a promise.
- Assert, then report: each run() ends in assertions over the exact
  deterministic outcomes, so a regression in the lab's grouping fails
  loudly here too.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the two-group optimizer reports lrs [1e-4, 1e-2] and
  parameter counts [4, 2]; both are asserted, and the audit's value
  counts (768 backbone values, 75 head values) are asserted too.
  Saves figures/fig_card_83_differential_lr_ex1.png, non-blank.
- Exercise 2: from identical float64 initial state and identical
  gradients, the backbone delta at lr 1e-4 is exactly one hundredth
  of the baseline's at lr 1e-2 (ratio within 1e-9 of 100), and the
  head tensors after the step are bit-identical to the baseline's
  (torch.equal). Saves figures/fig_card_83_differential_lr_ex2.png.
- Exercise 3: the ladder for base 1e-2, gamma 0.5, four layers is
  exactly [0.00125, 0.0025, 0.005, 0.01] — earlier layers smaller —
  and the grouped optimizer's param_groups carry exactly those
  rates. Saves figures/fig_card_83_differential_lr_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_83_differential_lr_solutions.py

Saves figures/fig_card_83_differential_lr_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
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
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the seed, the figures directory and the section printer.
from card_83_differential_lr_module import (
    FIGURES_DIR,
    SEED,
    DifferentialLRLab,
    build_two_part_net,
    section,
)


# ======================================================================
# EXERCISE 1 — GROUP PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the optimizer really carries the two rates and the right
    tensors: build the student, build the two-group optimizer, and
    assert what param_groups reports.
    """

    def run(self) -> Dict[str, object]:
        """Assert lrs and per-group counts; return the evidence."""
        lab = DifferentialLRLab()
        task = lab.make_task()
        model = task["student"]
        backbone, head = lab.group_params(model)
        opt = torch.optim.SGD([
            {"params": backbone, "lr": lab.backbone_lr},
            {"params": head, "lr": lab.head_lr},
        ])
        lrs = [g["lr"] for g in opt.param_groups]
        counts = [len(g["params"]) for g in opt.param_groups]
        values = [sum(p.numel() for p in g["params"]) for g in opt.param_groups]
        print(f"[Ex1] param_groups lrs        : {lrs}")
        print(f"[Ex1] tensors per group      : {counts}")
        print(f"[Ex1] parameter values/group : {values}")
        assert lrs == [1e-4, 1e-2], f"lrs wrong: {lrs}"
        assert counts == [4, 2], f"per-group tensor counts wrong: {counts}"
        assert values == [768, 75], f"per-group value counts wrong: {values}"
        # The per-group lr must also override the optimizer-level
        # default (verified on this build and re-proven here).
        opt_default = torch.optim.SGD(
            [{"params": backbone, "lr": lab.backbone_lr},
             {"params": head}],  # no 'lr': inherits the optimizer default
            lr=lab.head_lr,
        )
        inherited = [g["lr"] for g in opt_default.param_groups]
        print(f"[Ex1] group without 'lr' inherits default: {inherited}")
        assert inherited == [1e-4, 1e-2], f"inheritance broke: {inherited}"
        return {"lrs": lrs, "counts": counts, "values": values}

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of per-group lrs and parameter counts."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        groups = ["backbone\n(pretrained)", "head\n(fresh)"]
        lrs = evidence["lrs"]
        colors = ["#1565c0", "#c62828"]
        bars = ax.bar(groups, lrs, color=colors)
        for bar, lr, count, values in zip(
            bars, lrs, evidence["counts"], evidence["values"]
        ):
            ax.text(bar.get_x() + bar.get_width() / 2, lr,
                    f"lr {lr:g}\n{count} tensors / {values} values",
                    ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("learning rate (log scale)")
        ax.set_yscale("log")
        ax.set_ylim(5e-5, 1e-1)
        ax.set_title("Exercise 1 — param_groups: one lr per group")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_83_differential_lr_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — DELTA PROVER
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the two flames move the weights differently, bit-precisely:
    identical float64 start, identical gradients, one step with a
    differential optimizer versus a single-lr baseline.
    """

    lr_backbone: float = 1e-4
    lr_head: float = 1e-2

    def run(self) -> Dict[str, object]:
        """Assert the 100x backbone ratio and the bit-identical head."""
        # Identical initial state for both runs.
        torch.manual_seed(7)
        proto = build_two_part_net(7).double()
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(5, 6, dtype=torch.float64, generator=generator)
        y = torch.randn(5, 3, dtype=torch.float64, generator=generator)

        def run(lr_backbone: Optional[float]) -> Dict[str, torch.Tensor]:
            """One seeded step; None means the single-group baseline."""
            torch.manual_seed(7)
            net = build_two_part_net(7).double()
            net.load_state_dict(proto.state_dict())
            if lr_backbone is None:
                opt = torch.optim.SGD(net.parameters(), lr=self.lr_head)
            else:
                opt = torch.optim.SGD([
                    {"params": list(net.backbone.parameters()),
                     "lr": lr_backbone},
                    {"params": list(net.head.parameters()),
                     "lr": self.lr_head},
                ])
            loss = ((net(x) - y) ** 2).mean()
            opt.zero_grad()  # card 32: reset grads before each step
            loss.backward()
            opt.step()
            return {k: v.detach().clone() for k, v in net.state_dict().items()}

        before = {k: v.detach().clone() for k, v in proto.state_dict().items()}
        after_diff = run(self.lr_backbone)
        after_base = run(None)

        def part_max_delta(after: Dict[str, torch.Tensor],
                           prefix: str) -> float:
            """Largest absolute weight change on one part."""
            return max(
                (after[k] - before[k]).abs().max().item()
                for k in before if k.startswith(prefix)
            )

        bb_diff = part_max_delta(after_diff, "backbone")
        bb_base = part_max_delta(after_base, "backbone")
        ratio = bb_base / bb_diff
        head_same = all(
            torch.equal(after_diff[k], after_base[k])
            for k in before if k.startswith("head")
        )
        print(f"[Ex2] backbone delta, differential lr {self.lr_backbone:g}: "
              f"{bb_diff:.6e}")
        print(f"[Ex2] backbone delta, baseline lr     {self.lr_head:g}: "
              f"{bb_base:.6e}")
        print(f"[Ex2] ratio = {ratio:.6f} (expected 100)")
        print(f"[Ex2] head tensors bit-identical after step: {head_same}")
        assert abs(ratio - 100.0) < 1e-9, f"ratio {ratio} != 100"
        assert head_same, "head deltas differ from the single-lr baseline"
        return {
            "backbone_delta_diff": bb_diff,
            "backbone_delta_baseline": bb_base,
            "ratio": ratio,
            "head_bit_identical": head_same,
        }

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the measured per-part deltas."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = ["backbone\ndiff lr 1e-4", "backbone\nbaseline lr 1e-2"]
        values = [evidence["backbone_delta_diff"],
                  evidence["backbone_delta_baseline"]]
        bars = ax.bar(labels, values, color=["#1565c0", "#ef6c00"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:.2e}", ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("max |weight delta| after one step (float64)")
        ax.set_title(
            f"Exercise 2 — one step, same grads: delta ratio "
            f"{evidence['ratio']:.1f}x"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_83_differential_lr_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — LADDER BUILDER
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Build the layer-wise ladder independently and prove both the
    values and the rates the grouped optimizer actually carries.
    """

    base_lr: float = 1e-2
    gamma: float = 0.5
    n_layers: int = 4

    def ladder(self) -> List[float]:
        """
        The discriminative ladder: lr_i = base * gamma ** (n-1-i).

        Earlier layers get smaller rates — the convention the card's
        metadata names ("discriminative LR decay factor across
        depth") and the module documents.
        """
        return [
            self.base_lr * self.gamma ** (self.n_layers - 1 - i)
            for i in range(self.n_layers)
        ]

    def run(self) -> Dict[str, object]:
        """Assert the ladder values and the optimizer's rates."""
        ladder = self.ladder()
        print(f"[Ex3] ladder (base {self.base_lr:g}, gamma "
              f"{self.gamma:g}, {self.n_layers} layers): {ladder}")
        assert ladder == [0.00125, 0.0025, 0.005, 0.01], ladder
        # Monotone non-decreasing with depth: earlier layers smaller.
        assert all(a <= b for a, b in zip(ladder, ladder[1:])), ladder
        # The last layer always gets exactly the base rate.
        assert ladder[-1] == self.base_lr

        # Group a per-layer network and assert what it carries.
        torch.manual_seed(SEED)
        layers = [
            nn.Linear(6, 12), nn.Tanh(),
            nn.Linear(12, 12), nn.Tanh(),
            nn.Linear(12, 12), nn.Tanh(),
        ]
        net = nn.Sequential(*layers, nn.Linear(12, 3))
        layer_params: List[List[nn.Parameter]] = [
            list(m.parameters()) for m in net if isinstance(m, nn.Linear)
        ]
        opt = torch.optim.SGD([
            {"params": params, "lr": lr}
            for params, lr in zip(layer_params, ladder)
        ])
        carried = [g["lr"] for g in opt.param_groups]
        print(f"[Ex3] optimizer.param_groups lrs: {carried}")
        assert carried == ladder, f"optimizer carries {carried}, want {ladder}"
        assert [len(g["params"]) for g in opt.param_groups] == [2, 2, 2, 2]
        return {"ladder": ladder, "carried": carried}

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the ladder, earliest layer first."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        layers = list(range(1, self.n_layers + 1))
        bars = ax.bar(layers, evidence["ladder"],
                      color=["#90caf9", "#64b5f6", "#42a5f5", "#1e88e5"])
        for bar, lr in zip(bars, evidence["ladder"]):
            ax.text(bar.get_x() + bar.get_width() / 2, lr, f"{lr:g}",
                    ha="center", va="bottom", fontsize=10)
        ax.set_xlabel("layer (1 = earliest / most pretrained)")
        ax.set_ylabel("learning rate")
        ax.set_xticks(layers)
        ax.set_title("Exercise 3 — layer-wise lr ladder (earlier = smaller)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_83_differential_lr_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — GROUP PROVER")
    ex1 = Exercise1Solution()
    evidence1 = ex1.run()
    fig1 = ex1.plot(evidence1)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — DELTA PROVER")
    ex2 = Exercise2Solution()
    evidence2 = ex2.run()
    fig2 = ex2.plot(evidence2)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — LADDER BUILDER")
    ex3 = Exercise3Solution()
    evidence3 = ex3.run()
    fig3 = ex3.plot(evidence3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_83_differential_lr_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
