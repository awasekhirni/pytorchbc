"""
====================================================================
 Module Card 62 — Exercise Solutions: Applying weight decay properly
 (excluding biases/norms)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 62 (card_62_weight_decay_module.py). It imports the core class
WeightDecayLab, SEED, FIGURES_DIR and section() from the module —
never copy-pasting the core — so the learning module stays the single
source of truth (DRY).

Exercise 1 — SGD L2 prover: construct a weight matrix and a gradient
manually, assign the gradient directly to .grad, take one SGD step
with weight_decay, and assert the effective gradient recovered from
the step equals grad + wd * w elementwise.

Exercise 2 — AdamW decoupled prover: from a fixed start with a fixed
gradient sequence, assert the AdamW update equals the adaptive step
computed from the CLEAN gradient plus the direct lr * wd * w shrink.

Exercise 3 — Grouping builder: implement make_param_groups(model)
routing every parameter with ndim >= 2 into the decay group and every
bias or normalization parameter into the no-decay group, then assert
the classification for a model mixing Conv2d, BatchNorm2d, LayerNorm
and Linear.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed (the card's input is parameter collections, not data tensors).
All inputs are self-generated synthetic values (CC0) built with the
fixed SEED = 42 imported from the module: constructed weight/gradient
matrices, fixed gradient batteries assigned directly to .grad, and
toy models assembled from nn.Linear, nn.LayerNorm, nn.Conv2d and
nn.BatchNorm2d. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, SEED, FIGURES_DIR and section() come from the
  module via import; each exercise adds only its own proof loop.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism first: all proofs run in float64 on hard-coded
  gradient batteries, so every assertion is exact (1e-12) and every
  run is identical; no wall-clock value is ever measured.
- Fail fast: each run() asserts its own deterministic outcomes, so a
  clean exit certifies the proof.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: on a battery of three exact cases (including a zero
  data gradient that isolates the pure L2 pull), the effective
  gradient equals grad + wd * w elementwise and one SGD step equals
  w - lr * (g + wd * w), both at atol 1e-12 (float64); a 25-step
  torch trajectory equals the manual coupled loop exactly
  (max difference 0.0); saves figures/fig_card_62_weight_decay_ex1.png
  (three trajectories: with decay, without decay, and the L2 pull
  magnitude), non-blank.
- Exercise 2: the torch AdamW trajectory equals the manual decoupled
  loop (adaptive step on the CLEAN gradient plus the lr * wd * w
  shrink) point-wise at 1e-12 over a 7-gradient battery, and differs
  from the coupled Adam trajectory at the same weight_decay value;
  the wd = 0 degeneracy (AdamW(wd=0) == Adam(wd=0)) is bit-identical;
  saves figures/fig_card_62_weight_decay_ex2.png, non-blank.
- Exercise 3: for the Conv + BatchNorm + LayerNorm + Linear model,
  the decay roster is exactly [0.weight, 4.weight] and the no-decay
  roster is [0.bias, 1.weight, 1.bias, 3.weight, 3.bias, 4.bias];
  one zero-grad two-group SGD step moves every parameter exactly as
  its group dictates (decay group x (1 - lr * wd), no-decay group
  bit-identical); the multi-dimensional LayerNorm limitation
  (nn.LayerNorm([8, 5, 5]) weight has ndim 3) is demonstrated;
  saves figures/fig_card_62_weight_decay_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_62_weight_decay_solutions.py

Writes figures/fig_card_62_weight_decay_ex1.png,
figures/fig_card_62_weight_decay_ex2.png and
figures/fig_card_62_weight_decay_ex3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating.
from card_62_weight_decay_module import (
    FIGURES_DIR,
    SEED,
    WeightDecayLab,
    section,
)


# ======================================================================
# EXERCISE 1 — SGD L2 prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves SGD's weight_decay is the L2 penalty's gradient, added to
    the data gradient before the single update.

    Attributes
    ----------
    lr : float
        Learning rate of the proof (0.1 keeps the arithmetic readable).
    weight_decay : float
        The decay coefficient under proof.
    """

    lr: float = 0.1
    weight_decay: float = 0.05

    def run(self) -> Dict[str, object]:
        """
        Assert the coupling on a battery of exact constructed cases.

        Each case assigns the gradient directly to .grad (no data, no
        chance), takes one SGD step, and asserts both that the step
        equals w - lr * (g + wd * w) and that the recovered effective
        gradient (w - w_new) / lr equals g + wd * w.
        """
        lab = WeightDecayLab(lr=self.lr, weight_decay=self.weight_decay)
        cases: List[Tuple[Sequence[Sequence[float]], Sequence[Sequence[float]]]] = [
            ([[1.0, -2.0], [3.0, 0.5]], [[0.1, 0.2], [-0.3, 0.4]]),
            ([[2.0]], [[0.0]]),  # zero data gradient: the PURE L2 pull
            ([[-1.5, 0.0], [4.0, -0.5]], [[-0.7, 1.2], [0.3, -2.1]]),
        ]
        results = []
        for w, g in cases:
            check = lab.verify_sgd_l2(w, g)
            assert check["matches"], "step != w - lr*(g + wd*w)"
            assert check["l2_matches"], "effective grad != g + wd*w"
            results.append(check)
        # Trajectory-level proof: 25 steps on a constant gradient.
        p = torch.tensor([1.5], dtype=torch.float64)
        opt = torch.optim.SGD([p], lr=self.lr, weight_decay=self.weight_decay)
        torch_traj: List[float] = []
        for _ in range(25):
            opt.zero_grad()
            p.grad = torch.tensor([0.3], dtype=torch.float64)
            opt.step()
            torch_traj.append(p.item())
        w_manual = 1.5
        manual: List[float] = []
        for _ in range(25):
            # Same op order as torch's d_p = grad + wd*p; p -= lr*d_p.
            w_manual = w_manual - self.lr * (0.3 + self.weight_decay * w_manual)
            manual.append(w_manual)
        max_diff = max(abs(a - b) for a, b in zip(torch_traj, manual))
        assert max_diff < 1e-12, "manual coupled loop diverged"
        print(f"[Ex1] 3 elementwise cases: effective grad == g + wd*w (exact)")
        print(f"[Ex1] 25-step trajectory: max |torch - manual| = {max_diff:.1e}")
        return {"cases": len(results), "all_exact": True, "max_diff": max_diff}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Plot torch vs manual trajectories plus the L2 pull magnitude."""
        lab = WeightDecayLab(lr=self.lr, weight_decay=self.weight_decay)
        p = torch.tensor([1.5], dtype=torch.float64)
        opt = torch.optim.SGD([p], lr=self.lr, weight_decay=self.weight_decay)
        p_plain = torch.tensor([1.5], dtype=torch.float64)
        opt_plain = torch.optim.SGD([p_plain], lr=self.lr)
        with_decay, without_decay, l2_pull = [], [], []
        for _ in range(25):
            opt.zero_grad()
            p.grad = torch.tensor([0.3], dtype=torch.float64)
            opt.step()
            with_decay.append(p.item())
            opt_plain.zero_grad()
            p_plain.grad = torch.tensor([0.3], dtype=torch.float64)
            opt_plain.step()
            without_decay.append(p_plain.item())
            l2_pull.append(abs(self.weight_decay * p.item()))
        steps = list(range(1, 26))
        fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
        ax.plot(steps, without_decay, color="#455a64", lw=2.0,
                label="SGD without decay")
        ax.plot(steps, with_decay, color="#c62828", lw=2.0,
                label="SGD with wd (== manual coupled loop)")
        ax.plot(steps, l2_pull, color="#ff9800", lw=2.0, ls="--",
                label="L2 pull |wd * w| (shrinks as w shrinks)")
        ax.set_xlabel("step (constant gradient g = 0.3)")
        ax.set_ylabel("parameter w / pull size")
        ax.set_title("Exercise 1 — SGD's decay is the L2 term in the gradient")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_62_weight_decay_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — AdamW decoupled prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves AdamW's update is the adaptive step on the CLEAN gradient
    plus the direct lr * wd * w shrink — and nothing else.

    Attributes
    ----------
    lr : float
        Learning rate of the proof.
    weight_decay : float
        The decay coefficient under proof (0.1 makes the shrink visible).
    """

    lr: float = 0.05
    weight_decay: float = 0.1

    #: A longer fixed battery than the module's, for an independent proof.
    GRADS: Sequence[float] = (0.2, -0.1, 0.3, 0.3, -0.2, 0.15, -0.25)

    def run(self) -> Dict[str, object]:
        """Assert the decoupled rule, the coupled contrast, and the wd=0 degeneracy."""
        lab = WeightDecayLab(lr=self.lr, weight_decay=self.weight_decay)
        check = lab.verify_adamw_decoupled(
            w0=1.5, grads=self.GRADS, weight_decay=self.weight_decay
        )
        assert check["matches"], "AdamW != adaptive step + direct shrink"
        max_diff = max(
            abs(a - b) for a, b in zip(check["torch"], check["manual"])
        )
        # Contrast: the coupled form differs at the same wd value.
        cmp_check = lab.compare_coupled_vs_decoupled(
            w0=1.5, grads=self.GRADS, weight_decay=self.weight_decay
        )
        assert cmp_check["coupled_matches"] and cmp_check["decoupled_matches"]
        assert cmp_check["differ"], "coupled and decoupled must differ"
        # Degeneracy: with the shrink removed, AdamW IS Adam.
        degeneracy = lab.wd_zero_is_no_decay(w0=1.5, grads=self.GRADS)
        assert degeneracy["adamw_wd0_equals_adam"]
        print(f"[Ex2] 7-step battery: AdamW == manual decoupled loop "
              f"(max diff {max_diff:.1e})")
        print(f"[Ex2] coupled |w| {cmp_check['coupled_final']:.6f} vs "
              f"decoupled |w| {cmp_check['decoupled_final']:.6f} — differ: "
              f"{cmp_check['differ']}")
        print("[Ex2] wd = 0 degeneracy: AdamW(wd=0) == Adam(wd=0), "
              "bit-identical")
        return {
            "matches": bool(check["matches"]),
            "max_diff": max_diff,
            "differ": bool(cmp_check["differ"]),
            "wd0_deg": degeneracy["adamw_wd0_equals_adam"],
            "torch": list(check["torch"]),
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Plot torch AdamW vs the manual loop vs coupled Adam."""
        lab = WeightDecayLab(lr=self.lr, weight_decay=self.weight_decay)
        decoupled = lab.verify_adamw_decoupled(
            w0=1.5, grads=self.GRADS, weight_decay=self.weight_decay
        )
        coupled = lab.verify_adam_coupled(
            w0=1.5, grads=self.GRADS, weight_decay=self.weight_decay
        )
        steps = list(range(1, len(self.GRADS) + 1))
        fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
        ax.plot(steps, coupled["torch"], color="#c62828", lw=2.0,
                marker="o", label="Adam + wd (coupled, adaptive)")
        ax.plot(steps, decoupled["torch"], color="#2e7d32", lw=2.0,
                marker="s", label="torch AdamW (decoupled)")
        ax.plot(steps, decoupled["manual"], color="#1f77b4", lw=1.2, ls="--",
                label="manual: clean adaptive step + lr*wd*w shrink")
        ax.set_xlabel("step (fixed 7-gradient battery)")
        ax.set_ylabel("parameter w")
        ax.set_title("Exercise 2 — AdamW's decay bypasses the gradient")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_62_weight_decay_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Grouping builder
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Builds and audits the two-group optimizer for a shape-mixing model.

    The model mixes a 4-D conv kernel, 1-D BatchNorm and LayerNorm
    knobs, and a 2-D Linear matrix, so every branch of the ndim rule is
    exercised. A documented limitation is demonstrated too: a
    multi-dimensional LayerNorm weight (nn.LayerNorm([8, 5, 5])) has
    ndim 3 and lands in the DECAY bucket under the pure ndim rule —
    such models need a name- or module-type-based check on top.
    """

    weight_decay: float = 0.05

    @staticmethod
    def build_model() -> nn.Sequential:
        """
        Conv2d -> BatchNorm2d -> Flatten -> LayerNorm -> Linear.

        Shapes on a 5x5 input: conv kernel (8, 3, 3, 3), BN weight/bias
        (8,), flattened features 8*3*3 = 72, LN weight/bias (72,),
        Linear weight (4, 72). All 1-D tensors are biases or norm knobs.
        """
        torch.manual_seed(SEED)
        return nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3),  # 0.weight 4-D, 0.bias 1-D
            nn.BatchNorm2d(8),               # 1.weight 1-D, 1.bias 1-D
            nn.Flatten(),                    # no parameters
            nn.LayerNorm(72),                # 3.weight 1-D, 3.bias 1-D
            nn.Linear(72, 4),                # 4.weight 2-D, 4.bias 1-D
        ).double()

    def run(self) -> Dict[str, object]:
        """Assert the roster, the per-group decay application, and the limitation."""
        model = self.build_model()
        lab = WeightDecayLab(lr=0.1, weight_decay=self.weight_decay)
        decay_names, no_decay_names = WeightDecayLab.classify_parameters(model)
        assert decay_names == ["0.weight", "4.weight"], "decay roster wrong"
        assert no_decay_names == [
            "0.bias", "1.weight", "1.bias", "3.weight", "3.bias", "4.bias"
        ], "no-decay roster wrong"
        check = lab.verify_group_decay(model)
        assert check["matches"], "per-param decay application wrong"
        assert check["groups_wd"] == [self.weight_decay, 0.0]
        # Documented limitation of the pure ndim rule.
        wide_ln = nn.LayerNorm([8, 5, 5])
        wide_weight = dict(wide_ln.named_parameters())["weight"]
        assert wide_weight.ndim == 3, "multi-dim LN weight expected"
        print(f"[Ex3] decay    group: {decay_names}")
        print(f"[Ex3] no-decay group: {no_decay_names}")
        print(f"[Ex3] zero-grad two-group step: every parameter moved "
              f"exactly as its group dictates ({check['matches']})")
        print(f"[Ex3] limitation: nn.LayerNorm([8, 5, 5]) weight has ndim "
              f"{wide_weight.ndim} -> the pure ndim rule DECAYS it; such "
              "models need a name/type-based check")
        return {
            "matches": bool(check["matches"]),
            "decay_names": decay_names,
            "no_decay_names": no_decay_names,
            "wide_ln_ndim": wide_weight.ndim,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Bar chart of every parameter's size, colored by its group."""
        model = self.build_model()
        names, sizes, colors = [], [], []
        for name, p in model.named_parameters():
            names.append(name)
            sizes.append(p.numel())
            colors.append("#1f77b4" if p.ndim >= 2 else "#ff9800")
        y_pos = list(range(len(names)))
        fig, ax = plt.subplots(figsize=(7.0, 4.2), constrained_layout=True)
        ax.barh(y_pos, sizes, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        for y, size in zip(y_pos, sizes):
            ax.text(size * 1.02 + 1, y, str(size), va="center", fontsize=8)
        ax.set_xscale("log")  # conv kernel (216) dwarfs the 1-D knobs
        ax.set_xlabel("parameter count (numel, log scale)")
        ax.set_title("Exercise 3 — group audit: Conv + BN + LN + Linear")
        handles = [
            Patch(facecolor="#1f77b4", label="decay group (ndim >= 2)"),
            Patch(facecolor="#ff9800", label="no-decay group (ndim <= 1)"),
        ]
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_62_weight_decay_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and figure checks."""
    section("EXERCISE 1 — SGD L2 prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — AdamW decoupled prover")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Grouping builder")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures written: fig_card_62_weight_decay_ex1/2/3.png")


if __name__ == "__main__":
    main()
