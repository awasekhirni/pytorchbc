"""
====================================================================
 Module Card 80 — Exercise Solutions: Weight initialization schemes
 (Xavier, Kaiming)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 80 (card_80_weight_init_module.py). It imports the core class
WeightInitializer, the seed, the figures directory and the section()
helper from the module file — never duplicating them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Bound prover: initialize big matrices with all four
schemes and prove the measured min/max (uniform) and standard deviation
(normal) match the manual formulas within one to two percent.

Exercise 2 — Variance prover: send seeded noise through a twenty-layer
float64 ReLU stack and prove Kaiming preserves the activation variance
within [0.5, 2] of the start while zeros collapse and a huge init
explodes.

Exercise 3 — Apply-pattern prover: build a Sequential, apply the card's
init_weights function with net.apply, and prove every Linear was
reached — biases exactly zero and each weight's standard deviation
matching its own fan's formula.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
The "data" is module parameters and synthetic activation noise: weight
matrices initialized by torch's own init functions and 2048-row
standard-normal batches drawn under the fixed SEED = 42 imported from
the module. All generation code lives in this file (CC0, no license
restrictions); no dataset name, URL or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 (the card mandates PyTorch; torch.nn.init is the subject)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: WeightInitializer, SEED, FIGURES_DIR and section() come from
  the module via import; every manual formula is re-derivable from the
  module's own theory() ledger, never re-implemented here.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  with its own knobs (matrix shape, tolerances, stack depth, std band).
- Fail fast: every assert names the invariant it guards, so a broken
  proof points at the contract it broke.
- Determinism: every draw re-seeds (card-37 discipline), so run()
  outcomes are bit-stable and assertable on any host; no printed number
  is left un-asserted unless it is honestly labeled indicative.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints one measured-vs-formula line per case — the four
  schemes, the tanh-gain Xavier variant and the fan_out Kaiming
  variant — with every gap inside its 1%/2% band, plus a negative
  control showing the circulated sqrt(6/((1+gain^2)*fan)) form misses
  the measured band by over 100%; saves
  figures/fig_card_80_weight_init_ex1.png, non-blank.
- Exercise 2: prints the twenty-layer endpoint of six seeded float64
  trajectories and asserts Kaiming stays within [0.5, 2] (final ratio
  0.893 on this build), zeros give exact zeros from layer one,
  constant 0.1 and huge +/-5 explode past 1e60, Xavier through ReLU
  collapses below 1e-3 of the start while Xavier with tanh survives
  above 0.01; saves figures/fig_card_80_weight_init_ex2.png, non-blank.
- Exercise 3: asserts every Linear's weight actually changed under
  net.apply, every bias is exactly zero, the bias-free Linear stays
  bias-free, and each weight std matches sqrt(2/fan_in) within ten
  percent; saves figures/fig_card_80_weight_init_ex3.png, non-blank.
- main() exits 0 only after every assertion above has passed, and
  prints a DONE line naming the three figures.

SECTION 6 — HOW TO RUN

    python card_80_weight_init_solutions.py

Saves figures/fig_card_80_weight_init_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed). Runs offline in
seconds on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import torch
from torch import nn

# The module file is the single source of truth for the core class, the
# seed and the figures directory — importing beats duplicating (DRY).
from card_80_weight_init_module import (
    FIGURES_DIR,
    SEED,
    WeightInitializer,
    section,
)


# ======================================================================
# EXERCISE 1 — Bound prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the measured min/max (uniform) and standard deviation
    (normal) of big initialized matrices match the manual bound
    formulas.

    Attributes
    ----------
    shape : tuple
        Weight shape; (300, 400) = 120,000 elements keeps the sampling
        noise of the extreme order statistic far below the 1% band.
    tolerance_uniform : float
        Allowed relative gap for uniform schemes (measured |max| vs
        the band edge).
    tolerance_normal : float
        Allowed relative gap for normal schemes (measured std vs the
        formula).
    """

    shape: Tuple[int, ...] = (300, 400)
    tolerance_uniform: float = 0.01
    tolerance_normal: float = 0.02

    # The six proof cases: (scheme, nonlinearity, mode, plot label).
    CASES: ClassVar[Tuple[Tuple[str, str, str, str], ...]] = (
        ("xavier_uniform", "relu", "fan_in", "xavier_u\n(relu gain)"),
        ("xavier_normal", "relu", "fan_in", "xavier_n\n(relu gain)"),
        ("kaiming_uniform", "relu", "fan_in", "kaiming_u\n(fan_in)"),
        ("kaiming_normal", "relu", "fan_in", "kaiming_n\n(fan_in)"),
        ("xavier_uniform", "tanh", "fan_in", "xavier_u\n(tanh gain)"),
        ("kaiming_uniform", "relu", "fan_out", "kaiming_u\n(fan_out)"),
    )

    def run(self) -> List[Dict[str, object]]:
        """
        One measured-vs-formula proof per case; every gap asserted.

        Returns a row per case (label, measured, formula, gap, kind)
        plus the negative-control row proving the wrong circulated
        formula does NOT describe this build's samples.
        """
        rows: List[Dict[str, object]] = []
        for scheme, nonlinearity, mode, plot_label in self.CASES:
            tuner = WeightInitializer(scheme=scheme,
                                      nonlinearity=nonlinearity,
                                      mode=mode)
            measured, theory = tuner.measured(self.shape), tuner.theory(self.shape)
            label = f"{scheme} [{nonlinearity}, {mode}]"
            if theory["bound"] is not None:
                # Uniform scheme: BOTH edges of the band are provable.
                ref = float(theory["bound"])
                tol = self.tolerance_uniform
                value, key = measured["abs_max"], "abs_max"
                min_gap = abs(abs(measured["min"]) - ref) / ref
                assert min_gap <= tol, f"{label}: |min| off the band"
            else:
                # Normal scheme: the std is the provable quantity.
                ref = float(theory["std"])
                tol = self.tolerance_normal
                value, key = measured["std"], "std"
            gap = abs(value - ref) / ref
            assert gap <= tol, \
                f"{label}: measured {key} off formula by {gap:.2%}"
            print(f"[Ex1] {label:<40} measured {value:.6f} vs formula "
                  f"{ref:.6f} (gap {gap:.4%}, band {tol:.0%})")
            rows.append({"label": plot_label, "measured": value,
                         "formula": ref, "gap": gap,
                         "uniform": theory["bound"] is not None,
                         "negative": False})
        self._negative_control(rows)
        return rows

    def _negative_control(self, rows: List[Dict[str, object]]) -> None:
        """
        The bound sometimes circulated as sqrt(6/((1+gain^2)*fan)) is
        NOT this build's formula — a real proof rejects it, not just
        confirms the right one (the module's Section 3 discrepancy).
        """
        tuner = WeightInitializer(scheme="xavier_uniform", nonlinearity="tanh")
        theory = tuner.theory(self.shape)
        # Deterministic replay of the tanh case's draw: same scheme,
        # same shape, same seed -> the identical tensor.
        measured = tuner.measured(self.shape)
        wrong = math.sqrt(6.0 / ((1.0 + theory["gain"] ** 2) * theory["fan_in"]))
        wrong_gap = abs(measured["abs_max"] - wrong) / wrong
        print(f"[Ex1] negative control: measured {measured['abs_max']:.6f} vs "
              f"circulated sqrt(6/((1+gain^2)*fan)) = {wrong:.6f} "
              f"(misses by {wrong_gap:.0%})")
        assert wrong_gap > 0.10, "the wrong formula unexpectedly matched"
        rows.append({"label": "xavier_u\n(wrong form)",
                     "measured": measured["abs_max"], "formula": wrong,
                     "gap": wrong_gap, "uniform": True, "negative": True})

    def plot(self, rows: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Grouped bars, formula vs measured, per case; returns the path."""
        fig, (ax_u, ax_n) = plt.subplots(1, 2, figsize=(12.5, 4.6),
                                         constrained_layout=True)
        width = 0.38
        groups = (
            (ax_u, [r for r in rows if r["uniform"]],
             "band edge |max|",
             "(a) uniform schemes: measured |max| vs band"),
            (ax_n, [r for r in rows if not r["uniform"]],
             "standard deviation",
             "(b) normal schemes: measured std vs formula"),
        )
        for ax, group, ylabel, title in groups:
            x = list(range(len(group)))
            for i, row in enumerate(group):
                # Red bars flag the rejected formula (negative control).
                color = "#c62828" if row["negative"] else "#9e9e9e"
                ax.bar(i - width / 2, row["formula"], width, color=color)
            ax.bar([i + width / 2 for i in x],
                   [row["measured"] for row in group], width,
                   color="#1f77b4")
            for i, row in enumerate(group):
                word = "miss" if row["negative"] else "gap"
                ax.text(i + width / 2, row["measured"],
                        f"{word} {row['gap']:.2%}", ha="center",
                        va="bottom", fontsize=7)
            ax.set_xticks(x)
            ax.set_xticklabels([row["label"] for row in group], fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
        # Legend outside the axes, below the left panel.
        ax_u.legend(
            handles=[Patch(color="#9e9e9e", label="manual formula (matches)"),
                     Patch(color="#c62828", label="circulated wrong formula"),
                     Patch(color="#1f77b4", label="measured (120,000 draws)")],
            loc="upper center", bbox_to_anchor=(0.5, -0.22),
            ncol=3, fontsize=8)
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_80_weight_init_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Variance prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves Kaiming keeps activation variance alive through a deep
    float64 ReLU stack while the bad inits collapse or explode.

    Attributes
    ----------
    depth, fan : int
        Stack geometry: `depth` square Linear(fan, fan) + ReLU blocks.
        float64 (chosen inside the module) keeps the exploding arms
        finite so the printed endpoints are real numbers, not inf.
    """

    depth: int = 20
    fan: int = 512

    def run(self) -> Dict[str, List[float]]:
        """Six seeded trajectories; the preservation contract asserted."""
        trajectories: Dict[str, List[float]] = {}
        for kind in ("kaiming", "xavier", "xavier_tanh", "zeros",
                     "constant", "huge"):
            # Each call re-seeds internally, so every trajectory is a
            # clean same-input comparison across initialization kinds.
            trajectories[kind] = WeightInitializer().variance_pathway(
                kind=kind, depth=self.depth, fan=self.fan)
            walked = trajectories[kind]
            print(f"[Ex2] {kind:<12} start {walked[0]:.4f} -> layer "
                  f"{self.depth} {walked[-1]:.3e} "
                  f"(ratio {walked[-1] / walked[0]:.3e})")
        kaiming = trajectories["kaiming"]
        # The preservation contract: Kaiming never leaves [0.5, 2].
        assert all(0.5 <= v <= 2.0 for v in kaiming), \
            "kaiming drifted out of the preservation band"
        assert 0.5 <= kaiming[-1] / kaiming[0] <= 2.0, \
            "kaiming endpoint outside [0.5, 2]"
        # The contrast contracts, all deterministic on this build.
        assert all(v == 0.0 for v in trajectories["zeros"][1:]), \
            "zeros stayed alive"
        assert trajectories["constant"][-1] > 1e60, \
            "constant 0.1 did not explode"
        assert trajectories["huge"][-1] > 1e60, "huge +/-5 did not explode"
        assert trajectories["xavier"][-1] / trajectories["xavier"][0] < 1e-3, \
            "xavier through ReLU should collapse"
        assert trajectories["xavier_tanh"][-1] >= 0.01, \
            "xavier with tanh decayed implausibly hard"
        return trajectories

    def plot(self, trajectories: Dict[str, List[float]],
             save_to: Optional[Path] = None) -> Path:
        """One variance-vs-layer line per init kind; returns the path."""
        fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
        styles = {
            "kaiming": ("-o", "#2e7d32", 2.0, "kaiming + relu"),
            "xavier": ("-", "#1f77b4", 1.6, "xavier + relu (mismatch)"),
            "xavier_tanh": ("--", "#7b1fa2", 1.4, "xavier + tanh (paired)"),
            "zeros": ("-", "#9e9e9e", 1.2, "zeros"),
            "constant": ("-", "#ef6c00", 1.6, "constant 0.1"),
            "huge": ("-", "#c62828", 1.6, "huge +/-5"),
        }
        for kind, (style, color, width, label) in styles.items():
            walked = trajectories[kind]
            ax.plot(range(len(walked)), walked, style, color=color,
                    linewidth=width, markersize=3.5, label=label)
        ax.set_yscale("log")
        ax.set_ylim(1e-8, 1e70)
        ax.set_xlabel(f"layer index (of {self.depth} float64 ReLU layers)")
        ax.set_ylabel("activation variance (log scale)")
        ax.set_title("Exercise 2 — variance through a deep stack per init")
        ax.grid(alpha=0.3)
        # Legend outside the axes, to the right at the axes' height.
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_80_weight_init_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Apply-pattern prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves net.apply(init_fn) reaches every Linear: each weight really
    changed, each bias is exactly zero, each weight std matches the
    formula for its own layer's fan.

    Attributes
    ----------
    std_band : float
        Allowed relative deviation of a layer's measured weight std
        from sqrt(2/fan_in) (statistical tolerance for a finite layer).
    """

    std_band: float = 0.10

    def build_net(self) -> nn.Sequential:
        """The card's own snippet stack plus one bias-free Linear."""
        # Seed before building: both the construction draws and the
        # apply draws read the global rng and must replay identically.
        torch.manual_seed(SEED)
        return nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10),
            nn.Linear(128, 16, bias=False),
        )

    def run(self) -> List[Dict[str, object]]:
        """Apply the card's sweep and prove it reached every Linear."""
        net = self.build_net()
        linears = [m for m in net if isinstance(m, nn.Linear)]
        # Snapshot before: a weight that did not change was not reached.
        before = [m.weight.detach().clone() for m in linears]
        # init_module is exactly the card's pattern: a per-module callback
        # (Kaiming on the weight, zeros on a guarded bias) + module.apply.
        WeightInitializer("kaiming_normal", "relu").init_module(net)
        rows: List[Dict[str, object]] = []
        for index, module, old in zip((0, 2, 3), linears, before):
            fan_in = module.in_features  # the layer's own fan ledger entry
            formula = math.sqrt(2.0 / fan_in)
            measured = module.weight.std().item()
            bias_max = (module.bias.abs().max().item()
                        if module.bias is not None else None)
            bias_text = (f"{bias_max:.1f}" if bias_max is not None
                         else "None (bias-free)")
            print(f"[Ex3] net[{index}] Linear({fan_in}, "
                  f"{module.out_features}) weight std {measured:.4f} vs "
                  f"sqrt(2/{fan_in}) = {formula:.4f}; bias max {bias_text}")
            assert not torch.equal(module.weight.detach(), old), \
                f"net[{index}] weight untouched by apply"
            if module.bias is None:
                # The bias-free layer proves the card's None guard works.
                assert bias_max is None, f"net[{index}] gained a bias"
            else:
                assert bias_max == 0.0, f"net[{index}] bias not exactly zero"
            assert abs(measured - formula) <= self.std_band * formula, \
                f"net[{index}] weight std off formula"
            rows.append({"index": index, "fan_in": fan_in,
                         "out_features": module.out_features,
                         "measured": measured, "formula": formula})
        assert net[3].bias is None, "the bias-free Linear gained a bias"
        assert isinstance(net[1], nn.ReLU), "non-Linear module disturbed"
        return rows

    def plot(self, rows: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Per-layer measured std vs its own fan's formula; returns path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
        x = list(range(len(rows)))
        width = 0.38
        ax.bar([i - width / 2 for i in x], [r["formula"] for r in rows],
               width, color="#9e9e9e", label="formula sqrt(2/fan_in)")
        ax.bar([i + width / 2 for i in x], [r["measured"] for r in rows],
               width, color="#2e7d32", label="measured weight std")
        for i, row in enumerate(rows):
            ax.text(i - width / 2, row["formula"], f"{row['formula']:.4f}",
                    ha="center", va="bottom", fontsize=8)
            ax.text(i + width / 2, row["measured"], f"{row['measured']:.4f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"net[{r['index']}]\nLinear({r['fan_in']}, {r['out_features']})"
             for r in rows], fontsize=8)
        ax.set_ylabel("weight standard deviation")
        ax.set_ylim(0.0, 0.22)
        ax.set_title("Exercise 3 — net.apply reached every Linear "
                     "(all biases exactly 0)")
        ax.grid(axis="y", alpha=0.3)
        # Legend outside the axes, below the panel.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8)
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_80_weight_init_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Bound prover")
    ex1 = Exercise1Solution()
    rows1 = ex1.run()
    path1 = ex1.plot(rows1)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Variance prover")
    ex2 = Exercise2Solution()
    trajectories = ex2.run()
    path2 = ex2.plot(trajectories)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Apply-pattern prover")
    ex3 = Exercise3Solution()
    rows3 = ex3.run()
    path3 = ex3.plot(rows3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    for path in (path1, path2, path3):
        assert path.exists() and path.stat().st_size > 0, f"missing {path}"
    print("all three exercise solutions verified; figures "
          "fig_card_80_weight_init_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
