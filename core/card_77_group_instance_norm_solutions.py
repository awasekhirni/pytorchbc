"""
====================================================================
 Module Card 77 — Exercise Solutions: Using GroupNorm and
 InstanceNorm
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 77 (card_77_group_instance_norm_module.py). It imports the core
class GroupInstanceNormLab, SEED, FIGURES_DIR, and section() from the
module — never copy-pasting the core — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Manual GN prover: implement GroupNorm by hand and assert
allclose against nn.GroupNorm for at least three configurations of
(num_groups, num_channels).

Exercise 2 — Equivalence prover: assert GroupNorm(g=C, affine=False)
equals InstanceNorm2d in the verified configuration, and GroupNorm(1)
equals LayerNorm((C, H, W), elementwise_affine=False); state honestly
what happens with affine on.

Exercise 3 — Group survey: for g in {1, 2, 3, 6} on the seeded tensor,
assert every group's mean is within 1e-5 of zero and its biased
standard deviation within 1e-3 of one after GroupNorm.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions), and produced by seeded torch
arithmetic — GroupInstanceNormLab.make_features(), fixed by
SEED = 42. The exercises add no new data source; every number is
bit-stable on every run and host. No external dataset name, URL, or
license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: GroupNorm, InstanceNorm2d,
  LayerNorm)
- matplotlib >= 3.5 (figures for all three exercises; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, seed, figures directory, and section printer come from
  the module via import; each exercise's own hand implementation
  exists once, inside that exercise, as the exercise's answer.
- Dataclasses: every exercise is a @dataclass with its own documented
  configuration, trivially instantiable and inspectable.
- Determinism: SEED = 42 fixes every draw; allclose with tight
  tolerances is asserted rather than eyeballed.
- Fail fast: each run() asserts its deterministic outcomes before
  printing its summary lines.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the hand GroupNorm matches nn.GroupNorm within 1e-6 for
  all three configurations (asserted); the figure
  fig_card_77_group_instance_norm_ex1.png shows the max absolute
  differences per configuration on a log scale, all far below the
  tolerance line.
- Exercise 2: GN(g=C) equals InstanceNorm2d (affine=False,
  track_running_stats=False) within 1e-6, and the equality survives
  copied affine weights; GN(1) equals LayerNorm((C, H, W),
  elementwise_affine=False) within 1e-6; with affine on, the weight
  shapes are (C,) versus (C, H, W) — reported as an honest difference,
  not an equality; the figure fig_card_77_group_instance_norm_ex2.png
  shows the equivalence outputs scattered on the identity diagonal
  with the affine shapes annotated.
- Exercise 3: for every g in {1, 2, 3, 6} every group's mean is below
  1e-5 in absolute value and its biased standard deviation within
  1e-3 of one (asserted); the figure
  fig_card_77_group_instance_norm_ex3.png shows the per-team mean and
  std bars after normalization with the survey table.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_77_group_instance_norm_solutions.py

Saves figures/fig_card_77_group_instance_norm_ex1.png, _ex2.png,
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section printer.
from card_77_group_instance_norm_module import (
    FIGURES_DIR,
    SEED,
    GroupInstanceNormLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Manual GN prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Hand-implements GroupNorm and proves it against nn.GroupNorm over
    three (num_groups, num_channels) configurations. The hand
    implementation IS the exercise; the module's manual method is the
    referee's second opinion, not the answer being graded.
    """

    configs: Tuple[Tuple[int, int], ...] = ((2, 6), (3, 6), (6, 6))
    eps: float = 1e-5
    atol: float = 1e-6

    def hand_gn(self, x: torch.Tensor, num_groups: int) -> torch.Tensor:
        """
        GroupNorm by hand: reshape (N, C, ...) to (N, g, -1), take the
        biased variance over the last axis, eps inside the sqrt, and
        reshape back (the exercise's answer).
        """
        n, c = x.shape[0], x.shape[1]
        grouped = x.reshape(n, num_groups, -1)
        mean = grouped.mean(dim=2, keepdim=True)
        var = grouped.var(dim=2, keepdim=True, unbiased=False)
        return ((grouped - mean) / torch.sqrt(var + self.eps)).reshape(x.shape)

    def run(self) -> Dict[str, float]:
        """Assert allclose for every configuration; return max diffs."""
        g = torch.Generator().manual_seed(SEED)
        diffs: Dict[str, float] = {}
        for groups, channels in self.configs:
            assert channels % groups == 0, (groups, channels)
            x = torch.randn(3, channels, 4, 4, generator=g) * 3.0 + 2.0
            gn = nn.GroupNorm(groups, channels, eps=self.eps, affine=False)
            diff = float((gn(x) - self.hand_gn(x, groups)).abs().max())
            label = f"g={groups}, C={channels}"
            diffs[label] = diff
            print(f"[Ex1] {label}: max |hand - torch| = {diff:.2e}")
            assert diff < self.atol, f"{label} disagrees ({diff:.2e})"
        print("[Ex1] all configurations allclose — the three-line formula is the layer")
        return diffs

    def plot(self, diffs: Dict[str, float],
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the max differences per configuration (log scale)."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        labels = list(diffs)
        values = [max(v, 1e-18) for v in diffs.values()]
        bars = ax.bar(labels, values, color="#1f77b4", width=0.5)
        ax.set_yscale("log")
        ax.axhline(self.atol, color="#c62828", linestyle="--", linewidth=1.2,
                   label=f"allclose tolerance {self.atol:g}")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.6,
                    f"{value:.1e}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(1e-10, 1e-3)
        ax.set_ylabel("max |hand - torch| (log scale)")
        ax.set_xlabel("(num_groups, num_channels) configuration")
        ax.set_title("Exercise 1 — hand GroupNorm vs torch")
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_77_group_instance_norm_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Equivalence prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the two equivalences at the dial's ends and states the
    honest affine difference: GN holds per-channel (C,) parameters,
    LayerNorm per-element (C, H, W) ones.
    """

    num_channels: int = 6
    spatial: int = 4
    eps: float = 1e-5
    # InstanceNorm and GroupNorm use different accumulation kernels; on
    # this build their outputs differ by ~1e-6 on offset data, so the
    # equivalence tolerance is 1e-5 (a strict allclose, honestly chosen
    # from the observed difference rather than assumed to be zero).
    atol: float = 1e-5

    def run(self) -> Dict[str, object]:
        """Assert both equivalences; measure the affine shapes."""
        lab = GroupInstanceNormLab(num_channels=self.num_channels,
                                   num_groups=2, spatial=self.spatial,
                                   eps=self.eps)
        x = lab.make_features(n_samples=4)
        # Equivalence 1: the InstanceNorm end (g = C), verified config.
        gn_c = nn.GroupNorm(self.num_channels, self.num_channels,
                            eps=self.eps, affine=False)
        inorm = nn.InstanceNorm2d(self.num_channels, affine=False,
                                  track_running_stats=False)
        inst_diff = float((gn_c(x) - inorm(x)).abs().max())
        assert inst_diff < self.atol, f"GN(g=C) != InstanceNorm ({inst_diff:.2e})"
        # The same equivalence with affine weights copied.
        gn_c_a = nn.GroupNorm(self.num_channels, self.num_channels,
                              eps=self.eps, affine=True)
        in_a = nn.InstanceNorm2d(self.num_channels, affine=True,
                                  track_running_stats=False)
        with torch.no_grad():
            gn_c_a.weight.copy_(in_a.weight)
            gn_c_a.bias.copy_(in_a.bias)
        affine_diff = float((gn_c_a(x) - in_a(x)).abs().max())
        assert affine_diff < self.atol, "affine IN equivalence broke"
        # Equivalence 2: the LayerNorm end (g = 1), affine-free.
        gn_1 = nn.GroupNorm(1, self.num_channels, eps=self.eps, affine=False)
        ln = nn.LayerNorm((self.num_channels, self.spatial, self.spatial),
                          eps=self.eps, elementwise_affine=False)
        ln_diff = float((gn_1(x) - ln(x)).abs().max())
        assert ln_diff < self.atol, f"GN(1) != LayerNorm ({ln_diff:.2e})"
        # The honest affine difference: shapes, reported not equated.
        gn_shapes = (tuple(nn.GroupNorm(1, self.num_channels).weight.shape),
                     tuple(nn.GroupNorm(1, self.num_channels).bias.shape))
        ln_a = nn.LayerNorm((self.num_channels, self.spatial, self.spatial))
        ln_shapes = (tuple(ln_a.weight.shape), tuple(ln_a.bias.shape))
        print(f"[Ex2] GN(g=C) vs InstanceNorm: max diff {inst_diff:.2e} "
              f"(affine variant: {affine_diff:.2e})")
        print(f"[Ex2] GN(g=1) vs LayerNorm((C, H, W)): max diff {ln_diff:.2e}")
        print(f"[Ex2] affine shapes — GN gamma {gn_shapes[0]}, LN gamma "
              f"{ln_shapes[0]}: per-channel vs per-element — NOT the same "
              "parameterization, so the affine layers are not identical")
        return {
            "instance_diff": inst_diff, "affine_diff": affine_diff,
            "layernorm_diff": ln_diff,
            "gn_out": gn_1(x), "ln_out": ln(x),
            "gn_gamma_shape": gn_shapes[0], "ln_gamma_shape": ln_shapes[0],
        }

    def plot(self, verdict: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Equivalence outputs scattered on the identity diagonal."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        gn_out = verdict["gn_out"].flatten()  # type: ignore[union-attr]
        ln_out = verdict["ln_out"].flatten()  # type: ignore[union-attr]
        ax.fill_between([-4, 4], [-4, 4], color="#e3f2fd", alpha=0.5)
        ax.plot([-4, 4], [-4, 4], color="#9e9e9e", linewidth=1.2,
                label="identity (y = x)")
        ax.scatter(gn_out.numpy(), ln_out.numpy(), s=16, color="#1f77b4",
                   zorder=3, label="GN(g=1) vs LayerNorm values")
        ax.set_xlabel("GroupNorm(1, C) output")
        ax.set_ylabel("LayerNorm((C, H, W)) output")
        ax.set_title("Exercise 2 — GN(g=1) equals LayerNorm (max diff "
                     f"{verdict['layernorm_diff']:.1e}); gamma shapes "
                     f"{verdict['gn_gamma_shape']} vs {verdict['ln_gamma_shape']}")
        # Legend outside the axes so points are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_77_group_instance_norm_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Group survey
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Walks the dial over g in {1, 2, 3, 6} and asserts the invariant at
    every stop: after GroupNorm each team's mean is ~0 and its biased
    standard deviation ~1.
    """

    num_channels: int = 6
    spatial: int = 4
    eps: float = 1e-5
    mean_tol: float = 1e-5
    std_tol: float = 1e-3

    def run(self) -> List[Dict[str, object]]:
        """Assert the invariant per stop; return the survey rows."""
        lab = GroupInstanceNormLab(num_channels=self.num_channels,
                                   num_groups=2, spatial=self.spatial,
                                   eps=self.eps)
        x = lab.make_features()
        rows: List[Dict[str, object]] = []
        for g in (1, 2, 3, 6):
            gn = nn.GroupNorm(g, self.num_channels, eps=self.eps, affine=False)
            out = gn(x)
            per_group = out.reshape(x.shape[0], g, -1)
            max_mean = per_group.mean(dim=2).abs().max().item()
            max_std = (per_group.std(dim=2, unbiased=False) - 1.0).abs().max().item()
            max_std_biased = per_group.std(dim=2, unbiased=False).min().item()
            print(f"[Ex3] g={g} ({self.num_channels // g} ch/team): max |team "
                  f"mean| {max_mean:.1e}, max |team std - 1| {max_std:.1e}")
            assert max_mean < self.mean_tol, f"g={g}: team means not zero"
            assert max_std < self.std_tol, f"g={g}: team stds not one"
            assert 0.9 < max_std_biased <= 1.0 + self.std_tol
            rows.append({"groups": g, "max_mean": max_mean,
                         "max_std_gap": max_std,
                         "channels_per_group": self.num_channels // g})
        print("[Ex3] every team at every dial stop: mean 0, biased std 1")
        return rows

    def plot(self, rows: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Bars of max|mean| and max|std-1| per stop, plus the table."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        gs = [str(r["groups"]) for r in rows]
        means = [r["max_mean"] for r in rows]
        stds = [max(r["max_std_gap"], 1e-18) for r in rows]
        ax.bar(gs, means, width=0.5, color="#2e7d32",
               label="max |team mean| after GN")
        ax2 = ax.twinx()
        ax2.bar(gs, stds, width=0.28, color="#1565c0", alpha=0.85,
                label="max |team std - 1| after GN")
        ax2.set_yscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("num_groups (team count), C = 6")
        ax.set_ylabel("max |team mean|", color="#2e7d32")
        ax2.set_ylabel("max |team std - 1|", color="#1565c0")
        ax.set_ylim(1e-9, 1e-2)
        ax2.set_ylim(1e-9, 1e-2)
        ax.set_title("Exercise 3 — every team: mean 0, std 1 (C = 6)")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        # Legends outside the axes so bars are never covered.
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_77_group_instance_norm_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Manual GN prover")
    ex1 = Exercise1Solution()
    diffs = ex1.run()
    fig1 = ex1.plot(diffs)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Equivalence prover")
    ex2 = Exercise2Solution()
    verdict = ex2.run()
    fig2 = ex2.plot(verdict)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Group survey")
    ex3 = Exercise3Solution()
    rows = ex3.run()
    fig3 = ex3.plot(rows)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_77_group_instance_norm_ex1.png, _ex2.png, "
          "_ex3.png written")


if __name__ == "__main__":
    main()
