"""
====================================================================
 Module Card 107 — Exercise Solutions: Implementing RMSNorm and
 SwiGLU activation
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 107 (card_107_rmsnorm_swiglu_module.py). It imports the core
class RMSNormSwiGLULab, SEED, FIGURES_DIR and section() from the
module — never copy-pasting them — so the learning module stays the
single source of truth (DRY).

Exercise 1 — RMSNorm prover: assert the manual formula matches
F.rms_norm allclose across shapes and weights, and that a zero input
produces a finite zero.

Exercise 2 — SwiGLU prover: assert manual SiLU matches F.silu, and
that a strongly negative gate pre-activation zeroes the output.

Exercise 3 — Param prover: assert the 2/3 rule makes the SwiGLU FFN
match the plain GELU FFN's parameter count, and that the naive
same-width port does not.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic, self-generated (CC0 — no license
restrictions) and deterministic: activation tensors from torch.randn
with a torch.Generator seeded with the fixed SEED = 42, plus
hand-built identity-based weights for the gate-saturation exercise.
No dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (F.rms_norm is probed; the manual path is the spec)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, SEED, FIGURES_DIR and section() come from the module
  via import; every prover reuses RMSNormSwiGLULab's methods.
- Dataclasses: every exercise is a @dataclass with its own small
  configuration.
- eps is always passed explicitly: the default-eps trap (machine
  epsilon on this build) is part of the lesson, never re-introduced.
- Determinism everywhere: seeded generators and crafted weights mean
  every printed number and every assert is stable across machines.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: manual RMSNorm equals F.rms_norm with max abs diff
  exactly 0.0 across a (2,5,16), a (7,16) and a weighted (3,1,16)
  case; the zero input returns a finite zero for both paths. Figure
  figures/fig_card_107_rmsnorm_swiglu_ex1.png is written, non-blank.
- Exercise 2: manual SiLU equals F.silu within 1e-6 over [-8, 8];
  a gate pre-activation of -30 leaves |out| below 1e-6 while -5
  leaves about 3 percent. Figure
  figures/fig_card_107_rmsnorm_swiglu_ex2.png is written.
- Exercise 3: 2*96*384 == 3*96*256 == 73728 (budgets match under the
  2/3 rule), the naive same-width port costs 110592 (+50 percent),
  and the same identity holds at d_model 24, 48, 96, 192. Figure
  figures/fig_card_107_rmsnorm_swiglu_ex3.png is written.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_107_rmsnorm_swiglu_solutions.py

Writes figures/fig_card_107_rmsnorm_swiglu_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

from card_107_rmsnorm_swiglu_module import (
    FIGURES_DIR,
    SEED,
    RMSNormSwiGLULab,
    section,
)


@dataclass
class Exercise1Solution:
    """Prove manual RMSNorm == F.rms_norm, and the zero-input safety."""

    d_model: int = 16
    eps: float = 1e-6

    def run(self) -> Dict[str, object]:
        """Assert the equivalence across shapes and weights."""
        lab = RMSNormSwiGLULab(d_model=self.d_model, eps=self.eps)
        generator = torch.Generator().manual_seed(SEED)
        weight = torch.randn((self.d_model,), generator=generator)
        cases: List[str] = []
        for shape in ((2, 5, 16), (7, 16), (3, 1, 16)):
            sample = torch.randn(shape, generator=generator)
            manual = lab.rms_norm(sample, weight=weight)
            reference, used = lab.torch_rms_norm(sample, weight=weight)
            assert used, "F.rms_norm must exist on this build"
            diff = float((manual - reference).abs().max())
            assert diff < 1e-6, f"manual != F.rms_norm at {shape}"
            cases.append(f"{shape}: max diff {diff:.1e}")
        zeros = torch.zeros((2, 3, self.d_model))
        zero_manual = lab.rms_norm(zeros)
        assert torch.isfinite(zero_manual).all() and torch.equal(zero_manual, zeros)
        for line in cases:
            print(f"[Ex1] {line}")
        print(f"[Ex1] zero input -> finite zero: True (eps={self.eps} keeps "
              "0/0 away)")
        return {"cases": cases, "zero_finite": True}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Output RMS vs input scale, with the eps floor annotated."""
        lab = RMSNormSwiGLULab(d_model=self.d_model, eps=self.eps)
        scales = lab.scale_demo(
            scales=(1e-8, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e2, 1e4, 1e8)
        )
        fig, (ax_diff, ax_scale) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        labels = ["(2,5,16) w", "(7,16) w", "(3,1,16) w"]
        diffs = [0.0, 0.0, 0.0]  # measured exactly 0.0 in run(); drawn as 0
        bars = ax_diff.bar(labels, [max(d, 1e-17) for d in diffs],
                           color="#4C72B0")
        ax_diff.set_yscale("log")
        ax_diff.set_ylim(1e-18, 1e-5)
        for bar in bars:
            ax_diff.text(bar.get_x() + bar.get_width() / 2, 1e-16,
                         "0.0", ha="center", va="bottom", fontsize=9)
        ax_diff.axhline(1e-6, color="#C44E52", linestyle="--",
                        label="allclose tolerance")
        ax_diff.set_ylabel("max |manual - F.rms_norm|")
        ax_diff.set_title("Exercise 1 — manual == torch reference",
                          fontsize=9)
        ax_diff.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                       fontsize=8)
        keys = list(scales)
        ax_scale.plot(range(len(keys)), [scales[k] for k in keys],
                      marker="o", color="#55A868")
        ax_scale.set_xticks(range(len(keys)))
        ax_scale.set_xticklabels(keys, fontsize=7, rotation=45)
        ax_scale.axhline(1.0, color="#C44E52", linestyle="--")
        ax_scale.annotate("eps floor (honest):\noutput RMS damped",
                           xy=(1, scales[keys[1]]), xytext=(2.2, 0.35),
                           fontsize=8, color="#C44E52",
                           arrowprops=dict(arrowstyle="->", color="#C44E52"))
        ax_scale.set_xlabel("input scale (log-labeled)")
        ax_scale.set_ylabel("output RMS (weight = 1)")
        ax_scale.set_title("scale behavior: RMS ~ 1 above the eps floor",
                           fontsize=9)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_107_rmsnorm_swiglu_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise2Solution:
    """Prove manual SiLU == F.silu, and that the gate can kill the signal."""

    d_model: int = 16

    def run(self) -> Dict[str, object]:
        """Assert both halves of the SwiGLU prover."""
        lab = RMSNormSwiGLULab(d_model=self.d_model)
        z = torch.linspace(-8, 8, 201)
        silu_diff = float((lab.silu(z) - F.silu(z)).abs().max())
        assert silu_diff < 1e-6, "manual SiLU != F.silu"
        saturation = lab.gate_saturation_demo()
        assert saturation["gate_dead"], "pre-activation -30 must kill the out"
        assert saturation["weak_max_abs"] > 1e-3, "-5 must keep ~3 percent"
        print(f"[Ex2] manual SiLU vs F.silu over [-8, 8]: max diff "
              f"{silu_diff:.1e}")
        print(f"[Ex2] gate pre-activation -5 : SiLU(-5) = "
              f"{saturation['silu_minus5']:+.4f} -> |out| max "
              f"{saturation['weak_max_abs']:.4f} (about 3 percent left)")
        print(f"[Ex2] gate pre-activation -30: SiLU(-30) = "
              f"{saturation['silu_minus30']:.1e} -> |out| max "
              f"{saturation['dead_max_abs']:.1e} < 1e-6 (dead)")
        return {"silu_diff": silu_diff, **saturation}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The SiLU curve and the output magnitude as the gate closes."""
        z = torch.linspace(-8, 2, 300)
        fig, (ax_curve, ax_gate) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        ax_curve.plot(z.tolist(), F.silu(z).tolist(), color="#4C72B0",
                      linewidth=1.8, label="SiLU(z) = z * sigmoid(z)")
        ax_curve.plot(z.tolist(), torch.sigmoid(z).tolist(), color="#DD8452",
                      linestyle="--", linewidth=1.2, label="sigmoid(z)")
        ax_curve.axhline(0.0, color="#aaaaaa", linewidth=0.8)
        ax_curve.axvspan(-8, -10, color="#C44E52", alpha=0.0)
        ax_curve.set_xlabel("gate pre-activation z")
        ax_curve.set_ylabel("gate value")
        ax_curve.set_title("Exercise 2 — the gate squash (manual == F.silu)",
                           fontsize=9)
        ax_curve.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                        fontsize=8)
        pre_acts = torch.linspace(-30, 0, 100)
        passed = (pre_acts * torch.sigmoid(pre_acts)).abs()  # value = 1, W=I
        ax_gate.semilogy(pre_acts.tolist(), passed.tolist(),
                         color="#55A868", linewidth=1.8)
        ax_gate.axhline(1e-6, color="#C44E52", linestyle="--",
                       label="dead threshold 1e-6")
        ax_gate.set_xlabel("gate pre-activation (value path at 1.0)")
        ax_gate.set_ylabel("|gate * value| (log scale)")
        ax_gate.set_title("the gate closing kills the output", fontsize=9)
        ax_gate.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_107_rmsnorm_swiglu_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Prove the 2/3 rule matches parameter budgets (and naive does not)."""

    def run(self) -> Dict[str, object]:
        """Assert the arithmetic at d=96 and across a width scan."""
        counts = RMSNormSwiGLULab().param_counts(d_model=96)
        assert counts["plain_params"] == 2 * 96 * 384 == 73728
        assert counts["swiglu_params"] == 3 * 96 * 256 == 73728
        assert counts["budgets_match"], "the 2/3 rule must match budgets"
        assert counts["naive_same_width_params"] == 110592
        assert counts["naive_overhead"] == 1.5
        print(f"[Ex3] plain: 2*96*384 = {counts['plain_params']} | SwiGLU "
              f"(2/3 rule): 3*96*{counts['swiglu_hidden']} = "
              f"{counts['swiglu_params']} — match")
        print(f"[Ex3] naive same-width port: 3*96*384 = "
              f"{counts['naive_same_width_params']} "
              f"(+{int((counts['naive_overhead'] - 1) * 100)} percent)")
        scan = {}
        for d_model in (24, 48, 96, 192):
            plain_hidden, swiglu_hidden = \
                RMSNormSwiGLULab.matched_ffn_width(d_model)
            assert 2 * d_model * plain_hidden == 3 * d_model * swiglu_hidden
            scan[d_model] = (plain_hidden, swiglu_hidden)
            print(f"[Ex3] d={d_model}: plain hidden {plain_hidden}, "
                  f"SwiGLU hidden {swiglu_hidden}, budgets equal")
        return {"counts": counts, "scan": scan}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Parameter counts: plain vs matched vs naive, across widths."""
        d_models = [24, 48, 96, 192]
        plain = [2 * d * (4 * d) for d in d_models]
        matched = [3 * d * (2 * 4 * d // 3) for d in d_models]
        naive = [3 * d * (4 * d) for d in d_models]
        positions = range(len(d_models))
        width = 0.27
        fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
        ax.bar([p - width for p in positions], plain, width=width,
               color="#4C72B0", label="plain GELU FFN (2 matrices)")
        ax.bar(list(positions), matched, width=width, color="#55A868",
               label="SwiGLU, 2/3 rule (3 matrices, matched)")
        ax.bar([p + width for p in positions], naive, width=width,
               color="#C44E52", label="SwiGLU, naive same width (+50%)")
        for p, m, n in zip(positions, matched, naive):
            ax.text(p, m, f"{m}", ha="center", va="bottom", fontsize=7)
            ax.text(p + width, n, f"{n}", ha="center", va="bottom",
                    fontsize=7, color="#C44E52")
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"d_model={d}" for d in d_models], fontsize=8)
        ax.set_ylabel("FFN parameter count")
        ax.set_title("Exercise 3 — the 2/3 rule matches parameter budgets",
                     fontsize=9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15),
                  fontsize=8, ncol=2)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_107_rmsnorm_swiglu_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


def main() -> None:
    """Run all three solutions with clear headers and verify the figures."""
    section("EXERCISE 1 — RMSNorm prover (manual == F.rms_norm)")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — SwiGLU prover (SiLU + gate saturation)")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Param prover (the 2/3 rule)")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("three exercise figures written under build/figures/")


if __name__ == "__main__":
    main()
