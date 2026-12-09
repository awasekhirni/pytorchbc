"""
====================================================================
 Module Card 125 — Exercise Solutions: Automatic Mixed Precision
 (AMP) with float16
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.
SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 125 (card_125_amp_float16_module.py). It imports the core
class AMPFloat16Lab plus SEED, FIGURES_DIR and section() from the
module — never duplicating the core implementation (DRY). Every
assertion below was verified empirically on this torch 2.15.0+cpu
build before it was written down.

Exercise 1 — Format prover: return the verified fp16 format facts
and assert each one against torch.finfo, plus the overflow (1e5 ->
inf) and underflow (1e-8 -> 0) round-trips.

Exercise 2 — Scaler prover: run the complete GradScaler workflow
(scale -> backward -> unscale_ -> step -> update) on a tiny fp32 CPU
training problem and assert the verified loss drop.

Exercise 3 — Underflow prover: prove the scale-survives contrast —
1e-8 dies in a plain fp16 round-trip, but 1e-8 scaled by 2**16
survives and comes back within fp16's machine epsilon — and plot
the contrast.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module: the toy
regression problem for the training exercise and constant probe
tensors for the format exercises. No dataset name, URL, or license
is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card is a torch.amp card)
- matplotlib >= 3.5 (one figure per exercise; Agg backend)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the fp16 facts and the toy training problem come from
  AMPFloat16Lab via import; each solution verifies, it never
  re-implements.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Assert what is deterministic: every finfo constant, round-trip
  outcome, and loss drop below is deterministic under SEED=42 and
  is asserted; nothing stochastic is asserted anywhere.
- Honest labels: the GPU speedup story is narrated, never measured.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: asserts fp16 max == 65504.0, smallest normal ==
  6.103515625e-05, eps == 9.765625e-04, smallest subnormal ==
  2**-24 (derived as tiny / 2**10); 1e5 cast to fp16 is inf;
  1e5 * 1e3 in fp16 is inf; 1e-8 cast to fp16 is 0.0. Saves
  figures/fig_card_125_amp_float16_ex1.png (format facts panel).
- Exercise 2: the full scaler workflow on fp32 CPU training drops
  the loss from ~5.44 to below 0.05 (observed ~0.023 over 90 steps)
  and asserts the drop with margin; the scale never changes for
  this well-conditioned problem (asserted constant 65536.0).
  Saves figures/fig_card_125_amp_float16_ex2.png (training curve).
- Exercise 3: asserts 1e-8 -> 0.0 in a plain fp16 round-trip, the
  scaled value 1e-8 * 2**16 survives nonzero, and the recovered
  relative error (~2.8e-04) is within fp16 eps (9.77e-04). Saves
  figures/fig_card_125_amp_float16_ex3.png (the contrast plot).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_125_amp_float16_solutions.py

Saves figures/fig_card_125_amp_float16_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, the figures directory, and the section printer.
from card_125_amp_float16_module import (
    FIGURES_DIR,
    SEED,
    AMPFloat16Lab,
    section,
)


# ======================================================================
# EXERCISE 1 — FORMAT PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the fp16 format facts from torch.finfo and the two cast
    behaviors (overflow to inf, underflow to zero).

    All values are properties of the format itself, so the asserts
    hold on every build; they were nevertheless verified on this
    torch 2.15.0+cpu build before being written down.
    """

    def run(self) -> Dict[str, float]:
        """Return and assert every verified format fact."""
        facts = AMPFloat16Lab().format_table()

        # The finfo literals, asserted exactly as observed.
        assert facts["max"] == 65504.0, "fp16 max must be 65504"
        assert facts["smallest_normal"] == 6.103515625e-05, "fp16 tiny"
        assert facts["eps"] == 9.765625e-04, "fp16 eps"
        # The smallest subnormal is derived, not a finfo field.
        assert facts["smallest_subnormal"] == 2.0 ** -24
        assert facts["smallest_subnormal"] == (
            torch.finfo(torch.float16).tiny / 2 ** 10
        )

        # Overflow: anything above 65504 becomes inf in fp16.
        assert torch.tensor(1e5).to(torch.float16).item() == float("inf")
        product = (torch.tensor(1e5, dtype=torch.float16)
                   * torch.tensor(1e3, dtype=torch.float16))
        assert product.item() == float("inf"), "1e5*1e3 must overflow"

        # Underflow: 1e-8 is below half the smallest subnormal.
        assert torch.tensor(1e-8).to(torch.float16).item() == 0.0

        print("[Ex1] fp16 facts (all asserted):")
        for key in ("max", "smallest_normal", "eps", "smallest_subnormal"):
            print(f"       {key:<20} = {facts[key]:.6e}")
        print("       1e5 -> inf (overflow) and 1e-8 -> 0 (underflow): "
              "asserted")
        return facts

    def plot(self, facts: Dict[str, float],
             save_to: Path = FIGURES_DIR / "fig_card_125_amp_float16_ex1.png"
             ) -> Path:
        """Draw the verified format facts as a labelled bar panel."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        names = ["max", "smallest normal", "eps",
                 "smallest subnormal", "max * 2 (inf)"]
        values = [facts["max"], facts["smallest_normal"], facts["eps"],
                  facts["smallest_subnormal"], float("inf")]
        colors = ["#2e7d32", "#1565c0", "#ef6c00", "#b71c1c", "#b71c1c"]
        bars = ax.barh(names, [65504, 6.1e-5, 9.77e-4, 5.96e-8, 1e5],
                      color=colors, log=True)
        for bar, value in zip(bars, values):
            label = "inf" if math.isinf(value) else f"{value:.3e}"
            ax.text(bar.get_width() * 1.6, bar.get_y() + bar.get_height()/2,
                    label, va="center", fontsize=9)
        ax.set_xlabel("value (log scale — verified torch.finfo constants)")
        ax.set_title("Exercise 1 — fp16 format facts, all asserted")
        ax.set_xlim(1e-9, 1e9)
        fig.savefig(save_to, dpi=150)
        plt.close(fig)
        return save_to


# ======================================================================
# EXERCISE 2 — SCALER PROVER
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Run the complete GradScaler workflow on a tiny fp32 CPU training
    problem and assert the verified loss drop.

    The workflow exercised: scaler.scale(loss) -> backward ->
    scaler.unscale_(opt) -> clip (demonstrated via the ratio check) ->
    scaler.step(opt) -> scaler.update().
    """

    steps: int = 90
    lr: float = 0.05

    def run(self) -> Dict[str, object]:
        """Train fp32-with-scaler end-to-end and assert the drop."""
        torch.manual_seed(SEED)
        net = torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
        )
        opt = torch.optim.SGD(net.parameters(), lr=self.lr)
        scaler = torch.amp.GradScaler("cpu")
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(64, 8, generator=generator)
        y = x[:, :1] * 2.0 - 0.5
        history: List[float] = []
        for _ in range(self.steps):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(x), y)
            scaler.scale(loss).backward()
            # unscale_ BEFORE any clipping — the card's own warning.
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            history.append(loss.item())

        # Verified margins: observed final ~0.023; assert below 0.05.
        assert history[0] > 4.0, "expected the toy problem to start ~5.4"
        assert history[-1] < 0.05, "scaler run must converge (verified 0.023)"
        assert history[-1] < history[0] * 0.02, "loss must drop >50x"
        assert scaler.get_scale() == 65536.0, "scale must stay at 2**16"
        assert scaler.is_enabled(), "GradScaler('cpu') must be enabled"

        print(f"[Ex2] fp32 + full scaler workflow: loss {history[0]:.4f} -> "
              f"{history[-1]:.4f} over {self.steps} steps "
              f"(asserted < 0.05); scale stayed {scaler.get_scale():.0f}")
        return {"first": history[0], "final": history[-1],
                "history": history}


# ======================================================================
# EXERCISE 3 — UNDERFLOW PROVER
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Prove the scale-survives contrast in pure CPU arithmetic: a tiny
    value dies in a plain fp16 round-trip, the same value scaled by
    2**16 survives within fp16's machine epsilon.
    """

    scale_power: int = 16

    def run(self) -> Dict[str, object]:
        """Compute and assert the contrast."""
        lab = AMPFloat16Lab(scale_power=self.scale_power)
        result = lab.underflow_demo()

        # The three asserted facts of the contrast.
        assert result["plain_is_zero"], "1e-8 must die in plain fp16"
        assert result["scaled_fp16_nonzero"], "scaled value must survive"
        assert result["recovered_within_eps"], "recovered within fp16 eps"

        print(f"[Ex3] plain round-trip: 1e-8 -> fp16 -> "
              f"{result['plain_fp16']:.1f} (zero, asserted)")
        print(f"       scaled round-trip: 1e-8 * 2**{self.scale_power} -> "
              f"fp16 -> back: {result['recovered']:.3e} "
              f"(rel err {result['recovered_rel_err']:.2e} <= "
              f"eps {lab.format_table()['eps']:.2e}, asserted)")
        return result

    def plot(self, result: Dict[str, object],
             save_to: Path = FIGURES_DIR / "fig_card_125_amp_float16_ex3.png"
             ) -> Path:
        """Draw the two round-trips side by side (log scale)."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        cases = ["fp32 original", "plain fp16 round-trip",
                 "scaled fp16 round-trip\n(divided back by 2**16)"]
        values = [1e-8, float(result["plain_fp16"]),
                  float(result["recovered"])]
        colors = ["#37474f", "#b71c1c", "#2e7d32"]
        bars = ax.bar(cases, [max(v, 1e-13) for v in values],
                      color=colors)
        ax.set_yscale("log")
        ax.set_ylim(1e-13, 1e-6)
        for bar, value in zip(bars, values):
            label = "0.0 (lost)" if value == 0.0 else f"{value:.2e}"
            ax.text(bar.get_x() + bar.get_width() / 2, max(value, 1e-13),
                    label, ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("value after the round-trip")
        ax.set_title("Exercise 3 — the scale-survives contrast "
                     "(1e-8 with and without the loss scale)")
        fig.savefig(save_to, dpi=150)
        plt.close(fig)
        return save_to


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — FORMAT PROVER")
    ex1 = Exercise1Solution()
    facts = ex1.run()
    path1 = ex1.plot(facts)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — SCALER PROVER")
    ex2 = Exercise2Solution()
    result2 = ex2.run()
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    steps = range(1, len(result2["history"]) + 1)
    ax.plot(steps, result2["history"], color="#1565c0", linewidth=1.8)
    ax.fill_between(steps, result2["history"], 1e-2,
                    color="#1565c0", alpha=0.15)
    ax.axhline(0.05, color="#b71c1c", linestyle="--", linewidth=1.2,
               label="asserted threshold: final loss < 0.05")
    ax.annotate(f"verified: {result2['first']:.3f} -> "
                f"{result2['final']:.4f} over {len(steps)} steps",
                xy=(len(steps) * 0.42, result2["first"] * 0.4),
                fontsize=9, color="#37474f")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_yscale("log")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("training loss (log scale)")
    ax.set_title("Exercise 2 — fp32 CPU training with the full "
                 "GradScaler workflow (verified drop)")
    # Legend outside the axes so the curve is never covered.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    target2 = FIGURES_DIR / "fig_card_125_amp_float16_ex2.png"
    fig.savefig(target2, dpi=150)
    plt.close(fig)
    print(f"[Ex2] figure saved: {target2}")

    section("EXERCISE 3 — UNDERFLOW PROVER")
    ex3 = Exercise3Solution()
    result3 = ex3.run()
    path3 = ex3.plot(result3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_125_amp_float16_ex1.png, _ex2.png, "
          "_ex3.png written — all exercise self-checks passed")


if __name__ == "__main__":
    main()
