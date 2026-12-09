"""
====================================================================
 Module Card 126 — Exercise Solutions: Mixed Precision training
 with bfloat16 (no scaler needed)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 126 (card_126_bfloat16_training_module.py). It imports the
core class BFloat16Lab plus SEED, FIGURES_DIR and section() from
the module — never duplicating the core implementation (DRY). Every
assertion below was verified empirically on this torch 2.15.0+cpu
build before it was written down; hardware speedup claims stay
narrated and are never measured.

Exercise 1 — Format prover: return the verified three-format facts
and assert bf16 max is within one part in 256 of fp32 max, the
epsilon contrast (bf16 eps == 8 * fp16 eps), and the 1e-30 story
(survives bf16, exactly 0.0 in fp16).

Exercise 2 — Round-trip prover: measure the worst-case relative
error of the fp32 -> bf16 -> fp32 round-trip on a fixed test vector
and assert it stays within the verified margin 2**-8.

Exercise 3 — Autocast prover: run a tiny training under bf16
autocast on CPU, assert the verified loss drop with margin, assert
the observed output dtypes (linear output bfloat16, loss float32),
and assert the parameters stay float32.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module: the toy
regression problem for the training exercise and the module's fixed
seven-value round-trip test vector. No dataset name, URL, or
license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card is a torch.amp autocast card)
- matplotlib >= 3.5 (one figure per exercise; Agg backend)
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the format facts, the test vector, and the toy problem come
  from BFloat16Lab via import; each solution verifies, it never
  re-implements.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Assert what is deterministic: every finfo constant, round-trip
  outcome, and loss drop below is deterministic under SEED=42 and
  is asserted; nothing stochastic is asserted anywhere.
- Honest labels: Ampere+ hardware throughput is a reported fact,
  narrated and never measured on this CPU-only build.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: asserts bf16 max (3.3895313892515355e+38) within
  one part in 256 of fp32 max (3.4028234663852886e+38) while fp16
  max is only 65504; asserts bf16 eps == 0.0078125 == 8 * fp16 eps;
  asserts 1e-30 survives the bf16 round-trip (about 9.98e-31,
  relative error within 2**-8) and is exactly 0.0 in fp16. Saves
  figures/fig_card_126_bfloat16_training_ex1.png.
- Exercise 2: asserts the worst observed relative error of the
  fixed seven-value vector is about 0.0026 and stays within the
  theoretical ceiling 2**-8 = 0.00390625, i.e. two to three
  significant decimal digits. Saves
  figures/fig_card_126_bfloat16_training_ex2.png.
- Exercise 3: asserts the bf16-autocast training loss drops from
  about 5.44 to below 0.05 (observed ~0.023 over 90 steps), the
  linear layer emits bfloat16 inside the region, the loss stays
  float32, and the parameters stay float32. Saves
  figures/fig_card_126_bfloat16_training_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_126_bfloat16_training_solutions.py

Saves figures/fig_card_126_bfloat16_training_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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
from card_126_bfloat16_training_module import (
    FIGURES_DIR,
    SEED,
    BFloat16Lab,
    section,
)


# ======================================================================
# EXERCISE 1 — FORMAT PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the three-format facts from torch.finfo: the range
    inheritance (bf16 keeps fp32's max within one part in 256), the
    epsilon contrast (bf16 is exactly eight times coarser than
    fp16), and the 1e-30 story that retires the GradScaler.
    """

    def run(self) -> Dict[str, object]:
        """Return and assert every verified format fact."""
        lab = BFloat16Lab()
        facts = lab.format_table()
        story = lab.range_story()
        payoff = lab.no_scaler_payoff()

        # Range: bf16 inherits fp32's exponent field.
        assert 0.99 < story["ratio"] < 1.0, "bf16 max must be near fp32 max"
        assert story["ratio_within_one_part_in_256"]
        assert facts["bf16"]["max"] == 3.3895313892515355e+38
        assert facts["fp32"]["max"] == 3.4028234663852886e+38
        assert facts["fp16"]["max"] == 65504.0, "fp16 max is only 65504"
        assert story["value_1e5_survives_bf16"] and story["value_1e5_inf_fp16"]

        # Precision: the epsilons, with the exact 8x contrast.
        assert facts["bf16"]["eps"] == 0.0078125
        assert facts["bf16"]["eps"] == 8.0 * facts["fp16"]["eps"]
        assert facts["fp32"]["eps"] == 1.1920928955078125e-07

        # The 1e-30 story: survives bf16, exactly 0.0 in fp16.
        assert payoff["tiny_survives_bf16"], "1e-30 must survive bf16"
        assert payoff["tiny_zero_in_fp16"], "1e-30 must be 0.0 in fp16"
        assert payoff["tiny_rel_err_bf16"] <= 2.0 ** -8

        print(f"[Ex1] bf16 max / fp32 max = {story['ratio']:.6f} "
              f"(within 1/256, asserted); fp16 max = "
              f"{facts['fp16']['max']:.0f}")
        print(f"       eps: bf16 {facts['bf16']['eps']:.7f} == 8 * fp16 "
              f"{facts['fp16']['eps']:.7f} (asserted); fp32 "
              f"{facts['fp32']['eps']:.2e}")
        print(f"       1e-30 -> bf16 {payoff['tiny_bf16']:.3e} (survives) | "
              f"-> fp16 {payoff['tiny_fp16']:.1f} (zero) — asserted")
        return {"facts": facts, "range": story, "payoff": payoff}

    def plot(self, result: Dict[str, object],
             save_to: Path = (FIGURES_DIR /
                              "fig_card_126_bfloat16_training_ex1.png")
             ) -> Path:
        """Draw the range-vs-precision comparison for the three formats."""
        facts: Dict[str, Dict[str, float]] = result["facts"]  # type: ignore
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        names = ["fp32", "bf16", "fp16"]
        positions = [0, 1, 2]
        maxima = [facts[n]["max"] for n in names]
        bars = ax.bar(positions, maxima, width=0.55, color="#1565c0")
        ax.set_yscale("log")
        ax.set_ylim(1e2, 1e41)
        ax.set_xticks(positions)
        ax.set_xticklabels(names)
        ax.set_ylabel("max value (log scale)")
        for pos, value in zip(positions, maxima):
            ax.text(pos, value * 2.0, f"{value:.3e}", ha="center",
                    fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        ax2 = ax.twinx()
        epsilons = [facts[n]["eps"] for n in names]
        ax2.plot(positions, epsilons, "o--", color="#ef6c00")
        ax2.set_yscale("log")
        ax2.set_ylim(1e-8, 1e0)
        ax2.set_ylabel("machine epsilon (log scale)", color="#ef6c00")
        ax2.tick_params(axis="y", labelcolor="#ef6c00")
        ax.set_title("Exercise 1 — range inherited, precision spent: "
                     "the three verified formats")
        fig.savefig(save_to, dpi=150)
        plt.close(fig)
        return save_to


# ======================================================================
# EXERCISE 2 — ROUND-TRIP PROVER
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Measure the fp32 -> bf16 -> fp32 round-trip error on the fixed
    test vector and assert it stays within the verified margin
    2**-8 (half of bf16's unit-in-the-last-place at 1.0).
    """

    def run(self) -> Dict[str, object]:
        """Compute and assert the worst-case round-trip error."""
        lab = BFloat16Lab()
        result = lab.round_trip_precision()

        assert result["within_ceiling"], "worst rel err must stay <= 2**-8"
        assert result["worst_rel_err"] <= 2.0 ** -8
        assert result["worst_rel_err"] > 1e-4, "error must be nonzero too"

        print(f"[Ex2] worst round-trip rel err {result['worst_rel_err']:.4f} "
              f"<= ceiling 2**-8 = {result['ceiling']:.6f} (asserted)")
        print("       per-value relative errors:")
        for original, round_tripped, rel in zip(result["original"],
                                                result["round_tripped"],
                                                result["rel_errors"]):
            print(f"         {original:>14.7g} -> {round_tripped:>14.7g} "
                  f"(rel {rel:.2e})")
        print("       i.e. two to three significant decimal digits kept")
        return result

    def plot(self, result: Dict[str, object],
             save_to: Path = (FIGURES_DIR /
                              "fig_card_126_bfloat16_training_ex2.png")
             ) -> Path:
        """Draw the per-value round-trip errors against the ceiling."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        values = range(len(result["rel_errors"]))  # type: ignore
        rels = result["rel_errors"]  # type: ignore
        ax.bar(values, rels, color="#1565c0", label="relative error")
        ax.axhline(result["ceiling"], color="#b71c1c", linestyle="--",
                   linewidth=1.4,
                   label="verified ceiling 2**-8 = 0.00390625")
        ax.axhline(result["worst_rel_err"], color="#ef6c00",
                   linestyle=":", linewidth=1.4,
                   label=f"worst observed {result['worst_rel_err']:.4f}")
        ax.set_xticks(list(values))
        labels = [f"{v:.1e}" for v in result["original"]]  # type: ignore
        ax.set_xticklabels(labels, rotation=30, fontsize=7.5)
        ax.set_xlabel("test-vector value (fp32)")
        ax.set_ylabel("relative error of the bf16 round-trip")
        ax.set_title("Exercise 2 — bf16 round-trip precision on the fixed "
                     "test vector")
        ax.grid(True, axis="y", alpha=0.3)
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24),
                  fontsize=8)
        fig.savefig(save_to, dpi=150)
        plt.close(fig)
        return save_to


# ======================================================================
# EXERCISE 3 — AUTOCAST PROVER
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Run a tiny training under bf16 autocast on CPU and assert the
    verified loss drop, the observed output dtypes, and that the
    parameters stay float32 (master weights).
    """

    steps: int = 90
    lr: float = 0.05

    def run(self) -> Dict[str, object]:
        """Train under bf16 autocast and assert every observation."""
        torch.manual_seed(SEED)
        net = torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
        )
        opt = torch.optim.SGD(net.parameters(), lr=self.lr)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(64, 8, generator=generator)
        y = x[:, :1] * 2.0 - 0.5
        history: List[float] = []
        observed: Dict[str, str] = {}
        for _ in range(self.steps):
            opt.zero_grad()
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                hidden = net[0](x)
                pred = net(x)
                observed["hidden_out"] = str(hidden.dtype).replace(
                    "torch.", "")
                loss = torch.nn.functional.mse_loss(pred, y)
                observed["loss"] = str(loss.dtype).replace("torch.", "")
            loss.backward()  # no scaler — the whole point of bf16
            opt.step()
            history.append(loss.item())
        observed["param"] = str(net[0].weight.dtype).replace("torch.", "")

        # Verified margins: observed final ~0.023; assert below 0.05.
        assert history[0] > 4.0, "expected the toy problem to start ~5.4"
        assert history[-1] < 0.05, "bf16 autocast must converge (0.023)"
        assert observed["hidden_out"] == "bfloat16", "linear emits bf16"
        assert observed["loss"] == "float32", "the loss stays fp32"
        assert observed["param"] == "float32", "master weights stay fp32"

        print(f"[Ex3] bf16 autocast training: loss {history[0]:.4f} -> "
              f"{history[-1]:.4f} over {self.steps} steps (asserted < 0.05), "
              f"no scaler anywhere")
        print(f"       observed dtypes: hidden {observed['hidden_out']}, "
              f"loss {observed['loss']}, params {observed['param']} "
              "(all asserted)")
        return {"first": history[0], "final": history[-1],
                "history": history, "observed": observed}

    def plot(self, result: Dict[str, object],
             save_to: Path = (FIGURES_DIR /
                              "fig_card_126_bfloat16_training_ex3.png")
             ) -> Path:
        """Draw the training curve plus the observed dtype map."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        history = result["history"]  # type: ignore
        observed = result["observed"]  # type: ignore
        ax.plot(range(1, len(history) + 1), history, color="#2e7d32",
                linewidth=1.8)
        ax.set_yscale("log")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("training loss (log scale)")
        ax.grid(True, which="both", alpha=0.3)
        ax.text(0.03, 0.96,
                f"observed dtypes (asserted):\n"
                f"  linear out -> {observed['hidden_out']}\n"
                f"  loss -> {observed['loss']}\n"
                f"  params -> {observed['param']}",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round", facecolor="#f1f8e9"))
        ax.set_title("Exercise 3 — bf16 autocast training on CPU, "
                     "no GradScaler")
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
    result1 = ex1.run()
    path1 = ex1.plot(result1)
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — ROUND-TRIP PROVER")
    ex2 = Exercise2Solution()
    result2 = ex2.run()
    path2 = ex2.plot(result2)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — AUTOCAST PROVER")
    ex3 = Exercise3Solution()
    result3 = ex3.run()
    path3 = ex3.plot(result3)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_126_bfloat16_training_ex1.png, _ex2.png, "
          "_ex3.png written — all exercise self-checks passed")


if __name__ == "__main__":
    main()
