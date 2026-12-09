"""
====================================================================
 Module Card 04 — Exercise Solutions: Generate random uniform and
 normal tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 04 (card_04_random_uniform_normal_module.py). It imports the
core class RandomTensorFactory, SEED, FIGURES_DIR and section() from
the module — never copy-pasting them — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Seeded Monte Carlo pi estimate: estimate pi from seeded
uniform samples at sizes 10^2 to 10^6, plot the convergence against
the one-over-root-n reference and assert the 10^6 estimate is within
0.01 of pi.

Exercise 2 — Dropout-mask simulator: generate masks with
rand((n,)) < p for several probabilities and compare the empirical
drop rates to p.

Exercise 3 — Law of large numbers: compute the standard deviation of
the sample mean across repetitions for both distributions over
several sample sizes and plot it against n on log-log axes.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed — the card's input is a shape tuple plus a seeded generator.
All samples are self-generated (CC0) from torch's generator with the
fixed SEED = 42 imported from the module: quarter-circle point
clouds at five sample sizes, Bernoulli masks at four probabilities,
and two hundred repeated sample means per size and distribution for
the law-of-large-numbers spread. No dataset name, URL or license is
claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- numpy >= 1.24 — log-log slope fitting and array math in the
  convergence analysis (polyfit on log10 axes).
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: RandomTensorFactory, SEED, FIGURES_DIR and section() come
  from the module via import; every exercise rolls dice through the
  factory's validated methods instead of calling torch directly.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration (sizes, probabilities,
  repetition counts).
- Fresh factories, fixed seeds: each measurement constructs its own
  RandomTensorFactory(seed=SEED) so every stream — and therefore
  every asserted number — is reproducible run after run.
- Determinism where possible, honest labels where not: estimates,
  rates and slopes are asserted against stated tolerance bands; the
  figures label the statistical nature of what is drawn.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints one pi estimate per sample size with its
  absolute error; the 10^6 estimate is within 0.01 of pi — asserted
  (with this seed it lands around 3.1421); saves
  figures/fig_card_04_random_uniform_normal_ex1.png, a log-scale
  convergence plot with the one-over-root-n reference.
- Exercise 2: prints the empirical drop rate for each probability in
  (0.1, 0.25, 0.5, 0.75) at 100,000 draws; every rate is within 0.01
  of its probability — asserted — and
  figures/fig_card_04_random_uniform_normal_ex2.png shows the rates
  against the requested probabilities with tolerance bands.
- Exercise 3: prints the spread of the sample mean at sizes 10 to
  10^4 for both distributions; each fitted log-log slope is within
  (-0.60, -0.40) — asserted, theory is -0.5 — and
  figures/fig_card_04_random_uniform_normal_ex3.png plots the
  spreads against the theoretical one-over-root-n lines.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_04_random_uniform_normal_solutions.py

Saves figures/fig_card_04_random_uniform_normal_ex1.png,
figures/fig_card_04_random_uniform_normal_ex2.png and
figures/fig_card_04_random_uniform_normal_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import numpy as np
import torch

# The module file stays the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating (DRY).
from card_04_random_uniform_normal_module import (
    FIGURES_DIR,
    SEED,
    RandomTensorFactory,
    section,
)


# ======================================================================
# EXERCISE 1 — Seeded Monte Carlo pi estimate
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Estimates pi by dropping seeded uniform points into the unit
    square and counting the fraction that lands inside the quarter
    circle.

    Attributes
    ----------
    sizes : tuple of int
        Sample counts spanning four decades; 10^6 keeps the whole
        exercise seconds-fast on CPU.
    tolerance : float
        The stated tolerance for the 10^6 estimate — the exercise's
        pre-declared pass/fail line.
    """

    sizes: Tuple[int, ...] = (10**2, 10**3, 10**4, 10**5, 10**6)
    tolerance: float = 0.01

    def estimate(self, n: int) -> float:
        """One seeded pi estimate from n points (fresh stream per n)."""
        factory = RandomTensorFactory(seed=SEED)
        points = factory.uniform((n, 2))  # [0,1) x [0,1)
        inside = (points**2).sum(dim=1) <= 1.0
        return 4.0 * inside.float().mean().item()

    def run(self) -> List[float]:
        """Estimate at every size, print the table, assert the tolerance."""
        estimates = []
        print(f"[Ex1] {'samples':>10} {'pi estimate':>12} {'error':>10}")
        for n in self.sizes:
            est = self.estimate(n)
            estimates.append(est)
            print(f"[Ex1] {n:>10,} {est:>12.5f} "
                  f"{abs(est - math.pi):>10.5f}")
        best = estimates[-1]
        assert abs(best - math.pi) < self.tolerance, (
            f"pi estimate at 10^6 samples ({best:.5f}) is outside the "
            f"stated tolerance {self.tolerance}")
        print(f"[Ex1] tolerance met: |{best:.5f} - pi| = "
              f"{abs(best - math.pi):.5f} < {self.tolerance}")
        return estimates

    def plot(self, estimates: List[float],
             save_to: Optional[Path] = None) -> Path:
        """Convergence plot: absolute error vs sample size, log axes."""
        errors = [abs(est - math.pi) for est in estimates]
        sizes = list(self.sizes)
        # Reference line: the Monte Carlo error shrinks like
        # constant / sqrt(n); anchor the constant at the first point.
        reference = [errors[0] * math.sqrt(sizes[0] / n) for n in sizes]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.plot(sizes, errors, marker="o", color="#1f77b4",
                label="seeded estimate error")
        ax.plot(sizes, reference, linestyle="--", color="#b71c1c",
                label="one-over-root-n reference")
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Gridlines: log-log convergence is hard to read — and to
        # verify — without decade guides.
        ax.grid(True, which="major", alpha=0.4)
        ax.grid(True, which="minor", alpha=0.15)
        ax.set_xlabel("samples (log scale)")
        ax.set_ylabel("|estimate - pi| (log scale)")
        ax.set_title("Exercise 1 — Monte Carlo pi convergence (seed fixed)")
        # Legend outside the axes: the data lines stay visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_04_random_uniform_normal_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Dropout-mask simulator
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Generates dropout masks with rand((n,)) < p and audits the
    empirical drop rates against the requested probabilities.

    Attributes
    ----------
    probabilities : tuple of float
        Requested drop probabilities.
    n_draws : int
        Mask elements per probability; 100,000 puts the expected gap
        between empirical and requested rate far inside the 0.01
        tolerance.
    tolerance : float
        The stated tolerance for every rate — asserted, never waved
        through.
    """

    probabilities: Tuple[float, ...] = (0.1, 0.25, 0.5, 0.75)
    n_draws: int = 100_000
    tolerance: float = 0.01

    def run(self) -> Dict[float, float]:
        """Measure the drop rate per probability and assert the band."""
        rates: Dict[float, float] = {}
        print(f"[Ex2] {'p':>6} {'empirical rate':>15} {'gap':>10}")
        for p in self.probabilities:
            factory = RandomTensorFactory(seed=SEED)
            mask = factory.uniform((self.n_draws,)) < p
            rate = mask.float().mean().item()
            rates[p] = rate
            gap = abs(rate - p)
            print(f"[Ex2] {p:>6.2f} {rate:>15.5f} {gap:>10.5f}")
            assert gap < self.tolerance, (
                f"drop rate for p={p} is {rate:.5f}, outside the stated "
                f"tolerance {self.tolerance}")
        print(f"[Ex2] every gap < {self.tolerance} — asserted")
        return rates

    def plot(self, rates: Dict[float, float],
             save_to: Optional[Path] = None) -> Path:
        """Empirical rates vs requested probabilities with tolerance bands."""
        probs = list(rates)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        bars = ax.bar([str(p) for p in probs], [rates[p] for p in probs],
                      width=0.5, color="#7e57c2",
                      label="empirical drop rate")
        # Theory: the requested probability itself, with the stated
        # tolerance band drawn as error bars.
        ax.errorbar([str(p) for p in probs], probs,
                    yerr=self.tolerance, fmt="D", markersize=8,
                    color="#b71c1c", capsize=6, linewidth=1.8,
                    label="requested p +/- 0.01 tolerance band")
        ax.set_xlabel("requested drop probability p")
        ax.set_ylabel("empirical drop rate (100,000 draws)")
        ax.set_title("Exercise 2 — dropout-mask audit")
        # Legend outside the axes: the bars stay fully visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_04_random_uniform_normal_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Law of large numbers
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Measures how the spread of the sample mean shrinks with the
    sample size, for both distributions, and fits the log-log slope.

    Attributes
    ----------
    sizes : tuple of int
        Sample sizes spanning three decades.
    repetitions : int
        Sample means collected per size; 200 gives a stable spread
        while staying seconds-fast.
    slope_band : tuple of float
        The stated acceptance band for the fitted slope; the theory
        value is exactly -0.5.
    """

    sizes: Tuple[int, ...] = (10, 100, 1000, 10000)
    repetitions: int = 200
    slope_band: Tuple[float, float] = (-0.60, -0.40)

    def spreads(self, distribution: str) -> List[float]:
        """
        Standard deviation of the sample mean at each size, for
        'uniform' or 'normal', from one seeded stream.
        """
        factory = RandomTensorFactory(seed=SEED)
        sampler = (factory.uniform if distribution == "uniform"
                   else factory.normal)
        result: List[float] = []
        for n in self.sizes:
            means = [sampler((n,)).mean().item()
                     for _ in range(self.repetitions)]
            result.append(float(np.std(means)))
        return result

    def run(self) -> Dict[str, float]:
        """Measure both distributions, fit slopes, assert the band."""
        slopes: Dict[str, float] = {}
        log_sizes = np.log10(list(self.sizes))
        for distribution in ("uniform", "normal"):
            spread = self.spreads(distribution)
            slope = float(np.polyfit(log_sizes, np.log10(spread), 1)[0])
            slopes[distribution] = slope
            print(f"[Ex3] {distribution:<8} spreads: "
                  f"{[f'{s:.5f}' for s in spread]}")
            print(f"[Ex3] {distribution:<8} fitted log-log slope: "
                  f"{slope:.4f} (theory -0.5)")
            low, high = self.slope_band
            assert low < slope < high, (
                f"{distribution} slope {slope:.4f} is outside the stated "
                f"band ({low}, {high})")
        print(f"[Ex3] both slopes inside {self.slope_band} — asserted")
        return slopes

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Log-log spread vs size with theoretical reference lines."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        theoretical = {
            # Spread of a sample mean: sigma / sqrt(n).
            "uniform": lambda n: (1.0 / math.sqrt(12.0)) / math.sqrt(n),
            "normal": lambda n: 1.0 / math.sqrt(n),
        }
        colors = {"uniform": "#1f77b4", "normal": "#ef6c00"}
        for distribution in ("uniform", "normal"):
            spread = self.spreads(distribution)
            ax.plot(self.sizes, spread, marker="o",
                    color=colors[distribution],
                    label=f"{distribution} (measured)")
            ref = [theoretical[distribution](n) for n in self.sizes]
            ax.plot(self.sizes, ref, linestyle="--",
                    color=colors[distribution], alpha=0.6,
                    label=f"{distribution} (theory 1/sqrt(n))")
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Gridlines: the -0.5 slope claim is checked against the
        # guides, not against memory.
        ax.grid(True, which="major", alpha=0.4)
        ax.grid(True, which="minor", alpha=0.15)
        ax.set_xlabel("sample size n (log scale)")
        ax.set_ylabel("std of the sample mean (log scale)")
        ax.set_title("Exercise 3 — law of large numbers (slope ~ -0.5)")
        # Legend outside the axes: the data lines stay visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_04_random_uniform_normal_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Seeded Monte Carlo pi estimate")
    ex1 = Exercise1Solution()
    estimates = ex1.run()
    fig1 = ex1.plot(estimates)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Dropout-mask simulator")
    ex2 = Exercise2Solution()
    rates = ex2.run()
    fig2 = ex2.plot(rates)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Law of large numbers")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_04_random_uniform_normal_ex1.png + "
          "fig_card_04_random_uniform_normal_ex2.png + "
          "fig_card_04_random_uniform_normal_ex3.png written")


if __name__ == "__main__":
    main()
