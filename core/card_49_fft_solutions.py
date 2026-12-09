"""
====================================================================
 Module Card 49 — Exercise Solutions: Fast Fourier Transform (FFT)
 basics
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 49 (card_49_fft_module.py). It imports the core class
FFTEngine, SEED, FIGURES_DIR and section() from the module — never
copy-pasting the core implementation — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Round-trip prover: assert allclose(ifft(fft(x)).real,
x) for the lengths 8, 16, 97 and 1.

Exercise 2 — Tone detector: build x = sin(2*pi*f*t/n) with a known
integer-period f and assert argmax(|fft(x)|[:n//2]) == f; then do a
two-tone version and assert the top-2 magnitude bins are exactly the
two injected frequencies.

Exercise 3 — Slow-DFT prover: implement dft_bin(x, k) with an
explicit loop over t computing x[t] * exp(-2*pi*i*k*t/n), and assert
allclose to fft(x)[k] for k = 0, 1 and n//2.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every signal is self-generated synthetic data (CC0 — no
license restrictions): exact integer-period sinusoids built with
torch.arange and math constants, plus one seeded random signal built
from SEED = 42 imported from the module, identical on every run. No
dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a torch.fft card; the fast transform is
  the ground truth each exercise proves against.
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Standard library otherwise: cmath, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the tone recipe and the manual-bin recipe are reused from
  FFTEngine where the exercise allows; the local helpers exist only
  because the exercise asks to write them, and each is proven
  against the module's own wrappers.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism: every assertion is deterministic (float64 with
  explicit tolerances); the seeded battery is identical every run.
- Honesty at the corners: the degenerate length 1 is part of the
  asserted round-trip battery, and the tone detector keeps the
  integer-period discipline the module documents.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: round trips pass for lengths 8, 16, 97 and 1 with
  worst-case error below 1e-12 (printed, deterministic); saves
  figures/fig_card_49_fft_ex1.png, non-blank.
- Exercise 2: the integer-period tone's argmax bin equals f for a
  battery of f values, and the two-tone top-2 bins equal the two
  injected frequencies exactly; saves
  figures/fig_card_49_fft_ex2.png, non-blank.
- Exercise 3: the slow-DFT loop equals fft(x)[k] for k = 0, 1 and
  n//2 (allclose, atol=1e-8), and the exercise's own bin-0 shortcut
  (the plain sum) agrees too; saves
  figures/fig_card_49_fft_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_49_fft_solutions.py

Saves figures/fig_card_49_fft_ex1.png, _ex2.png and _ex3.png (Agg
backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import cmath
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating.
from card_49_fft_module import (
    FIGURES_DIR,
    SEED,
    FFTEngine,
    TWO_PI,
    section,
)


# ======================================================================
# EXERCISE 1 — Round-trip prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: ifft(fft(x)) == x, proven on the corners."""

    lengths: Tuple[int, ...] = (8, 16, 97, 1)

    def run(self) -> float:
        """
        Assert the round trip for every length in the battery,
        including the degenerate 1 and the prime 97; return the
        worst-case error (deterministic).
        """
        engine = FFTEngine()
        worst = 0.0
        for length in self.lengths:
            x = torch.arange(length, dtype=torch.float64) / (length + 1.0)
            rebuilt = engine.inverse(engine.forward(x)).real
            assert rebuilt.shape == x.shape, length
            assert torch.allclose(rebuilt, x, atol=1e-10), length
            error = float((rebuilt - x).abs().max())
            worst = max(worst, error)
            print(f"[Ex1] n={length:<3} round-trip max error {error:.2e}")
        assert worst < 1e-12
        return worst

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Original vs rebuilt for the prime length 97, plus errors."""
        engine = FFTEngine()
        x = torch.arange(97, dtype=torch.float64) / 98.0
        rebuilt = engine.inverse(engine.forward(x)).real
        errors = (rebuilt - x).abs()
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        axes[0].plot(range(97), x.tolist(), "o", markersize=4,
                     color="#37474f", label="original x")
        axes[0].plot(range(97), rebuilt.tolist(), "-", linewidth=1.2,
                     color="#ef6c00", label="ifft(fft(x))")
        axes[0].set_title("Exercise 1 — round trip, prime n=97", fontsize=10)
        axes[0].set_xlabel("sample index t", fontsize=9)
        axes[0].set_ylabel("value", fontsize=9)
        axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                       fontsize=8)
        axes[1].plot(range(97), errors.tolist(), "-", color="#c62828")
        axes[1].set_title(f"|ifft(fft(x)) - x| (max {errors.max():.1e})",
                          fontsize=10)
        axes[1].set_xlabel("sample index t", fontsize=9)
        axes[1].set_ylabel("absolute error", fontsize=9)
        for ax in axes:
            ax.grid(True, alpha=0.3)
        target = save_to if save_to else FIGURES_DIR / "fig_card_49_fft_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Tone detector (single tone + two tones)
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: name the notes that went in."""

    n: int = 128
    tones: Tuple[int, ...] = (5, 12, 31, 63)  # all integer periods < n//2

    @staticmethod
    def make_tone(f: int, n: int) -> torch.Tensor:
        """The exercise's local tone: sin(2*pi*f*t/n), f whole cycles."""
        t = torch.arange(n, dtype=torch.float64)
        return torch.sin(TWO_PI * f * t / n)

    def run(self) -> Tuple[int, List[int]]:
        """
        Single tones: argmax of the half-spectrum == f. Two tones:
        the top-2 bins are exactly the injected pair. Returns the
        last two-tone pair for the caller.
        """
        engine = FFTEngine()
        n = self.n
        for f in self.tones:
            x = self.make_tone(f, n)
            half = engine.magnitude(engine.forward(x))[: n // 2]
            peak = int(torch.argmax(half))
            assert peak == f, (f, peak)
            print(f"[Ex2] single tone f={f:<3} -> argmax bin {peak}")
        f1, f2 = 15, 40
        chord = self.make_tone(f1, n) + 0.5 * self.make_tone(f2, n)
        half = engine.magnitude(engine.forward(chord))[: n // 2]
        top2 = sorted(torch.topk(half, 2).indices.tolist())
        assert top2 == [f1, f2], top2
        print(f"[Ex2] two-tone ({f1}, {f2}) -> top-2 bins {top2}")
        return f1, f2

    def plot(self, f1: int, f2: int, save_to: Optional[Path] = None) -> Path:
        """The two-tone signal and its spectrum with both peaks marked."""
        engine = FFTEngine()
        n = self.n
        chord = self.make_tone(f1, n) + 0.5 * self.make_tone(f2, n)
        mags = engine.magnitude(engine.forward(chord))[: n // 2]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        axes[0].plot(range(n), chord.tolist(), color="#1565c0",
                     linewidth=0.9)
        axes[0].set_title(
            f"Exercise 2 — two-tone signal (f1={f1}, f2={f2})", fontsize=10,
        )
        axes[0].set_xlabel("sample index t", fontsize=9)
        axes[0].set_ylabel("amplitude", fontsize=9)
        axes[1].plot(range(len(mags)), mags.tolist(), color="#2e7d32",
                     linewidth=1.2)
        axes[1].plot([f1, f2], [mags[f1].item(), mags[f2].item()], "v",
                     color="#c62828", markersize=9, label="top-2 bins")
        axes[1].set_title("half-spectrum: two peaks, two injected tones",
                          fontsize=10)
        axes[1].set_xlabel("frequency bin k", fontsize=9)
        axes[1].set_ylabel("|X[k]|", fontsize=9)
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                       fontsize=8)
        for ax in axes:
            ax.grid(True, alpha=0.3)
        target = save_to if save_to else FIGURES_DIR / "fig_card_49_fft_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Slow-DFT prover (one bin, by hand)
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: the rotating-arrows sum, by hand."""

    n: int = 128

    @staticmethod
    def dft_bin(x: torch.Tensor, k: int) -> torch.Tensor:
        """
        The exercise's local slow DFT for one bin: an explicit loop
        over t accumulating x[t] * exp(-2*pi*i*k*t/n). cmath.exp
        returns a Python complex, which promotes cleanly.
        """
        n = x.shape[-1]
        if isinstance(k, bool) or not isinstance(k, int) or k < 0 or k >= n:
            raise ValueError(f"k must be an int in [0, {n}), got {k!r}")
        total = 0.0 + 0.0j
        for t in range(n):
            total = total + x[..., t].item() * cmath.exp(
                -2j * math.pi * k * t / n
            )
        # Python-complex default would be complex64; the signal is
        # float64, so build the complex128 result explicitly.
        return torch.tensor(total, dtype=torch.complex128)

    def run(self) -> List[float]:
        """
        Assert the slow bin equals fft(x)[k] for k = 0, 1, n//2, plus
        the honest bin-0 shortcut (the plain sum). Returns the
        absolute differences for inspection.
        """
        engine = FFTEngine()
        n = self.n
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(n, generator=generator, dtype=torch.float64)
        fast = engine.forward(x)
        diffs: List[float] = []
        for k in (0, 1, n // 2):
            slow = self.dft_bin(x, k)
            diff = float((slow - fast[k]).abs().max())
            assert torch.allclose(slow, fast[k], atol=1e-8), k
            diffs.append(diff)
            print(f"[Ex3] k={k:<4} slow {slow.real.item():9.4f}"
                  f"{slow.imag.item():+9.4f}j vs fft "
                  f"{fast[k].real.item():9.4f}{fast[k].imag.item():+9.4f}j "
                  f"(diff {diff:.1e})")
        # Bin 0 has an honest shortcut: every arrow has angle zero,
        # so X[0] is exactly the plain sum of the samples.
        plain_sum = torch.tensor(complex(float(x.sum()), 0.0),
                                 dtype=torch.complex128)
        assert torch.allclose(plain_sum, fast[0], atol=1e-8)
        print("[Ex3] bonus: X[0] == plain sum of samples (all arrows "
              "at angle 0)")
        return diffs

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The rotating arrows of one bin, and the partial sums growing."""
        engine = FFTEngine()
        n = self.n
        x = engine.tone(3, n)
        k = 3
        # Walk the partial sums so the arrows can be drawn tip-to-tail.
        points = [0.0 + 0.0j]
        for t in range(n):
            points.append(
                points[-1] + x[t].item() * cmath.exp(
                    -2j * math.pi * k * t / n
                )
            )
        final = points[-1]
        fast = engine.forward(x)[k]
        assert abs(abs(final) - abs(fast).item()) < 1e-9
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6),
                                 constrained_layout=True)
        ax = axes[0]
        ax.plot([p.real for p in points], [p.imag for p in points], "-",
                color="#90a4ae", linewidth=0.8)
        # Every arrow, thin enough to stay readable at n samples.
        for i in range(n):
            ax.annotate(
                "", xy=(points[i + 1].real, points[i + 1].imag),
                xytext=(points[i].real, points[i].imag),
                arrowprops=dict(arrowstyle="->", color="#1565c0",
                                linewidth=0.7, alpha=0.8),
            )
        ax.plot([final.real], [final.imag], "o", color="#c62828",
                markersize=10,
                label=f"X[{k}] = {final.real:.2f}{final.imag:+.2f}j")
        ax.axhline(0.0, color="#cfd8dc", linewidth=0.8)
        ax.axvline(0.0, color="#cfd8dc", linewidth=0.8)
        ax.set_title(f"slow DFT bin k={k}: {n} rotating arrows", fontsize=10)
        ax.set_xlabel("real part", fontsize=9)
        ax.set_ylabel("imaginary part", fontsize=9)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        mags = [abs(p) for p in points]
        axes[1].fill_between(range(n + 1), mags, color="#2e7d32", alpha=0.25)
        axes[1].plot(range(n + 1), mags, "-", color="#2e7d32", linewidth=1.2,
                     label="|partial sum|")
        axes[1].axhline(abs(final), color="#c62828", linewidth=1.2,
                        label=f"|X[{k}]| = {abs(final):.2f}")
        axes[1].set_title("the partial sums march toward |X[k]|",
                          fontsize=10)
        axes[1].set_xlabel("terms accumulated t", fontsize=9)
        axes[1].set_ylabel("|partial sum|", fontsize=9)
        axes[1].set_ylim(0, max(mags) * 1.15)
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0),
                       fontsize=8)
        for a in axes:
            a.grid(True, alpha=0.3)
        target = save_to if save_to else FIGURES_DIR / "fig_card_49_fft_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Round-trip prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Tone detector")
    ex2 = Exercise2Solution()
    f1, f2 = ex2.run()
    fig2 = ex2.plot(f1, f2)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Slow-DFT prover")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    assert fig1.exists() and fig1.stat().st_size > 0
    assert fig2.exists() and fig2.stat().st_size > 0
    assert fig3.exists() and fig3.stat().st_size > 0
    print("figures/fig_card_49_fft_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
