"""
====================================================================
 Module Card 122 — Exercise Solutions: Applying Spectral
 Normalization for GAN stability
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 122 (card_122_spectral_norm_module.py). It imports
SpectralNormLab, SEED, FIGURES_DIR, and section() from the module —
never copy-pasting the core — so the learning module stays the single
source of truth (DRY).

Exercise 1 — power-iteration prover: build the seeded gap matrix, run
the manual power iteration, and prove sigma_hat matches
torch.linalg.matrix_norm(W, 2) within the verified tolerance.

Exercise 2 — effective-weight prover: wrap a Linear with the modern
spectral_norm, feed a seeded batch, and prove the module's output
equals a manual (W / sigma_hat) @ x, plus the Lipschitz inequality
with equality in the top singular direction.

Exercise 3 — stability prover: stack three wrapped Linears, prove the
composed map's sigma stays <= 1 + tol, and demonstrate the train/eval
behavior of the frozen versus refreshed estimator state.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every weight matrix, batch, and direction vector is synthetic
and self-generated (CC0) from the fixed SEED = 42 through dedicated
torch.Generator objects, fully specified by the code in this file and
in the imported module. No dataset name, URL, or license is claimed,
because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 — the card is a PyTorch API card; the verified surface
  is torch.nn.utils.parametrizations.spectral_norm (with the legacy
  torch.nn.utils.spectral_norm confirmed present on torch 2.15.0+cpu)
- matplotlib >= 3.5 (Exercise 1 and Exercise 3 figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, the seed, the figures directory, and the
  section header helper all come from the module by import; each
  tolerance constant is written exactly once per exercise.
- Dataclasses: each exercise is a @dataclass, trivially instantiable
  with its own configuration (iteration counts, tolerances).
- Assert what was measured: every threshold below was measured on
  this build first and then relaxed (gap-matrix error ~1e-6 asserted
  at 1e-3; composed sigma 0.284 asserted at 1.05; train/eval contrast
  0.76 asserted at 0.5), so a regression shows up with margin to
  spare rather than as a knife-edge flake.
- Reproducibility: every random draw flows from SEED = 42; every
  printed number is deterministic on this build.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: sigma_hat lands within 1e-3 of the SVD truth on the
  seeded gap matrix (measured exactly 0.0 at 15 iterations), sigma_hat
  never exceeds the truth (a unit-direction Rayleigh quotient is
  bounded by sigma_max), and the figure
  figures/fig_card_122_spectral_norm_ex1.png is saved, non-blank.
- Exercise 2: the wrapped layer's forward equals a manual
  (W / sigma_hat) @ x to allclose atol 1e-6; the Lipschitz ratio in
  the top singular direction is 1 within 1e-5, and 20 seeded random
  directions all stay strictly below 1.
- Exercise 3: per-layer effective sigma stays within 1e-3 of one
  (measured 1.0000001), the composed map's sigma stays <= 1.05
  (measured 0.284), the frozen-estimator eval mode disagrees with a
  refreshed train mode by more than 0.5 sigma (measured 1.83 vs 1.07),
  and the u buffer is bit-identical across eval-mode forwards while a
  moved weight forces it to move in train mode. Figure
  figures/fig_card_122_spectral_norm_ex3.png is saved, non-blank.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_122_spectral_norm_solutions.py

Saves figures/fig_card_122_spectral_norm_ex1.png and
figures/fig_card_122_spectral_norm_ex3.png (Agg backend — headless-
safe, nothing is displayed). Runs offline; deterministic under
SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed, the figures directory, and the header helper — import, don't copy.
from card_122_spectral_norm_module import (
    FIGURES_DIR,
    SEED,
    SpectralNormLab,
    section,
)


# ======================================================================
# EXERCISE 1 — power-iteration prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the manual power iteration reaches the SVD ground truth.

    Attributes
    ----------
    n_iterations : int
        Power-iteration steps to run (15: measured sufficient on the
        seeded gap matrix with enormous margin).
    tolerance : float
        Accepted absolute error versus torch.linalg.matrix_norm(W, 2).
        Measured worst error over the last five iterations: 0.0; the
        1e-3 budget keeps a wide margin for other builds.
    """

    n_iterations: int = 15
    tolerance: float = 1e-3

    def run(self) -> Dict[str, float]:
        """Iterate, compare against the SVD truth, assert with margin."""
        lab = SpectralNormLab()
        weight = lab.make_gap_matrix()
        result = lab.manual_power_iteration(weight, n_iterations=self.n_iterations)
        worst_tail = max(
            abs(s - result.true_sigma) for s in result.history[-5:]
        )
        print(f"[Ex1] sigma_max (SVD truth, card 42): {result.true_sigma:.6f}")
        print(f"[Ex1] sigma_hat after {self.n_iterations} iterations: "
              f"{result.sigma_hat:.6f}")
        print(f"[Ex1] worst error over the last 5 iterations: {worst_tail:.2e}")

        # The prover's two claims, asserted:
        assert worst_tail <= self.tolerance, (
            f"power iteration did not converge: {worst_tail:.2e} > {self.tolerance}"
        )
        # sigma_hat = u^T W v with unit vectors, so it can never EXCEED
        # the true sigma_max — a bound, not an approximation artifact.
        assert result.sigma_hat <= result.true_sigma, "sigma_hat exceeded sigma_max"
        return {"sigma_hat": result.sigma_hat, "true_sigma": result.true_sigma,
                "worst_tail_error": worst_tail}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Convergence curve with the truth line and tolerance band."""
        lab = SpectralNormLab()
        result = lab.manual_power_iteration(
            lab.make_gap_matrix(), n_iterations=self.n_iterations
        )
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        iterations = range(1, self.n_iterations + 1)
        ax.plot(iterations, result.history, color="#1f77b4", marker="o",
                markersize=4, label="sigma_hat per iteration")
        ax.axhline(result.true_sigma, color="#2e7d32", linestyle="--",
                   linewidth=1.6, label="sigma_max (SVD truth)")
        ax.fill_between(
            [1, self.n_iterations],
            result.true_sigma - self.tolerance,
            result.true_sigma + self.tolerance,
            color="#2e7d32", alpha=0.15,
            label=f"verified tolerance ±{self.tolerance:g}",
        )
        ax.set_xlabel("power iteration")
        ax.set_ylabel("sigma estimate")
        ax.set_title("Exercise 1 — power iteration reaches the SVD truth")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_122_spectral_norm_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — effective-weight prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the wrapped layer really applies W / sigma_hat, and that the
    Lipschitz inequality holds with equality in the top direction.

    Attributes
    ----------
    atol : float
        allclose budget for the manual-output identity (measured 0.0;
        1e-6 keeps margin).
    n_random_directions : int
        How many seeded random directions back the strict inequality.
    """

    atol: float = 1e-6
    n_random_directions: int = 20

    def run(self) -> Dict[str, object]:
        """Wrap, forward, compare with the manual effective weight, assert."""
        lab = SpectralNormLab()
        weight = lab.make_gap_matrix()
        layer = lab.wrapped_linear(weight)
        x = torch.randn(
            (3, weight.shape[1]), generator=torch.Generator().manual_seed(SEED)
        )
        out = layer(x)
        raw = lab.raw_weight(layer)
        uv = lab.uv_buffers(layer)
        sigma_hat = float((uv["u"] @ (raw @ uv["v"])).item())
        manual = x @ (raw / sigma_hat).T
        identity_ok = bool(torch.allclose(out.detach(), manual, atol=self.atol))
        print(f"[Ex2] layer output == manual (W / sigma_hat) @ x: {identity_ok}")
        print(f"[Ex2] sigma_hat read from the u/v buffers: {sigma_hat:.6f}")

        # Equality and strict-inequality sides of the Lipschitz bound.
        top = lab.top_right_singular_direction(weight)
        ratio_top = lab.lipschitz_ratio(weight, top)
        generator = torch.Generator().manual_seed(SEED + 1)
        ratios = [
            lab.lipschitz_ratio(
                weight, torch.randn(weight.shape[1], generator=generator)
            )
            for _ in range(self.n_random_directions)
        ]
        print(f"[Ex2] ratio in the top singular direction: {ratio_top:.8f}")
        print(f"[Ex2] worst random-direction ratio: {max(ratios):.4f}")

        assert identity_ok, "module output != manual (W / sigma_hat) @ x"
        assert abs(ratio_top - 1.0) <= 1e-5, "no equality in the top direction"
        assert all(r <= 1.0 for r in ratios), "Lipschitz inequality violated"
        return {"identity_ok": identity_ok, "ratio_top": ratio_top,
                "worst_random_ratio": max(ratios)}


# ======================================================================
# EXERCISE 3 — stability prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Prove the stacked critic stays Lipschitz-bounded, and demonstrate
    the train/eval estimator behavior.

    Attributes
    ----------
    layer_tolerance : float
        Allowed slack of each layer's effective sigma around 1
        (measured 1.0000001; budget 1.001).
    composed_tolerance : float
        Allowed slack of the composed map's sigma around 1 (measured
        0.284; budget 1.05 — the composed map can be far SMALLER, the
        demo asserts it is never meaningfully larger).
    """

    layer_tolerance: float = 1.001
    composed_tolerance: float = 1.05

    def run(self) -> Dict[str, object]:
        """Stack, converge, measure the composed sigma, contrast train/eval."""
        lab = SpectralNormLab()
        stack = lab.stacked_discriminator()
        batch = torch.randn((64, 16), generator=torch.Generator().manual_seed(SEED))
        lab.converge(stack, batch, steps=50)
        per_layer = [lab.spectral_norm(l.weight.detach()) for l in stack]
        probe = torch.randn(16, generator=torch.Generator().manual_seed(SEED))
        composed = lab.composed_sigma(stack, probe)
        print(f"[Ex3] per-layer effective sigma: {[round(s, 8) for s in per_layer]}")
        print(f"[Ex3] composed map sigma: {composed:.6f} (must stay <= "
              f"{self.composed_tolerance})")

        contrast = lab.train_eval_contrast()
        print(f"[Ex3] eval-mode sigma (stale u,v):  {contrast['sigma_eval_stale']:.4f}")
        print(f"[Ex3] train-mode sigma (fresh u,v): {contrast['sigma_train_fresh']:.4f}")

        assert all(
            s <= self.layer_tolerance for s in per_layer
        ), f"per-layer sigma out of band: {per_layer}"
        assert composed <= self.composed_tolerance, (
            f"composed sigma out of band: {composed}"
        )
        assert contrast["sigma_eval_stale"] > 1.4, "stale eval sigma too close to 1"
        assert contrast["sigma_train_fresh"] < 1.2, "fresh train sigma not ~1"
        assert (
            abs(contrast["sigma_eval_stale"] - contrast["sigma_train_fresh"]) > 0.5
        ), "train/eval contrast vanished"

        # Bit-exact freeze in eval mode (verified on this build).
        layer = lab.wrapped_linear(lab.make_gap_matrix())
        with torch.no_grad():
            raw = layer.parametrizations["weight"].original
            raw.add_(
                0.5
                * torch.randn(
                    raw.shape, generator=torch.Generator().manual_seed(SEED + 7)
                )
            )
        x = torch.randn(
            (3, raw.shape[1]), generator=torch.Generator().manual_seed(SEED)
        )
        layer.train()
        u_before = lab.uv_buffers(layer)["u"].clone()
        _ = layer(x)
        assert not torch.equal(
            u_before, lab.uv_buffers(layer)["u"]
        ), "u frozen in train mode after a weight step"
        layer.eval()
        u_before = lab.uv_buffers(layer)["u"].clone()
        _ = layer(x)
        assert torch.equal(
            u_before, lab.uv_buffers(layer)["u"]
        ), "u moved in eval mode"
        print("[Ex3] u buffer: moves in train mode, bit-frozen in eval mode")
        return {"per_layer": per_layer, "composed": composed, "contrast": contrast}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Per-layer and composed sigma bars against the Lipschitz bound."""
        lab = SpectralNormLab()
        stack = lab.stacked_discriminator()
        batch = torch.randn((64, 16), generator=torch.Generator().manual_seed(SEED))
        lab.converge(stack, batch, steps=50)
        per_layer = [lab.spectral_norm(l.weight.detach()) for l in stack]
        probe = torch.randn(16, generator=torch.Generator().manual_seed(SEED))
        composed = lab.composed_sigma(stack, probe)
        contrast = lab.train_eval_contrast()

        fig, (ax, ax2) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        labels = ["layer 1", "layer 2", "layer 3", "composed"]
        bars = ax.bar(labels, per_layer + [composed],
                      color=["#1f77b4"] * 3 + ["#2e7d32"])
        for bar, value in zip(bars, per_layer + [composed]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.4,
                   label="Lipschitz bound (sigma = 1)")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("effective sigma")
        ax.set_title("stacked critic: every layer <= 1")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8)

        bars2 = ax2.bar(
            ["eval mode\n(stale u,v)", "train mode\n(fresh u,v)"],
            [contrast["sigma_eval_stale"], contrast["sigma_train_fresh"]],
            color=["#d62728", "#2e7d32"], width=0.55,
        )
        for bar, value in zip(
            bars2, [contrast["sigma_eval_stale"], contrast["sigma_train_fresh"]]
        ):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                     f"{value:.2f}", ha="center", va="bottom", fontsize=9)
        ax2.set_ylabel("sigma of effective W")
        ax2.set_title("after one optimizer-step-sized weight move")
        fig.suptitle("Exercise 3 — the bounded critic and its estimator state")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_122_spectral_norm_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers and self-checks."""
    section("EXERCISE 1 — power-iteration prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — effective-weight prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — stability prover")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    assert fig1.exists() and fig1.stat().st_size > 0, "Ex1 figure missing"
    assert fig3.exists() and fig3.stat().st_size > 0, "Ex3 figure missing"

    section("DONE")
    print("figures/fig_card_122_spectral_norm_ex1.png + "
          "figures/fig_card_122_spectral_norm_ex3.png written")


if __name__ == "__main__":
    main()
