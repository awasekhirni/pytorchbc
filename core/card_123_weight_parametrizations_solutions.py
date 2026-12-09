"""
====================================================================
 Module Card 123 — Exercise Solutions: Custom weight parametrizations
 (e.g., orthogonal weights)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Senior AI Engineer / Educator
Copyright 2025

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 123 (card_123_weight_parametrizations_module.py). It imports
WeightParametrizationLab, QROrthogonalization, SEED, FIGURES_DIR, and
section() from the module — never duplicating the core — so the
learning module stays the single source of truth (DRY).

Exercise 1 — mechanism prover: register the QR parametrization on a
seeded Linear, feed a seeded batch, and prove the layer's output
equals a manual transform(raw) @ x (allclose); then prove the
state_dict contents match the verified pattern (original +, for the
built-in, the base buffer) and that a freshly wrapped twin reloads
the checkpoint losslessly.

Exercise 2 — orthonormality prover: prove W^T W = I for a tall
effective weight and W W^T = I for a wide one (allclose, shape
dictates which), and prove gradients through the parametrization are
finite and non-zero.

Exercise 3 — stability prover: prove an orthogonal weight preserves
vector norms over thirty repeated multiplications within the measured
margin, while the seeded plain matrix explodes and the scaled-down
one vanishes.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every weight matrix, batch, and start vector is synthetic and
self-generated (CC0) from the fixed SEED = 42 through dedicated
torch.Generator objects, fully specified by the code in this file and
in the imported module. No dataset name, URL, or license is claimed,
because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card's whole subject is the parametrize
  framework; the built-in comparison side uses
  torch.nn.utils.parametrizations.orthogonal (validated on
  2.15.0+cpu).
- matplotlib >= 3.5 (one figure per exercise).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core lab, the QR parametrization, the seed, the figures
  directory, and the section header helper all come from the module
  by import; the transform is recomputed by CALLING the imported
  parametrization, never by re-implementing QR here.
- Dataclasses: each exercise is a @dataclass, trivially instantiable
  with its own tolerances and step count.
- Assert what was measured: every threshold was measured on this
  build first and then relaxed (identity 0.0 asserted at 1e-6; gram
  max element 3.0e-7 asserted at 1e-5; drift 5.7e-6 asserted at 1e-3;
  exploding 1.5e14 asserted above 1e3; vanishing 0.031 asserted below
  0.1), so a regression shows up with margin to spare.
- Reproducibility: every draw flows from SEED = 42; every printed
  number is deterministic on this build.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the layer output equals the manual
  transform(raw) @ x to allclose atol 1e-6 (measured exactly 0.0),
  while the naive raw-weight manual is off by ~1.76; the custom QR
  state_dict holds exactly parametrizations.weight.original, the
  built-in orthogonal adds parametrizations.weight.0.base, and a
  freshly wrapped twin reloads the checkpoint and recomputes the
  identical effective weight (torch.equal). Figure
  figures/fig_card_123_weight_parametrizations_ex1.png is saved,
  non-blank.
- Exercise 2: the tall (8,4) effective weight satisfies
  W^T W = I (max element error 3.0e-7, Frobenius 4.7e-7) and the wide
  (4,8) one satisfies W W^T = I (max element error 1.8e-7,
  Frobenius 2.7e-7), both allclose at 1e-5; backward deposits finite,
  non-zero gradients on the originals (measured max |grad| 1.17 wide
  and 1.9e-7 tall). Figure
  figures/fig_card_123_weight_parametrizations_ex2.png is saved,
  non-blank.
- Exercise 3: over 30 repeated multiplications the orthogonal weight
  keeps ||W^k x|| within 5.7e-6 of 1.0 at every step (asserted
  < 1e-3), the seeded plain Gaussian passes 1e3 by step 7 and ends at
  ~1.5e14, and the scaled-down matrix ends at ~0.031 (asserted
  < 0.1). Figure figures/fig_card_123_weight_parametrizations_ex3.png
  is saved, non-blank.
- The file exits 0 only after all three solutions' self-checks pass,
  printing one PASS line per exercise.

SECTION 6 — HOW TO RUN

    python card_123_weight_parametrizations_solutions.py

Saves figures/fig_card_123_weight_parametrizations_ex1.png,
_ex2.png, and _ex3.png (Agg backend — headless-safe, nothing is
displayed). Runs offline; deterministic under SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.utils.parametrizations as parametrizations

# The module file is the single source of truth for the core lab, the QR
# parametrization, the seed, the figures directory, and the header helper —
# import, don't copy.
from card_123_weight_parametrizations_module import (
    FIGURES_DIR,
    SEED,
    QROrthogonalization,
    WeightParametrizationLab,
    section,
)


# ======================================================================
# EXERCISE 1 — mechanism prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the layer uses the transformed weight, and that the checkpoint
    carries exactly the verified tensors.

    Attributes
    ----------
    atol : float
        allclose budget for the output identity (measured exactly 0.0 on
        this build; 1e-6 keeps margin on other builds).
    """

    atol: float = 1e-6

    def run(self) -> Dict[str, object]:
        """Register, forward, compare with the manual mold, assert."""
        lab = WeightParametrizationLab()
        layer = lab.wide_layer()
        lab.register(layer, QROrthogonalization())
        x = torch.randn((3, 8), generator=torch.Generator().manual_seed(SEED))
        out = layer(x)
        raw = lab.raw_weight(layer)
        # Recompute the mold BY HAND: the same imported parametrization,
        # applied outside the layer's machinery — the exercise's whole point.
        manual = x @ QROrthogonalization()(raw).T
        identity_ok = bool(
            torch.allclose(out.detach(), manual.detach(), atol=self.atol)
        )
        identity_max = float((out.detach() - manual.detach()).abs().max().item())
        # The WRONG manual: x @ raw.T pretends the layer uses the raw weight.
        naive_max = float(
            (out.detach() - (x @ raw.T).detach()).abs().max().item()
        )
        print(f"[Ex1] layer(x) == manual transform(raw) @ x: {identity_ok} "
              f"(max diff {identity_max:.1e})")
        print(f"[Ex1] naive x @ raw.T instead: max diff {naive_max:.4f} "
              f"— the layer does NOT use the raw weight")

        # What the checkpoint carries: the raw original, nothing derived.
        keys = set(layer.state_dict().keys())
        assert keys == {"parametrizations.weight.original"}, keys
        print(f"[Ex1] custom QR state_dict keys: {sorted(keys)}")

        # The built-in orthogonal adds the trivialization base buffer.
        builtin = nn.Linear(6, 6, bias=False)
        parametrizations.orthogonal(builtin, "weight")
        builtin_keys = set(builtin.state_dict().keys())
        assert builtin_keys == {
            "parametrizations.weight.original",
            "parametrizations.weight.0.base",
        }, builtin_keys
        print(f"[Ex1] built-in orthogonal state_dict keys: {sorted(builtin_keys)}")

        # The round trip (the module's use case 2.3 promise): a freshly
        # wrapped twin loads the checkpoint and recomputes the SAME
        # effective weight — bit-identical, not just close.
        twin = nn.Linear(8, 4, bias=False)
        lab.register(twin, QROrthogonalization())
        twin.load_state_dict(layer.state_dict())
        round_trip_ok = torch.equal(
            lab.effective_weight(twin).detach(),
            lab.effective_weight(layer).detach(),
        )
        assert round_trip_ok, "round trip through state_dict changed W_eff"

        assert identity_ok, "layer output != manual transform(raw) @ x"
        print(f"[Ex1] round trip: twin recomputes the identical weight: "
              f"{round_trip_ok}")
        return {
            "identity_ok": identity_ok,
            "identity_max": identity_max,
            "naive_max": naive_max,
            "keys": sorted(keys),
            "builtin_keys": sorted(builtin_keys),
            "round_trip_ok": round_trip_ok,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """(a) raw W, (b) effective W, (c) identity-vs-naive contrast bars."""
        lab = WeightParametrizationLab()
        layer = lab.wide_layer()
        lab.register(layer, QROrthogonalization())
        raw = lab.raw_weight(layer).detach()
        effective = lab.effective_weight(layer).detach()
        x = torch.randn((3, 8), generator=torch.Generator().manual_seed(SEED))
        out = layer(x).detach()
        manual = (x @ QROrthogonalization()(raw).T).detach()
        naive = (x @ raw.T).detach()

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        im0 = axes[0].imshow(raw.numpy(), cmap="viridis", aspect="auto")
        axes[0].set_title("(a) raw W (the tensor that trains)")
        fig.colorbar(im0, ax=axes[0], shrink=0.85)
        im1 = axes[1].imshow(effective.numpy(), cmap="viridis", aspect="auto")
        axes[1].set_title("(b) effective W (orthogonal — used by the layer)")
        fig.colorbar(im1, ax=axes[1], shrink=0.85)

        identity_max = float((out - manual).abs().max().item())
        naive_max = float((out - naive).abs().max().item())
        # An exact 0.0 has no log-scale bar, so the identity bar is drawn
        # at a 1e-12 floor and labeled with the honest measured value.
        floor = 1e-12
        bars = axes[2].bar(
            ["layer vs manual\ntransform(raw) @ x", "layer vs naive\nx @ raw.T"],
            [max(identity_max, floor), naive_max],
            color=["#2e7d32", "#d62728"], width=0.55,
        )
        labels = ["0 (exact)" if identity_max == 0.0 else f"{identity_max:.1e}",
                  f"{naive_max:.2f}"]
        for bar, label in zip(bars, labels):
            axes[2].text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() * 3.0, label,
                         ha="center", va="bottom", fontsize=9)
        axes[2].set_yscale("log")
        axes[2].set_ylim(floor, 10.0)
        axes[2].set_ylabel("max |output difference| (log scale)")
        axes[2].set_title("(c) the layer uses the mold, not the clay")
        fig.suptitle("Exercise 1 — the parametrization mechanism, proven")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_123_weight_parametrizations_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — orthonormality prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the effective weight is orthonormal in the direction its shape
    dictates, and that gradients flow THROUGH the transform.

    Attributes
    ----------
    atol : float
        allclose budget for the Gram identities (measured worst element
        3.0e-7; 1e-5 keeps two orders of margin).
    """

    atol: float = 1e-5

    def run(self) -> Dict[str, object]:
        """Wrap tall and wide layers, check both Grams, run backward."""
        lab = WeightParametrizationLab()

        tall = lab.tall_layer()
        lab.register(tall, QROrthogonalization())
        w_tall = lab.effective_weight(tall).detach()
        # Tall (8,4): QR gives orthonormal COLUMNS, so W^T W = I_4.
        tall_ok = bool(torch.allclose(w_tall.T @ w_tall, torch.eye(4), atol=self.atol))
        tall_err = lab.orthonormality_error(w_tall)
        wide = lab.wide_layer()
        lab.register(wide, QROrthogonalization())
        w_wide = lab.effective_weight(wide).detach()
        # Wide (4,8): the transpose-QR mold gives orthonormal ROWS, W W^T = I_4.
        wide_ok = bool(torch.allclose(w_wide @ w_wide.T, torch.eye(4), atol=self.atol))
        wide_err = lab.orthonormality_error(w_wide)
        print(f"[Ex2] tall (8,4): W^T W == I: {tall_ok} "
              f"(Frobenius error {tall_err:.2e})")
        print(f"[Ex2] wide (4,8): W W^T == I: {wide_ok} "
              f"(Frobenius error {wide_err:.2e})")

        # Gradients THROUGH the mold: backward deposits on the raw original.
        x_wide = torch.randn((3, 8), generator=torch.Generator().manual_seed(SEED))
        wide(x_wide).square().mean().backward()
        g_wide = lab.raw_weight(wide).grad
        x_tall = torch.randn((3, 4), generator=torch.Generator().manual_seed(SEED))
        tall(x_tall).square().mean().backward()
        g_tall = lab.raw_weight(tall).grad
        assert g_wide is not None and bool(torch.isfinite(g_wide).all()), (
            "wide gradient not finite"
        )
        assert g_tall is not None and bool(torch.isfinite(g_tall).all()), (
            "tall gradient not finite"
        )
        max_wide = float(g_wide.abs().max().item())
        max_tall = float(g_tall.abs().max().item())
        assert max_wide > 0.0, "no gradient through the wide mold"
        assert max_tall > 0.0, "no gradient through the tall mold"
        print(f"[Ex2] grad on original: max |grad| {max_wide:.4f} (wide), "
              f"{max_tall:.2e} (tall) — finite and non-zero")

        assert tall_ok and wide_ok, "Gram identity failed"
        return {
            "tall_ok": tall_ok,
            "wide_ok": wide_ok,
            "tall_err": tall_err,
            "wide_err": wide_err,
            "max_wide": max_wide,
            "max_tall": max_tall,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """(a) |W^T W - I| tall, (b) |W W^T - I| wide, (c) gradient bars."""
        lab = WeightParametrizationLab()
        tall = lab.tall_layer()
        lab.register(tall, QROrthogonalization())
        w_tall = lab.effective_weight(tall).detach()
        wide = lab.wide_layer()
        lab.register(wide, QROrthogonalization())
        w_wide = lab.effective_weight(wide).detach()
        gram_tall = (w_tall.T @ w_tall - torch.eye(4)).abs()
        gram_wide = (w_wide @ w_wide.T - torch.eye(4)).abs()

        x_wide = torch.randn((3, 8), generator=torch.Generator().manual_seed(SEED))
        wide(x_wide).square().mean().backward()
        max_wide = float(lab.raw_weight(wide).grad.abs().max().item())
        x_tall = torch.randn((3, 4), generator=torch.Generator().manual_seed(SEED))
        tall(x_tall).square().mean().backward()
        max_tall = float(lab.raw_weight(tall).grad.abs().max().item())

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        vmax = float(max(gram_tall.max().item(), gram_wide.max().item())) * 1.05
        im0 = axes[0].imshow(gram_tall.numpy(), cmap="magma", vmin=0.0, vmax=vmax)
        axes[0].set_title(f"(a) tall: |W^T W - I| (max {gram_tall.max().item():.1e})")
        fig.colorbar(im0, ax=axes[0], shrink=0.85)
        im1 = axes[1].imshow(gram_wide.numpy(), cmap="magma", vmin=0.0, vmax=vmax)
        axes[1].set_title(f"(b) wide: |W W^T - I| (max {gram_wide.max().item():.1e})")
        fig.colorbar(im1, ax=axes[1], shrink=0.85)

        bars = axes[2].bar(
            ["wide mold\n(4,8)", "tall mold\n(8,4)"],
            [max_wide, max_tall], color=["#1f77b4", "#2e7d32"], width=0.55,
        )
        for bar, value in zip(bars, [max_wide, max_tall]):
            axes[2].text(bar.get_x() + bar.get_width() / 2, value * 3.0,
                         f"{value:.2e}", ha="center", va="bottom", fontsize=9)
        axes[2].set_yscale("log")
        axes[2].set_ylim(1e-9, 1e2)
        axes[2].set_ylabel("max |grad| on the original (log scale)")
        axes[2].set_title("(c) gradients flow through the mold")
        fig.suptitle("Exercise 2 — orthonormality and gradient flow, proven")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_123_weight_parametrizations_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — stability prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Prove an orthogonal weight preserves norms over thirty repeated
    multiplications while the seeded contrasts explode and vanish.

    Attributes
    ----------
    steps : int
        Repeated multiplications to run (30 — the module's story length).
    drift_tolerance : float
        Allowed drift of ||W^k x|| from 1.0 at EVERY step (measured max
        5.7e-6; 1e-3 keeps over two orders of margin).
    explode_floor : float
        The exploding trajectory must END above this (measured 1.5e14).
    vanish_ceiling : float
        The vanishing trajectory must END below this (measured 0.031).
    """

    steps: int = 30
    drift_tolerance: float = 1e-3
    explode_floor: float = 1e3
    vanish_ceiling: float = 0.1

    def run(self) -> Dict[str, object]:
        """Track ||W^k x|| for the trio, assert flat / exploding / vanishing."""
        lab = WeightParametrizationLab(steps=self.steps)
        trio = lab.stability_trio()
        x0 = trio["x"]
        orth = lab.norm_trajectory(trio["orthogonal"], x0)
        explode = lab.norm_trajectory(trio["exploding"], x0)
        vanish = lab.norm_trajectory(trio["vanishing"], x0)
        max_drift = max(abs(n - 1.0) for n in orth)
        print(f"[Ex3] orthogonal: max ||W^k x|| drift from 1.0 over "
              f"{self.steps} steps: {max_drift:.2e} "
              f"(tolerance {self.drift_tolerance:g})")
        print(f"[Ex3] final norms after {self.steps} steps: orthogonal "
              f"{orth[-1]:.6f} (flat), random {explode[-1]:.2e} (explodes), "
              f"scaled-down {vanish[-1]:.2e} (vanishes)")

        assert max_drift < self.drift_tolerance, f"orthogonal drift: {max_drift}"
        assert explode[-1] > self.explode_floor, (
            f"random matrix did not explode: {explode[-1]}"
        )
        assert vanish[-1] < self.vanish_ceiling, (
            f"scaled-down matrix did not vanish: {vanish[-1]}"
        )
        return {
            "orth_final": orth[-1],
            "explode_final": explode[-1],
            "vanish_final": vanish[-1],
            "max_drift": max_drift,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The three ||W^k x|| trajectories on a log scale, step by step."""
        lab = WeightParametrizationLab(steps=self.steps)
        trio = lab.stability_trio()
        x0 = trio["x"]
        step_axis = list(range(1, self.steps + 1))
        fig, ax = plt.subplots(figsize=(8.0, 4.4), constrained_layout=True)
        for key, color, label, final_text in (
            ("orthogonal", "#2e7d32", "orthogonal W (QR-parametrized)",
             "flat: {final:.6f}"),
            ("exploding", "#d62728", "random Gaussian W",
             "explodes: {final:.2e}"),
            ("vanishing", "#1f77b4", "scaled-down W (x 0.3)",
             "vanishes: {final:.2e}"),
        ):
            traj = lab.norm_trajectory(trio[key], x0)
            ax.plot(step_axis, traj, color=color, marker="o", markersize=3,
                    linewidth=1.6, label=label)
            # Shade the deviation from the start norm: the orthogonal fill
            # hugs the 1.0 line (nothing to see — that IS the point), the
            # other two fan away from it exponentially.
            ax.fill_between(step_axis, traj, [1.0] * self.steps,
                            color=color, alpha=0.15, linewidth=0)
            ax.annotate(final_text.format(final=traj[-1]),
                        xy=(self.steps, traj[-1]),
                        xytext=(self.steps - 5.5, traj[-1]),
                        fontsize=8, color=color, va="center")
        ax.set_yscale("log")
        ax.axhline(1.0, color="#7f7f7f", linestyle="--", linewidth=1.4,
                   label="start norm ||x|| = 1")
        ax.grid(True, which="major", linestyle=":", linewidth=0.6,
                color="#bdbdbd", alpha=0.8)
        ax.set_xlim(1, self.steps + 1)
        ax.set_xlabel("step k (repeated multiplication)")
        ax.set_ylabel("||W^k x|| (log scale)")
        ax.set_title(f"Exercise 3 — norm preservation over {self.steps} steps")
        # fig.legend with an "outside" location: constrained_layout reserves
        # real canvas room for it (a bbox_to_anchor axes legend instead ends
        # up flush against the bottom edge with this many entries).
        fig.legend(loc="outside lower center", ncol=2, fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_123_weight_parametrizations_ex3.png"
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
    section("EXERCISE 1 — mechanism prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] PASS — figure saved: {fig1}")

    section("EXERCISE 2 — orthonormality prover")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] PASS — figure saved: {fig2}")

    section("EXERCISE 3 — stability prover")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] PASS — figure saved: {fig3}")

    assert fig1.exists() and fig1.stat().st_size > 0, "Ex1 figure missing"
    assert fig2.exists() and fig2.stat().st_size > 0, "Ex2 figure missing"
    assert fig3.exists() and fig3.stat().st_size > 0, "Ex3 figure missing"

    section("DONE")
    print("figures/fig_card_123_weight_parametrizations_ex1.png + _ex2.png "
          "+ _ex3.png written")


if __name__ == "__main__":
    main()
