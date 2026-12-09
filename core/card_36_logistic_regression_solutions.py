"""
====================================================================
 Module Card 36 — Exercise Solutions: Logistic regression from scratch
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 36 (card_36_logistic_regression_module.py). It imports the core
class LogisticRegressor, the seeded blob factory, SEED, FIGURES_DIR and
section() from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Stable-BCE prover: implement bce_clamped(p, y) with the
eps = 1e-7 clamp and assert it is allclose to
torch.nn.functional.binary_cross_entropy over a battery that includes
p = 0, 1, 1e-9 and 1-1e-9.

Exercise 2 — Full trainer: run the GD loop (leaf w and b, forward,
sigmoid, clamped BCE, backward, no_grad update, grad zeroing) on the
seeded blobs and assert accuracy >= 0.9, a monotone-ish loss decrease,
and probabilities strictly inside (0, 1).

Exercise 3 — Boundary extractor: from the trained (w, b) compute two
points on the decision line, assert the line separates the class
means, and assert predictions on the means have the correct signs.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic and self-generated (CC0) by the
module's make_blob_data() with the fixed SEED = 42 — 100 points per
class in float64 around (-2, -2) and (+2, +2) — and the random initial
boundary comes from initial_boundary(), so every number below is
reproducible. The BCE battery uses hand-picked probabilities (0, 1e-9,
1-1e-9, 1 and interior values) chosen to bracket both the clamp and
the library's own internal -100 log clamp.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, math, pathlib, typing).
- torch >= 2.0 — the card mandates raw-tensor math; the solutions also
  use torch.nn.functional.binary_cross_entropy as the verification
  reference for the manual loss.
- matplotlib >= 3.5 — one figure per exercise (Agg backend, headless).

SECTION 4 — DESIGN PRINCIPLES

- DRY: the regressor, the clamped BCE, the blobs, and section() come
  from the module via import; each exercise only adds its own
  verification and plotting logic.
- Dataclasses: every exercise is a @dataclass with a documented run()
  that asserts its deterministic outcomes and a plot() where a figure
  is meaningful.
- Honesty about build behaviour: the library's internal clamps (its
  100.0 log cap, and the ~2e-8 log1p rounding trace) are printed as
  observed facts; assertions are placed only on the build-independent
  invariants (finiteness, allclose on clamped inputs, accuracy,
  monotone loss, sign checks).
- Reproducibility: SEED = 42 fixes every asserted value; nothing
  stochastic is ever asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the manual clamped BCE matches
  F.binary_cross_entropy on the same clamped inputs over the battery
  including p = 0, 1, 1e-9 and 1-1e-9 (allclose), and directly on
  in-range probabilities; the naive formula is shown to return inf and
  nan at the saturated points while the library returns its observed
  internal-clamp value 100.0 on this build. Saves
  figures/fig_card_36_logistic_regression_ex1.png (loss vs p with both
  clamps visible, log-scale x).
- Exercise 2: on the seeded blobs the trainer reaches accuracy 0.995
  (asserted >= 0.9), the loss decreases monotonically within the 1e-6
  tolerance from about 0.649 to about 0.0139, and every probability
  stays strictly inside (0, 1) (measured range about [2.5e-7,
  0.9999996]). Saves figures/fig_card_36_logistic_regression_ex2.png
  (loss curve plus the accuracy curve sampled at checkpoints).
- Exercise 3: the extracted boundary points (about (-4, 4.37) and
  (4, -3.97)) satisfy |w . x + b| < 1e-9 (asserted), the class means
  score about -8.03 and +7.06 on the correct sides with margin > 1
  (asserted), and predictions on the means carry the correct signs
  (asserted). Saves figures/fig_card_36_logistic_regression_ex3.png
  (blobs, the extracted line, the two points, the class means).
- The file exits 0 only after every exercise assertion passes.

SECTION 6 — HOW TO RUN

    python card_36_logistic_regression_solutions.py

Saves figures/fig_card_36_logistic_regression_ex1.png, ..._ex2.png and
..._ex3.png (Agg backend — headless-safe, nothing is displayed). Works
offline on CPU-only and GPU hosts alike.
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

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class, the
# seeded data, the seed, and the figures directory (DRY).
from card_36_logistic_regression_module import (
    BCE_EPS,
    FIGURES_DIR,
    SEED,
    LogisticRegressor,
    check_legends_inside,
    initial_boundary,
    make_blob_data,
    section,
)


# ======================================================================
# EXERCISE 1 — Stable-BCE prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the clamped manual BCE against the library, extremes included.

    The battery brackets both clamps: eps = 1e-7 (ours) and the
    library's internal -100 log cap (observed 100.0 at p = 0 on this
    build). Comparisons are made on the same clamped inputs, plus a
    direct comparison wherever the clamp is inactive.
    """

    atol_per_element: float = 1e-6  # covers the library's log1p rounding trace

    def battery(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """The documented battery: extreme + interior probabilities."""
        probs = torch.tensor([0.0, 1e-9, 0.25, 0.5, 0.75, 1 - 1e-9, 1.0])
        targets = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        return probs, targets

    def run(self) -> Dict[str, float]:
        """
        Assert the allclose battery and demonstrate the real extremes.

        Returns
        -------
        dict
            The measured values (battery losses, the naive inf/nan
            evidence, the library's observed internal-clamp value).
        """
        model = LogisticRegressor()
        probs, targets = self.battery()
        manual = model.bce_loss(probs, targets)
        on_clamped = F.binary_cross_entropy(
            probs.clamp(min=BCE_EPS, max=1.0 - BCE_EPS), targets
        )
        assert torch.allclose(manual, on_clamped), (
            "the clamped manual BCE must match the library on clamped inputs"
        )
        # Direct comparison wherever the clamp is inactive.
        in_p = torch.tensor([0.25, 0.5, 0.75, 0.9999])
        in_y = torch.tensor([1.0, 0.0, 1.0, 0.0])
        assert torch.allclose(model.bce_loss(in_p, in_y),
                              F.binary_cross_entropy(in_p, in_y))
        # The real extremes, demonstrated: naive inf/nan vs library clamp.
        p_raw = torch.tensor([0.0, 1.0])
        y_raw = torch.tensor([1.0, 0.0])
        naive = -(y_raw * torch.log(p_raw) + (1.0 - y_raw) * torch.log(1.0 - p_raw))
        assert bool(torch.isinf(naive).any()), "naive must hit inf at log(0)"
        lib_extreme = F.binary_cross_entropy(p_raw, y_raw)
        assert bool(torch.isfinite(lib_extreme)), "library stays finite on this build"
        facts = {
            "battery_manual": manual.item(),
            "battery_library": on_clamped.item(),
            "library_at_p0": lib_extreme.item(),
        }
        print(f"[Ex1] battery incl. p=0/1/1e-9/1-1e-9: manual "
              f"{facts['battery_manual']:.6f} vs library "
              f"{facts['battery_library']:.6f} (allclose on clamped inputs)")
        print(f"[Ex1] naive BCE at p=[0,1]: {naive.tolist()} (inf/nan); library: "
              f"{facts['library_at_p0']:.1f} (internal clamp observed on this build)")
        return facts

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Loss vs p for y=1 with the eps clamp and library trace visible."""
        model = LogisticRegressor()
        ps = torch.logspace(-9, -0.0000001, 400)  # 1e-9 .. ~1, log spaced
        ys = torch.ones_like(ps)
        assert torch.allclose(
            model.bce_loss(ps, ys),
            F.binary_cross_entropy(ps.clamp(min=BCE_EPS, max=1.0 - BCE_EPS), ys),
        ), "the mean-level battery must match on clamped inputs"

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        # Element-wise traces: the library call needs reduction="none" and the
        # manual formula must be written out per element (bce_loss means).
        pc = ps.clamp(min=BCE_EPS, max=1.0 - BCE_EPS)
        lib_el = F.binary_cross_entropy(pc, ys, reduction="none")
        manual_el = -(ys * torch.log(pc) + (1.0 - ys) * torch.log(1.0 - pc))
        ax.plot(ps.tolist(), lib_el.tolist(), color="#1f77b4", linewidth=2.8,
                label="library on clamped inputs")
        ax.fill_between(ps.tolist(), lib_el.tolist(), 0.0, color="#dce9f7", alpha=0.6)
        ax.plot(ps.tolist(), manual_el.tolist(), color="#d62728", linewidth=2.0,
                linestyle="--", label="manual clamped (eps=1e-7)")
        ax.plot(ps.tolist(), (-torch.log(ps)).tolist(), color="#7f7f7f",
                linewidth=1.6, linestyle=":", label="-log(p), unclamped")
        ax.axvline(BCE_EPS, color="#2e7d32", linewidth=2.0,
                   label="our clamp eps=1e-7")
        ax.grid(True, which="both", linestyle=":", alpha=0.5, linewidth=1.2)
        ax.set_xscale("log")
        ax.set_xlabel("predicted probability p (log scale), label y = 1")
        ax.set_ylabel("BCE loss")
        ax.set_title("Exercise 1 — the clamp keeps the manual BCE finite")
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_36_logistic_regression_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Full trainer on the seeded blobs
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Run the card's training loop and assert every invariant it promises.

    The accuracy curve is sampled by refitting to fixed checkpoints —
    cheap here, and it keeps the module's fit() single-purpose.
    """

    lr: float = 0.3
    iterations: int = 300
    monotone_tolerance: float = 1e-6
    accuracy_floor: float = 0.9
    checkpoint_every: int = 30

    def run(self) -> Dict[str, object]:
        """Train on the seeded blobs and assert the required invariants."""
        X, y = make_blob_data()
        w_init, b_init = initial_boundary()
        model = LogisticRegressor(lr=self.lr, iterations=self.iterations)
        w, b, losses = model.fit(X, y, w_init=w_init, b_init=b_init)
        probs = model.predict_proba(X, w, b)
        acc = model.accuracy(X, y, w, b)

        assert acc >= self.accuracy_floor, "accuracy must reach 0.9"
        assert bool((losses.diff() <= self.monotone_tolerance).all()), (
            "the loss must not increase beyond the tolerance"
        )
        assert losses[-1].item() < losses[0].item(), "training must reduce the loss"
        assert bool((probs > 0).all()) and bool((probs < 1).all()), (
            "probabilities must stay strictly inside (0, 1)"
        )
        facts: Dict[str, object] = {
            "final_loss": losses[-1].item(),
            "initial_loss": losses[0].item(),
            "accuracy": acc,
            "p_min": probs.min().item(),
            "p_max": probs.max().item(),
        }
        print(f"[Ex2] loss {facts['initial_loss']:.4f} -> {facts['final_loss']:.5f}, "
              f"accuracy {acc:.3f}")
        print(f"[Ex2] probability range [{facts['p_min']:.2e}, {facts['p_max']:.7f}] "
              "— strictly inside (0, 1)")
        return facts

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Loss curve plus the accuracy curve sampled at checkpoints."""
        X, y = make_blob_data()
        w_init, b_init = initial_boundary()
        checkpoints = list(range(self.checkpoint_every, self.iterations + 1,
                                 self.checkpoint_every))
        accs: List[float] = []
        for it in checkpoints:
            w_k, b_k, _ = LogisticRegressor(lr=self.lr, iterations=it).fit(
                X, y, w_init=w_init, b_init=b_init
            )
            accs.append(LogisticRegressor().accuracy(X, y, w_k, b_k))
        w, b, losses = LogisticRegressor(lr=self.lr, iterations=self.iterations).fit(
            X, y, w_init=w_init, b_init=b_init
        )

        fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
        its = torch.arange(losses.shape[0])
        ax.grid(True, linestyle=":", alpha=0.5, linewidth=1.2)
        ax.plot(its.tolist(), losses.tolist(), color="#d62728", linewidth=2.4,
                label="training BCE loss")
        ax.fill_between(its.tolist(), losses.tolist(), 0.0, color="#ffe0e0", alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(checkpoints, accs, color="#1f77b4", marker="o", markersize=5,
                 linewidth=2.0, label="accuracy (sampled)")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel("accuracy", color="#1f77b4")
        ax.set_xlabel("iteration")
        ax.set_ylabel("BCE loss", color="#d62728")
        ax.set_title("Exercise 2 — training the weighted coin on the blobs")
        # One combined legend, kept outside the axes.
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), fontsize=8)
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_36_logistic_regression_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Boundary extractor
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Extract the decision line from the trained (w, b) and audit it.

    The extractor solves w . x + b = 0 for x2 at two x1 values — the
    same rearrangement every decision-surface plotter performs.
    """

    x_lo: float = -4.0
    x_hi: float = 4.0
    on_line_atol: float = 1e-9
    sign_margin: float = 1.0

    def boundary_points(self, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Two points (2, 2) on the line w . x + b = 0."""
        if not isinstance(w, torch.Tensor) or w.shape != (2,):
            raise ValueError(f"w must have shape (2,), got {w}")
        if not isinstance(b, torch.Tensor) or b.numel() != 1:
            raise ValueError("b must hold exactly one value")
        if w[1].abs().item() < 1e-12:
            raise ValueError("second weight is ~0: the boundary is vertical here")
        x1 = torch.tensor([self.x_lo, self.x_hi], dtype=w.dtype)
        x2 = -(w[0] * x1 + b[0]) / w[1]
        return torch.stack([x1, x2], dim=1)

    def run(self) -> Dict[str, object]:
        """Train, extract, and assert the separation checks."""
        X, y = make_blob_data()
        w_init, b_init = initial_boundary()
        model = LogisticRegressor(lr=0.3, iterations=300)
        w, b, _ = model.fit(X, y, w_init=w_init, b_init=b_init)
        pts = self.boundary_points(w, b)

        # Both extracted points lie on the line.
        for row in pts:
            residual = float(w[0] * row[0] + w[1] * row[1] + b[0])
            assert abs(residual) < self.on_line_atol, (
                "extracted points must lie on the decision line"
            )
        # The line separates the class means, with margin.
        n_half = X.shape[0] // 2
        mean0 = X[:n_half].mean(dim=0)
        mean1 = X[n_half:].mean(dim=0)
        s0 = float(model.score(mean0.reshape(1, 2), w, b).item())
        s1 = float(model.score(mean1.reshape(1, 2), w, b).item())
        assert s0 < -self.sign_margin and s1 > self.sign_margin, (
            "the boundary must separate the class means with margin"
        )
        # Predictions on the means carry the correct signs.
        pred0 = int(model.predict(mean0.reshape(1, 2), w, b).round().item())
        pred1 = int(model.predict(mean1.reshape(1, 2), w, b).round().item())
        assert pred0 == 0 and pred1 == 1, (
            "predictions on the class means must carry the correct signs"
        )
        facts: Dict[str, object] = {
            "points": pts.tolist(),
            "score_mean0": s0,
            "score_mean1": s1,
        }
        print(f"[Ex3] boundary points: "
              f"({pts[0, 0]:.2f}, {pts[0, 1]:.2f}) and ({pts[1, 0]:.2f}, {pts[1, 1]:.2f})")
        print(f"[Ex3] mean scores: class 0 {s0:+.2f} < 0, class 1 {s1:+.2f} > 0 "
              "(separation asserted with margin)")
        return facts

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Blobs, the extracted line, the two points, and the class means."""
        X, y = make_blob_data()
        w_init, b_init = initial_boundary()
        model = LogisticRegressor(lr=0.3, iterations=300)
        w, b, _ = model.fit(X, y, w_init=w_init, b_init=b_init)
        pts = self.boundary_points(w, b)
        n_half = X.shape[0] // 2
        mean0 = X[:n_half].mean(dim=0)
        mean1 = X[n_half:].mean(dim=0)

        fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
        ax.scatter(X[:n_half, 0].tolist(), X[:n_half, 1].tolist(), s=13,
                   color="#1f77b4", alpha=0.75, label="class 0")
        ax.scatter(X[n_half:, 0].tolist(), X[n_half:, 1].tolist(), s=13,
                   color="#ff7f0e", alpha=0.75, label="class 1")
        ax.plot(pts[:, 0].tolist(), pts[:, 1].tolist(), "k-", linewidth=1.8,
                label="extracted boundary (w . x + b = 0)")
        ax.scatter(pts[:, 0].tolist(), pts[:, 1].tolist(), s=70, color="#333333",
                   zorder=5, label="extracted points")
        ax.scatter([mean0[0].item()], [mean0[1].item()], marker="X", s=110,
                   color="#08306b", zorder=5, label="class means")
        ax.scatter([mean1[0].item()], [mean1[1].item()], marker="X", s=110,
                   color="#7f2704", zorder=5)
        ax.set_xlabel("feature x1")
        ax.set_ylabel("feature x2")
        ax.set_title("Exercise 3 — the extracted decision line separates the means")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_36_logistic_regression_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Stable-BCE prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Full trainer")
    ex2 = Exercise2Solution()
    ex2.run()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Boundary extractor")
    ex3 = Exercise3Solution()
    ex3.run()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_36_logistic_regression_ex1.png + _ex2.png + _ex3.png written")


if __name__ == "__main__":
    main()
