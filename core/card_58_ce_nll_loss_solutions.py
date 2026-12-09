"""
====================================================================
 Module Card 58 — Exercise Solutions: Using nn.CrossEntropyLoss vs.
 nn.NLLLoss
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 58
(card_58_ce_nll_loss_module.py). The core class LossComparer, SEED,
FIGURES_DIR, the shared allclose tolerances and section() are
imported from the module — the learning module stays the single
source of truth (DRY).

Exercise 1 — Identity prover: over several random batches and
shapes, assert F.cross_entropy(logits, y) equals
F.nll_loss(F.log_softmax(logits, dim=-1), y) for all three
reductions (mean, sum, none).

Exercise 2 — Smoothing prover: assert the manual
(1-eps)*nll + eps*mean(-logp) computation equals the built-in
label_smoothing=eps for several eps values, and that eps = 0
reproduces the plain cross-entropy.

Exercise 3 — Stability demo: on a sweep of logit gaps up to 2000,
assert the naive -log(softmax) path breaks (-inf; nan for the
exp-normalize-log variant) while the log_softmax path matches
cross_entropy and stays finite everywhere.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every batch is a synthetic self-generated random draw
(CC0 — no license restrictions) from the module's
LossComparer.random_batch with the fixed SEED = 42, and the
stability exercise uses fixed hand-chosen extreme-logit tensors.
No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the exercise figures; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the batch generator, the two loss paths and the smoothing
  formula all come from the module via import; each solution only
  adds its own assertion battery and plot.
- Dataclasses: every exercise is a @dataclass holding its own
  configuration (shapes, eps values, gaps, tolerances).
- Determinism where possible, honest labels where not: batches are
  seeded (SEED = 42), so every printed value is identical run to
  run; nothing stochastic is asserted loosely.
- Fail fast: each run() asserts its deterministic outcomes before
  returning, so a silent regression fails loudly.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for every shape and every reduction, the fused and
  two-step losses are allclose (rtol 1e-5, atol 1e-6); the maximum
  absolute difference over the whole battery is 0.0 on this build.
  Figure figures/fig_card_58_ce_nll_loss_ex1.png saved, non-blank.
- Exercise 2: for eps = 0.05, 0.1, 0.3 the manual
  (1-eps)*nll + eps*mean(-logp) value equals the built-in
  label_smoothing value (allclose), eps = 0 equals the plain
  cross-entropy, and the sweep curve shows both values coinciding.
  Figure figures/fig_card_58_ce_nll_loss_ex2.png saved, non-blank.
- Exercise 3: at every gap the CE value is finite and equals the
  log_softmax two-step value; at gap 1000 the CE is exactly 2000.0;
  the naive log(F.softmax) path produces -inf somewhere in the
  sweep (its loss becomes +inf) and the manual exp-normalize-log
  path produces nan; the figure marks where each naive path first
  breaks. Figure figures/fig_card_58_ce_nll_loss_ex3.png saved,
  non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_58_ce_nll_loss_solutions.py

Saves figures/fig_card_58_ce_nll_loss_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, not screens
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class,
# the seed, the tolerances, the figures directory and section()
# — importing beats duplicating (DRY).
from card_58_ce_nll_loss_module import (
    FIGURES_DIR,
    IDENTITY_ATOL,
    IDENTITY_RTOL,
    SEED,
    LossComparer,
    section,
)


# ======================================================================
# EXERCISE 1 — Identity prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the identity fused CE == two-step NLL over random batches,
    for all three reductions, to allclose precision.
    """

    shapes: Tuple[Tuple[int, int], ...] = ((4, 3), (8, 5), (16, 10), (7, 4))
    reductions: Tuple[str, ...] = ("mean", "sum", "none")

    def run(self) -> Dict[str, object]:
        """Assert the identity everywhere and return the evidence."""
        comparer = LossComparer()
        per_shape: List[Tuple[str, float, float]] = []
        max_diff = 0.0
        for n, c in self.shapes:
            logits, targets = comparer.random_batch(n, c)
            for red in self.reductions:
                fused = comparer.fused_ce(logits, targets, reduction=red)
                manual = comparer.two_step_nll(logits, targets, reduction=red)
                assert torch.allclose(
                    fused, manual, rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL
                ), f"identity failed at shape {(n, c)} reduction {red!r}"
                max_diff = max(max_diff, (fused - manual).abs().max().item())
            per_shape.append(
                (f"{n}x{c}", comparer.fused_ce(logits, targets).item(), max_diff)
            )
            print(f"[Ex1] shape {n}x{c}: fused = {per_shape[-1][1]:.6f} "
                  f"(identity holds for {self.reductions})")
        print(f"[Ex1] max |fused - two-step| over the whole battery: "
              f"{max_diff}")
        assert max_diff < IDENTITY_ATOL, "identity must hold to tolerance"
        return {"per_shape": per_shape, "max_diff": max_diff}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The two paths' mean losses per shape — one overlapping pair."""
        results = self.run()
        comparer = LossComparer()
        labels, fused_values, manual_values = [], [], []
        for n, c in self.shapes:
            logits, targets = comparer.random_batch(n, c)
            labels.append(f"{n}x{c}")
            fused_values.append(comparer.fused_ce(logits, targets).item())
            manual_values.append(
                comparer.two_step_nll(logits, targets).item()
            )
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        xs = range(len(labels))
        ax.plot(xs, fused_values, "o-", color="#1565c0", lw=2.2, ms=8,
                label="F.cross_entropy (fused)")
        ax.plot(xs, manual_values, "x", color="#2e7d32", ms=11, mew=2.4,
                label="log_softmax + F.nll_loss (two-step)")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels)
        ax.set_xlabel("random batch shape (N x C, seed 42)")
        ax.set_ylabel("batch mean loss")
        ax.set_title(
            f"Exercise 1 — the identity holds on every shape\n"
            f"(max |difference| = {results['max_diff']}, allclose "
            f"rtol {IDENTITY_RTOL} / atol {IDENTITY_ATOL})"
        )
        ax.grid(True, alpha=0.3)
        # Legend outside the axes so the markers are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_58_ce_nll_loss_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Smoothing prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves label_smoothing=eps equals the manual
    (1-eps)*nll + eps*mean(-logp) computation, for several eps.
    """

    eps_list: Tuple[float, ...] = (0.05, 0.1, 0.3)

    def run(self) -> List[Tuple[float, float, float]]:
        """Assert the smoothing formula matches the built-in slider."""
        comparer = LossComparer()
        logits, targets = comparer.random_batch(8, 5)
        rows: List[Tuple[float, float, float]] = []
        for eps in self.eps_list:
            builtin = comparer.fused_ce(logits, targets, label_smoothing=eps)
            manual = comparer.manual_smoothed_loss(logits, targets, eps)
            assert torch.allclose(
                builtin, manual, rtol=IDENTITY_RTOL, atol=IDENTITY_ATOL
            ), f"smoothing formula failed at eps = {eps}"
            rows.append((eps, builtin.item(), manual.item()))
            print(f"[Ex2] eps = {eps}: builtin = {builtin.item():.6f}, "
                  f"manual = {manual.item():.6f} (allclose)")
        # eps = 0 must reproduce the plain cross-entropy exactly in intent.
        plain = comparer.fused_ce(logits, targets)
        zero = comparer.fused_ce(logits, targets, label_smoothing=0.0)
        assert torch.allclose(plain, zero, rtol=IDENTITY_RTOL,
                              atol=IDENTITY_ATOL)
        print(f"[Ex2] eps = 0 equals the plain CE: {plain.item():.6f}")
        return rows

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The smoothing curve: built-in line vs manual markers."""
        self.run()
        comparer = LossComparer()
        logits, targets = comparer.random_batch(8, 5)
        sweep = [i * 0.05 for i in range(9)]  # 0.0 .. 0.4
        builtin_values = [
            comparer.fused_ce(logits, targets, label_smoothing=e).item()
            for e in sweep
        ]
        manual_values = [
            comparer.manual_smoothed_loss(logits, targets, e).item()
            for e in sweep
        ]
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        ax.plot(sweep, builtin_values, "o-", color="#1565c0", lw=2.2, ms=7,
                label="F.cross_entropy(label_smoothing=eps)")
        ax.plot(sweep, manual_values, "x", color="#2e7d32", ms=10, mew=2.4,
                label="manual (1-eps)*nll + eps*mean(-logp)")
        ax.axhline(builtin_values[0], color="#9e9e9e", ls="--", lw=1.4,
                   label=f"plain CE (eps = 0): {builtin_values[0]:.4f}")
        ax.set_xlabel("label smoothing eps")
        ax.set_ylabel("batch mean loss (same seeded 8x5 batch)")
        ax.set_title("Exercise 2 — the smoothing formula matches the "
                     "built-in slider\n(allclose at every eps; the loss "
                     "floor rises above the plain CE)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_58_ce_nll_loss_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Stability demo
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the naive -log(softmax) path breaks at extreme logits while
    the log_softmax path matches cross_entropy and stays finite.
    """

    gaps: Tuple[float, ...] = (1.0, 10.0, 30.0, 50.0, 60.0, 80.0,
                               90.0, 200.0, 1000.0, 2000.0)

    @staticmethod
    def _losses(gap: float) -> Dict[str, object]:
        """
        All four target-class facts at logits [gap, -gap].

        ``naive_loss`` is -log(F.softmax(x))[target] — positive inf once
        the target probability underflows to 0; ``manual_has_nan`` flags
        the fully manual exp-normalize-log path, whose WINNER entry
        becomes nan once exp overflows (verified on this build: its
        log-prob vector reads [nan, -inf] at gap 1000).
        """
        logits = torch.tensor([[gap, -gap]])
        target = torch.tensor([1])  # the losing (-gap) class
        ce = F.cross_entropy(logits, target).item()
        stable = F.nll_loss(F.log_softmax(logits, dim=-1), target).item()
        naive_logp = torch.log(F.softmax(logits, dim=-1))[0, 1]
        manual_logp = torch.log(
            torch.exp(logits) / torch.exp(logits).sum(dim=-1, keepdim=True)
        )
        naive_loss = (
            float("inf") if torch.isinf(naive_logp) else -naive_logp.item()
        )
        manual_loss = -manual_logp[0, 1].item()  # -inf stays -inf's negation
        if torch.isinf(manual_logp[0, 1]):
            manual_loss = float("inf")
        return {
            "ce": ce,
            "stable": stable,
            "naive_loss": naive_loss,
            "manual_loss": manual_loss,
            "manual_has_nan": bool(torch.isnan(manual_logp).any()),
        }

    def run(self) -> Dict[str, object]:
        """Sweep the gaps and assert which paths survive."""
        rows = []
        for gap in self.gaps:
            values = self._losses(gap)
            rows.append({"gap": gap, **values})
            broken = []
            if values["naive_loss"] == float("inf"):
                broken.append("naive = +inf (log-prob underflowed)")
            if values["manual_has_nan"]:
                broken.append("manual log-probs = nan (exp overflow)")
            print(f"[Ex3] gap {gap:>6}: CE = {values['ce']:.4f} (finite), "
                  f"two-step = {values['stable']:.4f}, "
                  f"naive loss = {values['naive_loss']}, "
                  f"manual loss = {values['manual_loss']}"
                  + (f"  <- {'; '.join(broken)}" if broken else ""))
        # The identity and finiteness hold at EVERY gap, extreme included.
        for row in rows:
            assert row["ce"] == row["ce"] and row["ce"] != float("inf"), row
            assert abs(row["ce"] - row["stable"]) < IDENTITY_ATOL, row
        # The headline verified fact: exactly 2000.0 at logits +1000/-1000.
        at_1000 = self._losses(1000.0)
        assert abs(at_1000["ce"] - 2000.0) < 1e-6, at_1000
        print(f"[Ex3] CE at logits [1000, -1000] is exactly "
              f"{at_1000['ce']} (finite) while the naive path's loss is "
              f"{at_1000['naive_loss']} and the manual path's log-probs "
              f"contain nan ({at_1000['manual_has_nan']})")
        # The naive paths must break somewhere in the sweep.
        first_naive_inf = next(
            (r["gap"] for r in rows if r["naive_loss"] == float("inf")), None)
        first_manual_nan = next(
            (r["gap"] for r in rows if r["manual_has_nan"]), None)
        assert first_naive_inf is not None, \
            "log(F.softmax)) must underflow to -inf somewhere"
        assert first_manual_nan is not None, \
            "the manual exp path must produce nan somewhere"
        print(f"[Ex3] log(F.softmax)) first yields +inf loss at gap "
              f"{first_naive_inf}; the manual exp path first yields nan "
              f"log-probs at gap {first_manual_nan} (float32 limits)")
        # While nothing has overflowed, all paths agree: the naive path is
        # fragile, not wrong (small float32 rounding is expected).
        small = rows[0]
        assert abs(small["naive_loss"] - small["ce"]) < 1e-5, small
        assert abs(small["manual_loss"] - small["ce"]) < 1e-5, small
        return {
            "rows": rows,
            "first_naive_inf": first_naive_inf,
            "first_manual_nan": first_manual_nan,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The target-class loss vs logit gap: who survives."""
        results = self.run()
        rows = results["rows"]
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        gaps = [r["gap"] for r in rows]
        ax.plot(gaps, [r["ce"] for r in rows], "o-", color="#1565c0",
                lw=2.2, ms=6,
                label="cross_entropy / log_softmax path (finite everywhere)")
        finite_naive = [r for r in rows if r["naive_loss"] not in
                        (float("inf"),) and r["naive_loss"] == r["naive_loss"]]
        ax.plot([r["gap"] for r in finite_naive],
                [r["naive_loss"] for r in finite_naive],
                "x", color="#c62828", ms=10, mew=2.2,
                label="naive -log(F.softmax)) (finite points only)")
        finite_manual = [r for r in rows
                         if r["manual_loss"] == r["manual_loss"]
                         and r["manual_loss"] != float("inf")]
        ax.plot([r["gap"] for r in finite_manual],
                [r["manual_loss"] for r in finite_manual],
                "s", color="#6a1b9a", ms=6,
                label="manual exp-normalize-log (finite points only)")
        ax.axvline(results["first_naive_inf"], color="#c62828", ls=":",
                   lw=1.5)
        ax.text(results["first_naive_inf"], 2600,
                f"naive path: log-prob\nunderflows to 0 from gap\n"
                f"{results['first_naive_inf']:.0f} (loss -> +inf)",
                fontsize=8, color="#c62828", ha="left")
        ax.axvline(results["first_manual_nan"], color="#6a1b9a", ls=":",
                   lw=1.5)
        ax.text(results["first_manual_nan"], 1100,
                f"manual path: exp\noverflows from gap\n"
                f"{results['first_manual_nan']:.0f} (nan log-probs)",
                fontsize=8, color="#6a1b9a", ha="left")
        ax.set_xscale("log")
        ax.set_xlabel("logit gap (logits [gap, -gap], target = losing class)")
        ax.set_ylabel("target-class loss")
        ax.set_title("Exercise 3 — the naive softmax path breaks, the "
                     "fused form does not\n(at gap 1000 CE is exactly "
                     "2000.0 and finite)")
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_58_ce_nll_loss_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Identity prover")
    ex1 = Exercise1Solution()
    ex1_path = ex1.plot()
    print(f"[Ex1] figure saved: {ex1_path}")

    section("EXERCISE 2 — Smoothing prover")
    ex2 = Exercise2Solution()
    ex2_path = ex2.plot()
    print(f"[Ex2] figure saved: {ex2_path}")

    section("EXERCISE 3 — Stability demo")
    ex3 = Exercise3Solution()
    ex3_path = ex3.plot()
    print(f"[Ex3] figure saved: {ex3_path}")

    for path in (ex1_path, ex2_path, ex3_path):
        assert path.exists() and path.stat().st_size > 0, \
            f"figure missing: {path}"
    section("DONE")
    print("figures/fig_card_58_ce_nll_loss_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
