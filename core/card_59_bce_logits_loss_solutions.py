"""
====================================================================
 Module Card 59 — Exercise Solutions: Using nn.BCEWithLogitsLoss
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 59
(card_59_bce_logits_loss_module.py). The core class BCEWithLogitsLab,
SEED, FIGURES_DIR and section() are imported from the module — the
learning module stays the single source of truth (DRY).

Exercise 1 — Stability prover: show the eps-clamped manual formula
matches the fused loss while the clamp stays inactive, then expose
the boundary — at z = -1000 the clamped formula saturates near
-ln(eps) while the exact stable formula y*softplus(-z) +
(1-y)*softplus(z) matches torch, and the naive path is inf.

Exercise 2 — pos_weight prover: verify on this build that pos_weight
multiplies the POSITIVE term inside the loss — the manual weighted
formula matches allclose while the negative-term hypothesis fails.

Exercise 3 — dtype auditor: demonstrate the real dtype errors of this
build (integer targets -> RuntimeError, integer logits ->
NotImplementedError), catch them broadly, and prove the
double-sigmoid trap changes the loss value.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic and self-generated (CC0): the
random batteries come from torch.Generator seeded with the fixed
SEED = 42 imported from the module, and the extreme battery is the
fixed vector [-1000, -3, 0, 3, 1000] with targets [1, 0, 1, 1, 0].
No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the three exercise figures; Agg backend)
- Standard library otherwise: json, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the seed and the section header come from the
  module via import; each manual reference formula is written once.
- Dataclasses: every exercise is a @dataclass holding its own
  configuration (battery size, pos_weight sweep, dtype cases).
- Determinism first: fixed seeds for every battery; the two manual
  hypotheses differ by construction, so every assertion is exact
  or tolerance-checked with a stated tolerance.
- Fail fast: each run() asserts its deterministic outcomes so a
  regression in torch semantics fails loudly at the right exercise.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: on the seeded 200-element battery (|z| <= 15) the
  clamped manual formula matches the fused loss (allclose,
  atol=1e-6); at z = -1000 the clamped element saturates near
  -ln(eps) ~ 16.1 while the exact stable formula returns 1000.0 and
  matches the fused loss; the naive element is +inf. Figure
  figures/fig_card_59_bce_logits_loss_ex1.png saved, non-blank.
- Exercise 2: for pos_weight in {0.5, 1, 2, 4, 8} the fused loss
  matches the positive-term manual formula (allclose, atol=1e-6)
  and the negative-term hypothesis differs wherever positives
  exist (asserted). Figure
  figures/fig_card_59_bce_logits_loss_ex2.png saved, non-blank.
- Exercise 3: integer targets raise RuntimeError and integer logits
  raise NotImplementedError from raw torch on this build (both
  caught and recorded); loss(sigmoid(z)) differs from loss(z)
  (asserted); a JSON audit report is printed. Figure
  figures/fig_card_59_bce_logits_loss_ex3.png saved, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_59_bce_logits_loss_solutions.py

Saves figures/fig_card_59_bce_logits_loss_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, not screens
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating.
from card_59_bce_logits_loss_module import (
    FIGURES_DIR,
    SEED,
    BCEWithLogitsLab,
    section,
)


def _battery(n: int = 200) -> tuple:
    """Seeded (logits, targets) battery with the clamp inactive.

    |z| <= 15 keeps every probability above eps = 1e-7, so the
    clamped manual formula and the fused loss must agree exactly —
    that is the regime Exercise 1 proves first.
    """
    gen = torch.Generator().manual_seed(SEED)
    logits = (torch.randn(n, generator=gen) * 6.0).clamp(-15.0, 15.0)
    targets = (torch.rand(n, generator=gen) < torch.sigmoid(logits)).float()
    return logits, targets


# ======================================================================
# EXERCISE 1 — Stability prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves where the clamped manual formula matches the fused loss."""

    atol: float = 1e-6  # tolerance for the moderate-battery match

    def run(self) -> Dict[str, object]:
        """Assert the match regime, the saturation, and the inf."""
        lab = BCEWithLogitsLab()
        logits, targets = _battery()
        fused = lab.loss(logits, targets)
        clamped = lab.manual_clamped(logits, targets)
        assert torch.allclose(fused, clamped, atol=self.atol), (
            "clamped manual must match the fused loss while the "
            "clamp is inactive (|z| <= 15)"
        )

        # The boundary battery: one element at each interesting logit.
        ext_logits = torch.tensor([-1000.0, -3.0, 0.0, 3.0, 1000.0])
        ext_targets = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
        ext_fused = lab.loss(ext_logits, ext_targets)
        ext_stable = lab.manual_stable(ext_logits, ext_targets)
        ext_clamped = lab.manual_clamped(ext_logits, ext_targets)
        assert torch.allclose(ext_fused, ext_stable, atol=1e-5), (
            "the exact stable formula must match the fused loss at |z| = 1000"
        )
        assert not torch.allclose(ext_fused, ext_clamped, atol=1e-3), (
            "the clamped formula must saturate (not match) at |z| = 1000"
        )
        # The saturated element: y=1 at z=-1000. True penalty: 1000.0.
        elem_clamped = -torch.log(
            torch.sigmoid(torch.tensor(-1000.0)).clamp(1e-7, 1 - 1e-7)
        ).item()
        assert abs(elem_clamped - (-math.log(1e-7))) < 1e-3, (
            "the clamped element should sit at -ln(eps) ~ 16.118"
        )
        elem_fused = nn.BCEWithLogitsLoss(reduction="none")(
            torch.tensor([-1000.0]), torch.tensor([1.0])
        ).item()
        assert abs(elem_fused - 1000.0) < 1e-3, (
            "the fused element penalty at z = -1000 is exactly ~1000.0"
        )
        # The naive path: sigmoid underflows, log(0) = -inf -> +inf.
        naive = -torch.log(torch.sigmoid(torch.tensor(-1000.0)))
        assert torch.isinf(naive) and naive.item() > 0, (
            "the naive path must be +inf at z = -1000"
        )
        print(f"[Ex1] moderate battery: fused {fused.item():.6f} == "
              f"clamped {clamped.item():.6f} (atol {self.atol})")
        print(f"[Ex1] z = -1000: fused element = {elem_fused:.1f}, "
              f"clamped element = {elem_clamped:.3f} (saturates at "
              f"-ln(eps) = {-math.log(1e-7):.3f}), naive = {naive.item()}")
        return {
            "battery_fused": fused.item(),
            "battery_clamped": clamped.item(),
            "extreme_fused_element": elem_fused,
            "extreme_clamped_element": elem_clamped,
            "naive_extreme": naive.item(),
        }

    def plot(self, save_to: Path = None) -> Path:
        """Loss-vs-z curves: exact vs clamped vs naive, plus the gap."""
        z = torch.linspace(-30.0, 5.0, 400)
        exact = nn.functional.softplus(-z)
        clamped = -torch.log(torch.sigmoid(z).clamp(1e-7, 1 - 1e-7))
        naive = -torch.log(torch.sigmoid(z))
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        ax1.plot(z.tolist(), exact.tolist(), color="#2e7d32", lw=2.2,
                 label="fused / exact (log-sigmoid identity)")
        ax1.plot(z.tolist(), clamped.tolist(), color="#ef6c00", lw=2.0,
                 ls="-.", label="manual clamped (eps = 1e-7)")
        finite = torch.isfinite(naive)
        ax1.plot(z[finite].tolist(), naive[finite].tolist(),
                 color="#c62828", lw=1.5, ls=":",
                 label="naive log(sigmoid z)")
        ax1.axvline(-math.log(1.0 / 1e-7 - 1.0), color="#ef6c00",
                    ls="--", lw=1.0)
        ax1.annotate("clamp engages at z ~ -16.1", xy=(-16.5, 17.5),
                     xytext=(-28.0, 24.0), fontsize=8, color="#ef6c00",
                     arrowprops=dict(arrowstyle="->", color="#ef6c00"))
        ax1.set_xlabel("logit z (target y = 1)")
        ax1.set_ylabel("elementwise loss")
        ax1.set_ylim(0, 32)
        ax1.set_title("elementwise formulas")
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                   fontsize=7.5)

        gap = (exact - clamped).abs()
        ax2.plot(z.tolist(), gap.tolist(), color="#6a1b9a", lw=2.0)
        ax2.fill_between(z.tolist(), 0.0, gap.tolist(), color="#6a1b9a",
                         alpha=0.15)
        ax2.set_xlabel("logit z (target y = 1)")
        ax2.set_ylabel("|exact - clamped|")
        ax2.set_title("clamped formula's error vs the fused value\n"
                      "(zero while the clamp is inactive, then unbounded)")
        fig.suptitle("Exercise 1 — stability prover")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_59_bce_logits_loss_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — pos_weight prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves pos_weight multiplies the POSITIVE term on this build."""

    sweep: tuple = (0.5, 1.0, 2.0, 4.0, 8.0)
    atol: float = 1e-6

    def run(self) -> Dict[str, object]:
        """Assert the positive-term hypothesis and refute the other one."""
        lab = BCEWithLogitsLab()
        logits, targets = _battery()
        n_pos = int(targets.sum().item())
        n_neg = int((1 - targets).sum().item())
        assert n_pos > 0 and n_neg > 0, "battery needs both classes"
        results: Dict[str, List[float]] = {"fused": [], "positive_term": [],
                                          "negative_term": []}
        for pw in self.sweep:
            fused = BCEWithLogitsLab(pos_weight=pw).loss(logits, targets)
            positive = lab.manual_pos_weight(logits, targets, pos_weight=pw)
            assert torch.allclose(fused, positive, atol=self.atol), (
                f"pos_weight = {pw}: fused must match the positive-term "
                "manual formula on this build"
            )
            # The rival hypothesis: weight the NEGATIVE term instead.
            p = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
            negative = -(targets * torch.log(p)
                        + pw * (1 - targets) * torch.log(1 - p)).mean()
            results["fused"].append(fused.item())
            results["positive_term"].append(positive.item())
            results["negative_term"].append(negative.item())
            if pw != 1.0:
                assert not torch.allclose(fused, negative, atol=1e-5), (
                    f"pos_weight = {pw}: the negative-term hypothesis "
                    "must NOT match (both classes are present)"
                )
        print(f"[Ex2] battery: {n_pos} positives vs {n_neg} negatives "
              f"(standard recipe pos_weight = num_neg/num_pos = "
              f"{n_neg / n_pos:.2f})")
        for pw, f_val, p_val, n_val in zip(self.sweep, results["fused"],
                                           results["positive_term"],
                                           results["negative_term"]):
            # At pos_weight = 1 the two hypotheses coincide by definition.
            tag = "match" if pw == 1.0 else "differs"
            print(f"[Ex2] pos_weight = {pw:>4}: fused {f_val:.6f} | "
                  f"positive-term {p_val:.6f} (match) | "
                  f"negative-term {n_val:.6f} ({tag})")
        return results

    def plot(self, results: Dict[str, List[float]],
             save_to: Path = None) -> Path:
        """Loss vs pos_weight: the matching line and the diverging one."""
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        ax.plot(self.sweep, results["fused"], "o-", color="#1565c0", lw=2.4,
                label="fused torch loss", zorder=3)
        ax.plot(self.sweep, results["positive_term"], "s--", color="#2e7d32",
                lw=1.8, label="manual: POSITIVE term weighted (matches)",
                zorder=2)
        ax.plot(self.sweep, results["negative_term"], "^:", color="#c62828",
                lw=1.8, label="manual: negative term weighted (refuted)",
                zorder=2)
        # Fills give the panel visual mass and make the growing gap
        # between the two hypotheses readable at a glance.
        ax.fill_between(self.sweep, results["fused"],
                        results["negative_term"], color="#c62828",
                        alpha=0.18, label="gap between the hypotheses")
        ax.fill_between(self.sweep, 0, results["fused"], color="#1565c0",
                        alpha=0.10)
        for pw, f_val in zip(self.sweep, results["fused"]):
            ax.annotate(f"{f_val:.3f}", xy=(pw, f_val), xytext=(0, 8),
                        textcoords="offset points", ha="center",
                        fontsize=8, color="#1565c0")
        ax.set_xlabel("pos_weight")
        ax.set_ylabel("mean loss on the seeded battery")
        ax.set_title("Exercise 2 — pos_weight multiplies the positive term")
        ax.set_ylim(0, max(results["fused"]) * 1.2)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_59_bce_logits_loss_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — dtype auditor
# ======================================================================

@dataclass
class Exercise3Solution:
    """Audits the real dtype errors and the double-sigmoid trap."""

    # Catch broadly: the exact subclass varies by build and device
    # (verified here: RuntimeError for targets, NotImplementedError
    # for logits — both must survive the catch on any host).
    catch: tuple = (TypeError, ValueError, RuntimeError, NotImplementedError)

    def run(self) -> Dict[str, str]:
        """Record the real errors, assert the trap changes the value."""
        logits = torch.tensor([-2.0, -0.5, 0.0, 0.5, 3.0, 8.0])
        targets = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
        audit: Dict[str, str] = {}

        try:
            nn.BCEWithLogitsLoss()(logits, targets.long())
            audit["int targets"] = "NO ERROR (unexpected)"  # pragma: no cover
        except self.catch as exc:
            audit["int targets"] = f"{type(exc).__name__}: {exc}"

        try:
            nn.BCEWithLogitsLoss()(logits.long(), targets)
            audit["int logits"] = "NO ERROR (unexpected)"  # pragma: no cover
        except self.catch as exc:
            audit["int logits"] = f"{type(exc).__name__}: {exc}"

        try:
            BCEWithLogitsLab().loss(logits, targets.long())
            audit["lab guard"] = "NO ERROR (unexpected)"  # pragma: no cover
        except self.catch as exc:
            audit["lab guard"] = f"{type(exc).__name__}: {exc}"

        raw, squashed = BCEWithLogitsLab().double_sigmoid_pair(logits, targets)
        assert not torch.allclose(raw, squashed), (
            "loss(sigmoid(z)) must differ from loss(z) — the double-sigmoid trap"
        )
        audit["loss(z)"] = f"{raw.item():.6f}"
        audit["loss(sigmoid(z))"] = f"{squashed.item():.6f}"

        print(f"[Ex3] int targets -> {audit['int targets']}")
        print(f"[Ex3] int logits -> {audit['int logits']}")
        print(f"[Ex3] lab pre-check -> {audit['lab guard']}")
        print(f"[Ex3] loss(z) = {audit['loss(z)']} vs "
              f"loss(sigmoid(z)) = {audit['loss(sigmoid(z))']} (DIFFER)")
        # Deterministic branch assertions for THIS build (broad classes,
        # so a GPU host naming a cuda kernel still passes).
        assert "RuntimeError" in audit["int targets"], (
            "integer targets must raise RuntimeError on this build"
        )
        assert "NotImplementedError" in audit["int logits"], (
            "integer logits must raise NotImplementedError on this build"
        )
        return audit

    def plot(self, audit: Dict[str, str], save_to: Path = None) -> Path:
        """Bar chart of the trap plus the audit table."""
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11.0, 4.2), constrained_layout=True
        )
        values = [float(audit["loss(z)"]), float(audit["loss(sigmoid(z))"])]
        bars = ax1.bar(["loss(z)\nraw logits", "loss(sigmoid(z))\ndouble-sigmoid"],
                       values, color=["#2e7d32", "#c62828"], width=0.55)
        for bar, value in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{value:.4f}", ha="center", va="bottom", fontsize=10)
        ax1.set_ylabel("mean fused loss")
        ax1.set_ylim(0, max(values) * 1.25)
        ax1.set_title("the double-sigmoid trap changes the loss")

        rows = [
            ("dtype case", "real behavior on this build"),
            ("int targets", audit["int targets"]),
            ("int logits", audit["int logits"]),
            ("lab pre-check", audit["lab guard"]),
        ]
        table = ax2.table(cellText=rows[1:], colLabels=rows[0],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.6)
        ax2.axis("off")
        ax2.set_title("dtype audit")
        fig.suptitle("Exercise 3 — dtype auditor")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_59_bce_logits_loss_ex3.png"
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
    section("EXERCISE 1 — Stability prover")
    ex1 = Exercise1Solution()
    ex1.run()
    ex1_path = ex1.plot()
    print(f"[Ex1] figure saved: {ex1_path}")

    section("EXERCISE 2 — pos_weight prover")
    ex2 = Exercise2Solution()
    results = ex2.run()
    ex2_path = ex2.plot(results)
    print(f"[Ex2] figure saved: {ex2_path}")

    section("EXERCISE 3 — dtype auditor")
    ex3 = Exercise3Solution()
    audit = ex3.run()
    ex3_path = ex3.plot(audit)
    print(f"[Ex3] figure saved: {ex3_path}")
    # A JSON artifact next to the figure: machine-readable audit trail.
    audit_path = Path(__file__).resolve().parent / "card_59_dtype_audit.json"
    audit_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"[Ex3] audit JSON written: {audit_path}")

    for path in (ex1_path, ex2_path, ex3_path):
        assert path.exists() and path.stat().st_size > 0, f"figure missing: {path}"
    section("DONE")
    print("figures/fig_card_59_bce_logits_loss_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
