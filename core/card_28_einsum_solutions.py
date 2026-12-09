"""
====================================================================
 Module Card 28 — Exercise Solutions: Einstein summation convention
 (einsum)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 28
(card_28_einsum_module.py). The core class EinsumEngine, SEED,
FIGURES_DIR, and section() are imported from the module — never
duplicated — so the learning module stays the single source of truth.

Exercise 1 — Equation translator: for a battery of named operations
(outer product, 2-D matmul, batched matmul, per-batch linear, matrix
trace, sum over dim 1) write the einsum equation for each and assert
allclose against the torch operation.

Exercise 2 — Attention scores einsum: with seeded Q and K of shape
(B, H, S, D), compute scores with "bhqd,bhkd->bhqk", softmax over the
last axis, then the weighted sum with "bhqk,bhkd->bhqd"; assert shapes
and verify one output cell by hand as a weighted sum of D-vectors.

Exercise 3 — Einsum-vs-loop prover: hand-compute "ij,j->i" with an
explicit double loop for a tiny 3x2 case, assert equality with einsum,
and print both results.

SECTION 2 — SOURCE DATASETS

No external dataset exists or is needed: every input tensor is
self-generated synthetic data (CC0 — no license restrictions) drawn
with the fixed SEED = 42 imported from the module (plus two hand-set
integer matrices for Exercise 3, so the loop arithmetic is checkable
by eye). All generation code lives in this file; every run is
byte-identical. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 — the card is a torch.einsum card
- matplotlib >= 3.5 — the three exercise figures
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: EinsumEngine, SEED, FIGURES_DIR, and section() come from the
  module via import; each exercise table is computed by one helper.
- Dataclasses: each exercise is a @dataclass, trivially configurable
  (shapes, tolerances, output paths).
- Single responsibility: each exercise class does exactly one thing;
  plotting is a separate plot() method, never mixed into run().
- Determinism where possible: seeds are fixed and every deterministic
  branch is asserted; nothing here is stochastic, so nothing is
  labeled indicative.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: six named operations each match their einsum equation
  with allclose True (outer "i,j->ij", 2-D matmul "ij,jk->ik", batched
  matmul "bij,bjk->bik", per-batch linear "bij,bj->bi", trace "ii->",
  sum over dim 1 "ij->i"); the table figure
  figures/fig_card_28_einsum_ex1.png is saved, non-blank.
- Exercise 2: seeded Q, K of shape (2, 3, 4, 5) give scores of shape
  (2, 3, 4, 4) and an output of shape (2, 3, 4, 5); the hand-computed
  cell out[0, 1, 2, :] equals the einsum output to 1e-6; the attention
  heatmap figures/fig_card_28_einsum_ex2.png is saved, non-blank.
- Exercise 3: the explicit double loop on a fixed 3x2 matrix and a
  2-vector returns exactly [4.0, 10.0, 16.0], identical to einsum's
  "ij,j->i"; the comparison figure figures/fig_card_28_einsum_ex3.png
  is saved, non-blank.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_28_einsum_solutions.py

Writes figures/fig_card_28_einsum_ex1.png, ..._ex2.png, ..._ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth (DRY).
from card_28_einsum_module import (
    FIGURES_DIR,
    SEED,
    EinsumEngine,
    section,
)


# ======================================================================
# EXERCISE 1 — Equation translator
# ======================================================================

@dataclass
class EquationTranslator:
    """
    A battery of named operations, each paired with its einsum equation.

    The equation is executed through EinsumEngine, so the module's
    validation runs for every row (fail fast) while the reference value
    comes from the named torch operation.
    """

    size: Dict[str, Tuple[int, ...]] = field(default_factory=lambda: {
        "u": (4,), "v": (3,),
        "a2": (2, 3), "b2": (3, 2),
        "ab": (2, 3, 4), "bb": (2, 4, 5),
        "am": (2, 3, 4), "av": (2, 4),   # per-batch linear operands
        "m": (3, 3), "x": (3, 4),
    })

    def _tensors(self) -> Dict[str, torch.Tensor]:
        """Seeded random tensors for every shape above (SEED = 42)."""
        generator = torch.Generator().manual_seed(SEED)
        return {
            name: torch.rand(shape, generator=generator)
            for name, shape in self.size.items()
        }

    def battery(self) -> List[Tuple[str, str, torch.Tensor, torch.Tensor]]:
        """
        One row per named op: (op name, equation, einsum, reference).

        The equations are the answers to the exercise; each is checked
        live against the named torch operation the exercise names.
        """
        t = self._tensors()
        return [
            ("outer product", "i,j->ij",
             EinsumEngine("i,j->ij", (t["u"], t["v"])).run(),
             torch.outer(t["u"], t["v"])),
            ("2-D matmul", "ij,jk->ik",
             EinsumEngine("ij,jk->ik", (t["a2"], t["b2"])).run(),
             t["a2"] @ t["b2"]),
            ("batched matmul", "bij,bjk->bik",
             EinsumEngine("bij,bjk->bik", (t["ab"], t["bb"])).run(),
             torch.bmm(t["ab"], t["bb"])),
            ("per-batch linear", "bij,bj->bi",
             EinsumEngine("bij,bj->bi", (t["am"], t["av"])).run(),
             torch.matmul(t["am"], t["av"].unsqueeze(-1)).squeeze(-1)),
            ("matrix trace", "ii->",
             EinsumEngine("ii->", (t["m"],)).run(),
             t["m"].trace().reshape(())),
            ("sum over dim 1", "ij->i",
             EinsumEngine("ij->i", (t["x"],)).run(),
             t["x"].sum(dim=1)),
        ]


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: translate, assert, and tabulate."""

    def run(self) -> List[Tuple[str, str, str, str]]:
        """Assert every equation matches its torch op; return the table."""
        rows: List[Tuple[str, str, str, str]] = []
        for op_name, equation, got, want in EquationTranslator().battery():
            match = bool(torch.allclose(got, want))
            print(f"[Ex1] {op_name:<16} {equation:<14} allclose: {match}")
            assert match, f"{op_name}: {equation} disagrees with torch op"
            rows.append((op_name, equation, str(tuple(got.shape)), str(match)))
        assert len(rows) == 6, "the battery must cover six named operations"
        return rows

    def plot(self, rows: List[Tuple[str, str, str, str]],
             save_to: Optional[Path] = None) -> Path:
        """Render the translation table as a figure; return the path."""
        fig, ax = plt.subplots(figsize=(7.5, 3.4), constrained_layout=True)
        ax.axis("off")
        table = ax.table(
            cellText=[list(r) for r in rows],
            colLabels=["named torch op", "einsum equation", "shape", "allclose"],
            cellLoc="center", loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.4)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")
        ax.set_title("Exercise 1 — einsum translation battery (all allclose)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_28_einsum_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Attention scores einsum
# ======================================================================

@dataclass
class AttentionPipeline:
    """
    Scaled multi-head attention built from exactly two einsum calls.

    Attributes
    ----------
    shape : tuple
        (B, H, S, D) — batch, heads, sequence positions, channels.
    """

    shape: Tuple[int, int, int, int] = (2, 3, 4, 5)

    def _inputs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Seeded Q and K of shape (B, H, S, D)."""
        generator = torch.Generator().manual_seed(SEED)
        b, h, s, d = self.shape
        q = torch.rand((b, h, s, d), generator=generator)
        k = torch.rand((b, h, s, d), generator=generator)
        return q, k

    def run(self) -> Dict[str, torch.Tensor]:
        """
        The full pipeline: scores -> softmax -> weighted values.

        Returns
        -------
        dict
            ``q``, ``k``, ``scores`` (B, H, S, S), ``weights`` (the
            softmax), and ``out`` (B, H, S, D).
        """
        q, k = self._inputs()
        b, h, s, d = self.shape
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / (d ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        out = torch.einsum("bhqk,bhkd->bhqd", weights, k)
        # Shapes are asserted here so callers never see a silent slip.
        assert tuple(scores.shape) == (b, h, s, s)
        assert tuple(out.shape) == (b, h, s, d)
        return {"q": q, "k": k, "scores": scores,
                "weights": weights, "out": out}

    def hand_check(self, result: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Recompute out[0, 1, 2, :] as an explicit weighted sum of the
        K vectors — the "verify one output cell by hand" requirement.
        """
        weights = result["weights"][0, 1, 2]           # one weight per key
        keys = result["k"][0, 1]                        # (S, D) key vectors
        manual = torch.zeros(keys.shape[1])
        for key_index in range(keys.shape[0]):          # plain weighted sum
            manual = manual + weights[key_index] * keys[key_index]
        return manual


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: run the pipeline and verify one cell."""

    def run(self) -> Dict[str, torch.Tensor]:
        """Run attention, compare the hand cell against einsum's output."""
        pipeline = AttentionPipeline()
        result = pipeline.run()
        manual = pipeline.hand_check(result)
        einsum_cell = result["out"][0, 1, 2, :]
        print(f"[Ex2] scores shape: {tuple(result['scores'].shape)} "
              f"(expected (2, 3, 4, 4))")
        print(f"[Ex2] output  shape: {tuple(result['out'].shape)} "
              f"(expected (2, 3, 4, 5))")
        print(f"[Ex2] hand cell: {manual.tolist()}")
        print(f"[Ex2] einsum   : {[round(x, 6) for x in einsum_cell.tolist()]}")
        assert torch.allclose(manual, einsum_cell, atol=1e-6), \
            "hand-computed cell disagrees with the einsum output"
        print("[Ex2] allclose to 1e-6: True")
        return result

    def plot(self, result: Dict[str, torch.Tensor],
             save_to: Optional[Path] = None) -> Path:
        """Heatmap of one head's attention weights; returns the path."""
        fig, ax = plt.subplots(figsize=(5.4, 4.2), constrained_layout=True)
        weights = result["weights"][0, 0].detach()
        image = ax.imshow(weights, cmap="viridis", aspect="auto")
        ax.set_xlabel("key position k (bhkd)")
        ax.set_ylabel("query position q (bhqd)")
        ax.set_title("Exercise 2 — attention weights [b=0, h=0]\n"
                     "('bhqd,bhkd->bhqk' then softmax)")
        # Colorbar outside the axes; values annotate every cell.
        fig.colorbar(image, ax=ax, shrink=0.85, label="softmax weight")
        for q in range(weights.shape[0]):
            for k in range(weights.shape[1]):
                ax.text(k, q, f"{weights[q, k].item():.2f}",
                        ha="center", va="center", fontsize=7,
                        color="white" if weights[q, k] < 0.5 else "black")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_28_einsum_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Einsum-vs-loop prover
# ======================================================================

@dataclass
class LoopProver:
    """
    Computes "ij,j->i" twice: an explicit double loop versus einsum.

    The data is fixed integers so the loop arithmetic can be checked
    by eye, which is the point of the exercise.
    """

    matrix: torch.Tensor = field(default_factory=lambda: torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))   # 3x2 (i x j)
    vector: torch.Tensor = field(default_factory=lambda: torch.tensor(
        [2.0, 1.0]))                              # (j,)

    def loop_result(self) -> List[float]:
        """Hand computation: for each i, accumulate sum_j A[i, j] * v[j]."""
        a = self.matrix.tolist()
        v = self.vector.tolist()
        out: List[float] = []
        for i in range(len(a)):            # outer loop over rows (axis i)
            total = 0.0
            for j in range(len(v)):        # inner loop over j — the summed axis
                total += a[i][j] * v[j]
            out.append(total)
        return out

    def einsum_result(self) -> torch.Tensor:
        """The one-line reference through the module's engine."""
        return EinsumEngine("ij,j->i", (self.matrix, self.vector)).run()


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: prove loop == einsum, print both."""

    def run(self) -> Tuple[List[float], torch.Tensor]:
        """Compute both ways, print, and assert equality."""
        prover = LoopProver()
        loop = prover.loop_result()
        einsum = prover.einsum_result()
        print(f"[Ex3] loop   'ij,j->i': {loop}")
        print(f"[Ex3] einsum 'ij,j->i': {einsum.tolist()}")
        assert torch.allclose(torch.tensor(loop), einsum, atol=1e-6), \
            "double loop disagrees with einsum"
        assert loop == [4.0, 10.0, 16.0], "hand arithmetic drifted"
        print("[Ex3] allclose to 1e-6: True (1*2+2*1, 3*2+4*1, 5*2+6*1)")
        return loop, einsum

    def plot(self, loop: List[float], einsum: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Side-by-side values plus the absolute difference; returns path."""
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        labels = ["i = 0", "i = 1", "i = 2"]
        axes[0].bar(labels, loop, color="#1f77b4")
        axes[0].set_title("(a) explicit double loop")
        axes[0].set_ylabel("out[i] = sum_j A[i, j] * v[j]")
        axes[1].bar(labels, einsum.tolist(), color="#2e7d32")
        axes[1].set_title('(b) einsum "ij,j->i"')
        axes[2].bar(labels, [abs(l - e) for l, e in
                             zip(loop, einsum.tolist())], color="#c62828")
        axes[2].set_title("(c) absolute difference")
        axes[2].set_ylabel("|loop - einsum|")
        for ax in axes:
            ax.set_ylim(0, 30)  # shared scale: the difference panel reads 0
        fig.suptitle("Exercise 3 — the loop and einsum agree exactly")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_28_einsum_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Equation translator")
    rows = Exercise1Solution().run()
    fig1 = Exercise1Solution().plot(rows)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Attention scores einsum")
    result = Exercise2Solution().run()
    fig2 = Exercise2Solution().plot(result)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Einsum-vs-loop prover")
    loop, einsum = Exercise3Solution().run()
    fig3 = Exercise3Solution().plot(loop, einsum)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_28_einsum_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
