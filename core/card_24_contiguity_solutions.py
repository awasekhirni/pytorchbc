"""
====================================================================
 Module Card 24 — Exercise Solutions: Contiguous memory layout
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 24 (card_24_contiguity_module.py). It imports the core class
ContiguityChecker, its static contiguous_strides, SEED, FIGURES_DIR
and section() from the module — never copy-pasting them — so the
learning module stays the single source of truth (DRY).

Exercise 1 — Stride calculator: given a shape tuple, compute the
row-major contiguous strides by the product rule and verify the
result against .stride() for a battery of shapes.

Exercise 2 — Contiguity auditor: for the ops (permute, transpose,
expand, x[::2], flip) build a table of (is_contiguous, strides), fix
every non-contiguous result with .contiguous(), then assert value
equality everywhere and a data_ptr change ONLY where the flag was
False.

Exercise 3 — Address-of-element prover: implement
linear_index(strides, idx) = sum(i * s) and verify that for
contiguous tensors t.flatten()[lin] == t[tuple(idx)] for many idx;
then show one case where the naive formula disagrees for a
non-contiguous tensor and explain why.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are tiny synthetic tensors built inline from
torch.arange / torch.rand with the fixed SEED = 42 (a seeded
torch.Generator produces the random shapes of Exercise 1), so every
run is bit-identical. All values are self-generated (CC0 — no
license restrictions); no dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1 figure; Agg backend, headless-safe)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the stride rule, the SEED, and the figures directory come
  from the module via import; linear_index exists once and is
  reused by every index of Exercise 3.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism first: shapes come from a seeded generator, all
  outcomes are asserted; nothing stochastic is measured here, so no
  indicative labels are needed.
- Fail fast: shape inputs reused from the module's validator, so
  bad batteries raise before any torch call is made.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for every battery shape (seeded random shapes plus
  fixed empty and 0-dim edge shapes) the product rule equals
  torch's .stride(); the assertion count is printed; the figure
  figures/fig_card_24_contiguity_ex1.png shows every predicted
  stride landing on the torch-stride diagonal.
- Exercise 2: the audit table prints one line per op with shape,
  strides, and contiguity; on this build flip() reports contiguous
  True (a fresh copy — verified, see module SECTION 3), while
  permute, transpose, expand and x[::2] report False; every fixed
  tensor equals its source, and data_ptr changed exactly where the
  flag was False (asserted).
- Exercise 3: for a contiguous (3, 4) tensor all 12 indices satisfy
  t.flatten()[linear_index(...)] == t[idx] (asserted); for its
  transpose the naive equality fails for most indices and the count
  of failures is printed, with the explanation that flatten follows
  logical order while the stride formula computes a storage offset.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_24_contiguity_solutions.py

Saves figures/fig_card_24_contiguity_ex1.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the stride rule, the seed, and the figures directory (DRY).
from card_24_contiguity_module import (
    FIGURES_DIR,
    SEED,
    ContiguityChecker,
    section,
)


# ======================================================================
# EXERCISE 1 — Stride calculator (product rule vs torch.stride())
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Computes contiguous strides by the product rule and proves them
    against torch for a seeded battery of shapes.

    Attributes
    ----------
    n_random : int
        How many random shapes the seeded generator contributes.
    max_ndim : int
        Largest number of dimensions for a random shape.
    """

    n_random: int = 12
    max_ndim: int = 4

    def battery(self) -> List[Tuple[int, ...]]:
        """Seeded random shapes plus the fixed edge shapes from the
        module's assumptions (empty dims, size-1 dims, 0-dim)."""
        generator = torch.Generator().manual_seed(SEED)
        shapes: List[Tuple[int, ...]] = []
        for _ in range(self.n_random):
            ndim = int(torch.randint(1, self.max_ndim + 1, (1,),
                                     generator=generator).item())
            sizes = torch.randint(0, 6, (ndim,), generator=generator)
            shapes.append(tuple(int(s) for s in sizes))
        # Fixed edges: empties, size-1 dims, and the 0-dim case.
        shapes += [(0, 3), (3, 0), (1, 7), (7, 1), (2, 1, 5), (1, 1), ()]
        return shapes

    def run(self) -> Dict[str, object]:
        """Verify the rule against torch for the whole battery."""
        checker = ContiguityChecker(torch.empty(0))
        rows: List[Dict[str, object]] = []
        for shape in self.battery():
            report = checker.stride_check(shape)
            assert report["match"], (
                f"product rule failed for {shape}: torch "
                f"{report['torch_strides']} vs rule "
                f"{report['rule_strides']}"
            )
            rows.append(report)
        print(f"[Ex1] {len(rows)} shapes verified: rule == .stride() "
              "for every one (incl. empty and 0-dim shapes)")
        print(f"[Ex1] examples: "
              + "; ".join(f"{r['shape']}->{r['torch_strides']}"
                          for r in rows[:4]))
        return {"rows": rows, "checked": len(rows)}

    def plot(self, rows: List[Dict[str, object]],
             save_to: Path | None = None) -> Path:
        """
        Scatter every predicted stride value against torch's value:
        a perfect diagonal proves the rule, wrong predictions would
        fall off the line.
        """
        predicted: List[int] = []
        actual: List[int] = []
        for row in rows:
            predicted.extend(row["rule_strides"])
            actual.extend(row["torch_strides"])
        fig, ax = plt.subplots(figsize=(5.4, 4.4), constrained_layout=True)
        ax.scatter(predicted, actual, s=55, color="#1f77b4",
                   label="one stride value per shape")
        top = max(max(predicted), max(actual)) + 1
        ax.plot([0, top], [0, top], color="#c62828", linewidth=1.8,
                linestyle="--", label="perfect agreement (y = x)")
        # Grid lines add the visual ruler that makes "on the diagonal"
        # checkable by eye on a sparsely populated scatter.
        ax.grid(True, alpha=0.55, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("product-rule stride value")
        ax.set_ylabel("torch .stride() value")
        ax.set_title("Exercise 1 — product rule vs torch, "
                     f"{len(predicted)} strides")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18))
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_24_contiguity_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Contiguity auditor
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Audits the five named ops, fixes non-contiguous results, and
    asserts the fix contract: values always equal, data_ptr changed
    exactly where the contiguity flag was False.
    """

    def run(self) -> List[Dict[str, object]]:
        """Build the audit table and verify the fix contract."""
        torch.manual_seed(SEED)
        base = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        flat = base.reshape(-1)
        candidates: List[Tuple[str, torch.Tensor]] = [
            ("permute(2, 0, 1)", base.permute(2, 0, 1)),
            ("transpose(0, 1)", base.transpose(0, 1)),
            ("expand(2, 3, 4)", base[:, :1, :].expand(2, 3, 4)),
            ("x[::2]", flat[::2]),
            ("flip(0)", base.flip(0)),
        ]
        rows: List[Dict[str, object]] = []
        for label, tensor in candidates:
            was_contiguous = tensor.is_contiguous()
            ptr_before = tensor.data_ptr()
            fixed = tensor.contiguous()
            copied = fixed.data_ptr() != ptr_before
            # The contract: a copy happens ONLY for non-contiguous
            # inputs, and values are always preserved exactly.
            assert copied == (not was_contiguous), (
                f"{label}: copied={copied} but contiguous="
                f"{was_contiguous}"
            )
            assert torch.equal(fixed, tensor), f"{label}: value drift"
            assert fixed.is_contiguous(), f"{label}: fix failed"
            rows.append({
                "op": label,
                "shape": tuple(tensor.shape),
                "strides": tuple(tensor.stride()),
                "contiguous": was_contiguous,
                "fixed_ptr_changed": copied,
            })
        for row in rows:
            print(f"[Ex2] {row['op']:<16} shape={str(row['shape']):<10} "
                  f"strides={str(row['strides']):<12} "
                  f"contiguous={row['contiguous']!s:<5} "
                  f"ptr_changed={row['fixed_ptr_changed']}")
        n_fixed = sum(1 for row in rows if not row["contiguous"])
        print(f"[Ex2] {n_fixed} of {len(rows)} ops needed the fix; "
              "on this build flip() is a contiguous copy (verified)")
        return rows


# ======================================================================
# EXERCISE 3 — Address-of-element prover
# ======================================================================

def linear_index(strides: Sequence[int], idx: Sequence[int]) -> int:
    """
    Storage offset of element ``idx`` for stride list ``strides``:
    sum(index * stride) — the address arithmetic from the module.

    Parameters
    ----------
    strides : sequence of int
        The tensor's .stride() tuple.
    idx : sequence of int
        The element's index, one entry per dimension.
    """
    if len(strides) != len(idx):
        raise ValueError(
            f"strides has {len(strides)} entries but idx has {len(idx)}"
        )
    return sum(i * s for i, s in zip(idx, strides))


@dataclass
class Exercise3Solution:
    """
    Proves the naive flatten-index formula on a contiguous tensor,
    then shows exactly where it breaks for a transposed one.
    """

    def run(self) -> Dict[str, object]:
        """
        Verify all indices on the contiguous tensor, count the
        failures on its transpose, and explain the difference.
        """
        # Values deliberately differ from their positions so a lucky
        # match cannot mask a formula error.
        base = torch.arange(12).reshape(3, 4) * 10 + 7  # 7, 17, ...
        flat = base.flatten()

        ok = 0
        for i in range(3):
            for j in range(4):
                lin = linear_index(base.stride(), (i, j))
                assert flat[lin] == base[i, j], f"contiguous case ({i},{j})"
                ok += 1
        print(f"[Ex3] contiguous (3, 4): {ok}/12 indices satisfy "
              "flatten()[stride-offset] == element")

        transposed = base.transpose(0, 1)  # (4, 3), strides (1, 4)
        tflat = transposed.flatten()
        good = bad = 0
        example: Dict[str, int] = {}
        for i in range(4):
            for j in range(3):
                lin = linear_index(transposed.stride(), (i, j))
                if tflat[lin] == transposed[i, j]:
                    good += 1  # luck: storage offset == logical position
                else:
                    bad += 1
                    if not example:
                        example = {"idx": i * 10 + j, "offset": lin,
                                   "formula_value": int(tflat[lin]),
                                   "true_value": int(transposed[i, j])}
        assert bad > 0, "the transposed case must break the formula"
        print(f"[Ex3] transposed (4, 3): {good} lucky matches, "
              f"{bad} failures of the naive formula")
        print(f"[Ex3] failure example: element ({example['idx'] // 10},"
              f"{example['idx'] % 10}) -> stride offset "
              f"{example['offset']}, flatten()[offset] = "
              f"{example['formula_value']} but the element is "
              f"{example['true_value']}")
        print("[Ex3] why: flatten() walks elements in LOGICAL order, "
              "while the stride formula computes a STORAGE offset; "
              "the two orders coincide exactly when the tensor is "
              "contiguous (row-major), and only by luck otherwise")
        return {"ok_contiguous": ok, "failures_transposed": bad,
                "example": example}


# ======================================================================
# DRIVER
# ======================================================================

@dataclass
class SolutionsDriver:
    """Runs the three exercises in order under their section headers."""

    exercise1: Exercise1Solution = field(default_factory=Exercise1Solution)
    exercise2: Exercise2Solution = field(default_factory=Exercise2Solution)
    exercise3: Exercise3Solution = field(default_factory=Exercise3Solution)

    def main(self) -> None:
        """Run all three solutions and print a DONE line."""
        section("EXERCISE 1 — Stride calculator")
        result1 = self.exercise1.run()
        fig_path = self.exercise1.plot(result1["rows"])
        print(f"[Ex1] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0

        section("EXERCISE 2 — Contiguity auditor")
        self.exercise2.run()

        section("EXERCISE 3 — Address-of-element prover")
        self.exercise3.run()

        section("DONE")
        print("figures/fig_card_24_contiguity_ex1.png written")


if __name__ == "__main__":
    SolutionsDriver().main()
