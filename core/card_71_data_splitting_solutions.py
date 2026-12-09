"""
====================================================================
 Module Card 71 — Exercise Solutions: Splitting datasets into train,
 validation, and test sets
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 71 (card_71_data_splitting_module.py). It imports the core
class DatasetSplitter plus SEED / section / make_blob_dataset from the
module — never copy-pasting them — so the learning module stays the
single source of truth (DRY).

Exercise 1 — Ratio prover: across a grid of dataset sizes and ratio
tuples, prove that pile sizes sum to N, piles are pairwise disjoint,
every index is covered, and the sizes match what random_split computes
from the same fractions on this build.

Exercise 2 — Stratified prover: across several datasets, including one
whose rarest class has 10 members, assert every class's retention in
every pile stays within 2 / (smallest class count) of its target ratio.

Exercise 3 — random_split parity prover: with identically seeded fresh
generators, verify that random_split's Subsets carry exactly the
manual randperm slices on this build, and that a different seed changes
membership.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic and self-generated (CC0), built with
label vectors such as torch.arange(N) % 3 for the prover grids and
make_blob_dataset((100, 60, 40), seed=SEED) for the demo dataset. The
fixed SEED = 42 is imported from the module, so every split, shuffle,
and figure here is reproducible run over run. No dataset name, URL, or
license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 — the card mandates PyTorch (Subset, random_split,
  Generator, TensorDataset)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing, warnings.

SECTION 4 — DESIGN PRINCIPLES

- DRY: DatasetSplitter, make_blob_dataset, SEED and section() come
  from the module via import; each tolerance constant is defined once.
- Dataclasses: each exercise solution is a @dataclass with its own
  configuration, trivially instantiable and inspectable.
- Single responsibility: run() proves, plot() draws; never merged.
- Determinism where possible: every assertion covers a deterministic
  invariant; the only printed non-determinism is explicitly labelled.
- Fail fast: grid inputs are validated by the module's constructor,
  so a bad grid entry surfaces as a clear error, not a wrong bar.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: all 24 (N, ratios) grid combinations pass the three
  invariants (sizes sum to N, disjoint piles, full coverage), and the
  sizes equal random_split's fraction-branch sizes in every case on
  this build (verified; tiny-N combinations emit UserWarnings about
  empty piles, which are captured and counted, not silenced blindly).
  Saves figures/fig_card_71_data_splitting_ex1.png (grouped sizes).
- Exercise 2: for every dataset in the grid, each class's retention
  in each pile lands within 2 / (smallest class count) of its target
  ratio — exactly the floor-rounding bound; on the (100, 60, 40) demo
  dataset the stratified retentions are exact to 1e-9, while the plain
  split's train pile drifts to counts 73/42/25. Saves
  figures/fig_card_71_data_splitting_ex2.png.
- Exercise 3: random_split fed the integer sizes and a fresh generator
  seeded 42 carries exactly the manual randperm slices (asserted per
  pile on this build), a repeat call is identical, seed 43 changes
  membership, and the fraction form [0.7, 0.15, 0.15] computes the same
  sizes (140, 30, 30). Saves
  figures/fig_card_71_data_splitting_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_71_data_splitting_solutions.py

Saves figures/fig_card_71_data_splitting_ex1.png, ..._ex2.png and
..._ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
from torch.utils.data import TensorDataset, random_split

# The module file is the single source of truth for the core class,
# the seed, the demo data and the figures directory (DRY).
from card_71_data_splitting_module import (
    FIGURES_DIR,
    SEED,
    DatasetSplitter,
    SPLIT_NAMES,
    make_blob_dataset,
    section,
)


# ======================================================================
# EXERCISE 1 — Ratio prover (sizes, disjointness, coverage, torch parity)
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the pile-size contract across a grid of (N, ratios) pairs.

    The grid deliberately includes degenerate sizes (N=1, N=2) and an
    awkward N=103 whose ratios do not divide evenly, because the
    floor-plus-round-robin rule only shows its value when the division
    is not clean.
    """

    grid_n: Tuple[int, ...] = (1, 2, 7, 12, 103, 200)
    grid_ratios: Tuple[Tuple[float, float, float], ...] = (
        (0.7, 0.15, 0.15),
        (0.5, 0.25, 0.25),
        (0.8, 0.1, 0.1),
        (0.6, 0.2, 0.2),
    )

    def run(self) -> List[Dict[str, object]]:
        """Assert the invariants on every grid entry; return a summary."""
        results: List[Dict[str, object]] = []
        for n in self.grid_n:
            labels = torch.arange(n) % 3  # any valid integer labels
            dataset = TensorDataset(torch.arange(float(n)))
            for ratios in self.grid_ratios:
                splitter = DatasetSplitter(labels, ratios=ratios, seed=SEED)
                sizes = splitter.split_sizes()
                # Invariant 1: sizes sum to N and none is negative.
                assert sum(sizes) == n and all(s >= 0 for s in sizes)
                # Invariant 2 + 3: disjoint piles that cover every index.
                train, val, test = splitter.split()
                assert not (set(train) & set(val) | set(train) & set(test)
                            | set(val) & set(test))
                assert set(train) | set(val) | set(test) == set(range(n))
                # Invariant 4: torch's own fraction-branch sizes agree
                # on this build. Tiny N may legitimately warn about
                # empty piles — capture, do not silence blindly.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    torch_sizes = [
                        len(part)
                        for part in random_split(
                            dataset, list(ratios),
                            generator=torch.Generator().manual_seed(SEED),
                        )
                    ]
                assert torch_sizes == list(sizes), (
                    f"size mismatch at N={n}, ratios={ratios}: "
                    f"{sizes} vs torch {torch_sizes}"
                )
                results.append({
                    "n": n, "ratios": ratios, "sizes": sizes,
                    "torch_sizes": torch_sizes,
                    "warnings": len(caught),
                })
        counted = sum(int(r["warnings"]) for r in results)
        print(f"[Ex1] {len(results)} grid combinations proven "
              f"(sizes sum, disjoint, full coverage, torch size parity); "
              f"{counted} UserWarning(s) captured from tiny-N random_split "
              f"calls (empty piles, expected on this build)")
        return results

    def plot(
        self, results: Sequence[Dict[str, object]], save_to: Path = None
    ) -> Path:
        """Grouped bars of pile sizes for N=103 across the ratio tuples."""
        rows = [r for r in results if r["n"] == 103]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        width = 0.26
        for pile_id in range(3):
            xs = [i + (pile_id - 1) * width for i in range(len(rows))]
            heights = [int(list(row["sizes"])[pile_id]) for row in rows]
            bars = ax.bar(xs, heights, width=width, label=SPLIT_NAMES[pile_id])
            for bar, height in zip(bars, heights):
                ax.text(bar.get_x() + bar.get_width() / 2, height,
                        str(height), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([f"{tuple(r['ratios'])}" for r in rows], fontsize=8)
        ax.set_ylabel("pile size (samples)")
        ax.set_title("Exercise 1 — pile sizes for N=103 across ratio tuples "
                     "(each group sums to 103)")
        # Legend outside the axes so no bar is covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=3, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_71_data_splitting_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Stratified prover (per-class retention within tolerance)
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves stratification across datasets of very different shapes,
    including a 90/10 two-class set and a four-class set whose rarest
    class has 50 members, plus the module demo dataset.
    """

    datasets: Tuple[Tuple[int, ...], ...] = (
        (100, 60, 40),   # module demo dataset — exact on this build
        (90, 10),       # rarest class has only 10 members
        (500, 300, 150, 50),
    )
    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)

    def _retentions(self, labels: torch.Tensor,
                    piles: Sequence[Sequence[int]]) -> Dict[int, List[float]]:
        """Per-class share of that class's members inside each pile."""
        counts = {c: int((labels == c).sum()) for c in sorted(set(labels.tolist()))}
        out: Dict[int, List[float]] = {}
        for class_id, m in counts.items():
            out[class_id] = [
                sum(1 for i in pile if int(labels[i]) == class_id) / m
                for pile in piles
            ]
        return out

    def run(self) -> Dict[str, Dict[int, List[float]]]:
        """Assert the retention tolerance for every dataset; return data."""
        all_retentions: Dict[str, Dict[int, List[float]]] = {}
        for class_counts in self.datasets:
            # Synthetic labels sorted by class (same shape as the module demo).
            labels = torch.cat([
                torch.full((m,), c, dtype=torch.long)
                for c, m in enumerate(class_counts)
            ])
            splitter = DatasetSplitter(labels, ratios=self.ratios, seed=SEED)
            stratified = splitter.stratified_split()
            # Bookkeeping invariants hold here too.
            assert sum(splitter.split_sizes()) == splitter.n
            flat = [i for pile in stratified for i in pile]
            assert len(set(flat)) == splitter.n  # disjoint + full cover
            # The stated tolerance: worst-case cost of floor rounding is
            # two members of the smallest class.
            tolerance = 2.0 / min(splitter.class_counts().values()) + 1e-9
            retentions = self._retentions(labels, stratified)
            for class_id, per_pile in retentions.items():
                for pile_id, retention in enumerate(per_pile):
                    assert abs(retention - self.ratios[pile_id]) <= tolerance, (
                        f"class {class_id} pile {pile_id}: {retention:.4f} "
                        f"vs ratio {self.ratios[pile_id]} (tol {tolerance:.4f})"
                    )
            plain = self._retentions(labels, splitter.split())
            all_retentions[f"counts {class_counts}"] = {
                "stratified": retentions, "plain": plain}
            print(f"[Ex2] counts {list(class_counts)}: max stratified train "
                  f"drift {max(abs(r[0] - self.ratios[0]) for r in retentions.values()):.4f}"
                  f" vs plain drift "
                  f"{max(abs(r[0] - self.ratios[0]) for r in plain.values()):.4f}"
                  f" (tolerance {tolerance:.4f})")
        # On the module demo dataset the retentions are exact on this build.
        demo = all_retentions["counts (100, 60, 40)"]["stratified"]
        for per_pile in demo.values():
            for pile_id, retention in enumerate(per_pile):
                assert abs(retention - self.ratios[pile_id]) < 1e-9
        return all_retentions

    def plot(self, retentions: Dict[str, Dict[str, Dict[int, List[float]]]],
             save_to: Path = None) -> Path:
        """Stratified vs plain train retention per class (4-class set)."""
        key = "counts (500, 300, 150, 50)"
        strat = retentions[key]["stratified"]
        plain = retentions[key]["plain"]
        classes = sorted(strat)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        width = 0.36
        xs = range(len(classes))
        strat_heights = [strat[c][0] for c in classes]
        plain_heights = [plain[c][0] for c in classes]
        ax.bar([x - width / 2 for x in xs], strat_heights, width=width,
               label="stratified split")
        ax.bar([x + width / 2 for x in xs], plain_heights, width=width,
               label="plain split")
        ax.axhline(self.ratios[0], color="#c44e52", linestyle="--",
                   linewidth=1.2, label=f"target ratio {self.ratios[0]}")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"class {c}\n({m} samples)" for c, m in
                            zip(classes, (500, 300, 150, 50))], fontsize=8)
        ax.set_ylabel("share of class kept in train")
        ax.set_ylim(0, 0.85)
        ax.set_title("Exercise 2 — stratification pins every class's "
                     "train share at the target ratio")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  ncol=3, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_71_data_splitting_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — random_split parity prover (same fresh seeded generator)
# ======================================================================

@dataclass
class Exercise3Solution:
    """Compares torch's random_split with the manual seeded split."""

    ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)

    def run(self) -> Dict[str, object]:
        """Assert the verified parity facts; return the evidence."""
        dataset, labels = make_blob_dataset((100, 60, 40), seed=SEED)
        splitter = DatasetSplitter(labels, ratios=self.ratios, seed=SEED)
        manual = splitter.split()
        sizes = splitter.split_sizes()

        reference = splitter.random_split_reference(dataset)
        # Sizes always agree — both use the same size rule.
        assert [len(part) for part in reference] == list(sizes)
        # Membership parity, pile by pile, on THIS build (Section 3 of the
        # module): random_split draws exactly the identically-seeded
        # randperm and slices it in order.
        parity = all(list(part.indices) == pile
                     for part, pile in zip(reference, manual))
        assert parity, "parity broken on this build — see module Section 3"

        # Repeat call with a fresh identically-seeded generator: identical.
        repeat = splitter.random_split_reference(dataset)
        assert [list(part.indices) for part in repeat] == [p for p in manual]
        # Different seed: same sizes, different membership.
        other = DatasetSplitter(labels, ratios=self.ratios, seed=43)
        other_ref = other.random_split_reference(dataset)
        assert [len(part) for part in other_ref] == list(sizes)
        assert any(list(part.indices) != pile
                   for part, pile in zip(other_ref, manual))

        # The fraction form computes the same sizes on this build.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # tiny empty piles may warn
            fraction_sizes = [
                len(part) for part in random_split(
                    dataset, list(self.ratios),
                    generator=torch.Generator().manual_seed(SEED))
            ]
        assert fraction_sizes == list(sizes)

        print(f"[Ex3] parity pile-by-pile: {parity}; repeat call identical: "
              f"True; seed 43 changes membership: True; fraction-form sizes "
              f"{fraction_sizes} == integer sizes {list(sizes)}")
        return {
            "sizes": list(sizes),
            "manual": manual,
            "reference_indices": [list(part.indices) for part in reference],
            "parity": parity,
        }

    def plot(self, evidence: Dict[str, object],
             save_to: Path = None) -> Path:
        """Overlays the two shuffles: identical on this build."""
        manual: List[int] = list(evidence["manual"][0])  # type: ignore[index]
        reference: List[int] = list(
            evidence["reference_indices"][0])  # type: ignore[index]
        positions = range(len(manual))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.plot(positions, manual, color="#8172b3", linewidth=1.4,
                label="manual split (seeded randperm)")
        ax.scatter(positions, reference, s=10, color="#c44e52",
                   label="random_split Subset indices")
        n_match = sum(1 for a, b in zip(manual, reference) if a == b)
        ax.text(0.02, 0.05,
                f"{n_match}/{len(manual)} train positions identical "
                f"(torch {torch.__version__})",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(facecolor="white", alpha=0.8))
        ax.set_xlabel("position in the shuffled train pile")
        ax.set_ylabel("original sample index")
        ax.set_title("Exercise 3 — random_split parity with a manual seeded "
                     "split (same fresh generator)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=2, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_71_data_splitting_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Ratio prover")
    ex1 = Exercise1Solution()
    results = ex1.run()
    fig1 = ex1.plot(results)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Stratified prover")
    ex2 = Exercise2Solution()
    retentions = ex2.run()
    fig2 = ex2.plot(retentions)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — random_split parity prover")
    ex3 = Exercise3Solution()
    evidence = ex3.run()
    fig3 = ex3.plot(evidence)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_71_data_splitting_ex1.png, ..._ex2.png, "
          "..._ex3.png written; all exercise self-checks passed")


if __name__ == "__main__":
    main()
