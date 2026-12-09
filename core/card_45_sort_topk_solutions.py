"""
====================================================================
 Module Card 45 — Exercise Solutions: Sorting tensors and getting
 top-k values
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 45 (card_45_sort_topk_module.py). It imports SortTopK, SEED,
FIGURES_DIR, and section() from the module — never copy-pasting the
core — so the learning module stays the single source of truth (DRY).

Exercise 1 — Round-trip prover: assert that x[sort_indices] ==
sorted_values and that argsort equals sort's indices, for both
ascending and descending order, on a seeded random battery plus the
toy scores.

Exercise 2 — Median-via-sort: implement the median from sort and from
kthvalue, assert equality with torch.median on odd lengths, and
DOCUMENT (not assert-against-the-mean) the even-length lower-middle
behavior verified on this build.

Exercise 3 — Leaderboard: map topk(3) of the toy scores to player
names, assert the values are the 3 largest in descending order and
the indices point at the right players.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic self-generated values (CC0) built
with the fixed SEED = 42 imported from the module: the seeded random
battery of the round-trip prover and the median battery. The toy
scores [3.0, 1.0, 4.0, 1.5, 9.0] with players ada, ben, cy, dee, eli
are imported from the module so the two files can never drift apart.
No dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; sort / argsort / topk /
  kthvalue / median are the exercised APIs)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: SortTopK, TOY_SCORES, TOY_PLAYERS, SEED, FIGURES_DIR, and
  section() come from the module via import; the leaderboard solution
  reuses the module's own topk instead of re-implementing selection.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Assert the specified, document the observed: odd-length medians are
  asserted against torch.median, while the even-length lower-middle
  behavior is printed as a verified observation and deliberately NOT
  asserted against the mean — the professionally honest split.
- Determinism everywhere: the seed fixes every random input, so every
  assertion is exact (torch.equal) rather than tolerance-based.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for the toy scores and a seeded 500-element random
  battery, in BOTH ascending and descending order,
  x[sort_indices] == sorted_values holds exactly and
  argsort(x) == sort(x).indices holds exactly; all four combinations
  print True and are asserted.
- Exercise 2: median via sort and median via kthvalue equal
  torch.median exactly on every odd-length battery (lengths 1, 3, 5,
  7, 101 seeded); for every even-length battery the three agree on
  the LOWER middle element, the printed documentation states the
  observed rule (2.0 for [1.0, 2.0, 3.0, 4.0], never the mean 3.0),
  and the mean is computed and printed to show the difference
  without asserting against it.
- Exercise 3: the leaderboard maps topk(3) to (name, score, index)
  triples eli 9.0, cy 4.0, ada 3.0; the values are asserted to be the
  3 largest in descending order and the indices asserted to point at
  the right players via a gather; the podium figure is saved as
  figures/fig_card_45_sort_topk_ex3.png (non-blank).
- The file exits 0 only after every assertion above passed.

SECTION 6 — HOW TO RUN

    python card_45_sort_topk_solutions.py

Saves figures/fig_card_45_sort_topk_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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

# The module file is the single source of truth for the core class, the
# toy data, the seed, the figures directory, and the section printer —
# importing beats duplicating (DRY).
from card_45_sort_topk_module import (
    FIGURES_DIR,
    SEED,
    TOY_PLAYERS,
    TOY_SCORES,
    SortTopK,
    section,
)


# ======================================================================
# EXERCISE 1 — Round-trip prover
# ======================================================================

@dataclass
class RoundTripProver:
    """Proves x[indices] == values and argsort == sort indices, both ways."""

    def batteries(self) -> Dict[str, torch.Tensor]:
        """The toy scores plus a seeded random battery."""
        generator = torch.Generator().manual_seed(SEED)
        return {
            "toy scores": torch.tensor(TOY_SCORES),
            "seeded random (500)": torch.randn(500, generator=generator),
        }

    def run(self) -> Dict[str, bool]:
        """Assert the round trip and the argsort equivalence, both orders."""
        results: Dict[str, bool] = {}
        for name, x in self.batteries().items():
            for descending in (False, True):
                values, indices = torch.sort(x, descending=descending)
                rebuilt = x[indices]  # THE round trip under test
                argsort = torch.argsort(x, descending=descending)
                ok = bool(
                    torch.equal(rebuilt, values)
                    and torch.equal(argsort, indices)
                )
                key = f"{name} | descending={descending}"
                results[key] = ok
                print(f"[Ex1] {key:<38}: round trip + argsort match: {ok}")
        assert all(results.values()), "a round trip or argsort equivalence failed"
        return results


# ======================================================================
# EXERCISE 2 — Median-via-sort
# ======================================================================

@dataclass
class MedianViaSort:
    """
    Median implemented from sort and from kthvalue, compared honestly
    against torch.median.
    """

    def from_sort(self, x: torch.Tensor) -> float:
        """Median by indexing the sorted vector (lower middle for even n)."""
        ordered = torch.sort(x).values
        n = ordered.numel()
        index = (n - 1) // 2 if n % 2 == 1 else n // 2 - 1  # lower middle
        return float(ordered[index])

    def from_kthvalue(self, x: torch.Tensor) -> float:
        """Median via the 1-indexed kthvalue (lower middle for even n)."""
        n = x.numel()
        k = (n + 1) // 2 if n % 2 == 1 else n // 2  # 1-indexed lower middle
        return float(x.kthvalue(k).values)

    def batteries(self) -> Dict[str, torch.Tensor]:
        """Seeded batteries over odd and even lengths, 1 through 101."""
        generator = torch.Generator().manual_seed(SEED)
        batteries = {
            "even [1,2,3,4]": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "odd [3,1,2]": torch.tensor([3.0, 1.0, 2.0]),
        }
        for n in (1, 3, 5, 7, 101):
            batteries[f"seeded odd len {n}"] = torch.randn(n, generator=generator)
        for n in (2, 4, 100):
            batteries[f"seeded even len {n}"] = torch.randn(n, generator=generator)
        return batteries

    def run(self) -> Dict[str, str]:
        """Assert odd-length equality; document the even-length rule."""
        outcomes: Dict[str, str] = {}
        for name, x in self.batteries().items():
            n = x.numel()
            via_sort = self.from_sort(x)
            via_kth = self.from_kthvalue(x)
            torch_value = float(torch.median(x))
            if n % 2 == 1:
                # Specified behavior on every build: assert it.
                assert via_sort == torch_value, f"{name}: sort median mismatch"
                assert via_kth == torch_value, f"{name}: kthvalue median mismatch"
                outcomes[name] = (f"odd len {n}: all three = {torch_value:.4f} "
                                  f"(asserted)")
            else:
                # Observed on this build: documented, never asserted
                # against the mean — the exercise's explicit instruction.
                mean = float(x.mean())
                outcomes[name] = (
                    f"even len {n}: torch/sort/kthvalue = {torch_value:.4f} "
                    f"(lower middle), mean would be {mean:.4f} (documented, "
                    "not asserted)"
                )
        for name, outcome in outcomes.items():
            print(f"[Ex2] {name:<20}: {outcome}")
        # The canonical even-length fact, stated as documentation.
        canonical = torch.tensor([1.0, 2.0, 3.0, 4.0])
        print("[Ex2] documented rule on this build: torch.median([1,2,3,4]) = "
              f"{float(torch.median(canonical)):.1f} (LOWER middle), not the "
              f"mean {float(canonical.mean()):.1f}")
        assert float(torch.median(canonical)) == 2.0  # the observed value itself
        return outcomes


# ======================================================================
# EXERCISE 3 — Leaderboard
# ======================================================================

@dataclass
class LeaderboardBuilder:
    """Maps topk(3) to player names and proves the index bookkeeping."""

    def run(self) -> Path:
        """Build the podium, assert every property, save the figure."""
        sorter = SortTopK(k=3)
        scores = torch.tensor(TOY_SCORES)
        names = list(TOY_PLAYERS)
        board = sorter.leaderboard(scores, names)  # (name, score, index)

        values, indices = sorter.topk(scores, k=3, largest=True)
        # Property 1: the values are the 3 largest, in descending order.
        assert values.tolist() == sorted(scores.tolist(), reverse=True)[:3], \
            "topk values are not the 3 largest in descending order"
        assert values.tolist() == [9.0, 4.0, 3.0], "unexpected top-3 values"
        # Property 2: the indices point at the right players (gather proof).
        assert torch.equal(scores[indices], values), \
            "indices do not point at the topk values"
        assert board == [("eli", 9.0, 4), ("cy", 4.0, 2), ("ada", 3.0, 0)], \
            "leaderboard mapping wrong"
        for entry_name, entry_score, entry_index in board:
            assert names[entry_index] == entry_name, "index/name mismatch"
            assert float(scores[entry_index]) == entry_score, "index/score mismatch"

        print(f"[Ex3] scores: {scores.tolist()}")
        print(f"[Ex3] players: {names}")
        for rank, (entry_name, entry_score, entry_index) in enumerate(board, 1):
            print(f"[Ex3] #{rank}: {entry_name:<4} {entry_score:.1f} "
                  f"(original seat {entry_index})")
        print("[Ex3] values are the 3 largest in descending order: True")
        print("[Ex3] indices point at the right players (gather proof): True")

        fig_path = self._plot(names, scores, indices.tolist())
        print(f"[Ex3] figure saved: {fig_path}")
        return fig_path

    @staticmethod
    def _plot(names: List[str], scores: torch.Tensor, top_indices: List[int]) -> Path:
        """Podium figure: all players as bars, the top-3 highlighted."""
        top_set = set(top_indices)
        positions = torch.arange(len(names)).tolist()
        colors = ["#2e7d32" if i in top_set else "#90a4ae" for i in positions]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        bars = ax.bar([names[i] for i in positions],
                     [float(scores[i]) for i in positions],
                     width=0.6, color=colors)
        for bar, i in zip(bars, positions):
            label = f"{float(scores[i]):.1f}" + ("  top-3" if i in top_set else "")
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    label, ha="center", va="bottom", fontsize=9)
        ax.set_xlabel("player (original seats)")
        ax.set_ylabel("score")
        ax.set_title("Exercise 3 — leaderboard via topk(3)")
        ax.set_ylim(0, float(scores.max()) + 1.8)
        # Legend outside the plot area so bars are never covered.
        from matplotlib.patches import Patch

        ax.legend(
            handles=[Patch(facecolor="#2e7d32", label="podium (top-3)"),
                     Patch(facecolor="#90a4ae", label="other players")],
            loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8,
        )
        target = FIGURES_DIR / "fig_card_45_sort_topk_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        assert target.exists() and target.stat().st_size > 0, "figure missing"
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Round-trip prover")
    RoundTripProver().run()

    section("EXERCISE 2 — Median-via-sort")
    MedianViaSort().run()

    section("EXERCISE 3 — Leaderboard")
    LeaderboardBuilder().run()

    section("DONE")
    print("figures/fig_card_45_sort_topk_ex3.png written")


if __name__ == "__main__":
    main()
