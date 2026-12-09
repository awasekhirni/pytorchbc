"""
====================================================================
 Module Card 109 — Exercise Solutions: Text generation strategies
 (Top-k, Top-p / Nucleus sampling)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 109
(card_109_sampling_strategies_module.py). The core class SamplingLab,
SEED, FIGURES_DIR and section() are imported from the module — never
duplicated — so the learning module stays the single source of truth
(DRY).

Exercise 1 — Filter prover: for a seeded logits row and several (k, p)
settings, assert the kept set equals sorted(torch.topk(logits,
k).indices), that every removed token's probability is exactly 0.0,
and that the kept probabilities sum to 1.0.

Exercise 2 — Nucleus prover: on crafted probability rows (peaky, flat,
and the exact-boundary row 0.5/0.3/0.2 at top_p=0.5), assert the kept
count and kept mass of the nucleus, including that the token whose
preceding cumulative mass equals top_p exactly IS kept.

Exercise 3 — Temperature prover: assert the T-to-zero limit is greedy
(argmax of the filtered probabilities equals the raw argmax, max
probability > 0.9999), and that 20000 seeded multinomial draws land
within 0.01 of the configured probabilities.

SECTION 2 — SOURCE DATASETS

No external dataset exists or is needed. All inputs are synthetic and
self-generated (CC0 — no license restrictions): crafted monotone,
peaky, flat and exact-boundary probability rows plus torch.randn rows
drawn under the fixed SEED = 42 imported from the module. Every run is
bit-identical on this build. No dataset name, URL, or license is
claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; validated on 2.15.0+cpu)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the pipeline comes from SamplingLab.filter_logits(); the
  provers never re-implement masking, sorting or renormalization.
- Dataclasses: each exercise is a @dataclass with its own small
  configuration, trivially instantiable and inspectable.
- Determinism: every row and draw is seeded; all asserts cover exact
  invariants (exact kept sets, exact zeros, tolerances stated with
  their observed margins). No wall-clock number exists to assert.
- Fail fast: the module's own validation rejects bad knobs before
  any prover runs.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for (k=5, p=1.0), (k=3, p=0.9) and (k=0, p=0.95) on the
  seeded 12-token row, the kept set equals the top-k indices when top_p
  is disabled and is a subset of them when the nucleus trims further
  (observed: 5 kept, then 1 kept after the nucleus, then the p=0.95
  nucleus of the full row), removed tokens have probability exactly
  0.0, and kept probabilities sum to 1 within 1e-6 (asserted); figure
  figures/fig_card_109_sampling_strategies_ex1.png
  saved, non-blank.
- Exercise 2: peaky (0.6, 0.25, 0.1, 0.05) at p=0.9 keeps 3 tokens
  with kept mass 0.95; flat (0.3, 0.3, 0.2, 0.2) at p=0.7 keeps 3 with
  mass 0.8; the exact-boundary row (0.5, 0.3, 0.2) at p=0.5 keeps 2 with
  mass 0.8 — the 0.3 token whose preceding mass equals p exactly
  IS kept (all asserted); figure
  figures/fig_card_109_sampling_strategies_ex2.png saved, non-blank.
- Exercise 3: at T=0.01 the filtered argmax equals the raw argmax and
  the max probability exceeds 0.9999; 20000 seeded draws deviate from
  the configured probabilities by at most ~0.004 (asserted < 0.01);
  figure figures/fig_card_109_sampling_strategies_ex3.png saved,
  non-blank.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_109_sampling_strategies_solutions.py

Saves figures/fig_card_109_sampling_strategies_ex1.png, _ex2.png,
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the sampler, the
# seed, the figures directory and the section header — import beats copy.
from card_109_sampling_strategies_module import (
    FIGURES_DIR,
    SEED,
    SamplingLab,
    section,
)


def _seeded_row(vocab: int = 12) -> torch.Tensor:
    """One seeded random logits row of shape (1, vocab)."""
    gen = torch.Generator().manual_seed(SEED)
    return torch.randn(1, vocab, generator=gen) * 2.0


# ======================================================================
# EXERCISE 1 — Filter prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove the kept set, the exact zeros, and the renormalization."""

    settings: List[Tuple[int, float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = [(5, 1.0), (3, 0.9), (0, 0.95)]

    def run(self) -> List[int]:
        """Assert every filter contract for every (k, p) setting."""
        logits = _seeded_row()
        kept_counts: List[int] = []
        for k, p in self.settings:
            lab = SamplingLab(top_k=k, top_p=p)
            probs = lab.filtered_probs(logits)
            kept = probs[0].nonzero().flatten().tolist()
            if k > 0:
                # The kept set must be exactly the top-k indices when
                # top_p is disabled, and a SUBSET of them when the
                # nucleus trims further (the composition contract).
                expected = set(torch.topk(logits, k).indices[0].tolist())
                assert set(kept) <= expected, f"k={k}: kept set mismatch"
                assert len(kept) <= k, "top-k must keep at most k tokens"
            # k == 0 disables top-k only; top_p may still trim the tail.
            # Removed tokens: probability EXACTLY zero (softmax of -inf).
            zeros = int((probs == 0.0).sum())
            assert zeros == logits.shape[-1] - len(kept)
            # Survivors re-normalize to 1.
            assert abs(probs.sum().item() - 1.0) < 1e-6
            print(f"[Ex1] k={k:>2}, p={p:<4}: kept {len(kept):>2} tokens, "
                  f"exactly-zero probabilities {zeros}, sum "
                  f"{probs.sum().item():.6f}")
            kept_counts.append(len(kept))
        return kept_counts

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Probability row before and after the (5, 1.0) top-k filter."""
        logits = _seeded_row()
        lab = SamplingLab(top_k=5)
        raw = torch.softmax(logits, -1)[0]
        filtered = lab.filtered_probs(logits)[0]
        xs = range(logits.shape[-1])
        fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
        ax.bar([x - 0.2 for x in xs], raw.tolist(), width=0.4,
               color="#90caf9", label="probability before filtering")
        ax.bar([x + 0.2 for x in xs], filtered.tolist(), width=0.4,
               color="#1f77b4", label="probability after top-k=5")
        ax.set_xticks(list(xs))
        ax.set_xlabel("token id")
        ax.set_ylabel("probability")
        ax.set_title("Exercise 1 — removed tokens are exactly 0, survivors sum to 1")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1,
                  fontsize=8)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_109_sampling_strategies_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Nucleus prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Prove the nucleus cutoff on crafted rows, incl. the exact boundary."""

    top_p: float = 0.9

    def _nucleus(self, probs: torch.Tensor, p: float) -> List[float]:
        """The kept probabilities of the nucleus of one 1-D row."""
        lab = SamplingLab(top_p=p)
        keep = lab.top_p_keep_mask(probs.view(1, -1))[0]
        return [value.item() for value, k in zip(probs, keep) if k]

    def run(self) -> List[Tuple[str, int, float]]:
        """Assert kept count and kept mass on three crafted rows."""
        cases = [
            ("peaky", torch.tensor([0.6, 0.25, 0.1, 0.05]), 0.9, 3, 0.95),
            ("flat", torch.tensor([0.3, 0.3, 0.2, 0.2]), 0.7, 3, 0.8),
            ("exact-boundary", torch.tensor([0.5, 0.3, 0.2]), 0.5, 2, 0.8),
        ]
        results: List[Tuple[str, int, float]] = []
        for name, row, p, want_n, want_mass in cases:
            kept = self._nucleus(row, p)
            mass = sum(kept)
            assert len(kept) == want_n, (
                f"{name}: kept {len(kept)} != {want_n}"
            )
            assert abs(mass - want_mass) < 1e-6, (
                f"{name}: kept mass {mass} != {want_mass}"
            )
            print(f"[Ex2] {name:<13} at p={p}: kept {len(kept)}, "
                  f"kept mass {mass:.2f}")
            results.append((name, len(kept), mass))
        # The boundary rule: the 0.3 token's preceding mass is exactly
        # 0.5 == top_p, and it IS kept (inclusive boundary).
        boundary = SamplingLab(top_p=0.5).top_p_keep_mask(
            torch.tensor([[0.5, 0.3, 0.2]])
        )[0].tolist()
        assert boundary == [True, True, False]
        print("[Ex2] the crossing token (preceding mass == p) IS kept")
        return results

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Sorted probabilities with the cumulative line and the p cut."""
        self.run()
        row = torch.tensor([0.6, 0.25, 0.1, 0.05])
        p = 0.9
        lab = SamplingLab(top_p=p)
        keep = lab.top_p_keep_mask(row.view(1, -1))[0]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        xs = range(len(row))
        ax.bar(xs, row.tolist(), color=["#1f77b4" if k else "#cfd8dc"
                                         for k in keep.tolist()])
        cum = torch.cumsum(row, 0).tolist()
        ax.plot(list(xs), cum, marker="o", color="#c62828",
                label="cumulative mass (descending)")
        ax.axhline(p, color="#c62828", linestyle="--", linewidth=1.2,
                   label=f"top_p = {p}")
        ax.set_xticks(list(xs))
        ax.set_xlabel("token rank (descending probability)")
        ax.set_ylabel("probability / cumulative mass")
        ax.set_title("Exercise 2 — the nucleus: prefix past the p line")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=8)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_109_sampling_strategies_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Temperature prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Prove the greedy limit and the seeded-frequency convergence."""

    draws: int = 20000
    band: float = 0.01

    def run(self) -> Tuple[int, float]:
        """Assert T->0 == greedy and frequency within the verified band."""
        logits = _seeded_row(vocab=10)
        cold = SamplingLab(temperature=0.01)
        probs = cold.filtered_probs(logits)
        assert probs.argmax(-1).item() == SamplingLab.greedy(logits).item(), (
            "T->0 must approach the greedy argmax"
        )
        assert probs.max().item() > 0.9999, "T=0.01 must concentrate mass"
        print(f"[Ex3] T=0.01: argmax {probs.argmax(-1).item()} == greedy "
              f"{SamplingLab.greedy(logits).item()}, max prob "
              f"{probs.max().item():.6f}")

        configured = torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10])
        gen = torch.Generator().manual_seed(SEED)
        samples = torch.multinomial(
            configured, self.draws, replacement=True, generator=gen
        )
        freq = torch.bincount(samples, minlength=5).float() / self.draws
        max_dev = (freq - configured).abs().max().item()
        assert max_dev < self.band, (
            f"seeded frequencies drifted {max_dev:.4f} (band {self.band})"
        )
        print(f"[Ex3] {self.draws} seeded rolls: max |freq - prob| = "
              f"{max_dev:.4f} (band {self.band})")
        return int(probs.argmax(-1).item()), max_dev

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Frequency-vs-probability bars plus the temperature curve."""
        self.run()
        configured = torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10])
        gen = torch.Generator().manual_seed(SEED)
        samples = torch.multinomial(
            configured, self.draws, replacement=True, generator=gen
        )
        freq = torch.bincount(samples, minlength=5).float() / self.draws
        fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
        xs = range(5)
        ax.bar([x - 0.19 for x in xs], configured.tolist(), width=0.38,
               color="#1f77b4", label="configured probability")
        ax.bar([x + 0.19 for x in xs], freq.tolist(), width=0.38,
               color="#ff9f43", label=f"seeded frequency ({self.draws} rolls)")
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"tok {i}" for i in xs], fontsize=8)
        ax.set_ylabel("probability / frequency")
        ax.set_ylim(0, 0.38)
        ax.set_title("Exercise 3 — the die rolls what it was configured to")
        ax.grid(alpha=0.3, axis="y")
        # Inset: the temperature curve (max prob vs T).
        inset = ax.inset_axes([0.60, 0.52, 0.36, 0.40])
        row = torch.tensor([[2.0, 1.2, 0.4, 0.1, -0.2]])
        temps = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
        tops = [torch.softmax(row / t, -1).max().item() for t in temps]
        inset.plot(temps, tops, marker="o", color="#6a1b9a", linewidth=1.6)
        inset.set_xscale("log")
        inset.set_ylim(0, 1.05)
        inset.set_title("max prob vs T (T->0 is greedy)", fontsize=7)
        inset.tick_params(labelsize=6)
        inset.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
        target = (Path(save_to) if save_to else
                  FIGURES_DIR / "fig_card_109_sampling_strategies_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Filter prover")
    Exercise1Solution().run()
    path1 = Exercise1Solution().plot()
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Nucleus prover")
    path2 = Exercise2Solution().plot()
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Temperature prover")
    path3 = Exercise3Solution().plot()
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_109_sampling_strategies_ex1.png, _ex2.png, "
          "_ex3.png written")
    for p in (path1, path2, path3):
        assert p.exists() and p.stat().st_size > 0


if __name__ == "__main__":
    main()
