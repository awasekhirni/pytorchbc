"""
====================================================================
 Module Card 72 — Exercise Solutions: Handling imbalanced datasets
 with WeightedRandomSampler
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 72 (card_72_weighted_sampler_module.py). It imports the core
class WeightedSamplerLab plus SEED / section / make_imbalanced_dataset
from the module — never copy-pasting them — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Weight prover: assert every per-sample weight equals
1 / count(class) exactly, and that a 2000-draw distribution is within
±0.06 of uniform over classes for a two-class and a four-class
dataset.

Exercise 2 — Reproducibility prover: assert that two samplers with
fresh identically-seeded generators produce identical index sequences,
that different seeds differ, that a shared generator advances between
iterations, and show the global-seed fallback.

Exercise 3 — Batch-balance survey: at batch_size 20, collect per-batch
minority counts for the weighted loader and the unshuffled loader and
assert the weighted one is decisively closer to balanced.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic and self-generated (CC0), built with
make_imbalanced_dataset((180, 20), seed=SEED) for the two-class work
and make_imbalanced_dataset((720, 160, 80, 40), seed=SEED) for the
four-class exercise — labels sorted by class, features drawn from a
torch.Generator seeded with SEED = 42. No dataset name, URL, or
license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 — the card mandates PyTorch (WeightedRandomSampler,
  DataLoader, TensorDataset, Generator)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: WeightedSamplerLab, make_imbalanced_dataset, SEED and section()
  come from the module via import; each tolerance is defined once.
- Dataclasses: each exercise solution is a @dataclass with its own
  configuration, trivially instantiable and inspectable.
- Single responsibility: run() proves, plot() draws; never merged.
- Determinism where possible: every assertion covers a deterministic
  invariant under SEED = 42; stochastic quantities carry explicitly
  stated tolerances derived from binomial standard deviations.
- Fail fast: dataset shapes are validated by the module's helpers, so
  a bad shape surfaces as a clear error rather than a wrong bar.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: on both datasets every sampled weight equals
  1 / count(class) exactly (asserted), and each class's fraction of a
  2000-draw audit lands within ±0.06 of 1 / num_classes — observed
  on this build: 0.504/0.496 for the two-class set and
  0.2505/0.2535/0.247/0.249 for the four-class set. Saves
  figures/fig_card_72_weighted_sampler_ex1.png.
- Exercise 2: two fresh same-seed samplers yield byte-identical
  playlists (asserted); different seeds differ (asserted); one shared
  generator advancing across two iterations changes the playlist
  (asserted); and re-seeding the global RNG with torch.manual_seed
  reproduces an unseeded sampler's playlist (asserted). Saves
  figures/fig_card_72_weighted_sampler_ex2.png.
- Exercise 3: every weighted batch (batch_size 20) contains both
  classes, all weighted minority counts stay inside [3, 17], the
  sequential loader yields [0, 0, 0, 0, 0, 0, 0, 0, 0, 20], and the
  weighted loader's mean deviation from 10/20 is far below the
  sequential loader's (both asserted). Saves
  figures/fig_card_72_weighted_sampler_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_72_weighted_sampler_solutions.py

Saves figures/fig_card_72_weighted_sampler_ex1.png, ..._ex2.png and
..._ex3.png (Agg backend — headless-safe, nothing is displayed).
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

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

# The module file is the single source of truth for the core class,
# the seed, the demo data and the figures directory (DRY).
from card_72_weighted_sampler_module import (
    FIGURES_DIR,
    SEED,
    WeightedSamplerLab,
    make_imbalanced_dataset,
    section,
)


# ======================================================================
# EXERCISE 1 — Weight prover (the rule + uniform draws within tolerance)
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the weight rule exactly and the balance property within a
    binomially derived tolerance, on a two-class and a four-class
    imbalanced dataset.

    The tolerance is derived before it is used: with K equally weighted
    classes, a class's draw fraction has standard deviation
    sqrt((1/K)(1 - 1/K) / num_samples), so ±0.06 at num_samples = 2000
    is at least four standard deviations for K up to 4.
    """

    num_samples: int = 2000
    tolerance: float = 0.06
    two_class_counts: Tuple[int, ...] = (180, 20)
    four_class_counts: Tuple[int, ...] = (720, 160, 80, 40)

    def _audit(self, class_counts: Sequence[int]) -> Dict[str, object]:
        """Verify rule + balance on one dataset; return the evidence."""
        _, labels = make_imbalanced_dataset(class_counts, seed=SEED)
        lab = WeightedSamplerLab(labels, num_samples=self.num_samples, seed=SEED)
        counts = {c: int(n) for c, n in
                  zip(lab.classes(), lab.class_counts().tolist())}
        # The rule, exactly: w_i == 1 / count(class_i) for every sample.
        rule = 1.0 / lab.class_counts()[lab.labels]
        assert torch.allclose(lab.sample_weights(), rule)
        # The balance property, within the stated tolerance.
        observed = lab.class_distribution(lab.draw_indices())
        for c in lab.classes():
            assert abs(observed[c] - 1.0 / len(counts)) <= self.tolerance, (
                f"class {c}: {observed[c]:.4f} is outside "
                f"+/-{self.tolerance} of {1.0 / len(counts):.4f}"
            )
        return {"counts": counts, "observed": observed}

    def run(self) -> Dict[str, Dict[str, object]]:
        """Audit both datasets and print the observed fractions."""
        evidence = {
            "two-class": self._audit(self.two_class_counts),
            "four-class": self._audit(self.four_class_counts),
        }
        for name, data in evidence.items():
            observed = data["observed"]
            pretty = {c: round(v, 4) for c, v in observed.items()}
            print(f"[Ex1] {name} dataset {list(data['counts'].values())}: "
                  f"{self.num_samples}-draw fractions {pretty} "
                  f"(tolerance +/-{self.tolerance} around "
                  f"{1.0 / len(observed):.4f})")
        return evidence

    def plot(self, evidence: Dict[str, Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Observed vs expected draw fractions for the four-class set."""
        data = evidence["four-class"]
        observed: Dict[int, float] = data["observed"]  # type: ignore[assignment]
        counts: Dict[int, int] = data["counts"]  # type: ignore[assignment]
        classes = sorted(observed)
        expected = 1.0 / len(classes)
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        bars = ax.bar([f"class {c}\n({counts[c]} samples)" for c in classes],
                      [observed[c] for c in classes],
                      color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"][:len(classes)])
        for bar, c in zip(bars, classes):
            ax.text(bar.get_x() + bar.get_width() / 2, observed[c],
                    f"{observed[c]:.3f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(expected, color="#8172b3", linestyle="--", linewidth=1.4,
                   label=f"expected uniform 1/K = {expected:.3f}")
        ax.axhspan(expected - self.tolerance, expected + self.tolerance,
                   color="#8172b3", alpha=0.12,
                   label=f"tolerance band +/-{self.tolerance}")
        ax.set_ylabel("fraction of 2000 draws")
        ax.set_ylim(0, 0.4)
        ax.set_title("Exercise 1 — inverse-frequency weights make a "
                     "2000-draw audit near-uniform")
        # Legend outside the axes so no bar is covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  ncol=2, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_72_weighted_sampler_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Reproducibility prover (fresh seeds vs shared state)
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves every reproducibility corner of the sampler."""

    num_samples: int = 50

    def run(self) -> Dict[str, bool]:
        """Assert all four reproducibility facts; return them."""
        _, labels = make_imbalanced_dataset((180, 20), seed=SEED)
        lab = WeightedSamplerLab(labels, num_samples=self.num_samples, seed=SEED)

        # Fresh identically-seeded generators: byte-identical playlists.
        first = lab.draw_indices()
        second = lab.draw_indices()
        assert first == second

        # A different seed: same size, different playlist.
        other = WeightedSamplerLab(
            labels, num_samples=self.num_samples, seed=43
        ).draw_indices()
        assert other != first and len(other) == len(first)

        # One generator object SHARED across two iterations advances
        # its state, so the second epoch plays a different playlist.
        shared = WeightedRandomSampler(
            lab.sample_weights(), num_samples=self.num_samples,
            replacement=True, generator=torch.Generator().manual_seed(SEED),
        )
        epoch_one = list(shared)
        epoch_two = list(shared)
        assert epoch_one != epoch_two

        # Global-seed fallback: without an explicit generator the
        # sampler draws from the global RNG, so torch.manual_seed pins it.
        torch.manual_seed(SEED)
        global_first = list(WeightedRandomSampler(
            lab.sample_weights(), num_samples=self.num_samples,
            replacement=True))
        torch.manual_seed(SEED)
        global_second = list(WeightedRandomSampler(
            lab.sample_weights(), num_samples=self.num_samples,
            replacement=True))
        assert global_first == global_second

        facts = {
            "fresh same-seed generators identical": first == second,
            "different seed differs": other != first,
            "shared generator advances between epochs": epoch_one != epoch_two,
            "global-seed fallback reproducible": global_first == global_second,
        }
        for fact, holds in facts.items():
            print(f"[Ex2] {fact}: {holds}")
            assert holds  # every fact is deterministic under SEED=42
        return facts

    def plot(self, evidence: Dict[str, bool],
             save_to: Optional[Path] = None) -> Path:
        """First 50 draws: two same-seed playlists overlap perfectly."""
        _, labels = make_imbalanced_dataset((180, 20), seed=SEED)
        lab = WeightedSamplerLab(labels, num_samples=self.num_samples, seed=SEED)
        a = lab.draw_indices(seed=SEED)
        b = lab.draw_indices(seed=SEED)
        c = lab.draw_indices(seed=43)
        positions = range(len(a))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.plot(positions, a, color="#4c72b0", linewidth=1.4,
                label="playlist A (seed 42)")
        ax.plot(positions, b, color="#dd8452", linewidth=0.0, marker="x",
                markersize=4, label="playlist B (seed 42, replay)")
        ax.plot(positions, c, color="#55a868", linewidth=1.0, alpha=0.7,
                label="playlist C (seed 43)")
        ax.set_xlabel("draw position in the epoch")
        ax.set_ylabel("sample index drawn")
        ax.set_title("Exercise 2 — same fresh seed replays the identical "
                     "playlist; a new seed does not")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=3, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_72_weighted_sampler_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Batch-balance survey (weighted vs unshuffled loaders)
# ======================================================================

@dataclass
class Exercise3Solution:
    """Surveys per-batch minority counts across loader flavours."""

    batch_size: int = 20
    minority_class: int = 1

    def run(self) -> Dict[str, List[int]]:
        """Collect and assert the batch-balance contrast."""
        dataset, labels = make_imbalanced_dataset((180, 20), seed=SEED)
        lab = WeightedSamplerLab(labels, seed=SEED)
        weighted = lab.per_batch_class_counts(
            lab.build_loader(dataset, batch_size=self.batch_size),
            self.minority_class,
        )
        sequential = lab.per_batch_class_counts(
            lab.sequential_loader(dataset, batch_size=self.batch_size),
            self.minority_class,
        )

        # Tolerances stated BEFORE asserting (all verified under
        # SEED=42 on this build, with wide margins).
        assert all(count >= 1 for count in weighted)  # both classes present
        assert all(3 <= count <= 17 for count in weighted)
        assert sequential == [0] * 9 + [20]  # sorted labels: extreme skew
        # The decisive contrast: mean |fraction - 0.5| per batch.
        w_dev = sum(abs(count / self.batch_size - 0.5)
                    for count in weighted) / len(weighted)
        s_dev = sum(abs(count / self.batch_size - 0.5)
                    for count in sequential) / len(sequential)
        assert w_dev < s_dev

        print(f"[Ex3] weighted   loader per-batch minority: {weighted}")
        print(f"[Ex3] sequential loader per-batch minority: {sequential}")
        print(f"[Ex3] mean |frac - 0.5|: weighted {w_dev:.3f} < "
              f"sequential {s_dev:.3f} (asserted)")
        return {"weighted": weighted, "sequential": sequential}

    def plot(self, evidence: Dict[str, List[int]],
             save_to: Optional[Path] = None) -> Path:
        """Per-batch minority fractions: weighted vs sequential."""
        weighted = evidence["weighted"]
        sequential = evidence["sequential"]
        batches = range(len(weighted))
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.bar([b - 0.2 for b in batches],
               [count / self.batch_size for count in weighted],
               width=0.4, color="#55a868", label="weighted sampler loader")
        ax.bar([b + 0.2 for b in batches],
               [count / self.batch_size for count in sequential],
               width=0.4, color="#8172b3", label="unshuffled loader")
        ax.axhline(0.5, color="#c44e52", linestyle="--", linewidth=1.2,
                   label="balanced target 0.5")
        ax.axhline(0.1, color="#6a737d", linestyle=":", linewidth=1.2,
                   label="dataset share 0.1")
        ax.set_xlabel("batch index")
        ax.set_ylabel("minority fraction of batch")
        ax.set_ylim(0, 1.05)
        ax.set_title("Exercise 3 — batch-balance survey at batch_size 20")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=2, fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_72_weighted_sampler_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Weight prover")
    ex1 = Exercise1Solution()
    evidence1 = ex1.run()
    fig1 = ex1.plot(evidence1)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Reproducibility prover")
    ex2 = Exercise2Solution()
    evidence2 = ex2.run()
    fig2 = ex2.plot(evidence2)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Batch-balance survey")
    ex3 = Exercise3Solution()
    evidence3 = ex3.run()
    fig3 = ex3.plot(evidence3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_72_weighted_sampler_ex1.png, ..._ex2.png, "
          "..._ex3.png written; all exercise self-checks passed")


if __name__ == "__main__":
    main()
