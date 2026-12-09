"""
====================================================================
 Module Card 37 — Exercise Solutions: Setting random seeds for
 reproducibility
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 37 (card_37_random_seeds_module.py). It imports SeedManager,
SEED, FIGURES_DIR, and section() from the module — never copy-pasting
it — so the learning module stays the single source of truth (DRY).

Exercise 1 — Reproducibility harness: run a three-op pipeline (rand,
randn, randint) twice, reseeding before each run, and assert every
output pair is elementwise identical.

Exercise 2 — Generator sandbox: two torch.Generator objects seeded
with the same value produce equal draws, and drawing from a generator
must not change what the global stream yields next.

Exercise 3 — Divergence prover: without reseeding, two consecutive
randn draws differ (the state advances); reseeding makes the second
draw replay the first.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All draws are synthetic and self-generated (CC0 — no license
restrictions), fully specified by SEED = 42 and the code in this
file: the pipeline tensors of Exercise 1, the seeded "training loss"
curves of Exercise 1's figure (a decaying exponential plus seeded
randn noise), and the toy streams of Exercises 2 and 3. No dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: SeedManager, SEED, and section() come from the module via
  import; each exercise's seeding recipe exists exactly once.
- Dataclasses: every exercise runner is a @dataclass, trivially
  configurable with its own seeds.
- Determinism where possible, honest labels where not: every equality
  is asserted bitwise with torch.equal; no wall-clock value is
  asserted anywhere in this file.
- Single responsibility: each exercise has run() (prove + assert) and
  plot() (visualize the proof) as separate methods.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: two reseeded runs of the rand/randn/randint pipeline
  are elementwise identical (asserted with torch.equal per pair);
  the figure shows two seeded "loss curves" that overlap exactly for
  seed 42 and a visibly different curve for seed 43.
- Exercise 2: g1 and g2 (both seed 7) yield equal draws (assert);
  after fixing the global stream, drawing five numbers from g1 does
  NOT change the global stream's next draw (assert). The figure shows
  the two private streams agreeing and the global stream unchanged.
- Exercise 3: two consecutive draws WITHOUT reseeding differ (assert
  not torch.equal); after reseeding, the replay equals the first draw
  (assert torch.equal). The figure marks the divergence of successive
  draws and the replay point.
- Each plot saves figures/fig_card_37_random_seeds_exK.png, non-blank;
  the file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_37_random_seeds_solutions.py

Saves figures/fig_card_37_random_seeds_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_37_random_seeds_module import (
    FIGURES_DIR,
    SEED,
    SeedManager,
    section,
)


# ======================================================================
# EXERCISE 1 — Reproducibility harness
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Runs the three-op pipeline twice (reseeding before each run) and
    asserts every output pair is elementwise identical.

    Attributes
    ----------
    seed : int
        Seed applied at the top of every run (the card's pattern).
    """

    seed: int = SEED

    def _pipeline(self) -> List[torch.Tensor]:
        """One run: seed once, then the three canonical draws."""
        torch.manual_seed(self.seed)
        return [
            torch.rand(5),
            torch.randn(5),
            torch.randint(0, 100, (5,)),
        ]

    def run(self) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Two reseeded runs; every pair must be bitwise identical."""
        first = self._pipeline()
        second = self._pipeline()  # reseeding happens inside each run
        for name, a, b in zip(("rand", "randn", "randint"), first, second):
            print(f"[Ex1] {name:<7} run1 {a.tolist()}")
            print(f"[Ex1] {name:<7} run2 {b.tolist()}  identical: {torch.equal(a, b)}")
            # Bitwise equality is the whole point of seeding: any
            # tolerance-based comparison would hide a broken guarantee.
            assert torch.equal(a, b), f"{name} draws differ across reseeds"
        return first, second

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Seeded "training loss" curves: two runs under seed 42 overlap
        exactly; a run under seed 43 visibly diverges.
        """
        steps = torch.arange(30).float()
        curves = {}
        for label, seed_value in (("run 1 (seed 42)", SEED),
                                  ("run 2 (seed 42)", SEED),
                                  ("run 3 (seed 43)", 43)):
            torch.manual_seed(seed_value)
            noise = torch.randn(len(steps))
            curves[label] = 5.0 * torch.exp(-0.12 * steps) + 0.15 * noise
        # The deterministic core of the reproducibility claim: the two
        # seed-42 curves are bitwise equal, the seed-43 one is not.
        assert torch.equal(curves["run 1 (seed 42)"], curves["run 2 (seed 42)"])
        assert not torch.equal(curves["run 1 (seed 42)"], curves["run 3 (seed 43)"])

        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        styles = ("-", "--", "-")
        colors = ("#1f77b4", "#1f77b4", "#d62728")
        for (label, curve), style, color in zip(curves.items(), styles, colors):
            ax.plot(steps.tolist(), curve.tolist(), style, color=color,
                    linewidth=1.4, label=label)
        ax.fill_between(steps.tolist(), curves["run 1 (seed 42)"].tolist(),
                        color="#1f77b4", alpha=0.08)  # ink under the curves
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("training step")
        ax.set_ylabel("loss (seeded noise)")
        ax.set_title("Exercise 1 — reseeding makes both seed-42 runs identical")
        # Legend outside the plot area so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_37_random_seeds_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Generator sandbox
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Two generators with the same seed produce equal draws, and their
    draws never disturb the global stream.
    """

    generator_seed: int = 7
    global_seed: int = SEED
    n_draws: int = 8

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prove generator equality and global-stream isolation."""
        manager = SeedManager(self.global_seed)
        draw_a, draw_b = manager.generator_equality(self.generator_seed)
        print(f"[Ex2] g1 draw: {[round(v, 4) for v in draw_a.tolist()]}")
        print(f"[Ex2] g2 draw: {[round(v, 4) for v in draw_b.tolist()]}")
        assert torch.equal(draw_a, draw_b), "same-seed generators disagreed"

        # Isolation: fix the global stream, snapshot its next value,
        # draw from the generator in between, then compare.
        torch.manual_seed(self.global_seed)
        expected = torch.randn(4)
        torch.manual_seed(self.global_seed)
        scratch = manager.make_generator(self.generator_seed)
        _ = torch.rand(5, generator=scratch)  # private-stream draws only
        actual = torch.randn(4)
        print(f"[Ex2] global next value unchanged by generator draws: "
              f"{torch.equal(expected, actual)}")
        assert torch.equal(expected, actual), "generator draw leaked into the global stream"
        return draw_a, expected

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The two private streams agree; the global stream differs."""
        g1 = SeedManager().make_generator(self.generator_seed)
        g2 = SeedManager().make_generator(self.generator_seed)
        stream_g1 = torch.randn(self.n_draws, generator=g1).tolist()
        stream_g2 = torch.randn(self.n_draws, generator=g2).tolist()
        torch.manual_seed(self.global_seed)
        stream_global = torch.randn(self.n_draws).tolist()
        assert stream_g1 == stream_g2  # equality survives to Python lists too
        assert stream_g1 != stream_global

        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        x = range(self.n_draws)
        ax.plot(x, stream_g1, "o-", color="#1f77b4", label="generator g1 (seed 7)")
        ax.plot(x, stream_g2, "s--", color="#2e7d32", label="generator g2 (seed 7) — equal")
        ax.plot(x, stream_global, "d:", color="#d62728", label=f"global stream (seed {self.global_seed})")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("draw index")
        ax.set_ylabel("randn value")
        ax.set_title("Exercise 2 — private streams agree; the global stream is separate")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_37_random_seeds_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Divergence prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Without reseeding, consecutive draws differ (the state advances);
    reseeding rewinds the stream and replays the first draw.
    """

    seed: int = SEED

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prove divergence, then prove the reseed replay."""
        torch.manual_seed(self.seed)
        first = torch.randn(6)
        second = torch.randn(6)  # NO reseed: the state has advanced
        print(f"[Ex3] draw 1: {[round(v, 4) for v in first.tolist()]}")
        print(f"[Ex3] draw 2: {[round(v, 4) for v in second.tolist()]}")
        print(f"[Ex3] consecutive draws differ (state advances): "
              f"{not torch.equal(first, second)}")
        assert not torch.equal(first, second), "consecutive draws unexpectedly equal"

        torch.manual_seed(self.seed)  # reseed: rewind the machine
        replayed = torch.randn(6)
        print(f"[Ex3] after reseed, replay equals draw 1: {torch.equal(first, replayed)}")
        assert torch.equal(first, replayed), "reseeding failed to replay the sequence"
        return first, replayed

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Successive draws drift apart; the reseed snaps the stream back."""
        torch.manual_seed(self.seed)
        draws = [torch.randn(4) for _ in range(6)]
        torch.manual_seed(self.seed)
        draws.append(torch.randn(4))  # reseed replay == draws[0]

        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        x = range(len(draws) + 1)
        firsts = [draws[0][0].item()] + [d[0].item() for d in draws]
        ax.plot(x, firsts, "o-", color="#1f77b4", label="first component of each draw")
        ax.scatter([len(draws)], [draws[-1][0].item()], s=140, facecolors="none",
                   edgecolors="#d62728", linewidths=2,
                   label="after reseed: replays draw 1 (asserted)")
        ax.axvline(5.5, color="#9e9e9e", linestyle="--", linewidth=1)
        ax.grid(True, alpha=0.3)
        ax.text(5.5, max(firsts), " torch.manual_seed(42) again",
                fontsize=8, va="top", color="#455a64")
        ax.set_xlabel("draw index (no reseeding before the dashed line)")
        ax.set_ylabel("randn value (component 0)")
        ax.set_title("Exercise 3 — draws diverge until the reseed rewinds the stream")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_37_random_seeds_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Reproducibility harness")
    ex1 = Exercise1Solution()
    ex1.run()
    path1 = ex1.plot()
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Generator sandbox")
    ex2 = Exercise2Solution()
    ex2.run()
    path2 = ex2.plot()
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Divergence prover")
    ex3 = Exercise3Solution()
    ex3.run()
    path3 = ex3.plot()
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    for path in (path1, path2, path3):
        assert path.exists() and path.stat().st_size > 0, f"figure missing: {path}"
    print("figures/fig_card_37_random_seeds_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
