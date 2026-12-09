"""
====================================================================
 Module Card 113 — Exercise Solutions: Building a Siamese Network
 with Contrastive/Triplet Loss
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 113 (card_113_siamese_network_module.py). It imports the core
class SiameseNetworkLab, SEED, and the dataset helpers from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — sharing prover: build the twin model and the fake twin,
then assert that the twin returns identical outputs for the same input
in both branches and that its parameter count equals a single
encoder's, while the fake twin's doubles.

Exercise 2 — loss prover: craft pairs and triples with exact 3-4-5
distances and assert the losses by hand — a satisfied triple must be
exactly 0, a violated triple must equal the margin gap, and a
same-class pair beyond the margin must still contribute D^2.

Exercise 3 — trainer: train the seeded lab on the two-cluster pairs,
evaluate on fresh points, and assert that the mean inter-class distance
exceeds the mean intra-class distance by a margin-bearing threshold.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: fully synthetic, self-generated data
(CC0 — no license restrictions), fixed SEED = 42 everywhere. The
two-cluster Gaussians come from generator seeds 101/202 (training) and
303/404 (fresh evaluation); the pair batches from seed 42; the encoders
from torch.manual_seed(42). No external dataset name, URL, or license
is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card mandates PyTorch (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Exercise 1 and Exercise 3 figures
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the seeds, the dataset builders, and section() come
  from the module via import; the exercises add only what is new.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  with its own configuration.
- Determinism first: every number asserted below was produced by the
  seeded pipeline and re-verified before the threshold was written;
  thresholds sit well below the observed values (margin).
- Single responsibility: one exercise per class, run() asserts,
  plot() draws, and neither mixes concerns.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the twin model returns identical outputs for an
  identical input (torch.equal True), holds 82 parameters — exactly a
  single encoder's count — while the fake twin holds 164 and returns
  different outputs for the same input. Figure
  figures/fig_card_113_siamese_network_ex1.png shows the three counts.
- Exercise 2: the satisfied triple (d(a,p)=5, d(a,n)=10) loses exactly
  0.0; the violated triple (5 vs 3) loses exactly 3.0 == 5-3+1 and
  matches nn.TripletMarginLoss within 1e-5; the same-class pair beyond
  the margin still loses 25.0 == D^2; the different-class pair beyond
  the margin loses exactly 0.0.
- Exercise 3: the seeded training converges (first loss > 0.01, final
  loss < 0.01); on fresh points the mean intra-class distance is
  ~0.007 and the mean inter-class distance ~1.286, so the asserted
  threshold gap >= 0.8 holds with ample margin. Figure
  figures/fig_card_113_siamese_network_ex3.png shows the loss curve
  and the intra/inter bars.
- The file exits 0 only after every exercise's assertions pass.

SECTION 6 — HOW TO RUN

    python card_113_siamese_network_solutions.py

Writes figures/fig_card_113_siamese_network_ex1.png and
figures/fig_card_113_siamese_network_ex3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never screen
import matplotlib.pyplot as plt
import torch

# The module file is the single source of truth for the core class, the
# seeds, the dataset builders, and the section() helper.
from card_113_siamese_network_module import (
    FIGURES_DIR,
    SEED,
    SiameseNetworkLab,
    make_pair_dataset,
    make_two_clusters,
    section,
)


# ======================================================================
# EXERCISE 1 — sharing prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the weight-sharing contract of the siamese twins with three
    assertions: identical outputs from both branches on the same
    input, a parameter count equal to a single encoder's, and a fake
    twin (two encoders) that fails both.
    """

    def run(self) -> Dict[str, object]:
        """Build both twins and assert the sharing contract end to end."""
        lab = SiameseNetworkLab()
        twin = lab.build_siamese()
        single = lab.build_encoder()  # same seed -> the same fresh weights
        fake = lab.build_fake_siamese()

        n_twin = sum(p.numel() for p in twin.parameters())
        n_single = sum(p.numel() for p in single.parameters())
        n_fake = sum(p.numel() for p in fake.parameters())

        probe = torch.tensor([[0.7, -0.3]])
        e1, e2 = twin(probe, probe)      # ONE encoder, called twice
        f1, f2 = fake(probe, probe)       # two encoders — the classic trap

        assert torch.equal(e1, e2), "shared branches must give identical outputs"
        assert n_twin == n_single, "twin must hold exactly one encoder's params"
        assert n_fake == 2 * n_single, "fake twin must double the parameters"
        assert not torch.equal(f1, f2), "separate encoders must disagree"

        print(f"[Ex1] twin: {n_twin} params == single encoder: {n_single}")
        print(f"[Ex1] same input, both twin branches: identical = {torch.equal(e1, e2)}")
        print(f"[Ex1] fake twin: {n_fake} params, identical outputs = "
              f"{torch.equal(f1, f2)} — NOT siamese")
        return {"twin": n_twin, "single": n_single, "fake": n_fake}

    def plot(self, counts: Dict[str, object], save_to: Optional[Path] = None) -> Path:
        """Bar chart of the three parameter counts; returns the saved path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = ["single encoder", "twin (shared)", "fake twin (2 encoders)"]
        values = [counts["single"], counts["twin"], counts["fake"]]
        colors = ["#90a4ae", "#2e7d32", "#c62828"]
        bars = ax.bar(labels, values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value}", ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("parameter count")
        ax.set_title("Exercise 1 — the twins share ONE encoder (82 = 82, not 164)")
        ax.text(0.02, 0.95, "sharing proven: identical inputs -> identical "
                "outputs, one encoder's knobs", transform=ax.transAxes,
                va="top", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9",
                          edgecolor="#2e7d32", alpha=0.9))
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_113_siamese_network_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — loss prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves both losses on hand-crafted geometry: every distance is an
    exact integer (the 3-4-5 craft), so every expected loss is a number
    a learner can verify with pencil and paper.
    """

    def run(self) -> Dict[str, float]:
        """Compute the crafted losses and assert each one by hand."""
        lab = SiameseNetworkLab()  # margin 1.0
        anchor = torch.tensor([[0.0, 0.0]])
        pos = torch.tensor([[3.0, 4.0]])      # d(a,p) = 5 exactly
        neg_far = torch.tensor([[6.0, 8.0]])  # d(a,n) = 10 -> satisfied
        neg_near = torch.tensor([[3.0, 0.0]])  # d(a,n) = 3 -> violated by 1

        t_satisfied = lab.triplet_loss(anchor, pos, neg_far).item()
        t_violated = lab.triplet_loss(anchor, pos, neg_near).item()
        t_torch = torch.nn.TripletMarginLoss(margin=1.0)(anchor, pos, neg_near).item()

        same_beyond = lab.contrastive_loss(anchor, pos, torch.tensor([0.0])).item()
        diff_beyond = lab.contrastive_loss(anchor, neg_far, torch.tensor([1.0])).item()

        assert t_satisfied == 0.0, "a satisfied triple must lose exactly 0"
        assert abs(t_violated - 3.0) < 1e-5, "violated triple = 5-3+1 = 3"
        assert abs(t_violated - t_torch) < 1e-5, "must match torch's own loss"
        assert abs(same_beyond - 25.0) < 1e-4, "same pair beyond margin keeps D^2"
        assert diff_beyond == 0.0, "diff pair beyond margin loses exactly 0"

        print(f"[Ex2] satisfied triple (5 vs 10): loss {t_satisfied:.1f} (exactly 0)")
        print(f"[Ex2] violated triple (5 vs 3): loss {t_violated:.4f} == 5-3+1; "
              f"torch's own: {t_torch:.6f}")
        print(f"[Ex2] same pair, D=5 > margin: loss {same_beyond:.1f} == D^2 "
              "(the pull never switches off)")
        print(f"[Ex2] different pair, D=10 > margin: loss {diff_beyond:.1f} "
              "(hinge saturated)")
        return {
            "satisfied": t_satisfied,
            "violated": t_violated,
            "torch_violated": t_torch,
            "same_beyond": same_beyond,
            "diff_beyond": diff_beyond,
        }


# ======================================================================
# EXERCISE 3 — trainer
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Trains the seeded lab on the two-cluster pairs, evaluates on fresh
    points, and asserts the inter-over-intra separation with a
    threshold verified empirically and set with margin (observed gap
    ~1.28, threshold 0.8).
    """

    epochs: int = 300
    lr: float = 0.03

    def run(self) -> Dict[str, object]:
        """Train, evaluate on fresh points, assert the separation."""
        lab = SiameseNetworkLab()
        X, _y = make_two_clusters()
        x1, x2, labels = make_pair_dataset(X)
        result = lab.train_pairs(x1, x2, labels, epochs=self.epochs, lr=self.lr)
        Xe, ye = make_two_clusters(n_per_cluster=40, seed_a=303, seed_b=404)
        report = lab.separation_report(result["model"], Xe, ye)

        assert result["first_loss"] > 0.01, "training must start above 0.01"
        assert result["final_loss"] < 0.01, "training must converge"
        assert report["gap"] >= 0.8, "fresh-eval gap must exceed 0.8 (margin)"
        assert report["intra"] <= 0.1, "intra-class distance must collapse"
        assert report["inter"] >= 1.1, "inter-class distance must exceed 1.1"

        print(f"[Ex3] training: loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.6f} over {self.epochs} epochs")
        print(f"[Ex3] fresh eval: intra {report['intra']:.4f}, inter "
              f"{report['inter']:.4f}, gap {report['gap']:.4f} "
              f"(threshold 0.8 — margin verified empirically)")
        return {"result": result, "report": report}

    def plot(
        self, run_data: Dict[str, object], save_to: Optional[Path] = None
    ) -> Path:
        """Loss curve + intra/inter distance bars; returns the saved path."""
        result = run_data["result"]
        report = run_data["report"]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2),
                                  constrained_layout=True)
        axes[0].plot(result["loss_history"], color="#1f77b4", linewidth=1.4)
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("contrastive loss")
        axes[0].set_title(
            f"loss {result['first_loss']:.4f} -> {result['final_loss']:.6f}"
        )
        bars = axes[1].bar(
            ["intra-class\n(fresh points)", "inter-class\n(fresh points)"],
            [report["intra"], report["inter"]],
            color=["#2e7d32", "#c62828"],
        )
        for bar, value in zip(bars, [report["intra"], report["inter"]]):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                         f"{value:.4f}", ha="center", va="bottom", fontsize=10)
        axes[1].set_ylabel("mean embedding distance")
        axes[1].set_title(f"separation gap = {report['gap']:.4f} (>= 0.8)")
        fig.suptitle("Exercise 3 — seeded training separates the clusters")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_113_siamese_network_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — sharing prover")
    ex1 = Exercise1Solution()
    counts = ex1.run()
    fig1 = ex1.plot(counts)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — loss prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — trainer")
    ex3 = Exercise3Solution()
    run_data = ex3.run()
    fig3 = ex3.plot(run_data)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_113_siamese_network_ex1.png + "
          "figures/fig_card_113_siamese_network_ex3.png written")


if __name__ == "__main__":
    main()
