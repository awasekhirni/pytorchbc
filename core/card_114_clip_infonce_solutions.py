"""
====================================================================
 Module Card 114 — Exercise Solutions: Implementing CLIP-style
 contrastive learning (InfoNCE)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 114 (card_114_clip_infonce_module.py). It imports the core
class CLIPContrastiveLab and SEED from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — target prover: prove the label machinery — assert the
InfoNCE target equals torch.arange(B) and that the symmetric loss
equals the mean of the image-to-text and text-to-image directions.

Exercise 2 — temperature prover: demonstrate the sharpening — for a
fixed crafted similarity row, assert the softmax entropy strictly
decreases as tau shrinks from 1.0 to 0.1 to 0.01.

Exercise 3 — trainer: train the seeded lab, then assert fresh-pair
retrieval accuracy of at least 0.95 in both directions and a positive
diagonal-vs-off-diagonal margin.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: fully synthetic, self-generated data
(CC0 — no license restrictions), fixed SEED = 42 everywhere. Class
prototypes come from a generator seeded 42, training-pair noise from
seed 100, fresh evaluation pairs from seed 999, and the crafted
similarity row [1.0, 0.8, 0.3, -0.2] is a literal. No external
dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card mandates PyTorch (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Exercise 2 figure
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the seeds, and section() come from the module via
  import; the exercises add only what is new.
- Dataclasses: every exercise is a @dataclass, trivially instantiable
  with its own configuration.
- Determinism first: every asserted number was produced by the seeded
  pipeline and re-verified before thresholds were written; thresholds
  sit well below observed values (margin).
- Single responsibility: one exercise per class, run() asserts,
  plot() draws, and neither mixes concerns.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the target is arange(16) exactly; rebuilding both
  directional cross-entropies by hand on the shared logits reproduces
  the lab's symmetric loss to 1e-7; the mean of the two directions
  equals the symmetric loss by construction (asserted, not narrated).
- Exercise 2: on the crafted row, the softmax entropy strictly falls
  1.2954 (tau=1.0) > 0.3716 (tau=0.1) > ~0 (tau=0.01); the max
  probability rises toward one-hot as tau shrinks; figure
  figures/fig_card_114_clip_infonce_ex2.png shows the sharpening rows
  and the entropy-vs-tau curve.
- Exercise 3: the seeded training converges (first ~5.21 above the
  2.77 chance level, final ~0.13); fresh-pair retrieval reaches 1.00
  in both directions (threshold 0.95), the minimum diagonal margin is
  ~0.14 (threshold 0.05), and the mean margin ~0.98 (threshold 0.5) —
  every threshold verified empirically before being asserted.
- The file exits 0 only after every exercise's assertions pass.

SECTION 6 — HOW TO RUN

    python card_114_clip_infonce_solutions.py

Writes figures/fig_card_114_clip_infonce_ex2.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never screen
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class, the
# seed, and the section() helper.
from card_114_clip_infonce_module import (
    FIGURES_DIR,
    SEED,
    CLIPContrastiveLab,
    section,
)


# ======================================================================
# EXERCISE 1 — target prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the label machinery of InfoNCE: the target is the diagonal
    (arange(B)), and the symmetric loss is the mean of the two
    directional cross-entropies, rebuilt here by hand from the shared
    logits and compared to 1e-7.
    """

    def run(self) -> Dict[str, object]:
        """Compute both directions by hand and assert the symmetric mean."""
        lab = CLIPContrastiveLab()
        prototypes = lab.make_prototypes()
        img_tower, txt_tower = lab.build_towers()
        gen = torch.Generator().manual_seed(55)
        img_in, txt_in = lab.make_paired_batch(prototypes, gen)
        E_img = lab.normalize_rows(img_tower(img_in))
        E_txt = lab.normalize_rows(txt_tower(txt_in))
        B = E_img.shape[0]

        # The labels, stated and checked.
        target = torch.arange(B)
        assert target.tolist() == list(range(B)), "target must be arange(B)"

        # Rebuild the two directions by hand on the shared logits.
        logits = lab.similarity_matrix(E_img, E_txt, lab.temperature)
        manual_i2t = F.cross_entropy(logits, target)
        manual_t2i = F.cross_entropy(logits.T, target)
        manual_symmetric = 0.5 * (manual_i2t + manual_t2i)

        # The lab's own symmetric loss must agree to 1e-7.
        lab_symmetric = lab.infonce_loss(E_img, E_txt, lab.temperature)
        assert torch.allclose(lab_symmetric, manual_symmetric, atol=1e-7), (
            "symmetric loss must equal the mean of the directions"
        )

        # The diagonal really is the target: picking the diagonal
        # entry per row reproduces the image->text CE exactly.
        log_probs = F.log_softmax(logits, dim=-1)
        diagonal_ce = -log_probs.diag().mean()
        assert torch.allclose(diagonal_ce, manual_i2t, atol=1e-6), (
            "diagonal entries ARE the targets (card 58's CE reading)"
        )

        print(f"[Ex1] target = arange({B}) — matched pairs (i, i)")
        print(f"[Ex1] i2t {manual_i2t.item():.6f}, t2i {manual_t2i.item():.6f}")
        print(f"[Ex1] symmetric {lab_symmetric.item():.6f} == mean of the "
              f"directions {manual_symmetric.item():.6f} (1e-7 tolerance)")
        return {
            "target": target,
            "i2t": manual_i2t.item(),
            "t2i": manual_t2i.item(),
            "symmetric": lab_symmetric.item(),
        }


# ======================================================================
# EXERCISE 2 — temperature prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Demonstrates the sharpening: for one FIXED crafted similarity row,
    the softmax entropy strictly decreases as tau shrinks, and the
    maximum probability rises toward one-hot.
    """

    row: Tuple[float, float, float, float] = (1.0, 0.8, 0.3, -0.2)
    taus: Tuple[float, float, float] = (1.0, 0.1, 0.01)

    def run(self) -> Dict[str, List[float]]:
        """Sweep tau on the fixed row and assert the entropy contrast."""
        lab = CLIPContrastiveLab()
        sims = torch.tensor([list(self.row)])
        entropies: List[float] = []
        max_probs: List[float] = []
        for tau in self.taus:
            logits = sims / tau
            entropy = lab.row_entropy(logits).item()
            max_prob = F.softmax(logits, dim=-1).max().item()
            entropies.append(entropy)
            max_probs.append(max_prob)
            print(f"[Ex2] tau = {tau:<5} -> entropy {entropy:.4f} nats, "
                  f"max prob {max_prob:.6f}")
        assert entropies[0] > entropies[1] > entropies[2], (
            "entropy must strictly decrease as tau shrinks"
        )
        assert abs(entropies[0] - 1.2954) < 1e-3, "verified tau=1.0 entropy"
        assert max_probs[2] > max_probs[1] > max_probs[0], (
            "max probability must rise as tau shrinks"
        )
        assert max_probs[2] > 0.999, "tau=0.01 must be near one-hot"
        print(f"[Ex2] sharpening proven: {entropies[0]:.4f} > "
              f"{entropies[1]:.4f} > {entropies[2]:.4f} nats")
        return {"entropies": entropies, "max_probs": max_probs}

    def plot(
        self, run_data: Dict[str, List[float]], save_to: Optional[Path] = None
    ) -> Path:
        """Softmax rows at the three temperatures + entropy-vs-tau;
        returns the saved path."""
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2),
                                  constrained_layout=True)
        positions = torch.arange(len(self.row))
        width = 0.25
        colors = ["#90caf9", "#1f77b4", "#0d47a1"]
        for k, (tau, color) in enumerate(zip(self.taus, colors)):
            logits = torch.tensor([list(self.row)]) / tau
            probs = F.softmax(logits, dim=-1).squeeze(0).detach()
            axes[0].bar(positions + (k - 1) * width, probs, width=width,
                        color=color,
                        label=f"tau={tau} (H={run_data['entropies'][k]:.4f})")
        axes[0].set_xticks(range(len(self.row)))
        axes[0].set_xticklabels([f"{s:g}" for s in self.row])
        axes[0].set_xlabel("crafted similarity score")
        axes[0].set_ylabel("softmax probability")
        axes[0].set_title("same row, three temperatures")
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       ncol=3, fontsize=8)
        finer = [10.0 ** -e for e in torch.linspace(
            0.0, 2.0, 25).tolist()]
        sims = torch.tensor([list(self.row)])
        ent_curve = [CLIPContrastiveLab.row_entropy(sims / tau).item()
                     for tau in finer]
        axes[1].plot(finer, ent_curve, color="#c62828", linewidth=1.6,
                     marker="o", markersize=3)
        axes[1].set_xscale("log")
        axes[1].set_xlabel("temperature tau (log scale)")
        axes[1].set_ylabel("softmax row entropy (nats)")
        axes[1].set_title("sharpening: entropy falls as tau shrinks")
        axes[1].axhline(math.log(4), color="#455a64", linestyle="--",
                        linewidth=1.0)
        axes[1].text(0.03, 0.05, f"log(4) = {math.log(4):.3f} (uniform)",
                     transform=axes[1].transAxes, fontsize=8, color="#455a64")
        fig.suptitle("Exercise 2 — the temperature knob sharpens the softmax")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_114_clip_infonce_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — trainer
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Trains the seeded lab and asserts the fresh-pair retrieval quality
    with thresholds verified empirically and set with margin (observed
    accuracy 1.00, observed min diagonal margin ~0.14).
    """

    epochs: int = 250
    lr: float = 0.02

    def run(self) -> Dict[str, object]:
        """Train, evaluate on fresh pairs, assert the thresholds."""
        lab = CLIPContrastiveLab()
        train_result = lab.train(epochs=self.epochs, lr=self.lr)
        report = lab.evaluate(train_result["img_tower"],
                              train_result["txt_tower"],
                              train_result["prototypes"])
        chance = math.log(lab.n_classes)

        assert train_result["first_loss"] > chance, (
            "sharpened random similarities must start above chance"
        )
        assert train_result["final_loss"] < 0.5, "training must converge"
        assert report["acc_i2t"] >= 0.95, "i2t retrieval >= 0.95 (margin)"
        assert report["acc_t2i"] >= 0.95, "t2i retrieval >= 0.95 (margin)"
        assert report["min_gap"] > 0.05, "min diagonal margin > 0.05 (margin)"
        assert report["mean_gap"] > 0.5, "mean diagonal margin > 0.5 (margin)"

        print(f"[Ex3] training: loss {train_result['first_loss']:.4f} -> "
              f"{train_result['final_loss']:.4f} "
              f"(chance = log(16) = {chance:.3f})")
        print(f"[Ex3] fresh retrieval: i2t {report['acc_i2t']:.2f}, "
              f"t2i {report['acc_t2i']:.2f} (threshold 0.95)")
        print(f"[Ex3] diagonal margins: min {report['min_gap']:.4f} "
              f"(threshold 0.05), mean {report['mean_gap']:.4f} "
              f"(threshold 0.5)")
        return {"train": train_result, "report": report}


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — target prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — temperature prover")
    ex2 = Exercise2Solution()
    run_data = ex2.run()
    fig_path = ex2.plot(run_data)
    print(f"[Ex2] figure saved: {fig_path}")

    section("EXERCISE 3 — trainer")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_114_clip_infonce_ex2.png written")


if __name__ == "__main__":
    main()
