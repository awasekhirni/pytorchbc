"""
====================================================================
 Module Card 121 — Exercise Solutions: Weight tying
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 121 (card_121_weight_tying_module.py). It imports the core
classes, SEED, FIGURES_DIR, and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — identity prover: build the tied model and assert the tie
is real (same object, same storage, one tensor in parameters()) and
that the untied twin has exactly vocab*d more values, counted by torch
itself.

Exercise 2 — gradient prover: build an untied twin with the SAME
seeded matrix in both slots, backward the same loss, and assert the
tied model's gradient equals the sum of the twin's two gradients.

Exercise 3 — trainer: train the tied model on the toy next-token
corpus, assert the loss drops with margin, then round-trip the
state_dict into a fresh tied model and assert outputs are preserved.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. All inputs are self-generated synthetic values (CC0) built
with the fixed SEED = 42 imported from the module — the repeated token
pattern for the corpus, a seeded shared matrix and id/target batches
for the gradient proof, and a seeded input batch for the round-trip
comparison. Every number is reproducible on every run.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch card (validated on
  2.15.0+cpu)
- matplotlib >= 3.5 — the Exercise 2 and Exercise 3 figures
- Standard library otherwise: dataclasses, pathlib, tempfile, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: WeightTyingLab, the corpus builder, SEED and section() come
  from the module via import; each solution reuses the lab instead of
  re-implementing the tie.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Deterministic branches asserted, observations reported: the three
  proofs assert their invariants; the untied twin's final loss is
  printed as observed without any tied-vs-untied ordering assertion.
- Fail fast: each run() ends with the assertions that make the proof
  — a clean exit IS the demonstration.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints the identity table — head.weight is
  embed.weight True, data pointers match, parameters() holds one
  tensor — and the exact counts tied 128 vs untied 256 (savings 128 =
  vocab*d, vocab=8, d_model=16); all asserted.
- Exercise 2: the tied gradient equals emb grad + head grad of the
  untied twin with torch.allclose (observed max abs diff 0.0 on this
  build); saves figures/fig_card_121_weight_tying_ex2.png with the
  three gradient heatmaps and the verified difference.
- Exercise 3: the tied model falls from cross-entropy about 16.45 to
  about 1.49 over 200 seeded SGD steps (asserted below 1.7 with
  margin and below a quarter of its start); the untied twin's final
  loss is printed as observed; the state_dict round-trip preserves
  outputs (asserted); saves
  figures/fig_card_121_weight_tying_ex3.png with both loss curves.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_121_weight_tying_solutions.py

Saves figures/fig_card_121_weight_tying_ex2.png and
figures/fig_card_121_weight_tying_ex3.png (Agg backend — headless-safe,
nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core classes,
# the seed, and the figures directory (DRY).
from card_121_weight_tying_module import (
    FIGURES_DIR,
    SEED,
    TiedBigramLM,
    UntiedBigramLM,
    WeightTyingLab,
    section,
)


# ======================================================================
# EXERCISE 1 — identity prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the tie is REAL, not merely value-equal, and count the
    difference with torch's own walk.

    The point of the exercise: torch.equal would pass for two
    independent tensors holding equal values; only the `is` test and
    the parameter walk prove sharing.
    """

    vocab: int = 8
    d_model: int = 16

    def run(self) -> Dict[str, object]:
        """
        Build both models and assert every identity invariant; the
        printed table IS the deliverable.
        """
        torch.manual_seed(SEED)
        tied = TiedBigramLM(self.vocab, self.d_model)
        untied = UntiedBigramLM(self.vocab, self.d_model)

        # The identity contract — assert, never eyeball.
        assert tied.head.weight is tied.embed.weight, "tie is not the same object"
        assert (tied.head.weight.data_ptr()
                == tied.embed.weight.data_ptr()), "storage differs"
        tied_params = list(tied.parameters())
        assert len(tied_params) == 1, "shared tensor must appear exactly once"
        assert tied_params[0] is tied.embed.weight, "wrong tensor in the walk"
        assert untied.head.weight is not untied.embed.weight, "twin must be untied"

        # The arithmetic contract, straight from torch's own count.
        n_tied = sum(p.numel() for p in tied.parameters())
        n_untied = sum(p.numel() for p in untied.parameters())
        assert n_tied == self.vocab * self.d_model
        assert n_untied == 2 * self.vocab * self.d_model
        assert n_untied - n_tied == self.vocab * self.d_model

        print(f"[Ex1] head.weight is embed.weight: "
              f"{tied.head.weight is tied.embed.weight}")
        print(f"[Ex1] data pointers match: "
              f"{tied.head.weight.data_ptr() == tied.embed.weight.data_ptr()}")
        print(f"[Ex1] parameters(): {len(tied_params)} tensor, "
              f"{n_tied} values; untied twin: "
              f"{len(list(untied.parameters()))} tensors, {n_untied} values")
        print(f"[Ex1] savings {n_untied - n_tied} == vocab*d "
              f"({self.vocab * self.d_model}) — verified against torch's count")
        return {"n_tied": n_tied, "n_untied": n_untied}


# ======================================================================
# EXERCISE 2 — gradient prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove gradient pooling: the tied model's gradient is the SUM of the
    untied twin's two gradients, under the same initial matrix and
    the identical loss.
    """

    vocab: int = 8
    d_model: int = 4

    def run(self) -> Dict[str, object]:
        """
        Build the untied twin with the SAME seeded matrix in both
        slots, backward the same cross-entropy loss on both models,
        and assert allclose.
        """
        lab = WeightTyingLab(vocab=self.vocab, d_model=self.d_model)
        proof = lab.gradient_proof()
        assert proof["allclose"], "tied grad != emb grad + head grad"
        assert proof["losses_match"], "twins must see the same loss"
        print(f"[Ex2] shared loss {proof['loss_value']:.4f} on both models")
        print(f"[Ex2] tied grad == emb grad + head grad: {proof['allclose']} "
              f"(max abs diff {proof['max_abs_diff']:.1e})")
        return proof

    def plot(self, proof: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """
        Render the three gradients side by side: the untied twin's two
        contributions, and the tied model's single pooled gradient.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0),
                                 constrained_layout=True)
        panels = [
            ("untied twin: embedding-path grad", proof["emb_grad"]),
            ("untied twin: head-path grad", proof["head_grad"]),
            ("tied model: pooled grad (the sum)", proof["tied_grad"]),
        ]
        images = []
        for ax, (title, grad) in zip(axes, panels):
            im = ax.imshow(grad.numpy(), cmap="coolwarm", aspect="auto")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("d_model")
            ax.set_ylabel("vocab")
            images.append(im)
        # One shared colorbar keeps the three panels comparable.
        fig.colorbar(images[0], ax=axes, shrink=0.85, label="gradient value")
        fig.suptitle(
            "Exercise 2 — the tie pools gradients: tied = embedding + head"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_121_weight_tying_ex2.png")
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
    Train the tied model end to end and prove the checkpoint contract:
    a loss drop with margin, and a state_dict round-trip that
    preserves outputs into a fresh tied model.
    """

    lab: WeightTyingLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default lab so the dataclass stays trivially instantiable."""
        if self.lab is None:
            self.lab = WeightTyingLab()

    def run(self) -> Dict[str, object]:
        """Train, assert the drop, round-trip, assert the outputs."""
        demo = self.lab.train_demo()
        # The margin assertions: each model against its OWN start (the
        # tied-vs-untied ordering is reported, never asserted).
        assert demo["tied_final"] < 1.7, "tied model failed to train below 1.7"
        assert demo["tied_final"] < 0.25 * demo["tied_init"], (
            "tied loss drop too small"
        )
        assert demo["untied_final"] < 0.5 * demo["untied_init"], (
            "untied twin failed to train"
        )
        print(f"[Ex3] tied:   {demo['tied_init']:.4f} -> "
              f"{demo['tied_final']:.4f} (asserted below 1.7 and below "
              "a quarter of its start)")
        print(f"[Ex3] untied: {demo['untied_init']:.4f} -> "
              f"{demo['untied_final']:.4f} (observed, no ordering asserted)")

        # The round-trip: save, load into a fresh tied model, compare
        # outputs on a seeded batch.
        trip = self.lab.state_dict_round_trip()
        assert trip["keys"] == ["embed.weight", "head.weight"]
        assert trip["both_keys_equal"] and trip["outputs_preserved"]
        print(f"[Ex3] round-trip: keys {trip['keys']}, outputs preserved: "
              f"{trip['outputs_preserved']} (torch.allclose), untied model "
              f"loads the same file: {trip['untied_loads']}")
        return {"demo": demo, "trip": trip}

    def plot(self, demo: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Both training curves — the tied drop is the asserted one."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        steps = range(1, len(demo["tied_losses"]) + 1)
        ax.fill_between(steps, demo["tied_losses"], color="#1565c0",
                        alpha=0.12)
        ax.fill_between(steps, demo["untied_losses"], color="#c62828",
                        alpha=0.12)
        ax.plot(steps, demo["tied_losses"], color="#1565c0", linewidth=1.8,
                label=f"tied (asserted: {demo['tied_init']:.2f} -> "
                      f"{demo['tied_final']:.2f})")
        ax.plot(steps, demo["untied_losses"], color="#c62828",
                linewidth=1.8, linestyle="--",
                label=f"untied twin (observed: "
                      f"{demo['untied_init']:.2f} -> "
                      f"{demo['untied_final']:.2f})")
        ax.set_xlabel("SGD step")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title("Exercise 3 — the tied model trains on the toy "
                     "next-token corpus")
        # Legend outside the plot area so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1,
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_121_weight_tying_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — identity prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — gradient prover")
    ex2 = Exercise2Solution()
    proof = ex2.run()
    fig2 = ex2.plot(proof)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — trainer")
    ex3 = Exercise3Solution()
    result = ex3.run()
    fig3 = ex3.plot(result["demo"])
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_121_weight_tying_ex2.png + "
          "figures/fig_card_121_weight_tying_ex3.png written")


if __name__ == "__main__":
    main()
