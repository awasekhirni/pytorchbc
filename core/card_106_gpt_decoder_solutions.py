"""
====================================================================
 Module Card 106 — Exercise Solutions: Building a Decoder-only
 Transformer (GPT architecture)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 106 (card_106_gpt_decoder_module.py). It imports the core
classes, SEED, FIGURES_DIR, and section() from the module — never
copy-pasting them — so the learning module stays the single source of
truth (DRY).

Exercise 1 — Causality prover: implement a prover that perturbs every
token after a split position t and asserts that logits at positions
<= t are unchanged while future logits do move.

Exercise 2 — Shape-and-param prover: assert that (B, L) int64 indices
produce (B, L, vocab) logits for several (B, L) combinations, and that
the by-hand parameter formula equals sum(p.numel()) for the default
config and at least two modified configs (one with tie_weights=False).

Exercise 3 — Trainer: train the seeded copy task and assert the loss
falls by a wide margin and next-token accuracy on the repeated region
clears its thresholds with margin, then greedy-generate from fresh
prompts.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: all data is synthetic, self-generated
(CC0 — no license restrictions), and produced by seeded torch
arithmetic inside the module file (GPTDecoderLab.make_induction_dataset,
SEED = 42). The exercises add no new data source; every random draw
they touch (content tokens, weight init) is fixed by the same seed, so
every assert here is stable on every run and host. No external dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch: Embedding, Linear,
  LayerNorm, cross-entropy, Adam)
- matplotlib >= 3.5 (figures for Exercises 1-3; Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: GPTDecoderLab, GPTConfig, causal_mask, SEED, FIGURES_DIR, and
  section() are imported from the module; the causality prover reuses
  the module's own causality_proof() for one split and extends it to
  several splits, so the exercise can only pass if the module's
  property is real.
- Dataclasses: every exercise is a @dataclass with its own documented
  configuration, trivially instantiable and inspectable.
- Determinism where possible, honest labels where not: every number
  in these exercises is bit-stable under SEED = 42; nothing stochastic
  (no timings) is printed or asserted.
- Fail fast: each run() asserts its deterministic outcomes before
  printing DONE-style lines, so a silent regression cannot pass.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: for every split in {3, 7, 10} on a 12-token batch, the
  max abs difference on untouched positions is 0.0 on this CPU build
  (asserted < 1e-5 so GPU hosts also pass) while future logits move
  (asserted > 0); the figure figures/fig_card_106_gpt_decoder_ex1.png
  shows the per-position logit change with the split marked: exactly
  zero left of it, non-zero right of it.
- Exercise 2: four (B, L) combinations all yield (B, L, 17) logits;
  the formula equals torch's count for the default config (27040), a
  deeper config, and an untied config (27584) — all asserted; the
  figure fig_card_106_gpt_decoder_ex2.png prices each component for
  tied versus untied heads.
- Exercise 3: training is deterministic under SEED = 42 (observed
  loss 2.8219 -> about 0.29 over 250 epochs, train copy accuracy
  1.000, fresh accuracy about 0.92, greedy token match about 0.94);
  asserted with margin: first loss > 2.5, final loss < 0.5, train
  accuracy >= 0.95, fresh accuracy >= 0.85, generated token match
  >= 0.75; the figure fig_card_106_gpt_decoder_ex3.png shows the loss
  curve and the fresh-sequence accuracy curve.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_106_gpt_decoder_solutions.py

Saves figures/fig_card_106_gpt_decoder_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core classes,
# the seed, the figures directory, and the section printer.
from card_106_gpt_decoder_module import (
    FIGURES_DIR,
    SEED,
    GPTConfig,
    GPTDecoderLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Causality prover
# ======================================================================


@dataclass
class Exercise1Solution:
    """
    Proves causality at several split points by perturbation.

    For each split t, every token after t is replaced by a different
    valid id; untouched logits must not move (the property a decoder
    exists to have) and future logits must move (the perturbation was
    real). The tolerance 1e-5 is generous: on this CPU build the
    difference is exactly 0.0.
    """

    splits: Tuple[int, ...] = (3, 7, 10)
    seq_len: int = 12
    tolerance: float = 1e-5

    def run(self) -> List[Dict[str, object]]:
        """Assert the property at every split; return the evidence."""
        lab = GPTDecoderLab()
        model = lab.build()
        generator = torch.Generator().manual_seed(SEED)
        idx = torch.randint(
            0, lab.config.vocab_size, (2, self.seq_len), generator=generator
        )
        results: List[Dict[str, object]] = []
        for split in self.splits:
            proof = lab.causality_proof(model, idx, split=split)
            assert proof["max_past_diff"] < self.tolerance, proof
            assert proof["max_future_diff"] > 0.0, proof
            results.append(proof)
            print(
                f"[Ex1] split t={split}: past max diff "
                f"{proof['max_past_diff']:.2e} (<{self.tolerance:g}), "
                f"future max diff {proof['max_future_diff']:.2e} "
                f"(bitwise equal past: {proof['bitwise_equal_past']})"
            )
        print(f"[Ex1] causality holds at all {len(self.splits)} splits")
        return results

    def plot(
        self, save_to: Optional[Path] = None
    ) -> Path:
        """Per-position max |logit change| around one split."""
        lab = GPTDecoderLab()
        model = lab.build()
        generator = torch.Generator().manual_seed(SEED)
        idx = torch.randint(
            0, lab.config.vocab_size, (1, self.seq_len), generator=generator
        )
        split = self.splits[len(self.splits) // 2]  # a representative split
        with torch.no_grad():
            logits_a = model(idx)
            perturbed = idx.clone()
            perturbed[:, split + 1:] = (
                perturbed[:, split + 1:] + 1
            ) % lab.config.vocab_size
            logits_b = model(perturbed)
        delta = (logits_a - logits_b).abs().max(dim=-1).values[0]
        positions = list(range(self.seq_len))
        colors = [
            "#2e7d32" if p <= split else "#c62828" for p in positions
        ]
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        ax.bar(positions, delta.tolist(), color=colors)
        ax.axvline(
            split + 0.5, color="#455a64", linestyle="--", linewidth=1.4,
            label=f"split t = {split} (future perturbed)",
        )
        ax.set_xlabel("logit position")
        ax.set_ylabel("max |logit change|")
        ax.set_title(
            "Exercise 1 — perturbing the future leaves past logits frozen"
        )
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_106_gpt_decoder_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Shape-and-param prover
# ======================================================================


@dataclass
class Exercise2Solution:
    """
    Asserts the logit shape for several batch/length combinations and
    the by-hand parameter formula against torch's own count for three
    different configs (including an untied head).
    """

    shape_cases: Tuple[Tuple[int, int], ...] = ((1, 5), (2, 12), (4, 17), (8, 1))

    def run(self) -> Dict[str, int]:
        """Assert every shape and count; return the counts per config."""
        counts: Dict[str, int] = {}
        lab = GPTDecoderLab()
        model = lab.build()
        for batch, length in self.shape_cases:
            ids = torch.zeros(batch, length, dtype=torch.int64)
            logits = model(ids)
            assert tuple(logits.shape) == (
                batch, length, lab.config.vocab_size
            ), (batch, length, tuple(logits.shape))
            assert logits.dtype == torch.float32
        print(f"[Ex2] {len(self.shape_cases)} shape cases all yield "
              f"(B, L, {lab.config.vocab_size}) float32 logits")

        configs = {
            "default (tied)": lab.config,
            "deeper d=48": GPTConfig(
                vocab_size=33, d_model=48, n_head=4, n_layer=3, block_size=64
            ),
            "untied": GPTConfig(tie_weights=False),
        }
        for label, config in configs.items():
            built = GPTDecoderLab(config).build()
            torch_count = sum(p.numel() for p in built.parameters())
            formula = GPTDecoderLab.param_count(config)
            assert formula == torch_count, (label, formula, torch_count)
            counts[label] = torch_count
            print(f"[Ex2] {label:<15} formula {formula:>6} == torch "
                  f"{torch_count:>6}")
        untied_lab = GPTDecoderLab(GPTConfig(tie_weights=False)).build()
        assert untied_lab.lm_head.weight is not untied_lab.tok_emb.weight
        tied_model = GPTDecoderLab().build()
        assert tied_model.lm_head.weight is tied_model.tok_emb.weight
        print("[Ex2] tie verified by object identity in both settings")
        return counts

    def plot(self, counts: Dict[str, int], save_to: Optional[Path] = None) -> Path:
        """Component-by-component price, tied versus untied."""
        lab = GPTDecoderLab()
        config = lab.config
        d, n_layer = config.d_model, config.n_layer
        components = {
            "token emb": config.vocab_size * d,
            "pos emb": config.block_size * d,
            "blocks": n_layer * (12 * d * d + 13 * d),
            "final LN": 2 * d,
            "LM head": 0,  # tied: the embedding matrix is reused
        }
        untied_head = config.vocab_size * d
        labels = list(components)
        tied_values = [components[k] for k in labels]
        untied_values = [
            components[k] + (untied_head if k == "LM head" else 0)
            for k in labels
        ]
        x = range(len(labels))
        width = 0.38
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        ax.bar([i - width / 2 for i in x], tied_values, width,
               color="#1f77b4", label="tied head")
        ax.bar([i + width / 2 for i in x], untied_values, width,
               color="#ff8f00", label="untied head (+V*d)")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("parameters")
        ax.set_yscale("log")
        ax.set_title(
            f"Exercise 2 — where the {counts['default (tied)']} parameters live"
        )
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_106_gpt_decoder_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Trainer
# ======================================================================


@dataclass
class Exercise3Solution:
    """
    Trains the seeded copy task end to end and asserts the outcome
    with margin, then greedy-generates from fresh prompts.
    """

    epochs: int = 250
    lr: float = 0.01
    train_accuracy_threshold: float = 0.95  # observed 1.000 — margin
    fresh_accuracy_threshold: float = 0.85  # observed ~0.92 — margin
    token_match_threshold: float = 0.75  # observed ~0.94 — margin

    def run(self) -> Dict[str, object]:
        """Train, assert, generate; return the training summary."""
        lab = GPTDecoderLab()
        model = lab.build()
        train_seqs = lab.make_induction_dataset(n_sequences=96)
        fresh_seqs = lab.make_induction_dataset(n_sequences=64, seed=4242)
        result = lab.train_lm(
            model, train_seqs, epochs=self.epochs, lr=self.lr,
            eval_sequences=fresh_seqs,
        )
        print(f"[Ex3] loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over {self.epochs} epochs "
              "(deterministic under SEED = 42)")
        print(f"[Ex3] copy accuracy: train {result['train_accuracy']:.4f} "
              f"(threshold {self.train_accuracy_threshold}), fresh "
              f"{result['eval_accuracy']:.4f} "
              f"(threshold {self.fresh_accuracy_threshold})")
        assert result["first_loss"] > 2.5, result["first_loss"]
        assert result["final_loss"] < 0.5, result["final_loss"]
        assert result["first_loss"] - result["final_loss"] > 2.0
        assert result["train_accuracy"] >= self.train_accuracy_threshold
        assert result["eval_accuracy"] >= self.fresh_accuracy_threshold
        generation = lab.generation_report(model, fresh_seqs, n_prompts=8)
        print(f"[Ex3] greedy token match over 8 fresh prompts: "
              f"{generation['token_match']:.4f} "
              f"(threshold {self.token_match_threshold})")
        assert generation["token_match"] >= self.token_match_threshold
        row = generation["rows"][0]
        print(f"[Ex3] sample prompt {row[1]}")
        print(f"[Ex3] generated     {row[2]} (expected {row[3]})")
        assert row[2] == row[3] or row[4] >= 6, row
        return result

    def plot(
        self, result: Dict[str, object], save_to: Optional[Path] = None
    ) -> Path:
        """Loss curve + fresh-sequence accuracy curve, side by side."""
        fig, (ax_loss, ax_acc) = plt.subplots(
            1, 2, figsize=(9.5, 4.0), constrained_layout=True
        )
        history = result["loss_history"]  # type: ignore[index]
        ax_loss.plot(
            range(len(history)), history, color="#1f77b4", linewidth=1.5,
            label="CE loss per epoch",
        )
        ax_loss.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax_loss.set_ylabel("cross-entropy loss")
        ax_loss.set_title("Exercise 3 — training loss")
        ax_loss.set_ylim(bottom=0.0)
        ax_loss.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                       fontsize=8)
        eval_history = result["eval_history"]  # type: ignore[index]
        epochs = [e for e, _ in eval_history]
        accs = [a for _, a in eval_history]
        ax_acc.plot(
            epochs, accs, color="#2e7d32", linewidth=1.5, marker="o",
            markersize=3, label="copy accuracy on fresh sequences",
        )
        ax_acc.axhline(
            self.fresh_accuracy_threshold, color="#c62828",
            linestyle="--", linewidth=1.2,
            label=f"assert threshold {self.fresh_accuracy_threshold}",
        )
        ax_acc.set_xlabel("epoch")
        ax_acc.set_ylabel("accuracy")
        ax_acc.set_ylim(0.0, 1.05)
        ax_acc.set_title("Exercise 3 — generalization to fresh sequences")
        ax_acc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                      fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_106_gpt_decoder_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================


def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Causality prover")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Shape-and-param prover")
    ex2 = Exercise2Solution()
    counts = ex2.run()
    fig2 = ex2.plot(counts)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Trainer")
    ex3 = Exercise3Solution()
    result3 = ex3.run()
    fig3 = ex3.plot(result3)
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_106_gpt_decoder_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
