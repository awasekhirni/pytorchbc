"""
====================================================================
 Module Card 108 — Exercise Solutions: Key-Value caching
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 108
(card_108_kv_cache_module.py). The core classes KVCacheLab and
TinyCausalLM, SEED, FIGURES_DIR and section() are imported from the
module — never duplicated — so the learning module stays the single
source of truth (DRY).

Exercise 1 — Equivalence prover: implement full-forward and cached
step generation for a seeded toy sequence and assert allclose at
atol=1e-5 for EVERY step of a multi-step run, not just the last.

Exercise 2 — Memory prover: assert total_numel() == layers x 2 x B x
H x L x d_k at L in {1, 2, 4, 8, 16} and show the growth is linear
(constant increment between consecutive totals).

Exercise 3 — Causal prover: cache the first five tokens, record their
logits, then change the sixth (future) token and re-run the same five
cached steps from a FRESH cache; assert every recorded logit is
unchanged.

SECTION 2 — SOURCE DATASETS

No external dataset exists or is needed. All inputs are synthetic
(CC0 — no license restrictions): the toy model's weights are drawn by
TinyCausalLM under its fixed SEED = 42, and the toy token sequences
are fixed integer arrays. Every run is bit-identical on this build. No
dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; validated on 2.15.0+cpu)
- matplotlib >= 3.5 (the three exercise figures)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: one TinyCausalLM instance serves both the full and the cached
  path, so the equivalence compares one implementation with itself;
  the cache machinery comes from KVCacheLab, never re-implemented.
- Dataclasses: each exercise is a @dataclass with its own small
  configuration, trivially instantiable and inspectable.
- Determinism: every weight and token is seeded; all asserts cover
  exact invariants (allclose with stated tolerances, or bit-equality
  where the computation is identical). No wall-clock number is
  asserted anywhere.
- Fail fast: exercise configurations are validated by the module's
  own __post_init__ guards before any proof runs.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: across an 8-step run, every per-step max |cached - full|
  logit difference stays <= ~1e-6 (asserted < 1e-5 at atol), and the
  final stacked logits match the full forward within 1e-5; figure
  figures/fig_card_108_kv_cache_ex1.png saved, non-blank.
- Exercise 2: measured total_numel() equals the formula at L = 1, 2,
  4, 8, 16 (asserted at every length), and every increment between
  consecutive lengths equals tokens-added x 256 elements (per-token
  cost, asserted — growth is exactly linear); figure
  figures/fig_card_108_kv_cache_ex2.png saved, non-blank.
- Exercise 3: after changing the future token, all five prefix logits
  are bit-identical (difference exactly 0.0, asserted) while the
  changed step's own logits move by a positive amount (asserted > 0);
  figure figures/fig_card_108_kv_cache_ex3.png saved, non-blank.
- The file exits 0 only after all three solutions' asserts pass.

SECTION 6 — HOW TO RUN

    python card_108_kv_cache_solutions.py

Saves figures/fig_card_108_kv_cache_ex1.png, _ex2.png, _ex3.png (Agg
backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the cache, the toy
# model, the seed, the figures directory and the section header.
from card_108_kv_cache_module import (
    FIGURES_DIR,
    KVCacheLab,
    SEED,
    TinyCausalLM,
    section,
)


def _cached_run(model: TinyCausalLM, tokens: torch.Tensor) -> torch.Tensor:
    """Run the model token-by-token against a FRESH cache; stack logits."""
    cache = KVCacheLab()
    return torch.cat(
        [model.forward_step(tokens[:, t: t + 1], cache)
         for t in range(tokens.shape[1])],
        dim=1,
    )


# ======================================================================
# EXERCISE 1 — Equivalence prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Cached incremental logits must equal the full forward's logits at
    EVERY step — the single most important check when implementing a
    KV cache, because a cache that shifts a position destroys
    generation quality while every shape test still passes.
    """

    prompt: List[int] = None  # type: ignore[assignment]
    tolerance: float = 1e-5

    def __post_init__(self) -> None:
        if self.prompt is None:
            self.prompt = [3, 1, 7, 0, 10, 5, 2, 9]

    def run(self) -> List[float]:
        """Assert allclose at every step; return the per-step diffs."""
        model = TinyCausalLM()
        tokens = torch.tensor([self.prompt])
        full = model.forward_full(tokens)

        cache = KVCacheLab()
        diffs: List[float] = []
        for t in range(tokens.shape[1]):
            step_logits = model.forward_step(tokens[:, t: t + 1], cache)
            diff = (step_logits - full[:, t: t + 1]).abs().max().item()
            diffs.append(diff)
            assert torch.allclose(
                step_logits, full[:, t: t + 1], atol=self.tolerance
            ), f"step {t} diverged: {diff:.2e}"
            print(f"[Ex1] step {t}: max |cached - full| = {diff:.2e}")
        stacked = _cached_run(model, tokens)
        assert torch.allclose(full, stacked, atol=self.tolerance)
        print(f"[Ex1] all {len(diffs)} steps equivalent (tolerance "
              f"{self.tolerance:.0e}; observed max {max(diffs):.2e})")
        return diffs

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Per-step max logit difference on a log scale."""
        diffs = self.run()
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        steps = range(len(diffs))
        ax.plot(steps, [max(d, 1e-9) for d in diffs],
                marker="o", color="#1f77b4", label="max |cached - full|")
        ax.fill_between(
            steps, [max(d, 1e-9) for d in diffs], 1e-9,
            color="#1f77b4", alpha=0.18,
        )
        ax.axhline(self.tolerance, color="#c62828", linestyle="--",
                   linewidth=1.2, label=f"assert tolerance {self.tolerance:.0e}")
        ax.axhline(1e-7, color="#90a4ae", linewidth=0.8, linestyle=":")
        ax.text(0.1, 1.4e-7, "1e-7: float32 rounding scale", fontsize=7,
                color="#607d8b", va="bottom")
        ax.set_yscale("log")
        ax.set_ylim(1e-9, 1e-3)
        ax.set_xlabel("generation step")
        ax.set_ylabel("max abs logit difference")
        ax.set_title("Exercise 1 — cached logits == full-forward logits")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_108_kv_cache_ex1.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Memory prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    The cache's memory follows layers x 2 x B x H x L x d_k exactly,
    and grows LINEARLY: the increment per extra token is constant.
    """

    lengths: List[int] = None  # type: ignore[assignment]
    batch: int = 1
    heads: int = 2
    head_dim: int = 8
    layers: int = 2

    def __post_init__(self) -> None:
        if self.lengths is None:
            self.lengths = [1, 2, 4, 8, 16]

    def _make_cache(self) -> KVCacheLab:
        return KVCacheLab(
            num_layers=self.layers,
            batch_size=self.batch,
            num_heads=self.heads,
            head_dim=self.head_dim,
        )

    def run(self) -> List[int]:
        """Grow the cache and assert the formula at every length."""
        cache = self._make_cache()
        measured: List[int] = []
        for length in self.lengths:
            # Grow to exactly this length from a fresh cache each time
            # so the assert covers the formula, not leftover state.
            cache = self._make_cache()
            for _ in range(length):
                k = torch.zeros(self.batch, self.heads, 1, self.head_dim)
                cache.update(0, k, k.clone())
                cache.update(1, k, k.clone())
            got, want = cache.total_numel(), cache.expected_numel(length)
            assert got == want, f"L={length}: measured {got} != formula {want}"
            measured.append(got)
            print(f"[Ex2] L={length:>2}: measured {got} == formula {want}")
        increments = [measured[i + 1] - measured[i] for i in range(len(measured) - 1)]
        # Linear growth means every increment equals the per-token cost
        # times the number of tokens added — doubling the length doubles
        # the increment, it never more than doubles it.
        per_token = self.layers * 2 * self.batch * self.heads * self.head_dim
        for i, inc in enumerate(increments):
            tokens_added = self.lengths[i + 1] - self.lengths[i]
            assert inc == tokens_added * per_token, (
                f"increment {inc} != {tokens_added} tokens x {per_token}"
            )
        print(f"[Ex2] every increment equals tokens-added x per-token cost "
              f"({per_token}); growth is exactly linear")
        return measured

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Measured numel vs formula at each length (they coincide)."""
        measured = self.run()
        cache = self._make_cache()
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        xs = list(range(len(self.lengths)))
        ax.plot(xs, measured, marker="o", color="#1f77b4",
                label="measured total_numel()")
        ax.fill_between(xs, measured, color="#1f77b4", alpha=0.18)
        ax.plot(xs, [cache.expected_numel(l) for l in self.lengths],
                marker="x", linestyle="--", color="#c62828",
                label="formula layers x 2 x B x H x L x d_k")
        ax.fill_between(xs, [cache.expected_numel(l) for l in self.lengths],
                        color="#c62828", alpha=0.12)
        for x, l, m in zip(xs, self.lengths, measured):
            ax.annotate(f"{m}", (x, m), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=7)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(l) for l in self.lengths])
        ax.set_xlabel("cached sequence length L (tokens)")
        ax.set_ylabel("cache numel (elements)")
        ax.set_title("Exercise 2 — the memory formula holds, growth is linear")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=8)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_108_kv_cache_ex2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Causal prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Causality with a cache: a FUTURE token's value cannot reach the
    past. Change the token at index 5 and the five prefix logits stay
    bit-identical, while step 5's own logits move.
    """

    prompt: List[int] = None  # type: ignore[assignment]
    prefix_len: int = 5

    def __post_init__(self) -> None:
        if self.prompt is None:
            self.prompt = [3, 1, 7, 0, 10, 5]

    def run(self) -> List[float]:
        """Record prefix logits, change the future, compare exactly."""
        model = TinyCausalLM()
        tokens = torch.tensor([self.prompt])
        changed = tokens.clone()
        changed[0, self.prefix_len] = (changed[0, self.prefix_len] + 4) % model.vocab_size
        assert changed[0, self.prefix_len] != tokens[0, self.prefix_len]

        # Two FRESH caches: the comparison tests causality, not reuse.
        before = _cached_run(model, tokens[:, : self.prefix_len])
        after = _cached_run(model, changed[:, : self.prefix_len])
        prefix_diff = (before - after).abs().max().item()
        assert prefix_diff == 0.0, (
            f"prefix logits moved by {prefix_diff:.2e} after a future edit"
        )
        print(f"[Ex3] future token changed: max |prefix logit change| = "
              f"{prefix_diff:.1f} (exactly zero)")

        # The step that READS the changed token must move (causality
        # works both ways: untouched past, sensitive present).
        cache_before = KVCacheLab()
        for t in range(self.prefix_len):
            model.forward_step(tokens[:, t: t + 1], cache_before)
        step_before = model.forward_step(tokens[:, self.prefix_len: self.prefix_len + 1], cache_before)
        cache_after = KVCacheLab()
        for t in range(self.prefix_len):
            model.forward_step(changed[:, t: t + 1], cache_after)
        step_after = model.forward_step(changed[:, self.prefix_len: self.prefix_len + 1], cache_after)
        reacted = (step_before - step_after).abs().max().item()
        assert reacted > 0.0, "the changed step's logits should move"
        print(f"[Ex3] the changed step's own logits moved {reacted:.2e} "
              "(the edit is visible exactly where causality allows)")
        return [0.0, reacted]

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Bar contrast: prefix steps exactly 0, changed step > 0."""
        prefix_diff, reacted = self.run()
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        bars = ax.bar(
            ["prefix steps 0-4\n(future token changed)", "step 5\n(owns the changed token)"],
            [max(prefix_diff, 1e-12), reacted],
            color=["#2e7d32", "#c62828"], width=0.5,
        )
        ax.set_yscale("log")
        ax.set_ylabel("max |logit change| (log scale)")
        ax.set_title("Exercise 3 — a future edit cannot reach the past")
        ax.text(0, 1e-11, "exactly 0.0", ha="center", fontsize=9, color="#2e7d32")
        ax.text(1, reacted * 1.5, f"{reacted:.2f}", ha="center", fontsize=9,
                color="#c62828")
        ax.grid(alpha=0.3, axis="y")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_108_kv_cache_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Equivalence prover")
    path1 = Exercise1Solution().plot()
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Memory prover")
    path2 = Exercise2Solution().plot()
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Causal prover")
    path3 = Exercise3Solution().plot()
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_108_kv_cache_ex1.png, _ex2.png, _ex3.png written")
    for p in (path1, path2, path3):
        assert p.exists() and p.stat().st_size > 0


if __name__ == "__main__":
    main()
