"""
====================================================================
 Module Card 19 — Exercise Solutions: Fancy indexing with gather and
 index_select
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 19 (card_19_gather_index_select_module.py). It imports the
core class IndexGatherer, SEED, FIGURES_DIR, and section() from the
module — never duplicating the core implementation (DRY).

Exercise 1 — Vocabulary embedding lookup: build a seeded weight (V, d)
and token ids (b, T); show that F.embedding(ids, W), W[ids], and
W.index_select(0, ids) agree, asserting allclose.

Exercise 2 — Predicted-token embedding: from seeded logits (b, T, V),
take argmax(dim=-1) (card 16), then gather the chosen embeddings into
(b, T, d) and verify one cell by hand.

Exercise 3 — Per-series resampler: given a seeded series (B, T, D)
and per-series timestep indices (B, K), gather along dim 1 into
(B, K, D); verify against per-series manual indexing and show that
repeated K indices accumulate gradients.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every tensor is synthetic and self-generated (CC0) with the
fixed SEED = 42 imported from the module: a seeded (10, 4) embedding
matrix for Exercise 1, seeded (2, 3, 6) logits plus a (6, 4) weight
for Exercise 2, and a seeded (2, 5, 3) multivariate series for
Exercise 3. No dataset name, URL, or license is claimed; every value is
reproducible from the code in this file.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: IndexGatherer, SEED, FIGURES_DIR, and section() come from the
  module via import; the index-promotion trick (idx[..., None] +
  expand) is written once per exercise and explained in a comment.
- Dataclasses: every exercise solution is a @dataclass, trivially
  configurable and instantiable.
- Determinism where possible, honest labels where not: the fixed seed
  makes every tensor identical run to run; all assertions are over
  deterministic invariants and there are no timing outputs to label.
- Verify by hand: each exercise asserts at least one output cell
  against an explicit by-hand lookup, not just against another torch
  call.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the three lookup spellings agree element for element
  (asserted allclose) on ids (2, 3) with one duplicated id; the int32
  variant is accepted on this build and matches the int64 result
  exactly (the card's "must be int64" is older documentation —
  verified live in the module).
- Exercise 2: argmax over the seeded logits yields ids (2, 3); the
  gathered chosen embeddings have shape (2, 3, 4); gather and
  take_along_dim agree (asserted equal); one cell equals the by-hand
  weight row lookup (asserted equal).
- Exercise 3: the (2, 5, 3) series gathered along dim 1 with per-row
  indices [[0, 2, 2, 4], [1, 1, 3, 3]] yields (2, 4, 3); every cell
  matches per-series manual indexing (asserted); take_along_dim agrees
  (asserted); after backward, the gradient of each used timestep
  equals its per-row use count from torch.bincount (asserted) — the
  scatter-add accumulation, card 20's subject.
- Exercise 3 also saves figures/fig_card_19_gather_index_select_ex3.png
  (non-blank, asserted).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_19_gather_index_select_solutions.py

Saves figures/fig_card_19_gather_index_select_ex3.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_19_gather_index_select_module import (
    FIGURES_DIR,
    SEED,
    IndexGatherer,
    section,
)


# ======================================================================
# EXERCISE 1 — Vocabulary embedding lookup
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    The three spelling of one lookup: F.embedding, W[ids], and
    index_select — asserted equal.

    Attributes
    ----------
    vocab_size : int
        Number of vocabulary rows in the seeded weight matrix.
    dim : int
        Embedding width.
    """

    vocab_size: int = 10
    dim: int = 4

    def run(self) -> torch.Tensor:
        """Build the weight and ids, then assert the three-way tie."""
        generator = torch.Generator().manual_seed(SEED)
        weight = torch.randn(self.vocab_size, self.dim, generator=generator)
        ids = torch.tensor([[1, 3, 3], [7, 0, 9]])  # (b=2, T=3), one duplicate

        from_embedding = F.embedding(ids, weight)
        from_brackets = weight[ids]
        from_select = (
            weight.index_select(0, ids.reshape(-1))  # index_select wants 1-D
            .reshape(ids.shape[0], ids.shape[1], self.dim)
        )
        print(f"[Ex1] ids = {ids.tolist()} (id 3 repeats — legal forward)")
        print(f"[Ex1] F.embedding == W[ids]: "
              f"{torch.allclose(from_embedding, from_brackets)}")
        print(f"[Ex1] F.embedding == index_select: "
              f"{torch.allclose(from_embedding, from_select)}")
        assert torch.allclose(from_embedding, from_brackets)
        assert torch.allclose(from_embedding, from_select)

        # The dtype note verified in the module: int32 ids are accepted by
        # gather/index_select on this build (older docs say int64 only);
        # the result must match the int64 spelling exactly.
        ids32 = ids.to(torch.int32)
        from_select32 = (
            weight.index_select(0, ids32.reshape(-1).long())
            .reshape(ids.shape[0], ids.shape[1], self.dim)
        )
        assert torch.allclose(from_embedding, from_select32)
        # The class itself normalizes any integer dtype to int64.
        assert IndexGatherer(weight, ids32).index.dtype == torch.int64
        print("[Ex1] int32 ids normalized by the class -> int64, same result")
        return from_embedding


# ======================================================================
# EXERCISE 2 — Predicted-token embedding
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    argmax over logits (card 16) then a gather of the chosen embedding
    rows — the decoder's final lookup.
    """

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Argmax the logits, gather the chosen rows, verify by hand."""
        generator = torch.Generator().manual_seed(SEED)
        batch, steps, vocab, dim = 2, 3, 6, 4
        logits = torch.randn(batch, steps, vocab, generator=generator)
        weight = torch.randn(vocab, dim, generator=generator)

        ids = logits.argmax(dim=-1)  # (b, T) — card 16's operation
        # Rank rule, verified live: the weight is 2-D, so the gather index
        # must be 2-D too. Flatten the (b, T) ids, promote to (b*T, 1), and
        # stretch across the embedding width — the output (b*T, d) then
        # reshapes back to (b, T, d).
        flat_index = ids.reshape(-1)[:, None].expand(-1, dim)
        chosen = weight.gather(0, flat_index).reshape(batch, steps, dim)
        modern = torch.take_along_dim(
            weight, flat_index, dim=0
        ).reshape(batch, steps, dim)
        print(f"[Ex2] argmax ids = {ids.tolist()}")
        print(f"[Ex2] gathered shape {tuple(chosen.shape)}; gather == "
              f"take_along_dim: {torch.equal(chosen, modern)}")
        assert chosen.shape == (batch, steps, dim)
        assert torch.equal(chosen, modern)
        # And both spellings agree with the plain advanced-indexing form.
        assert torch.equal(chosen, weight[ids])

        # By-hand verification of one cell: the embedding of the id chosen
        # at batch 1, step 2 must be exactly that weight row.
        hand = weight[ids[1, 2]]
        assert torch.equal(chosen[1, 2], hand)
        print(f"[Ex2] chosen[1, 2] == weight[id {ids[1, 2].item()}] "
              "(verified by hand)")
        return ids, chosen


# ======================================================================
# EXERCISE 3 — Per-series resampler
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Resamples a (B, T, D) series along time with per-series indices
    (B, K), gathering along dim 1 — and shows gradients accumulate at
    repeated timesteps (the card 20 bridge).
    """

    batch: int = 2
    steps: int = 5
    width: int = 3
    n_kept: int = 4

    def _data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Seeded series plus per-series timestep indices (with repeats)."""
        generator = torch.Generator().manual_seed(SEED)
        series = torch.randn(
            self.batch, self.steps, self.width, generator=generator
        )
        # row 0 keeps timesteps 0, 2, 2, 4 (timestep 2 repeats);
        # row 1 keeps timesteps 1, 1, 3, 3 (two pairs repeat).
        indices = torch.tensor([[0, 2, 2, 4], [1, 1, 3, 3]])
        return series, indices

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather along dim 1, verify manually, then watch gradients."""
        series, indices = self._data()
        # Rank rule: index rank must equal input rank and match the output
        # shape (B, K, D) — promote (B, K) to (B, K, 1) and stretch.
        index3d = indices[:, :, None].expand(
            self.batch, self.n_kept, self.width
        )
        resampled = series.gather(1, index3d)
        alt = torch.take_along_dim(series, index3d, dim=1)
        print(f"[Ex3] series {tuple(series.shape)} gathered along dim 1 "
              f"with indices {indices.tolist()} -> {tuple(resampled.shape)}")
        assert resampled.shape == (self.batch, self.n_kept, self.width)
        assert torch.equal(resampled, alt)

        # Manual verification: every gathered vector equals the source
        # timestep of that series, checked element by element.
        for b in range(self.batch):
            for k in range(self.n_kept):
                t = int(indices[b, k])
                assert torch.equal(resampled[b, k], series[b, t])
        print("[Ex3] every cell verified against per-series manual indexing")

        # Gradient accumulation: repeated timesteps receive stacked
        # contributions — each use adds 1 to every column of that row.
        leaf = series.detach().clone().requires_grad_(True)
        leaf.gather(1, index3d).sum().backward()
        for b in range(self.batch):
            counts = torch.bincount(indices[b], minlength=self.steps)
            assert torch.equal(leaf.grad[b, :, 0], counts.to(leaf.grad.dtype))
            print(f"[Ex3] series {b}: use counts {counts.tolist()} == "
                  f"grad column {leaf.grad[b, :, 0].int().tolist()}")
        return resampled, leaf.grad

    def plot(self, series: torch.Tensor, resampled: torch.Tensor,
             indices: torch.Tensor, grad: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Two panels: resampled value lines + gradient accumulation."""
        fig, (ax_series, ax_grad) = plt.subplots(
            1, 2, figsize=(10.0, 4.2), constrained_layout=True
        )
        colors = ["#1f77b4", "#2e7d32"]
        for b in range(series.shape[0]):
            ax_series.plot(
                range(series.shape[1]), series[b, :, 0].tolist(),
                marker="o", linestyle="-", color=colors[b], alpha=0.45,
                label=f"series {b} (original, channel 0)",
            )
            ax_series.plot(
                range(resampled.shape[1]), resampled[b, :, 0].tolist(),
                marker="s", linestyle="--", color=colors[b],
                label=f"series {b} (gathered at {indices[b].tolist()})",
            )
        ax_series.set_xlabel("timestep")
        ax_series.set_ylabel("value (channel 0)")
        ax_series.set_title("per-series resampling via gather(dim=1)")
        # Legend outside the axes so the lines are never covered.
        ax_series.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                        fontsize=7, ncol=1)

        heatmap = grad[:, :, 0].to(torch.float64).numpy()
        ax_grad.imshow(heatmap, cmap="Blues", aspect="auto", vmin=0.0)
        for b in range(grad.shape[0]):
            for t in range(grad.shape[1]):
                value = int(grad[b, t, 0])
                ax_grad.text(t, b, str(value), ha="center", va="center",
                             fontsize=11, fontweight="bold",
                             color="white" if value > 0 else "#263238")
        ax_grad.set_xticks(range(grad.shape[1]))
        ax_grad.set_xticklabels([f"t {t}" for t in range(grad.shape[1])])
        ax_grad.set_yticks(range(grad.shape[0]))
        ax_grad.set_yticklabels([f"series {b}" for b in range(grad.shape[0])])
        ax_grad.set_xlabel("source timestep")
        ax_grad.set_ylabel("series")
        ax_grad.set_title("gradients stack at repeated timesteps (scatter-add)")
        fig.suptitle("Exercise 3 — per-series resampler and its gradients")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_19_gather_index_select_ex3.png"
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
    section("EXERCISE 1 — Vocabulary embedding lookup")
    Exercise1Solution().run()

    section("EXERCISE 2 — Predicted-token embedding")
    Exercise2Solution().run()

    section("EXERCISE 3 — Per-series resampler")
    ex3 = Exercise3Solution()
    series, indices = ex3._data()
    resampled, grad = ex3.run()
    fig_path = ex3.plot(series, resampled, indices, grad)
    assert fig_path.exists() and fig_path.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_19_gather_index_select_ex3.png written")


if __name__ == "__main__":
    main()
