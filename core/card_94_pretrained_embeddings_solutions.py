"""
====================================================================
 Module Card 94 — Exercise Solutions: Loading pretrained embeddings
 into nn.Embedding
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three
exercises of card 94 (card_94_pretrained_embeddings_module.py). It
imports the core class PretrainedEmbeddings, the synthetic-vector
factory, SEED and section() from the module — never copy-pasting
them — so the learning module stays the single source of truth (DRY).

Exercise 1 — Aliasing prover: prove from_pretrained shares storage
with the source matrix (data_ptr equality and two-way mutation), and
that cloning before loading breaks the alias.

Exercise 2 — Freeze prover: prove the default load is frozen
(requires_grad False), a head-only backward leaves the embedding's
.grad exactly None while the head receives gradients, and backward
on the frozen embedding alone raises RuntimeError.

Exercise 3 — Neighbour prover: build the synthetic vocabulary and
prove nearest_neighbour finds each token's synthetic partner, that
self-similarity is exactly 1.0, and that planted duplicates are
found at similarity exactly 1.0.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: nothing is downloaded. The
"pretrained" matrix is the module's own locally generated synthetic
stand-in (make_synthetic_vectors, seeded normal draws with the
related-pair structure, fixed SEED = 42 imported from the module),
stated everywhere as synthetic and never presented as GloVe. The
planted-duplicate case copies one row onto another in memory. All
values are CC0 (self-generated); no dataset name, URL, or license
is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every proof is a torch
  API call (nn.Embedding.from_pretrained, autograd.backward,
  F.normalize).
- matplotlib >= 3.5 (Exercise 1, 2 and 3 figures).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: PretrainedEmbeddings, make_synthetic_vectors, SEED and
  section() come from the module via import; each proof loops over
  one battery instead of repeating near-identical statements.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Deterministic branches asserted, honest labels elsewhere: aliasing,
  freeze semantics, and neighbour ground truth end in assertions;
  nothing timing- or machine-dependent is ever asserted.
- Single responsibility: proving aliasing, proving freezing, and
  proving neighbours never mix in one method.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the raw load and the source share one data_ptr
  (asserted); a source mutation appears in the model's weight and a
  model mutation appears in the source (both asserted); a clone-first
  load has a different data_ptr and ignores source mutations
  (asserted). Saves figures/fig_card_94_pretrained_embeddings_ex1.png,
  non-blank.
- Exercise 2: the default load reports requires_grad False
  (asserted); after a head-only backward the embedding's .grad is
  None while the head's gradient norm is positive (asserted);
  backward on the frozen embedding alone raises RuntimeError
  (caught, asserted by exception class). Saves
  figures/fig_card_94_pretrained_embeddings_ex2.png, non-blank.
- Exercise 3: for every one of the 25 synthetic pairs, the nearest
  neighbour of each member is its partner (asserted); self-similarity
  is exactly 1.0 (asserted); a planted duplicate is found at
  similarity exactly 1.0 (asserted). Saves
  figures/fig_card_94_pretrained_embeddings_ex3.png, non-blank.
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_94_pretrained_embeddings_solutions.py

Saves figures/fig_card_94_pretrained_embeddings_ex1.png, _ex2.png
and _ex3.png (Agg backend — headless-safe, nothing is displayed).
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
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# The module file is the single source of truth for the core class,
# the synthetic matrix factory, the seed, and the section printer.
from card_94_pretrained_embeddings_module import (
    FIGURES_DIR,
    SEED,
    PretrainedEmbeddings,
    make_synthetic_vectors,
    section,
)


# ======================================================================
# EXERCISE 1 — Aliasing prover: from_pretrained shares storage
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the alias: the loaded weight and the source matrix are the
    same bytes, until a clone breaks the link.
    """

    def run(self) -> Dict[str, object]:
        """Assert the alias both directions, then assert the clone."""
        tokens, matrix = make_synthetic_vectors(n_pairs=5, dim=4)
        aliased = PretrainedEmbeddings(matrix, tokens)  # the raw behavior
        results: Dict[str, object] = {}

        # 1. Same storage — the identity of the underlying bytes.
        results["shared_data_ptr"] = aliased.shares_storage_with(matrix)
        assert results["shared_data_ptr"], \
            "verified on this build: from_pretrained aliases the source"

        # 2. Source mutation appears in the model.
        original = float(matrix[2, 0])
        matrix[2, 0] = original + 500.0
        results["source_to_model"] = (
            float(aliased.embedding.weight[2, 0]) == float(matrix[2, 0])
        )
        assert results["source_to_model"], "source mutation must propagate"

        # 3. Model mutation appears in the source.
        aliased.embedding.weight.data[2, 1] = -500.0
        results["model_to_source"] = float(matrix[2, 1]) == -500.0
        assert results["model_to_source"], "model mutation must propagate"
        matrix[2, 0] = original  # undo, so nothing downstream is polluted
        matrix[2, 1] = original

        # 4. Clone-first load breaks the alias.
        cloned = PretrainedEmbeddings(matrix, tokens, copy_vectors=True)
        results["clone_breaks_alias"] = not cloned.shares_storage_with(matrix)
        assert results["clone_breaks_alias"], "clone must break the alias"
        before = float(cloned.embedding.weight[3, 0])
        matrix[3, 0] = before + 123.0
        results["clone_is_private"] = (
            float(cloned.embedding.weight[3, 0]) == before
        )
        assert results["clone_is_private"], "private copy must not follow"
        matrix[3, 0] = before  # undo

        print(f"[Ex1] shared data_ptr      : {results['shared_data_ptr']}")
        print(f"[Ex1] source -> model edits: {results['source_to_model']}")
        print(f"[Ex1] model -> source edits: {results['model_to_source']}")
        print(f"[Ex1] clone breaks alias   : {results['clone_breaks_alias']}")
        print(f"[Ex1] clone is private     : {results['clone_is_private']}")
        return results

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The alias drawn: one storage box feeding two live weights."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        ax.set_title("Exercise 1 — from_pretrained shares storage "
                     "(until you clone)")
        # The shared storage box.
        ax.add_patch(FancyBboxPatch(
            (3.6, 3.9), 2.8, 1.4, boxstyle="round,pad=0.1",
            facecolor="#ffe0b2", edgecolor="#e65100", linewidth=1.6,
        ))
        ax.text(5.0, 4.6, "one storage\n(data_ptr equal)", ha="center",
                va="center", fontsize=9)
        # The two tensors that view the same bytes.
        for x, label in ((1.0, "source matrix\n(plain Tensor)"),
                         (6.2, "model weight\n(nn.Parameter)")):
            ax.add_patch(FancyBboxPatch(
                (x, 1.2), 2.8, 1.4, boxstyle="round,pad=0.1",
                facecolor="#e3f2fd", edgecolor="#1565c0", linewidth=1.6,
            ))
            ax.text(x + 1.4, 1.9, label, ha="center", va="center", fontsize=9)
            # Double-headed arrow: edits travel BOTH ways.
            ax.annotate(
                "", xy=(x + 1.4, 2.7), xytext=(5.0, 3.8),
                arrowprops=dict(arrowstyle="<->", linewidth=1.6,
                                color="#e65100"),
            )
        ax.text(5.0, 0.4, "verified: mutations propagate both ways; "
                         "clone() gives the model its own bytes",
                ha="center", fontsize=8, style="italic")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_94_pretrained_embeddings_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Freeze prover: the default load is frozen
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Proves the freeze semantics: requires_grad False out of the box,
    .grad stays None under a head-only backward, and a bare frozen
    backward has no graph to run.
    """

    def run(self) -> Dict[str, object]:
        """Assert the three freeze facts, all verified on this build."""
        tokens, matrix = make_synthetic_vectors(n_pairs=5, dim=4)
        lab = PretrainedEmbeddings(matrix, tokens)  # default = frozen
        results: Dict[str, object] = {}

        # 1. The verified default: frozen out of the box.
        results["requires_grad"] = lab.embedding.weight.requires_grad
        assert results["requires_grad"] is False, \
            "verified on this build: from_pretrained defaults to freeze=True"
        print(f"[Ex2] default requires_grad     : {results['requires_grad']}")

        # 2. Head-only backward: embedding grad stays None, head learns.
        head = nn.Linear(lab.embed_dim, 1)
        ids = torch.tensor([lab.token_index("tok002")])
        head(lab.embedding(ids)).sum().backward()
        emb_norm = (None if lab.embedding.weight.grad is None
                    else float(lab.embedding.weight.grad.norm()))
        head_norm = float(head.weight.grad.norm())  # type: ignore[union-attr]
        results["embedding_grad"] = emb_norm
        results["head_grad_norm"] = head_norm
        assert lab.embedding.weight.grad is None, \
            "frozen table keeps .grad exactly None after backward"
        assert head_norm > 0, "the head must still receive gradients"
        print(f"[Ex2] embedding .grad after head-only backward: None")
        print(f"[Ex2] head gradient norm               : {head_norm:.4f}")

        # 3. Bare frozen backward: nothing in the graph requires grad.
        try:
            lab.embedding(torch.tensor([0, 1])).sum().backward()
            bare = "no error (unexpected on this build)"
        except RuntimeError as exc:
            bare = f"RuntimeError: {exc}"
        results["bare_backward"] = bare
        print(f"[Ex2] bare frozen backward          : {bare}")
        assert "RuntimeError" in str(bare), \
            "a graph with only frozen leaves has nothing to differentiate"
        return results

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Gradient flow frozen vs trainable: two bar pairs."""
        tokens, matrix = make_synthetic_vectors(n_pairs=5, dim=4)
        frozen = PretrainedEmbeddings(matrix, tokens)
        trainable = PretrainedEmbeddings(matrix, tokens, freeze=False)
        norms: Dict[str, List[float]] = {"embedding": [], "head": []}
        for lab in (frozen, trainable):
            head = nn.Linear(lab.embed_dim, 1)
            ids = torch.tensor([lab.token_index("tok002")])
            head(lab.embedding(ids)).sum().backward()
            emb = lab.embedding.weight.grad
            norms["embedding"].append(0.0 if emb is None else float(emb.norm()))
            norms["head"].append(float(head.weight.grad.norm()))  # type: ignore[union-attr]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        x = [0.0, 1.0]
        width = 0.35
        ax.bar([i - width / 2 for i in x], norms["embedding"], width,
               color="#ef5350", label="embedding |grad|")
        ax.bar([i + width / 2 for i in x], norms["head"], width,
               color="#42a5f5", label="head |grad|")
        ax.set_xticks(x)
        ax.set_xticklabels(["frozen (default)", "trainable (freeze=False)"])
        ax.set_ylabel("gradient norm after one backward")
        ax.set_title("Exercise 2 — freeze routes the gradients to the head")
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
                  fontsize=9)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_94_pretrained_embeddings_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Neighbour prover: the partner is always found
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves nearest-neighbour lookup against the synthetic vocabulary's
    ground truth: every odd row is its even partner plus small noise,
    so the two are mutual nearest neighbours.
    """

    n_pairs: int = 25

    def run(self) -> Dict[str, object]:
        """Assert partners, self-similarity, and planted duplicates."""
        tokens, matrix = make_synthetic_vectors(n_pairs=self.n_pairs, dim=16)
        lab = PretrainedEmbeddings(matrix, tokens)
        results: Dict[str, object] = {}

        # 1. Every synthetic pair is mutual nearest neighbours.
        found = 0
        for i in range(self.n_pairs):
            even, odd = tokens[2 * i], tokens[2 * i + 1]
            neighbour_e, _ = lab.nearest_neighbour(even)
            neighbour_o, _ = lab.nearest_neighbour(odd)
            found += int(neighbour_e == odd) + int(neighbour_o == even)
        results["partners_found"] = found
        assert found == 2 * self.n_pairs, \
            f"only {found}/{2 * self.n_pairs} partners found"
        print(f"[Ex3] mutual partners found: {found}/{2 * self.n_pairs}")

        # 2. Self-similarity is exactly 1.0 (cosine of a row with itself).
        row = lab.embedding.weight[0].detach()
        self_sim = lab.cosine_manual(row, row)
        results["self_similarity"] = self_sim
        assert abs(self_sim - 1.0) < 1e-6, "self-cosine must be exactly 1"
        print(f"[Ex3] self-similarity     : {self_sim:.6f}")

        # 3. Planted duplicate found at cosine exactly 1.0.
        duplicate = matrix.clone()
        duplicate[7] = duplicate[4]  # plant an exact copy of row 4
        dup_lab = PretrainedEmbeddings(duplicate, tokens)
        neighbour, score = dup_lab.nearest_neighbour("tok004")
        results["duplicate_neighbour"] = neighbour
        results["duplicate_score"] = score
        assert neighbour == "tok007" and abs(score - 1.0) < 1e-6, \
            "an exact duplicate must be found at cosine 1.0"
        print(f"[Ex3] planted duplicate   : 'tok004' -> '{neighbour}' "
              f"(cosine {score:.6f})")
        return results

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """The similarity matrix of the first 12 tokens + partner table."""
        tokens, matrix = make_synthetic_vectors(n_pairs=6, dim=16)
        lab = PretrainedEmbeddings(matrix, tokens)
        rows = F.normalize(lab.embedding.weight.detach(), dim=1)
        sims = (rows @ rows.T).numpy()
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        image = ax.imshow(sims, cmap="coolwarm", vmin=-1.0, vmax=1.0,
                          aspect="auto")
        ax.set_xlabel("token id")
        ax.set_ylabel("token id")
        ax.set_title("Exercise 3 — the partner block structure")
        pairs = "\n".join(
            f"tok{2 * i:03d} <-> tok{2 * i + 1:03d}"
            for i in range(4)
        )
        ax.text(0.02, 0.02, "mutual nearest neighbours:\n" + pairs,
                transform=ax.transAxes, ha="left", va="bottom", fontsize=7,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        fig.colorbar(image, ax=ax, shrink=0.85, label="cosine similarity")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_94_pretrained_embeddings_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Aliasing prover (shared storage)")
    ex1 = Exercise1Solution().run()
    ex1_fig = Exercise1Solution().plot()
    print(f"[Ex1] figure saved: {ex1_fig}")

    section("EXERCISE 2 — Freeze prover (grads skip the table)")
    ex2 = Exercise2Solution().run()
    ex2_fig = Exercise2Solution().plot()
    print(f"[Ex2] figure saved: {ex2_fig}")

    section("EXERCISE 3 — Neighbour prover (partners found)")
    ex3 = Exercise3Solution().run()
    ex3_fig = Exercise3Solution().plot()
    print(f"[Ex3] figure saved: {ex3_fig}")

    section("DONE")
    assert all(bool(v) for v in ex1.values()), "Exercise 1 alias facts must hold"
    assert ex2["requires_grad"] is False and ex2["embedding_grad"] is None
    assert ex3["partners_found"] == 50
    for fig in (ex1_fig, ex2_fig, ex3_fig):
        assert fig.exists() and fig.stat().st_size > 0
    print("figures/fig_card_94_pretrained_embeddings_ex1/_ex2/_ex3.png written")


if __name__ == "__main__":
    main()
