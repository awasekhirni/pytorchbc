"""
====================================================================
 Module Card 124 — Implementing LoRA (Low-Rank Adaptation) from scratch
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's picture is a giant textbook with a thin pamphlet of
corrections slipped between the pages: small, cheap, and swappable.
Fine-tuning used to mean rewriting the whole textbook for every new
task; LoRA (Low-Rank Adaptation) instead FREEZES the pretrained
weights W and learns only a low-rank correction Delta W = (alpha/r)
* B @ A, where A is a small r-by-d_in sheet, B is a d_out-by-r sheet,
and the rank r is tiny compared to both dimensions. Training touches
only the pamphlet — thousands of values instead of millions — and the
base stays byte-identical, so one textbook serves every task. This
module builds the wrapper from scratch, proves the parameter savings
against torch's own count, proves the B-zeros init changes nothing on
day one, trains a frozen baseline (which cannot move) against a LoRA
adapter (which recovers most of the gap), and merges the pamphlet
back into the textbook for zero-overhead inference.

SECTION 2 — USE CASES

2.1 Parameter-efficient fine-tuning of LLMs

Full fine-tuning writes a complete copy of the model per task: a
7-billion-parameter base trained on three downstream jobs consumes
four full sets of weights — the base plus three adapted copies — and
Adam multiplies each copy by three again with its momentum and
variance states (card 61's optimizer tour). LoRA breaks the
multiplication: freeze the base, learn only a low-rank update Delta
W = (alpha/r) * B @ A, and store just A and B per task. The
arithmetic is the card's headline: a rank-4 adapter over a
512-by-512 projection adds 4 * (512 + 512) = 4,096 trainable values
against the layer's 262,144 — under two percent — and this module
verifies both counts with torch's own walk. The
fine-tuning story connects straight back to cards 81 and 82:
transfer learning froze backbones to protect pretrained features,
and LoRA is the same freeze-and-adapt philosophy with the adaptation
budget measured in thousands instead of millions. The base weight
never enters an optimizer, never accumulates momentum, and never
changes — which is why one frozen base can serve every task. The
gradient story is equally clean: backward flows through the frozen
W like any constant while A and B receive gradients and train (card
30's machinery). The module's demo compresses the workflow: a
'pretrained' layer, a drifted task, a frozen-only baseline whose
loss cannot move one bit, and a rank-8 adapter that recovers most of
the gap while training a fraction of the values.

2.2 Task-specific adapters that are swappable at inference

A chat product serves a base model behind a dozen skills: SQL
answering, summarization, code review, three registers of small talk.
Full fine-tuning needs a dozen full-size model copies in memory;
LoRA needs one base plus a drawer of pamphlets. Each task's adapter
is just two thin matrices, A and B — kilobytes to a few megabytes
against gigabytes — and swapping adapters is a pointer change, not a
model load. The card's outcome field names the property precisely:
small trainable LoRA parameters preserving the original frozen
weights, same output shape as the base layer. Swappability composes
with serving economics: the base stays resident in accelerator
memory (the expensive part), adapters stream in per request, and a
task switch costs a small matrix copy rather than a checkpoint
load. Versioning gets lighter too — a fix to one skill ships one
small file, rolling back is loading the previous pamphlet, and the
base's version is pinned once. The module demonstrates the primitive
underneath all of this: its LoRALinear wrapper holds the frozen base
and the two small trainable matrices in ONE module, so an adapter is
a self-contained object a program can save, load, swap, or discard
(card 84's serialization story). Multi-tenant inference stacks — one
base, many concurrent adapters — are exactly this object model
scaled up, and the merge/unmerge demo in Section A is what a serving
box does when it wants zero adapter overhead for one hot task.

2.3 Fine-tuning on consumer GPUs (with QLoRA)

The card's third scenario is the one that democratized fine-tuning:
adapting giant models on hardware a hobbyist already owns. The
reasoning is pure arithmetic. Full fine-tuning of a 7-billion-
parameter model needs the weights, the gradients, and Adam's two
state tensors — roughly 16 bytes per parameter per step, over 100 GB
before activations. QLoRA stacks two ideas from this card family:
quantize the frozen base to 4 bits (about half a byte per parameter,
roughly 3.5 GB for 7B) and keep LoRA adapters in float16 — so a 24
GB consumer card fine-tunes a model it could not even hold in
float32. The LoRA half is exactly what this module implements from
scratch; the 4-bit half (card 9's dtype story) is narrated honestly
rather than demonstrated, because this sandbox is CPU-only and
headless — but the parameter accounting is device-independent, and
the module proves the key numbers with torch's own count. The
gradient flow matters as much as the memory: gradients and optimizer
states exist ONLY for A and B, a few million values instead of
billions, which is why the training loop's footprint barely moves
with base size. Consumer fine-tuning also inherits the safety
property from card 82: the pretrained weights are frozen, so a bad
learning rate or a noisy batch can wreck the adapter without
corrupting the base — retrain the pamphlet, never the textbook.

2.4 The trainable-budget arithmetic

Before training anything, a LoRA deployment answers one question:
how big should the adapter be? The budget law is a single line: a
rank-r adapter over a d_out-by-d_in layer costs r * (d_in + d_out)
trainable values, while full fine-tuning costs d_in * d_out. For a
512-by-512 layer that is 1,024 values per rank against 262,144 — the
adapter is cheaper than full fine-tuning only while r stays below
the crossover rank d_in * d_out / (d_in + d_out), which is exactly
256 here. Below the crossover, the savings ratio is 1 - r * (d_in +
d_out) / (d_in * d_out); above it, the budget pays MORE than full
fine-tuning for a strictly LESS expressive update (the low-rank
constraint never buys expressivity back). The module sweeps r for a
real 512-by-512 layer and draws the curve crossing the full
fine-tuning line at exactly r = 256, with the card's own headline
point marked: r = 4 costs 4,096 values, 1.6 percent of full. Card
55's counting audit supplies the verification habit — every number
in the sweep is a sum over torch's own parameter walk, never a
formula copied on faith. The budget view also explains team
practice: adapters are budgeted in RANK, allocated like memory, and
argued across target modules (which projections deserve the rank)
before training starts. The oversized-rank scenario in Section B
shows the other side: the wrapper still runs above the crossover —
a bad deal, not an error.

2.5 Merge-to-serve and unmerge-to-adapt workflows

LoRA's production superpower is that the adapter is OPTIONAL at
inference. The forward y = W x + (alpha/r) B (A x) is mathematically
identical to a plain linear layer whose weight is W' = W + (alpha/r)
B A — so a serving stack can glue the pamphlet into the textbook:
copy W' into a plain nn.Linear and delete the adapter code from the
hot path entirely. Zero overhead, exactly as the card promises. This
module proves the equivalence numerically: it builds the merged plain
layer, feeds the same seeded batch through wrapper and merged layer,
and asserts allclose (observed maximum difference about 5e-7 on this
build — float32 rounding between computing (W + Delta) x versus
W x + Delta x, nothing more). The inverse operation is just as
important: unmerge subtracts Delta W back out, and the module
asserts the original base weight is restored to within float32
rounding — the base is never consumed by merging. Together they make
the multi-task serving loop: keep one frozen base, merge the hot
task's adapter for zero-overhead serving, unmerge, merge the next.
It also future-proofs storage: ship the base once plus a drawer of
tiny A/B pairs, and reconstruct any task's full model on demand with
one matrix addition. Card 84's checkpoint machinery carries the
pieces; the merge operation is what makes the reconstruction a
plain, boring Linear layer that every framework already knows how to
run.

2.6 Start from identity: the B = 0 initialization trick

An adapter that changed the model's behavior on step zero would be a
bug, not a feature — the whole point of starting from a pretrained
base is preserving it. LoRA's initialization trick guarantees the
clean start: A is random (small-scale noise), B is exactly zero, so
the product B @ A is a zero matrix and Delta W = 0. The module
asserts the consequence directly: with the same seeded input batch,
the wrapper's output equals the frozen base's output to float32
exactness (allclose, observed difference exactly 0.0 — B is
literally zeros, so the bypass adds nothing). The trick also solves
the cold-start problem of training: because A is random and NOT
zero, the gradient of B is nonzero from the very first backward
pass, so learning starts immediately, with no warm-up hack. Compare
the two alternatives to see why this design wins: initializing BOTH
matrices randomly perturbs the pretrained behavior from step zero
(and, scaled by alpha/r, can perturb it a lot); initializing both
to zero makes each factor's gradient contain the other factor —
which is zero — so nothing ever trains, the classic dead-symmetry
trap. One zero matrix breaks the symmetry exactly where it should.
Every training run in this module inherits the guarantee, which is
why the LoRA loss curve starts exactly at the frozen baseline's
value rather than somewhere random, and why the extreme-alpha
scenario in Section B can isolate the adapter's effect cleanly.

2.7 Where to aim: attention Q/K/V projections

LoRA's original paper did not just propose the mechanism; it
proposed WHERE to spend it: the attention projections W_q and W_v —
the query and value matrices of each transformer block — while
leaving W_k and the feed-forward block alone. Card 103's multi-head
attention built the machinery: every head computes its queries, keys,
and values by projecting hidden states through per-head Linear
layers (card 106's decoder wraps four such projections per block).
Those projections are exactly the d_out-by-d_in weights this
module's LoRALinear wraps, so 'LoRA on q_proj / v_proj' means
re-instantiating the wrapper around those layers, one adapter per
projection, and letting gradients flow only through the bypass. The
empirical finding behind the choice: adapting the query and value
paths captured most of the downstream benefit per trainable value,
while the key path added little. A modern nuance is worth teaching:
later practice often adapts ALL linear projections (query, key,
value, output, and the MLP matrices) at smaller rank, trading
breadth for depth of adaptation — the rank-versus-target-module
budget from the previous use case, applied a second time. The
frozen-backbone mechanics come from card 82: requires_grad False on
the base, adapters stay trainable, and the optimizer's param groups
contain only the small matrices. Card 121 pairs with this story too:
a tied embedding/output table can be LoRA-adapted as one shared
table, so reading and writing adapt together under one budget, and
the tied parameter's pooled gradient (card 121's proof) flows through
the shared adapter.

2.8 Choosing the rank: capacity versus budget

Rank r is LoRA's one deep hyperparameter, and it is a capacity knob.
The update Delta W = B @ A can only ever be a rank-r matrix — it
lives in the span of B's r columns — so r caps how different the
adapted layer can be from its pretrained self. When the true
adaptation is approximately low-rank (many fine-tuning updates are),
tiny ranks suffice; when it
is not, a starved rank stalls visibly. The module demonstrates the
stall deterministically: it constructs a task whose required weight
change is EXACTLY rank 2, then trains rank-1 and rank-8 adapters on
it. The rank-1 adapter cannot represent the required
change (a rank-2 update) and its loss plateaus high; the rank-8
adapter contains the rank-2 solution inside its span and drives the
loss to the floor — the capacity gap IS the story, verified with
numbers rather than narrated. The connection to card 42's SVD is
exact: the best rank-r approximation of any matrix is its top-r
singular components, so a rank-r LoRA can express precisely the
top-r slice of the full fine-tuning update; if that slice carries
the meaning, small r wins, and if it does not, no amount of training
recovers the missing directions. Practice lands on r between 4 and
32 for language tasks, with alpha near 2r — and the honest answer
for a new task is empirical: sweep r, watch the training
loss, and stop where the curve stops caring.

SECTION 3 — ASSUMPTIONS

- Verified empirically on CPython 3.12 and torch 2.15.0+cpu (CUDA
  unavailable in this sandbox). The code assumes nothing
  GPU-specific and behaves identically on CUDA hosts; the QLoRA
  consumer-GPU story is narrated, not demonstrated.
- VERIFIED: with A random and B zeros, the wrapper's output equals
  the frozen base's output exactly at init (allclose, observed max
  difference 0.0 — the bypass adds literal zeros).
- VERIFIED: the raw wrapper with r=0 raises ZeroDivisionError
  ('division by zero' for an integer alpha, 'float division by zero'
  for the float default) from the alpha / r division in __init__ — the
  real error behind the card's alpha/r scaling. The LAB validates
  rank >= 1 first and raises a clear ValueError; both are
  demonstrated in Section B.
- VERIFIED: r >= min(d_in, d_out) still runs — r=16 on an 8-by-8
  layer trains 256 values against the full 64. More parameters than
  full fine-tuning, but no error; narrated honestly as a bad deal.
- VERIFIED: a mis-shaped A or B raises nothing at construction; the
  failure surfaces at forward as RuntimeError 'mm: mat1 and mat2
  shapes cannot be multiplied (2x5 and 4x8)'. Caught in Section B.
- VERIFIED: wrapping a base with no .weight attribute raises
  AttributeError "'ReLU' object has no attribute 'weight'".
- VERIFIED: a non-frozen base still works — the base weight receives
  gradients too, so 'still works' is not 'parameter-efficient'.
- VERIFIED: a huge alpha dominates — with alpha/r = 4000 and a
  nonzero trained B, the adapter update's norm exceeds the base
  output's norm (the update swamps the pretrained behavior). A risk,
  not an error.
- VERIFIED: merge then unmerge restores the original weight to
  float32 rounding (observed max abs diff about 1e-7); the merged
  plain linear matches the wrapper's output (observed max abs diff
  about 5e-7). Both asserted with atol=1e-5 margins.
- VERIFIED: torch.optim.SGD over an EMPTY trainable list raises
  ValueError 'optimizer got an empty parameter list' — the frozen
  baseline therefore runs as repeated evaluation, and its loss is
  bit-identical across steps (asserted).
- Training numbers are deterministic under SEED = 42 on this build;
  thresholds are asserted with margins verified empirically.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. Everything is synthetic
  and self-generated (CC0): the 'pretrained' layer W_pre is a seeded
  random matrix perturbed from a target W_star by seeded noise; the
  task data X is a seeded random batch with targets Y = X @ W_star.T;
  the rank-effect task perturbs W_pre by an exactly rank-2 seeded
  update U @ Vt.
- All draws come from torch.Generator objects seeded with SEED = 42,
  so every printed number is reproducible on every run; the full
  generation code lives in this file.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch card; every scenario in it is
  torch API usage (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Section D figure only
- numpy >= 1.24 — the rank-sweep arrays in the Section D figure only
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one LoRALinear wrapper feeds the prints, the self-checks, the
  walkthrough, and the figure; one seeded task builder serves the
  training and rank demos.
- Dataclasses: LoRALab is a @dataclass, so the demo's dimensions and
  training knobs are inspectable at a glance.
- Single responsibility: happy path (A), failure demonstrations (B),
  narrated walkthrough (C), and figure (D) never mix.
- Fail fast: the lab validates every field before building anything
  (rank >= 1, positive alpha, integer dims); the raw wrapper stays
  close to the card's snippet so the REAL errors surface and are
  demonstrated, not pre-empted.
- Reproducibility: SEED = 42 behind every random draw; the training
  loops consume no randomness, so every printed loss is identical
  every run. No timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the wrapper's init equivalence holds
  (allclose, max difference 0.0, Delta W exactly zero); the
  trainable mask marks only lora_A and lora_B (base weight False);
  the savings headline reads exactly 4,096 trainable values against
  262,144 for a 512-by-512 layer at r=4, with the sweep crossing the
  full fine-tuning line at rank 256.
- Training demo (deterministic under SEED = 42 on this build): the
  frozen-only baseline stays at mean-squared error about 2.80
  (bit-identical across all 400 steps); the rank-8 adapter falls
  from the same 2.80 to well below 1.4 (observed about 0.87 on this
  build), asserted with margin against the frozen final.
- Rank effect (deterministic): on the exactly rank-2 adaptation task
  over 300 steps, the rank-1 adapter plateaus high (observed about
  1.24 on this build, asserted above 1.0) while the rank-8 adapter
  reaches the floor (observed about 0.007, asserted below 0.05), the
  capacity gap asserted at a factor of ten.
- Alpha scaling: with the same trained A and B, doubling alpha
  doubles the update — the delta matrices double bit-exactly, and the
  output differences on a crafted probe batch double to float32
  rounding (allclose with atol=1e-5, because subtracting two O(1)
  base outputs leaves ~1e-7 noise against a ~1e-2 update).
- Merge/unmerge: the merged plain linear matches the wrapper's
  output (max abs diff about 5e-7); after merge, the base alone
  matches the wrapper; after unmerge, the original weight is
  restored (max abs diff about 1e-7).
- Edge cases (Section B): each scenario prints one documented line —
  the AttributeError for a weightless base, the empty batch's
  (0, d_out) output, the TypeError for a string rank, the huge-alpha
  update that dominates the base output, the ZeroDivisionError at
  r=0 (raw) beside the lab's ValueError, the oversized rank that
  still runs, the forward-time mm RuntimeError for a mis-shaped A,
  and the non-frozen base that still works.
- Figure: figures/fig_card_124_lora.png exists, non-blank, with
  panels (a) the LoRA structure drawn, (b) the rank sweep with the
  full fine-tuning crossover, (c) the frozen-vs-LoRA training curves
  plus the merge equivalence.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — savings prover: verify the trainable budget with
torch's own count — exactly r*(d_in + d_out) for the adapter against
d_in * d_out for full fine-tuning (r=4, 512-by-512: 4,096 vs
262,144) — and assert the init equivalence (Delta W = 0, outputs
allclose). Hint: count trainable values with sum(p.numel() for p in
wrapper.parameters() if p.requires_grad); compare wrapper and base
outputs on the same seeded batch under torch.no_grad().

Exercise 2 — merge prover: assert that a plain nn.Linear built with
weight W + (alpha/r) B @ A produces the same output as the wrapper
(allclose), and that unmerge restores the original weight to float32
rounding. Hint: compute the wrapper's output BEFORE merging (after
a merge the bypass would double-count); compare with atol=1e-5,
because (W + Delta) x and W x + Delta x differ by float32 rounding.

Exercise 3 — trainer: train the LoRA adapter on the drifted task and
assert the loss drops below a margin you verify empirically, while
the frozen-only baseline stays bit-identical across the same number
of steps. Hint: the frozen baseline has no trainable parameters —
an optimizer over an empty list raises ValueError on this build —
so run it as repeated evaluation and assert first == last.

SECTION 9 — HOW TO RUN

    python card_124_lora_module.py

Saves figure figures/fig_card_124_lora.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and
GPU hosts alike in well under a minute.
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
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one seed this module fixes everywhere
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class LoRALinear(nn.Module):
    """
    A frozen base Linear plus a low-rank trainable bypass — the card's
    wrapper, built from scratch.

    The base layer keeps its pretrained weight W (frozen by default);
    the adapter adds two small sheets — lora_A of shape (r, d_in),
    lora_B of shape (d_out, r) — and the forward becomes

        y = W x + (alpha / r) * B (A x)

    so the effective weight is W + Delta W with Delta W =
    (alpha/r) * B @ A: a rank-r update the optimizer can learn while
    W stays byte-identical. Initialization follows the card: A is
    small random noise, B is exactly zero, so Delta W = 0 and day one
    changes nothing.

    The constructor deliberately mirrors the card's snippet and does
    NOT validate r: rank 0 raises the REAL ZeroDivisionError from
    alpha / r (demonstrated in Section B); the LoRALab class is the
    validated entry point.
    """

    def __init__(
        self,
        base: nn.Module,
        r: int = 4,
        alpha: float = 8.0,
        freeze_base: bool = True,
        seed: int = SEED,
    ) -> None:
        super().__init__()
        self.base = base
        if freeze_base:
            # Card 82's freeze: the pretrained weight never enters an
            # optimizer and never changes during adaptation.
            for p in self.base.parameters():
                p.requires_grad_(False)
        d_out, d_in = base.weight.shape
        gen = torch.Generator().manual_seed(seed)
        # The init trick: A random (small), B zero -> Delta W = 0.
        self.lora_A = nn.Parameter(torch.randn(r, d_in, generator=gen) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r  # the card's scaling (r=0 -> ZeroDivisionError)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Base output plus the scaled low-rank bypass."""
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale

    def delta(self) -> torch.Tensor:
        """The low-rank update Delta W = (alpha/r) * B @ A, shape (d_out, d_in)."""
        return self.scale * (self.lora_B @ self.lora_A)

    def trainable_numel(self) -> int:
        """Values the optimizer actually trains (A and B only)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def merged_linear(self) -> nn.Linear:
        """
        A plain Linear with weight W + Delta W (call BEFORE merge()).

        After this, a serving stack can delete the adapter entirely —
        the merged layer computes the identical function with zero
        adapter overhead.
        """
        d_out, d_in = self.base.weight.shape
        lin = nn.Linear(d_in, d_out, bias=self.base.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + self.delta())
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin

    def merge(self) -> None:
        """Glue the pamphlet into the textbook: W <- W + Delta W, in place."""
        with torch.no_grad():
            self.base.weight.add_(self.delta())

    def unmerge(self) -> None:
        """Peel it back off: W <- W - Delta W, in place."""
        with torch.no_grad():
            self.base.weight.sub_(self.delta())


@dataclass
class LoRALab:
    """
    The adaptation workbench: builds a 'pretrained' layer and a drifted
    task, proves the savings arithmetic and the identity init, trains a
    frozen baseline against a LoRA adapter, demonstrates the rank
    effect and the alpha scaling, and merge/unmerges the adapter.

    Attributes
    ----------
    d_in, d_out, n_samples : int
        Toy dimensions (defaults keep every tensor tiny and printable).
    rank, alpha : int, float
        The adapter's rank r and scaling alpha (alpha/r is the update
        scale; the defaults follow the card's 2r convention).
    noise : float
        How far the 'pretrained' weight sits from the task's target.
    steps, lr : int, float
        Training-loop knobs; the defaults converge comfortably
        (verified empirically) in well under a second.
    seed : int
        The single seed behind every random draw.
    """

    d_in: int = 32
    d_out: int = 32
    n_samples: int = 64
    rank: int = 8
    alpha: float = 16.0
    noise: float = 0.3
    steps: int = 400
    lr: float = 0.1
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before anything is built."""
        for name in ("d_in", "d_out", "n_samples", "rank", "steps", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
        if self.d_in < 1 or self.d_out < 1:
            raise ValueError(
                f"d_in and d_out must be >= 1, got {self.d_in} x {self.d_out}"
            )
        if self.n_samples < 1:
            raise ValueError(
                f"n_samples must be >= 1, got {self.n_samples}"
            )
        if self.rank < 1:
            # The raw wrapper would raise ZeroDivisionError from alpha/r
            # (demonstrated in Section B); the lab fails fast instead.
            raise ValueError(
                f"rank must be >= 1, got {self.rank} (rank 0 divides "
                "alpha by zero — the card's alpha/r scaling)"
            )
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        for name, must_be_positive in (("alpha", True), ("noise", False),
                                       ("lr", True)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be a real number, got {type(value).__name__}"
                )
            if value < 0 or (must_be_positive and value <= 0):
                raise ValueError(f"{name} must be {'>' if must_be_positive else '>='} 0, got {value}")

    # ------------------------------------------------------------------
    # The pretrained layer and its drifted task
    # ------------------------------------------------------------------
    def pretrained_task(self) -> Dict[str, torch.Tensor]:
        """
        A 'pretrained' layer plus the task it must adapt to.

        W_star is the task's true weight; W_pre sits `noise` away from
        it (the drift a real fine-tune must close); the base layer is
        initialized with W_pre. Targets are Y = X @ W_star.T.
        """
        gen = torch.Generator().manual_seed(self.seed)
        X = torch.randn(self.n_samples, self.d_in, generator=gen)
        W_star = torch.randn(self.d_out, self.d_in, generator=gen) * 0.5
        Y = X @ W_star.T
        W_pre = W_star + torch.randn(
            self.d_out, self.d_in, generator=gen
        ) * self.noise
        pre = nn.Linear(self.d_in, self.d_out, bias=False)
        with torch.no_grad():  # an untracked copy of the pretrained state
            pre.weight.copy_(W_pre)
        return {"X": X, "Y": Y, "pre": pre, "W_star": W_star, "W_pre": W_pre}

    def build_adapter(
        self, base: Optional[nn.Module] = None, r: Optional[int] = None,
        alpha: Optional[float] = None,
    ) -> LoRALinear:
        """
        The validated path to a fresh adapter (fail-fast, unlike the
        raw wrapper): r is checked against 1, and the base must be a
        weight-bearing nn.Module.
        """
        if base is None:
            base = self.pretrained_task()["pre"]
        if not isinstance(base, nn.Module):
            raise TypeError(
                f"base must be an nn.Module, got {type(base).__name__}"
            )
        if r is not None:
            if isinstance(r, bool) or not isinstance(r, int):
                raise TypeError(f"r must be int, got {type(r).__name__}")
            if r < 1:
                raise ValueError(f"r must be >= 1, got {r}")
        return LoRALinear(
            base,
            r=self.rank if r is None else r,
            alpha=self.alpha if alpha is None else alpha,
            seed=self.seed,
        )

    # ------------------------------------------------------------------
    # The identity init
    # ------------------------------------------------------------------
    def init_equivalence(self, d: int = 8, r: int = 4) -> Dict[str, object]:
        """
        Prove the B-zeros trick: at init the wrapper IS the frozen base.

        Same seeded batch through base and wrapper; Delta W is exactly
        zero because B is exactly zeros, so the outputs match to
        float32 exactness — day one of adaptation changes nothing.
        """
        torch.manual_seed(self.seed)
        pre = nn.Linear(d, d, bias=False)
        wrapper = LoRALinear(pre, r=r, alpha=2.0 * r, seed=self.seed)
        x = torch.randn(3, d, generator=torch.Generator().manual_seed(self.seed))
        with torch.no_grad():
            base_out = pre(x)
            wrap_out = wrapper(x)
        return {
            "allclose": bool(torch.allclose(wrap_out, base_out)),
            "max_diff": (wrap_out - base_out).abs().max().item(),
            "delta_zero": bool((wrapper.delta() == 0).all()),
            "trainable": wrapper.trainable_numel(),
            "full": sum(p.numel() for p in pre.parameters()),
        }

    # ------------------------------------------------------------------
    # The savings arithmetic (headline + rank sweep)
    # ------------------------------------------------------------------
    def param_savings(self, d: int = 512, r_headline: int = 4) -> Dict[str, object]:
        """
        The budget law, verified by torch's own count on real layers:
        adapter trainable = r * (d_in + d_out); full fine-tune =
        d_in * d_out; the sweep crosses the full line at rank
        d * d / (d + d) = d / 2 (256 for a 512-by-512 layer).
        """
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError(f"d must be a positive int, got {d!r}")
        full_layer = nn.Linear(d, d, bias=False)
        full = sum(p.numel() for p in full_layer.parameters())
        wrapper = LoRALinear(full_layer, r=r_headline, alpha=2.0 * r_headline,
                            seed=self.seed)
        headline = wrapper.trainable_numel()
        sweep: List[Tuple[int, int]] = []
        for r in (1, 2, 4, 8, 16, 32, 64, 128, 256, 384):
            layer = nn.Linear(d, d, bias=False)
            sweep.append(
                (r, LoRALinear(layer, r=r, alpha=2.0 * r,
                               seed=self.seed).trainable_numel())
            )
        return {
            "d": d,
            "full": full,
            "headline_rank": r_headline,
            "headline_trainable": headline,
            "sweep": sweep,
            "crossover_rank": d * d // (d + d),
        }

    # ------------------------------------------------------------------
    # The frozen-vs-LoRA training demo
    # ------------------------------------------------------------------
    def train_demo(self) -> Dict[str, object]:
        """
        The frozen-only baseline cannot move; the adapter recovers.

        The baseline runs as repeated evaluation: its trainable list
        is empty, and torch rejects an optimizer over an empty list
        (verified), which is the honest shape of 'training' a model
        with nothing trainable. The adapter trains A and B only.
        """
        task = self.pretrained_task()
        X, Y, pre = task["X"], task["Y"], task["pre"]
        # Frozen-only baseline: bit-identical loss at every step.
        frozen_losses = [
            F.mse_loss(pre(X), Y).item() for _ in range(self.steps)
        ]
        # LoRA adapter around the SAME frozen base.
        adapter = LoRALinear(pre, r=self.rank, alpha=self.alpha, seed=self.seed)
        opt = torch.optim.SGD(
            [adapter.lora_A, adapter.lora_B], lr=self.lr
        )
        lora_losses: List[float] = []
        for _ in range(self.steps):
            loss = F.mse_loss(adapter(X), Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lora_losses.append(loss.item())
        return {
            "frozen_first": frozen_losses[0],
            "frozen_final": frozen_losses[-1],
            "frozen_losses": frozen_losses,
            "lora_first": lora_losses[0],
            "lora_final": lora_losses[-1],
            "lora_losses": lora_losses,
            "trainable": adapter.trainable_numel(),
            "full": pre.weight.numel(),
        }

    # ------------------------------------------------------------------
    # The rank effect (capacity story)
    # ------------------------------------------------------------------
    def rank_effect(self, steps: int = 300, lr: float = 0.05) -> Dict[str, object]:
        """
        An exactly rank-2 adaptation task: r=1 starves, r=8 reaches.

        The task's required weight change is U @ Vt (rank 2 by
        construction). A rank-1 adapter cannot represent a rank-2
        update, so its loss plateaus; a rank-8 adapter contains the
        rank-2 solution in its span and reaches the floor. The
        capacity gap IS the story, with alpha = 2r keeping the scale
        identical across ranks so only capacity differs.
        """
        gen = torch.Generator().manual_seed(self.seed)
        X = torch.randn(self.n_samples, self.d_in, generator=gen)
        W_pre = torch.randn(self.d_out, self.d_in, generator=gen) * 0.5
        U = torch.randn(self.d_out, 2, generator=gen) * 0.5
        Vt = torch.randn(2, self.d_in, generator=gen) * 0.5
        # The adaptation the task needs: exactly rank 2 (U @ Vt).
        Y = X @ (W_pre - U @ Vt).T
        pre = nn.Linear(self.d_in, self.d_out, bias=False)
        with torch.no_grad():
            pre.weight.copy_(W_pre)
        results: Dict[str, float] = {}
        for r in (1, 8):
            adapter = LoRALinear(pre, r=r, alpha=2.0 * r, seed=self.seed)
            opt = torch.optim.SGD(
                [adapter.lora_A, adapter.lora_B], lr=lr
            )
            for _ in range(steps):
                loss = F.mse_loss(adapter(X), Y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            results[str(r)] = loss.item()
        return {"rank1_final": results["1"], "rank8_final": results["8"],
                "steps": steps}

    # ------------------------------------------------------------------
    # The alpha scaling
    # ------------------------------------------------------------------
    def alpha_scaling(self, steps: int = 20) -> Dict[str, object]:
        """
        Alpha scales the update: train briefly (so B is nonzero), then
        compare two wrappers holding the SAME trained A and B with
        different alpha — the adapter update doubles exactly.
        """
        task = self.pretrained_task()
        X, Y, pre = task["X"], task["Y"], task["pre"]
        wrapper = LoRALinear(pre, r=self.rank, alpha=self.alpha, seed=self.seed)
        opt = torch.optim.SGD(
            [wrapper.lora_A, wrapper.lora_B], lr=self.lr
        )
        for _ in range(steps):
            loss = F.mse_loss(wrapper(X), Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        b_nonzero = bool((wrapper.lora_B != 0).any())

        # Two fresh wrappers with different alpha, same trained A/B.
        low = LoRALinear(pre, r=self.rank, alpha=self.alpha, seed=self.seed)
        high = LoRALinear(pre, r=self.rank, alpha=2.0 * self.alpha,
                          seed=self.seed)
        with torch.no_grad():
            for tgt in (low, high):
                tgt.lora_A.copy_(wrapper.lora_A)
                tgt.lora_B.copy_(wrapper.lora_B)
            probe = X[:3]
            base_out = pre(probe)
            update_low = low(probe) - base_out
            update_high = high(probe) - base_out
        # The delta MATRICES double bit-exactly (power-of-two scaling);
        # the output differences carry ~1e-7 fp32 noise from subtracting
        # two O(1) base outputs, so their comparison needs atol=1e-5.
        return {
            "b_nonzero": b_nonzero,
            "scale_low": low.scale,
            "scale_high": high.scale,
            "delta_doubles_exactly": bool(
                torch.allclose(high.delta(), 2.0 * low.delta())
            ),
            "update_norm_low": update_low.norm().item(),
            "update_norm_high": update_high.norm().item(),
            "update_doubles": bool(
                torch.allclose(update_high, 2.0 * update_low, atol=1e-5)
            ),
        }

    # ------------------------------------------------------------------
    # Merge / unmerge
    # ------------------------------------------------------------------
    def merge_unmerge(self, d: int = 8, r: int = 2) -> Dict[str, object]:
        """
        The full serve cycle, asserted numerically at every stage:

        1. merged plain linear (weight W + Delta) == wrapper output;
        2. after merge(), the base ALONE == wrapper output;
        3. after unmerge(), the original W is restored.
        """
        torch.manual_seed(self.seed)
        pre = nn.Linear(d, d, bias=False)
        wrapper = LoRALinear(pre, r=r, alpha=2.0 * r, seed=self.seed)
        # A deterministic 'trained' adapter: nonzero A and B.
        gen = torch.Generator().manual_seed(self.seed)
        with torch.no_grad():
            wrapper.lora_A.normal_(0.0, 0.5, generator=gen)
            wrapper.lora_B.normal_(0.0, 0.5, generator=gen)
        x = torch.randn(3, d, generator=torch.Generator().manual_seed(self.seed))
        w_before = pre.weight.detach().clone()
        wrapper_out = wrapper(x).detach().clone()

        plain = wrapper.merged_linear()  # computed BEFORE the in-place merge
        plain_out = plain(x).detach()
        wrapper.merge()
        base_alone_out = pre(x).detach()  # the base now carries the update
        wrapper.unmerge()
        return {
            "delta_nonzero": bool((wrapper.delta() != 0).any()),
            "max_diff_merged": (plain_out - wrapper_out).abs().max().item(),
            "max_diff_base_alone": (base_alone_out - wrapper_out).abs().max().item(),
            "max_diff_restored": (pre.weight - w_before).abs().max().item(),
        }

    # ------------------------------------------------------------------
    # The trainable mask
    # ------------------------------------------------------------------
    def trainable_mask(self) -> Dict[str, bool]:
        """
        Card 82's freeze, audited: only lora_A and lora_B require grad;
        the frozen base weight does not.
        """
        wrapper = self.build_adapter()
        return {
            name: bool(p.requires_grad)
            for name, p in wrapper.named_parameters()
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class LoRALabEdgeCases:
    """
    The four canonical failure shapes — missing value, empty input,
    wrong type, extreme value — plus the LoRA-specific traps: rank 0's
    real ZeroDivisionError, the oversized rank, the mis-shaped A/B,
    and the non-frozen base.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    d: int = 8

    def scenario_missing_value(self) -> str:
        """
        Missing value: a base module with no .weight to adapt.

        VERIFIED message: AttributeError "'ReLU' object has no
        attribute 'weight'" — the weight the wrapper needs to wrap is
        simply missing.
        """
        try:
            LoRALinear(nn.ReLU(), r=4, alpha=8.0)  # type: ignore[arg-type]
        except AttributeError as exc:
            return f"caught AttributeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a length-0 batch.

        VERIFIED: the frozen base and the bypass both accept it; the
        wrapper returns (0, d_out) — empty in, empty out, no error.
        """
        wrapper = LoRALinear(nn.Linear(self.d, self.d), r=4, alpha=8.0)
        out = wrapper(torch.empty(0, self.d))
        return (
            f"empty batch: forward runs fine, output shape "
            f"{tuple(out.shape)} — no error"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: the rank passed as a string.

        The lab's validated path raises TypeError before anything is
        built; the message names the expected type.
        """
        try:
            LoRALab(rank="4")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a huge alpha (alpha/r = 4000).

        VERIFIED: no crash — the adapter update simply DOMINATES the
        pretrained output (update norm exceeds base-output norm), which
        is the risk the card's scaling hides: alpha is a strength knob,
        and it can drown the textbook in pamphlet.
        """
        pre = nn.Linear(self.d, self.d, bias=False)
        wrapper = LoRALinear(pre, r=2, alpha=8000.0, seed=SEED)
        gen = torch.Generator().manual_seed(SEED)
        with torch.no_grad():  # a 'trained'-like nonzero adapter state
            wrapper.lora_A.normal_(0.0, 1.0, generator=gen)
            wrapper.lora_B.normal_(0.0, 1.0, generator=gen)
        x = torch.randn(3, self.d, generator=torch.Generator().manual_seed(SEED))
        with torch.no_grad():
            base_norm = pre(x).norm().item()
            update_norm = (wrapper(x) - pre(x)).norm().item()
        return (
            f"alpha=8000, r=2 (alpha/r=4000): update norm "
            f"{update_norm:.1f} vs base output norm {base_norm:.1f} — "
            f"update dominates: {update_norm > base_norm} (no error, "
            "just a drowned textbook)"
        )

    def scenario_rank_zero(self) -> str:
        """
        Rank 0: the alpha/r division's REAL error, beside the lab's.

        VERIFIED: the raw wrapper raises ZeroDivisionError 'division
        by zero' from alpha / r; the lab validates rank first and
        raises a ValueError that explains why.
        """
        try:
            LoRALinear(nn.Linear(self.d, self.d), r=0)  # alpha / 0
        except ZeroDivisionError as exc:
            raw = f"raw wrapper raises ZeroDivisionError: {exc}"
        else:  # pragma: no cover — by design
            return "no error (unexpected)"
        try:
            LoRALab(rank=0)
        except ValueError as exc:
            return f"{raw} | lab fails fast: ValueError: {exc}"
        return raw  # pragma: no cover — by design

    def scenario_oversized_rank(self) -> str:
        """
        Extreme rank: r=16 on an 8-by-8 layer (r >= min(d_in, d_out)).

        VERIFIED: still runs — just a bad deal: 256 trainable values
        against the full fine-tune's 64, and the update stays rank-
        constrained. An economic error, not a runtime one.
        """
        pre = nn.Linear(self.d, self.d, bias=False)
        wrapper = LoRALinear(pre, r=16, alpha=32.0, seed=SEED)
        out = wrapper(torch.empty(2, self.d))  # runs, right shape
        return (
            f"r=16 on 8x8: runs (output {tuple(out.shape)}), trainable "
            f"{wrapper.trainable_numel()} vs full fine-tune "
            f"{pre.weight.numel()} — MORE parameters for a rank-limited "
            "update: a bad deal, not an error"
        )

    def scenario_wrong_shape(self) -> str:
        """
        A mis-shaped A: 5 rows where B expects 4.

        VERIFIED: nothing raises at construction; the failure surfaces
        at forward as the matmul error below. Debug from the forward.
        """
        wrapper = LoRALinear(nn.Linear(self.d, self.d), r=4, alpha=8.0)
        # Overwrite A with a shape inconsistent with B (d_out x r).
        wrapper.lora_A = nn.Parameter(torch.randn(5, self.d))
        try:
            _ = wrapper(torch.randn(2, self.d))
        except RuntimeError as exc:
            return f"construction silent; forward raises RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_nonfrozen_base(self) -> str:
        """
        A base that was never frozen (freeze_base=False).

        VERIFIED: the wrapper still runs and still starts at identity
        (B = 0), but the base weight now receives gradients too —
        'still works' stops meaning 'parameter-efficient'.
        """
        pre = nn.Linear(self.d, self.d, bias=False)
        wrapper = LoRALinear(pre, r=4, alpha=8.0, freeze_base=False,
                             seed=SEED)
        x = torch.randn(2, self.d, generator=torch.Generator().manual_seed(SEED))
        init_ok = bool(
            torch.allclose(wrapper(x), pre(x))  # B=0 identity still holds
        )
        wrapper(x).square().sum().backward()
        base_trains = wrapper.base.weight.grad is not None
        return (
            f"non-frozen base: still runs, init still identity "
            f"({init_ok}), but base.weight got a gradient too "
            f"({base_trains}) — the savings are gone"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class LoRAELI5Walkthrough:
    """
    Narrates the card in seven steps, in plain language, on the
    textbook-and-pamphlet metaphor from the module docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the seven steps and return the artifacts so
        callers can assert the walkthrough's promises without
        re-running it.
        """
        lab = LoRALab(d_in=8, d_out=8, rank=2, alpha=4.0)

        print("STEP 1/7 — the frozen textbook (the pretrained layer)")
        pre = lab.pretrained_task()["pre"]
        print(f"        weight shape {tuple(pre.weight.shape)}, "
              f"requires_grad={pre.weight.requires_grad} "
              f"(frozen by the wrapper next)")

        print("STEP 2/7 — slip in the pamphlet (A and B)")
        wrapper = lab.build_adapter(pre)
        print(f"        A {tuple(wrapper.lora_A.shape)} (random), "
              f"B {tuple(wrapper.lora_B.shape)} (zeros); "
              f"trainable {wrapper.trainable_numel()} values vs full "
              f"{pre.weight.numel()}")

        print("STEP 3/7 — day one changes NOTHING (the B=0 trick)")
        init = lab.init_equivalence(d=8, r=2)
        print(f"        wrapper output == frozen base output: "
              f"{init['allclose']} (Delta W exactly zero: "
              f"{init['delta_zero']})")

        print("STEP 4/7 — the forward with the bypass")
        x = torch.randn(3, 8, generator=torch.Generator().manual_seed(SEED))
        y = wrapper(x)
        print(f"        y = W x + (alpha/r) B (A x); x {tuple(x.shape)} "
              f"-> y {tuple(y.shape)}; alpha/r = {wrapper.scale}")

        print("STEP 5/7 — train ONLY the pamphlet")
        task = lab.pretrained_task()
        X, Y, pre2 = task["X"], task["Y"], task["pre"]
        wrapper2 = lab.build_adapter(pre2)  # freezes pre2 on construction
        frozen_loss = F.mse_loss(pre2(X), Y).item()
        opt = torch.optim.SGD(
            [wrapper2.lora_A, wrapper2.lora_B], lr=0.5
        )
        for _ in range(20):  # twenty tiny steps, enough to see movement
            loss = F.mse_loss(wrapper2(X), Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"        frozen loss {frozen_loss:.4f}; after 20 "
              f"adapter-only steps: {loss.item():.4f} (the base never "
              f"changed: {not pre2.weight.requires_grad})")

        print("STEP 6/7 — glue the pamphlet in (merge)")
        merge = lab.merge_unmerge(d=8, r=2)
        print(f"        merged plain linear == wrapper: max diff "
              f"{merge['max_diff_merged']:.1e} (allclose); base alone "
              f"after merge: max diff {merge['max_diff_base_alone']:.1e}")

        print("STEP 7/7 — peel it off (unmerge)")
        print(f"        original weight restored: max diff "
              f"{merge['max_diff_restored']:.1e} — the textbook is "
              "reusable for the next pamphlet")
        return {"init": init, "merge": merge,
                "trainable": wrapper.trainable_numel()}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class LoRALabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        lab: LoRALab,
        demo: Optional[Dict[str, object]] = None,
        savings: Optional[Dict[str, object]] = None,
        merge: Optional[Dict[str, object]] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the LoRA structure, (b) the rank sweep with the full
        fine-tuning crossover, (c) the frozen-vs-LoRA training curves
        plus the merge equivalence; return the saved path so main()
        can assert the file exists.

        demo/savings/merge may be passed in so main() never runs the
        training twice (DRY); they are computed here only when absent.
        """
        if demo is None:
            demo = lab.train_demo()
        if savings is None:
            savings = lab.param_savings()
        if merge is None:
            merge = lab.merge_unmerge()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1], savings)
        self._panel_outcome(axes[2], demo, merge)
        fig.suptitle(
            "Card 124 — Implementing LoRA (Low-Rank Adaptation) from scratch"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_124_lora.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the frozen W, the low-rank bypass, the scale."""
        ax.set_title("(a) input: frozen W + low-rank bypass")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.2, 4.2, 1.8, 1.6, "x", "#ffcdd2"),
            (2.6, 3.6, 3.2, 2.8,
             "W (d_out x d_in)\nFROZEN\nrequires_grad False", "#cfd8dc"),
            (2.6, 0.2, 1.4, 1.3, "A\n(r x d_in)\ntrainable", "#c8e6c9"),
            (4.4, 0.2, 1.4, 1.3, "B\n(d_out x r)\ntrainable", "#c8e6c9"),
            (6.2, 0.5, 1.7, 0.9, "x alpha/r", "#fff9c4"),
            (7.0, 4.2, 1.6, 1.6, "+", "#fff9c4"),
            (9.2, 4.2, 2.6, 1.6, "y = W x\n+ (alpha/r) B(A x)", "#e3f2fd"),
        ]
        for x, y, w, h, label, face in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor="#455a64", facecolor=face,
            ))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=7.5)
        for (x0, y0), (x1, y1) in [((2.0, 5.0), (2.6, 5.0)),
                                   ((5.8, 5.0), (7.0, 5.0)),
                                   ((2.7, 0.85), (2.6, 3.6)),
                                   ((4.0, 0.85), (4.4, 0.85)),
                                   ((5.8, 0.85), (6.2, 0.85)),
                                   ((7.9, 0.95), (7.8, 4.2)),
                                   ((8.6, 5.0), (9.2, 5.0))]:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                        color="#455a64"))
        ax.text(6.0, 9.3, "train only the green pamphlet; the grey textbook "
                "never changes", ha="center", fontsize=8, style="italic")

    def _panel_process(self, ax, savings: Dict[str, object]) -> None:
        """Panel (b): trainable values vs rank, with the full-FT crossover."""
        ax.set_title("(b) processing: the budget law vs rank")
        sweep = savings["sweep"]
        ranks = np.array([r for r, _ in sweep])
        params = np.array([n for _, n in sweep])
        line, = ax.plot(
            ranks, params, color="#1565c0", marker="o", markersize=4,
            linewidth=1.6, label="LoRA trainable: r*(d_in+d_out)",
        )
        full = int(savings["full"])
        full_line = ax.axhline(
            full, color="#c62828", linestyle="--", linewidth=1.6,
            label=f"full fine-tuning: d_in*d_out = {full:,}",
        )
        crossover = int(savings["crossover_rank"])
        cross_marker = ax.plot(
            [crossover], [full], marker="*", markersize=14,
            color="#f9a825", linestyle="none",
            label=f"crossover at r = {crossover}",
        )[0]
        headline_rank = int(savings["headline_rank"])
        headline = int(savings["headline_trainable"])
        head_marker = ax.plot(
            [headline_rank], [headline], marker="D", markersize=6,
            color="#2e7d32", linestyle="none",
            label=f"card headline r={headline_rank}: {headline:,}",
        )[0]
        ax.set_yscale("log")
        ax.set_xlabel("rank r (512 x 512 layer)")
        ax.set_ylabel("trainable values (log scale)")
        ax.grid(True, which="both", alpha=0.25)
        # Legend outside the plot area so curves are never covered.
        ax.legend(handles=[line, full_line, cross_marker, head_marker],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  ncol=2, fontsize=7.2)

    def _panel_outcome(self, ax, demo: Dict[str, object],
                       merge: Dict[str, object]) -> None:
        """Panel (c): frozen vs LoRA training curves + merge equivalence."""
        ax.set_title("(c) outcome: frozen flat, LoRA adapts")
        steps = range(1, len(demo["frozen_losses"]) + 1)
        frozen_line, = ax.plot(steps, demo["frozen_losses"], color="#c62828",
                               linewidth=1.8, linestyle="--",
                               label=f"frozen only (flat at "
                                     f"{demo['frozen_final']:.2f})")
        lora_line, = ax.plot(steps, demo["lora_losses"], color="#2e7d32",
                             linewidth=1.8,
                             label=f"LoRA r=8 (falls to "
                                   f"{demo['lora_final']:.2f})")
        ax.set_xlabel("SGD step")
        ax.set_ylabel("mean-squared error")
        ax.text(
            0.03, 0.95,
            f"trainable: {demo['trainable']} of {demo['full']} values\n"
            f"merged == wrapper: max diff {merge['max_diff_merged']:.1e}\n"
            f"unmerge restores W: max diff {merge['max_diff_restored']:.1e}",
            transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                      edgecolor="#9e9d24", alpha=0.95),
        )
        # Legend outside the plot area so curves are never covered.
        ax.legend(handles=[frozen_line, lora_line], loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.5)


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    section("SECTION A — HAPPY PATH: wrap, count, prove, train, merge")
    lab = LoRALab()

    init = lab.init_equivalence()
    print(f"init equivalence: wrapper == frozen base: {init['allclose']} "
          f"(max diff {init['max_diff']:.1e}, Delta W exactly zero: "
          f"{init['delta_zero']})")

    mask = lab.trainable_mask()
    print(f"trainable mask: {mask} (only lora_A and lora_B may train)")

    savings = lab.param_savings()
    print(f"savings: r={savings['headline_rank']} on "
          f"{savings['d']}x{savings['d']}: trainable "
          f"{savings['headline_trainable']:,} vs full "
          f"{savings['full']:,}; crossover rank "
          f"{savings['crossover_rank']}")

    demo = lab.train_demo()
    print(f"training demo ({lab.steps} seeded SGD steps, lr={lab.lr}):")
    print(f"  frozen-only baseline: first {demo['frozen_first']:.4f}, "
          f"final {demo['frozen_final']:.4f} (bit-identical — nothing "
          "trains)")
    print(f"  LoRA adapter: first {demo['lora_first']:.4f} -> final "
          f"{demo['lora_final']:.4f}, training {demo['trainable']} of "
          f"{demo['full']} values")

    rank = lab.rank_effect()
    print(f"rank effect (exactly rank-2 task, {rank['steps']} steps): "
          f"r=1 plateaus at {rank['rank1_final']:.4f}; r=8 reaches "
          f"{rank['rank8_final']:.6f}")

    scaling = lab.alpha_scaling()
    print(f"alpha scaling: B nonzero after training: {scaling['b_nonzero']}; "
          f"update norm at alpha/r={scaling['scale_low']:.0f}: "
          f"{scaling['update_norm_low']:.4f}; at "
          f"{scaling['scale_high']:.0f}: "
          f"{scaling['update_norm_high']:.4f}; delta matrices double "
          f"exactly: {scaling['delta_doubles_exactly']}; outputs double: "
          f"{scaling['update_doubles']}")

    merge = lab.merge_unmerge()
    print(f"merge/unmerge: Delta W nonzero: {merge['delta_nonzero']}; "
          f"merged plain linear vs wrapper: max diff "
          f"{merge['max_diff_merged']:.1e}; base alone after merge: "
          f"{merge['max_diff_base_alone']:.1e}; unmerge restores: "
          f"{merge['max_diff_restored']:.1e}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = LoRALabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[rank zero     ] {edges.scenario_rank_zero()}")
    print(f"[oversized rank] {edges.scenario_oversized_rank()}")
    print(f"[wrong shape   ] {edges.scenario_wrong_shape()}")
    print(f"[non-frozen    ] {edges.scenario_nonfrozen_base()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = LoRAELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = LoRALabVisualizer().plot(
        lab, demo=demo, savings=savings, merge=merge
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- the identity init ------------------------------------------------
    assert init["allclose"] and init["delta_zero"], "init must be identity"
    assert init["max_diff"] == 0.0, "B=0 must add exactly nothing"
    # -- the trainable mask ------------------------------------------------
    assert mask == {"lora_A": True, "lora_B": True,
                    "base.weight": False}, "freeze contract broken"
    # -- the savings arithmetic --------------------------------------------
    assert savings["headline_trainable"] == 4 * (512 + 512) == 4096
    assert savings["full"] == 512 * 512 == 262144
    assert savings["crossover_rank"] == 256
    for r, n in savings["sweep"]:
        assert n == r * (512 + 512), "budget law broken in the sweep"
    # -- the training demo (margins verified empirically) ------------------
    assert demo["frozen_first"] == demo["frozen_final"], (
        "frozen baseline must be bit-identical"
    )
    assert demo["lora_first"] == demo["frozen_first"], (
        "LoRA must start exactly at the frozen loss (B=0)"
    )
    assert demo["lora_final"] < 1.4, "LoRA failed to adapt below 1.4"
    assert demo["lora_final"] < 0.7 * demo["frozen_final"], (
        "LoRA must beat the frozen baseline with margin"
    )
    assert demo["trainable"] == 8 * (32 + 32) and demo["full"] == 32 * 32
    # -- the rank effect ----------------------------------------------------
    assert rank["rank1_final"] > 1.0, "rank-1 must stall visibly"
    assert rank["rank8_final"] < 0.05, "rank-8 must reach the floor"
    assert rank["rank1_final"] > 10 * rank["rank8_final"], (
        "the capacity gap must be at least 10x"
    )
    # -- the alpha scaling ---------------------------------------------------
    assert scaling["b_nonzero"], "B must be nonzero after training"
    assert scaling["delta_doubles_exactly"], (
        "alpha must scale Delta W exactly"
    )
    assert scaling["update_doubles"], "alpha must scale the update"
    assert scaling["update_norm_high"] > scaling["update_norm_low"]
    # -- merge / unmerge -------------------------------------------------------
    assert merge["delta_nonzero"]
    assert merge["max_diff_merged"] < 1e-5, "merged layer != wrapper"
    assert merge["max_diff_base_alone"] < 1e-5, "merged base != wrapper"
    assert merge["max_diff_restored"] < 1e-6, "unmerge must restore W"
    # -- the edge scenarios returned their documented lines --------------
    assert edges.scenario_missing_value().startswith("caught AttributeError")
    assert "(0, 8)" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "update dominates: True" in edges.scenario_extreme_value()
    assert "ZeroDivisionError" in edges.scenario_rank_zero() and \
        "ValueError" in edges.scenario_rank_zero()
    assert "MORE parameters" in edges.scenario_oversized_rank()
    assert "mm: mat1 and mat2" in edges.scenario_wrong_shape()
    assert "savings are gone" in edges.scenario_nonfrozen_base() and \
        "still runs" in edges.scenario_nonfrozen_base()
    # -- the walkthrough kept its promises -------------------------------
    assert walked["init"]["allclose"] and walked["init"]["delta_zero"]
    assert walked["merge"]["max_diff_merged"] < 1e-5
    assert walked["trainable"] == 2 * (8 + 8)
    # -- the figure exists ---------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 124 verified")


if __name__ == "__main__":
    main()
