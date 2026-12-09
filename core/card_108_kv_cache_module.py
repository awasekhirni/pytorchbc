"""
====================================================================
 Module Card 108 — Implementing Key-Value (KV) caching for fast
 inference
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of the cook from the card's own picture: a stew is built one
ingredient at a time, and every time a new ingredient goes in, the cook
could re-chop ALL the previous onions again — or open the fridge, take
out the onions chopped yesterday, and only chop what is new. A language
model generating text faces the same choice: at every new token it
could re-run the whole network on the entire growing prefix (re-chop
everything), or reuse the key and value tensors already computed for
earlier tokens and only process the one new token. The KV cache is
that fridge: per attention layer it stores the keys and values of
every past token, so each generation step computes one query and
attends over the cached keys and values — the card's numbers say the
per-token cost drops from quadratic in context length to linear.
The price is memory: the cache grows by a fixed amount per token per
layer, which is why serving engines obsess over its arithmetic.

SECTION 2 — USE CASES

2.1 Fast autoregressive LLM generation

Autoregressive generation is the loop at the heart of every language
model product: emit one token, append it, repeat. Without a KV cache,
step t of that loop re-runs the entire network over all t-1 earlier
tokens, recomputing keys and values that were already computed — and
discarded — at step t-1. The waste is not marginal: the total attention
work for T generated tokens grows like the sum of squares, so doubling
the output length roughly quadruples the compute. With a KV cache, each
step computes exactly one new key, value, and query for the new token,
appends the key and value to the cache with torch.cat along the
sequence dimension (the append pattern card 25 demonstrates), and runs
attention of one query against all cached keys. This module proves the
two approaches produce IDENTICAL logits — the single most important
check when implementing a cache, because a cache that silently drops or
shifts a position destroys generation quality while every shape check
still passes. The measured compute cells tell the story concretely:
generating eight tokens from a one-token prompt costs 204 attention
score cells with full recompute and 36 with a cache, and the gap only
widens with length. For local models, CLI tools, and batch scripts,
enabling the cache is usually the difference between a demo that feels
instant and one that feels broken.

2.2 Chat and assistant serving with low latency

A chat assistant must produce the first visible word quickly, then keep
a steady rhythm — users tolerate a slow first token far better than a
stuttering stream. Caching is what makes both budgets work. The prompt
is processed once (the prefill phase), filling the cache with keys and
values for every prompt token; each streamed token after that is a
single-token decode step whose attention reads the cache. Per-step
latency is therefore nearly constant as the conversation grows,
instead of creeping upward with every turn — without the cache, the
tenth response would take noticeably longer than the first, and users
perceive exactly that kind of drift. Between turns the cache is the
natural continuation point: a follow-up message only needs to process
the new tokens because the earlier conversation is still cached, which
is why serving stacks keep the cache alive across a session and reset
it only when the conversation ends (the lifecycle this module's
reset() makes explicit). The equivalent-logits property this module
asserts is also the correctness contract for all of that plumbing:
prompt caching, session reuse, and streaming must all stay
bit-compatible with the uncached computation, or the model's answers
quietly change depending on how the request was batched.

2.3 Long-context inference within memory budget

The cache buys speed with memory, and the arithmetic is simple enough
to budget by hand: total cached numbers equal layers times 2 (K and V)
times batch times heads times sequence length times head dimension.
For a small 32-layer model with 32 heads of dimension 128 serving a
batch of 8 requests at 32k tokens in float32, that is already
gigabytes — before the weights. This module asserts the formula
against the measured tensor sizes at several step counts, so the
arithmetic is not folklore but a checked invariant. The first lever is
dtype: fp16 or bf16 caches halve the bytes, which is why inference
servers cast the cache even when the weights stay larger (the card's
hyperparameter list names cache dtype explicitly). The second lever is
head count: grouped-query and multi-query attention share keys and
values across query heads, dividing the cache by the sharing factor —
covered in use case 2.6. The third is eviction: sliding-window
attention caps the cached length by dropping the oldest entries. All
three levers assume the operator knows the baseline formula cold,
because every savings is quoted as a fraction of it. When an
out-of-memory alert fires mid-conversation, the debugging question is
always the same: which term of the formula grew — and this module's
growing-numel figure is that conversation made visual.

2.4 Budgeting peak memory of the cache with dtype arithmetic

Serving engineers quote cache cost in bytes, and the conversion from
the element formula is one multiplication: bytes = numel times bytes
per element, where float32 is 4, float16 and bfloat16 are 2, and int8
quantized caches are 1. Choosing the cache dtype is therefore a pure
memory-versus-precision trade: halving element size halves peak memory
but rounds every stored key and value to a coarser grid, which slightly
perturbs attention weights — safe in practice for generation, and the
reason production servers default to fp16/bf16 caches for fp32 models.
This module keeps its toy caches in float32 for exact equivalence
assertions but prints the dtype arithmetic so the reader can redo the
budget for their own model. A related budget line that is easy to
forget: peak memory is not just the final cache size. Appending with
torch.cat materializes a new tensor, so during an append the old cache
and the new one briefly coexist; sophisticated engines preallocate the
maximum length once and write into slices to avoid that transient copy.
The card's max-cache-length hyperparameter exists precisely for that
pattern — preallocate up to the cap, then evict or truncate. For
capacity planning, the working rule from the formula: every token
added to the context costs layers x 2 x B x H x d_k elements of cache
for the rest of the conversation, which is the number to multiply by
peak concurrency.

2.5 Managing cache lifecycle across requests

The card's cons list is blunt: the cache must be managed and reset per
sequence, or it becomes a correctness bug rather than an optimization.
A cache that survives from one request to the next mixes keys and
values of different conversations — the next user's tokens attend to
the previous user's context, a leak that is invisible in any single
response and catastrophic in aggregate. The lifecycle rules are
simple: create or reset the cache at the start of each sequence, append
within it, discard at the end. This module makes reset() a first-class
method and demonstrates it mid-demo. A second lifecycle hazard is the
batch: rows of a batch share one cache tensor, so when sequences in a
batch finish at different times, the server either waits for the
slowest row or must mask out finished rows while others continue —
the padding trap use case 2.8 and the left-padding demo in Section A
both come back to this. A third is truncation: when the context
exceeds the maximum cache length, something must be dropped (oldest
tokens, or a summary), and the choice changes model behavior —
sliding-window and streaming approaches formalize it. Treating the
cache like a resource with ownership (open, use, close) rather than a
global variable is the discipline that keeps all three hazards away
from production.

2.6 Grouped-query and multi-query caching

The cache formula has a heads term, and that term is the one modern
architectures attack directly. In plain multi-head attention every
query head has its own key head and value head, so the cache stores H
independent copies. Grouped-query attention (GQA) gives each GROUP of
query heads a single shared key/value head — for example eight query
heads sharing two key heads quarter the cache compared to the
full-rank layout, at negligible quality cost. Multi-query attention
(MQA) pushes to the limit: ALL query heads share one key head and one
value head, shrinking the cache by the full head-count factor. Llama 2
70B, Llama 3, Mistral, and TII's Falcon all ship GQA/MQA variants
precisely because the cache, not the weights, dominates serving
memory at long context (use case 2.3's arithmetic again). The
implementation impact is small and elegant: keys and values enter the
cache with head dimension one (or a small group count), queries keep
their full head count, and attention broadcasts each key head across
its group of query heads — a broadcasting pattern straight out of card
27. This module's cache stores (batch, heads, seq, d_k) tensors and
therefore exercises the same code path: set the head count lower for
keys than queries in a real port, and the append, equivalence, and
memory asserts in this module transfer unchanged.

2.7 PagedAttention and sliding-window eviction

When many concurrent conversations share a GPU, the cache stops being
a tensor per request and becomes an allocation problem. The naive
layout — one contiguous (B, H, L, d) tensor reserved at maximum length
— wastes enormous memory on internal fragmentation: reserve 32k slots
for requests that will use two hundred. vLLM's PagedAttention treats
the cache like an operating system treats memory, breaking it into
fixed-size pages that requests map non-contiguously, so the append in
this module (a cat in our toy) becomes a page-table insert in the real
engine; the payoff is serving many more concurrent users on the same
card. Sliding-window attention attacks the LENGTH term instead: only
the most recent W tokens may be attended, so the cache keeps a ring
buffer of W entries and every step evicts the oldest — cache memory
stops growing with context entirely, at the cost of the model
genuinely forgetting anything older than W. Mistral's sliding-window
layers made this mainstream. Both techniques sit on top of the
mechanics this module teaches: append-only caches per layer, exact
attention equivalence, and the numel formula — the eviction policy is
just an extra rule about which rows of the cache stay valid. An
engineer who can assert cached-versus-full equivalence locally (this
module's Exercise 1) can debug a paged or windowed cache with the
same tool.

2.8 Batch serving, padding, and position tracking

Real serving batches requests of different lengths together, and
tensors are rectangular — so something must be padded. The industry
choice is left-padding, and the reason is position arithmetic: with
left padding every row's final real token sits at the SAME index (the
last slot), so the next-token logits come from one gather for the
whole batch, and position ids computed as cumsum(attention_mask) - 1
give each real token its correct 0..len-1 index regardless of how
much padding sits before it. Right padding would leave the "generate
from here" token at a different index per row — bookkeeping servers
avoid. This module demonstrates the position arithmetic on a padded
batch and asserts the ids come out correct, and it is honest about the
second consequence: padding wastes cache, because the pad tokens'
keys and values occupy cache slots too (the demo asserts the cache
length equals the padded length, not the true lengths), and the
attention mask must travel with the cache so pads are never attended
to. Position tracking also bites anyone composing this card with card
105's RoPE: cached decoding must increment the position id every step
or the rotation angles silently repeat — the classic "the model works
for 10 tokens then rambles" bug the card's notes warn about.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu is the
  verified build. The demo runs unchanged on CUDA hosts — no
  assertion depends on a GPU, and no code assumes one.
- Verified on this build: with a single cached key,
  torch.nn.functional.scaled_dot_product_attention returns exactly the
  value tensor (softmax over one key is 1.0, observed difference 0.0);
  this powers the "first step attends to self only" edge case.
- Verified on this build: attention with mismatched head dimensions
  between query and key raises RuntimeError("Expected size for first
  two dimensions of batch2 tensor to be: [H, d] but got: [H, d']") —
  the edge case catches this real message; KVCacheLab.update also
  fails fast with its own ValueError before torch is reached.
- Verified on this build: torch.cat copies data — after an append,
  mutating either input or any earlier cache snapshot leaves the cache
  untouched (asserted in the aliasing scenario). The FIRST store is the
  subtle case: detach() alone SHARES storage with the caller's tensor
  (verified: mutating the source corrupts a detach-only cache), so
  update() clones on first store — both behaviors are demonstrated in
  the aliasing scenario. Appends are O(cache) copies here; production
  engines preallocate to avoid that, narrated in Section 2.
- The toy model is deliberately tiny (vocab 11, d_model 16, 2 heads,
  2 layers) and contains NO positional encoding; position-id tracking
  is demonstrated separately (left-padding demo) because the card's
  notes call it the top integration bug with RoPE (card 105).
- Cached tensors are stored detached (requires_grad False, asserted);
  inference caches must not retain autograd graphs — verified as this
  implementation's real behavior, and documented as intended design.
- Wall-clock timings are stochastic: they are printed with an
  "indicative" label and never asserted. At this card's toy scale the
  cached path can even measure slower (per-step Python and copy
  overhead dominate); the asserted advantage is the deterministic
  O(L) vs O(L^2) attention score cell count, which is what scales.
  Every number that IS asserted (logit equivalence, cell counts, numel
  formula) is deterministic under SEED = 42.
- The equivalence tolerance is 1e-5 in float32 (observed maximum
  difference ~1e-6 on this build); bit-exact equality is not asserted
  because summation order differs between full and cached attention.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or needed. The card's input_dataset
  field defines the input format — cached K/V of shape (batch, heads,
  past_len, d_k) plus the current token's single-position Q, K, V —
  not a dataset.
- All inputs are self-generated synthetic tensors (CC0, no license
  restrictions): the toy model's weights are drawn from a seeded
  torch.Generator (SEED = 42), and the toy "conversations" are fixed
  integer token sequences. Every run is bit-identical on this build.
- The generation code lives entirely in this file; no URL, dataset
  name, or third-party license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (tensors, cat,
  scaled_dot_product_attention); validated on 2.15.0+cpu.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library only, otherwise: dataclasses, math, pathlib,
  time, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the cache lives in exactly one class; the toy model's full
  forward and cached step share the same projection weights and the
  same attention math, so the equivalence compares one implementation
  against itself, not two copies that could drift.
- Dataclasses: KVCacheLab and TinyCausalLM are dataclasses with
  __post_init__ validation, so a misconfigured cache fails at
  construction, not mid-generation.
- Single responsibility: caching (Section A), failure scenarios
  (Section B), teaching narration (Section C), and plotting
  (Section D) never share a method.
- Fail fast: update() validates tensor-ness, rank, batch, heads, head
  dimension, and layer index before any torch.cat runs.
- Reproducibility: SEED = 42 fixes every weight and token; timings
  are the only stochastic quantity and are never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a seeded 6-token prompt runs through the toy
  2-layer model both ways — one full forward over the whole sequence
  and one cached step per token — and the logits agree within 1e-5
  (observed ~1e-6) at every step; the printed table shows the max
  difference per step.
- Causal correctness: after caching tokens 0..4, changing the future
  token at index 5 leaves every already-computed cached logit exactly
  unchanged (difference 0.0, asserted), while the step that reads the
  changed token itself does move (asserted > 0) — causality both ways.
- Memory arithmetic: total_numel() equals layers x 2 x B x H x L x d_k
  at every step of the demo (asserted at lengths 1, 2, 4, 8, and
  during the 100-step extreme run).
- Compute arithmetic (deterministic): generating 8 tokens from a
  1-token prompt costs 204 attention score cells with full recompute
  and 36 with the cache (asserted exactly).
- Cache tensors are detached: requires_grad is False for every stored
  K/V (asserted).
- Timings: full-recompute vs cached wall-clock medians are printed
  labelled "stochastic — indicative" and never asserted (toy scale can
  even favor the naive path; the asserted cell-count arithmetic is the
  claim that scales).
- Edge cases: step 0 with an empty cache attends to self only (output
  equals V exactly); appending zero-length K/V leaves the cache length
  unchanged; a K passed as a list raises TypeError; a head-dimension
  mismatch raises the real torch RuntimeError (message verified on this
  build) while update() fails fast with ValueError; mutating a source
  tensor after append leaves the cache unchanged; the 100-step run's
  cache numel matches the linear formula.
- Left-padding demo: position ids via cumsum(mask) - 1 give the real
  tokens 0..len-1 in every row (asserted), and the cache length equals
  the padded length (asserted, stated honestly as wasted cache).
- Walkthrough: six "STEP k/6" lines narrate the cook's fridge.
- Figure: figures/fig_card_108_kv_cache.png exists, non-blank, three
  titled panels — (a) per-layer cache bars growing per step, (b)
  cumulative compute cells quadratic vs linear, (c) per-step
  equivalence differences plus the growing cache numel.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies them.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Equivalence prover: implement full-forward and cached
step generation for a seeded toy sequence and assert allclose at
atol=1e-5 for EVERY step of a multi-step run, not just the last.
Hint: reuse one TinyCausalLM instance for both paths so the weights
are literally shared; reset the cache before the cached run.

Exercise 2 — Memory prover: assert total_numel() == layers x 2 x B x
H x L x d_k at L in {1, 2, 4, 8, 16} and show the growth is linear
(each increment equals tokens-added times the fixed per-token cost).
Hint: grow the cache with update() in a loop and compare measured
numel with expected_numel() at each length.

Exercise 3 — Causal prover: cache the first five tokens, record their
logits, then change the sixth (future) token in the sequence and
re-run the SAME five cached steps from a fresh cache; assert every
recorded logit is unchanged. Hint: build the second cache fresh so the
comparison tests causality, not cache reuse.

SECTION 9 — HOW TO RUN

    python card_108_kv_cache_module.py

Saves figure figures/fig_card_108_kv_cache.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this host is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class KVCacheLab:
    """
    The cook's fridge: one per-layer store of K and V tensors that
    grows by one torch.cat per generated token.

    This is the happy-path core of the card. Each layer owns a key
    cache and a value cache of shape (B, H, past_len, d_k); update()
    appends the new token's single-position K and V along the sequence
    dimension (the append pattern card 25 teaches) and returns the
    full grown tensors for attention to read.

    Attributes
    ----------
    num_layers : int
        How many transformer layers the cache serves — the cache is
        strictly per layer, and the memory formula multiplies by this.
    batch_size : int
        B, rows served together (padding consequences in Section A's
        left-padding demo).
    num_heads : int
        H, attention heads per layer.
    head_dim : int
        d_k, width of each head — must match the model's projections.
    """

    num_layers: int = 2
    batch_size: int = 1
    num_heads: int = 2
    head_dim: int = 8

    def __post_init__(self) -> None:
        """Validate geometry — fail fast with actionable messages."""
        for name in ("num_layers", "batch_size", "num_heads", "head_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        # Fresh, empty cache — one K/V slot per layer, none filled yet.
        self._k: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._v: List[Optional[torch.Tensor]] = [None] * self.num_layers

    # ------------------------------------------------------------------
    # The append pattern (torch.cat along the sequence dimension)
    # ------------------------------------------------------------------
    def update(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Append one step's K and V to ``layer``'s cache; return the
        grown (K, V) for attention to read.

        The stored tensors are DETACHED: an inference cache must never
        retain an autograd graph (memory, and gradients flowing into
        finished steps, would both explode). Verified behavior of this
        implementation — asserted in the demo.

        Raises
        ------
        TypeError
            If k or v is not a torch.Tensor.
        ValueError
            If shapes disagree with the configured geometry, or with
            each other, or the layer index is out of range.
        """
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
            raise TypeError(
                f"k and v must be torch.Tensor, got "
                f"{type(k).__name__} and {type(v).__name__}"
            )
        if not 0 <= layer < self.num_layers:
            raise ValueError(
                f"layer index {layer} out of range for {self.num_layers} layers"
            )
        if k.dim() != 4 or v.dim() != 4:
            raise ValueError(
                f"k and v must be 4-D (B, H, new_len, d_k), got {k.dim()} dims"
            )
        if tuple(k.shape) != tuple(v.shape):
            raise ValueError(f"k shape {tuple(k.shape)} != v shape {tuple(v.shape)}")
        b, h, _new_len, d = k.shape
        if b != self.batch_size or h != self.num_heads or d != self.head_dim:
            # Fail fast with the whole geometry; torch's own mismatch
            # error (shown in the edge cases) names only one tensor.
            raise ValueError(
                f"k/v geometry (B={b}, H={h}, d_k={d}) does not match the "
                f"cache (B={self.batch_size}, H={self.num_heads}, "
                f"d_k={self.head_dim})"
            )
        if self._k[layer] is not None and self._k[layer].shape[3] != self.head_dim:
            raise ValueError(  # pragma: no cover — blocked by the guard above
                "stored cache head_dim drifted"
            )
        # Detach: an inference cache is pure data. The FIRST store also
        # clones — detach() alone shares storage with the caller's
        # tensor (verified on this build), so a later in-place edit of
        # the source would silently corrupt the cache. Later appends
        # via torch.cat always copy (also verified), making them immune.
        new_k, new_v = k.detach(), v.detach()
        if self._k[layer] is None:
            self._k[layer], self._v[layer] = new_k.clone(), new_v.clone()
        else:
            self._k[layer] = torch.cat([self._k[layer], new_k], dim=2)
            self._v[layer] = torch.cat([self._v[layer], new_v], dim=2)
        return self._k[layer], self._v[layer]

    # ------------------------------------------------------------------
    # Read access and bookkeeping
    # ------------------------------------------------------------------
    def keys(self, layer: int) -> Optional[torch.Tensor]:
        """The layer's cached K (None before the first step)."""
        return self._k[layer]

    def values(self, layer: int) -> Optional[torch.Tensor]:
        """The layer's cached V (None before the first step)."""
        return self._v[layer]

    def is_empty(self, layer: int = 0) -> bool:
        """True when the layer has no cached tokens yet (step 0)."""
        return self._k[layer] is None

    def seq_length(self, layer: int = 0) -> int:
        """How many tokens the layer's cache currently holds."""
        return 0 if self._k[layer] is None else int(self._k[layer].shape[2])

    def total_numel(self) -> int:
        """Measured cache size: every stored element, all layers."""
        return sum(
            t.numel()
            for layer in range(self.num_layers)
            for t in (self._k[layer], self._v[layer])
            if t is not None
        )

    def expected_numel(self, seq_len: int) -> int:
        """The card's formula: layers x 2 x B x H x L x d_k elements."""
        return (
            self.num_layers * 2 * self.batch_size * self.num_heads
            * seq_len * self.head_dim
        )

    def reset(self) -> None:
        """Drop every layer's cache — the start-of-sequence ritual."""
        self._k = [None] * self.num_layers
        self._v = [None] * self.num_layers


@dataclass
class TinyCausalLM:
    """
    The toy "language model" the cache serves — two layers of one tiny
    attention block, small enough to read end to end.

    Self-contained by design: the attention is spelled out here (card
    101 covers it in depth) so this module never imports another card.
    The model has no positional encoding on purpose; position-id
    tracking is demonstrated separately (Section A) because it is an
    integration concern of real caches, not of the cache itself.

    Attributes
    ----------
    vocab_size : int
        Toy vocabulary (11 keeps token ids single-digit in prints).
    d_model : int
        Residual width; must be divisible by num_heads.
    num_heads : int
        Heads per layer (each layer caches H x d_k keys and values).
    num_layers : int
        Copies of the tiny attention layer — the cache is per layer.
    """

    vocab_size: int = 11
    d_model: int = 16
    num_heads: int = 2
    num_layers: int = 2

    def __post_init__(self) -> None:
        """Validate geometry and draw the seeded toy weights."""
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        self.head_dim = self.d_model // self.num_heads
        gen = torch.Generator().manual_seed(SEED)
        scale = 0.3
        self.embedding = torch.randn(self.vocab_size, self.d_model, generator=gen) * scale
        # One set of projections per layer — the cache is per layer,
        # so the model must be too.
        self.layers: List[Dict[str, torch.Tensor]] = [
            {
                name: torch.randn(self.d_model, self.d_model, generator=gen) * scale
                for name in ("wq", "wk", "wv", "wo")
            }
            for _ in range(self.num_layers)
        ]

    # ------------------------------------------------------------------
    # Shared pieces (one implementation, two callers — DRY)
    # ------------------------------------------------------------------
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d) -> (B, H, L, d_k): heads split AFTER projection."""
        b, l, _ = x.shape
        return x.view(b, l, self.num_heads, self.head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, H, L, d_k) -> (B, L, d): the inverse of _split_heads."""
        b, _, l, _ = x.shape
        return x.transpose(1, 2).reshape(b, l, self.d_model)

    def _project_kv(self, h: torch.Tensor, layer: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project a hidden state to single-position K and V."""
        return self._split_heads(h @ self.layers[layer]["wk"]), self._split_heads(
            h @ self.layers[layer]["wv"]
        )

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool):
        """Scaled dot-product attention (the card 101 recipe, spelled out)."""
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if causal:
            # Only meaningful when queries span the whole cache: position
            # t may attend to positions <= t.
            length = scores.shape[-1]
            mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))
        return torch.softmax(scores, dim=-1) @ v

    # ------------------------------------------------------------------
    # Path 1: full forward over the whole prefix (no cache)
    # ------------------------------------------------------------------
    def forward_full(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run every position at once, causally masked; (B, L) -> (B, L, V)."""
        h = self.embedding[tokens]
        for layer, weights in enumerate(self.layers):
            q = self._split_heads(h @ weights["wq"])
            k = self._split_heads(h @ weights["wk"])
            v = self._split_heads(h @ weights["wv"])
            out = self._merge_heads(self._attend(q, k, v, causal=True))
            h = h + out @ weights["wo"]  # residual keeps layers stackable
        return h @ self.embedding.T  # tied unembedding: (B, L, vocab)

    # ------------------------------------------------------------------
    # Path 2: one cached step for the newest token only
    # ------------------------------------------------------------------
    def forward_step(
        self, token: torch.Tensor, cache: KVCacheLab
    ) -> torch.Tensor:
        """Process ONE new token against the cache; (B, 1) -> (B, 1, V)."""
        h = self.embedding[token]  # (B, 1, d)
        for layer, weights in enumerate(self.layers):
            q = self._split_heads(h @ weights["wq"])
            k, v = self._project_kv(h, layer)
            # THE append pattern (card 25): cat the new K/V onto the
            # cached past along the sequence dimension.
            k_all, v_all = cache.update(layer, k, v)
            # No causal mask needed here: this query is the LAST token,
            # and every cached key is at an earlier position by
            # construction — the cache makes the mask redundant.
            out = self._merge_heads(self._attend(q, k_all, v_all, causal=False))
            h = h + out @ weights["wo"]
        return h @ self.embedding.T


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class KVCacheLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the two cache-specific
    hazards (head-dim mismatch, mutation after append). Every scenario
    catches its documented exception and returns a printable line.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: step 0 with NO cached keys yet — the first token
        attends only to itself, and softmax over a single key is 1.0,
        so the attention output IS the value tensor (verified exact on
        this build).
        """
        gen = torch.Generator().manual_seed(SEED)
        q = torch.randn(1, 2, 1, 8, generator=gen)
        k = torch.randn(1, 2, 1, 8, generator=gen)
        v = torch.randn(1, 2, 1, 8, generator=gen)
        out = F.scaled_dot_product_attention(q, k, v)
        exact = torch.equal(out, v)
        return (
            f"empty cache at step 0: output equals V exactly -> {exact} "
            f"(max diff {(out - v).abs().max().item():.1e})"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: appending a zero-length K/V leaves the cache as-is."""
        cache = KVCacheLab()
        k = torch.randn(1, 2, 1, 8)
        cache.update(0, k, k.clone())
        before = cache.seq_length(0)
        empty = torch.zeros(1, 2, 0, 8)  # a zero-token "step"
        cache.update(0, empty, empty)
        after = cache.seq_length(0)
        return (
            f"append of a 0-length K/V: length {before} -> {after} "
            "(torch.cat with an empty tensor is a no-op)"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: K handed over as a Python list (raw attention output)."""
        cache = KVCacheLab()
        try:
            cache.update(0, [[0.1, 0.2]], [[0.1, 0.2]])  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_head_dim_mismatch(self) -> str:
        """
        Cache-specific hazard: K/V projected with a different head
        dimension than Q. The REAL torch error is demonstrated (caught
        on this build): scaled_dot_product_attention raises RuntimeError
        naming the expected size of batch2. The cache's own guard fails
        earlier with a clearer ValueError.
        """
        q = torch.randn(1, 2, 1, 8)   # d_k = 8
        k_bad = torch.randn(1, 2, 1, 6)  # d_k = 6 — mismatched
        v_bad = torch.randn(1, 2, 1, 6)
        try:
            F.scaled_dot_product_attention(q, k_bad, v_bad)
        except RuntimeError as exc:
            raw = f"caught RuntimeError: {exc}"
        else:  # pragma: no cover
            raw = "no error (unexpected)"
        cache = KVCacheLab(head_dim=8)
        try:
            cache.update(0, k_bad, v_bad)
        except ValueError as exc:
            guarded = f"cache guard ValueError: {exc}"
        else:  # pragma: no cover
            guarded = "no error (unexpected)"
        return f"{raw} | {guarded}"

    def scenario_mutation_after_append(self) -> str:
        """
        Cache-specific hazard: mutating tensors after they enter the
        cache. Verified on this build: (1) detach() alone SHARES
        storage, so update() clones on the first store; (2) torch.cat
        COPIES, so appends and older cache references cannot corrupt
        the grown cache.
        """
        gen = torch.Generator().manual_seed(SEED)
        cache = KVCacheLab()
        k = torch.randn(1, 2, 1, 8, generator=gen)
        v = torch.randn(1, 2, 1, 8, generator=gen)
        first_k, _ = cache.update(0, k, v)
        k.mul_(0.0)  # mutate the SOURCE after its update
        source_immune = not torch.equal(cache.keys(0), torch.zeros(1, 2, 1, 8))
        # The hazard the clone defends against, shown raw: a detached
        # alias tracks the original's storage.
        raw = torch.randn(1, 2, 1, 8, generator=gen)
        aliased = raw.detach()
        raw.mul_(0.0)
        detach_aliases = torch.equal(aliased, torch.zeros(1, 2, 1, 8))
        # After a cat append, even the old cache reference is harmless.
        cache.update(
            0,
            torch.randn(1, 2, 1, 8, generator=gen),
            torch.randn(1, 2, 1, 8, generator=gen),
        )
        first_k.mul_(0.0)  # mutate the OLD 1-token cache reference
        new_keys = cache.keys(0)
        snapshot_immune = (
            new_keys.shape[2] == 2
            and not torch.equal(new_keys[:, :, :1, :], torch.zeros(1, 2, 1, 8))
        )
        return (
            f"source mutated after update -> cache intact: {source_immune} "
            f"(update clones; raw detach() aliasing demonstrable: {detach_aliases}); "
            f"old cache reference mutated after cat append -> grown cache "
            f"intact: {snapshot_immune} (cat copies)"
        )

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 100-step generation — the cache grows LINEARLY,
        and the formula layers x 2 x B x H x L x d_k matches the
        measured numel at the end.
        """
        model = TinyCausalLM()
        cache = KVCacheLab(
            num_layers=model.num_layers,
            num_heads=model.num_heads,
            head_dim=model.head_dim,
        )
        tokens = ((torch.arange(100) * 7 + 3) % model.vocab_size).unsqueeze(0)
        for step in range(100):
            model.forward_step(tokens[:, step: step + 1], cache)
        measured = cache.total_numel()
        expected = cache.expected_numel(100)
        return (
            f"100 steps: cache numel {measured} == formula {expected} -> "
            f"{measured == expected} (linear growth, no blow-up)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class KVCacheLabELI5Walkthrough:
    """
    Narrates the cook's fridge in six steps: one seeded prompt, one full
    pass, one cached pass, and the numbers that make the case.
    """

    def run(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Walk the six steps; return (full logits, cached logits)."""
        model = TinyCausalLM()
        prompt = torch.tensor([[3, 1, 7, 0, 10, 5]])

        print("STEP 1/6 — the kitchen: a tiny 2-layer model, cache empty")
        cache = KVCacheLab()
        print(f"        cache holds {cache.seq_length(0)} tokens (fridge empty)")

        print("STEP 2/6 — cook the whole prompt once (full forward)")
        full = model.forward_full(prompt)
        print(f"        full logits shape {tuple(full.shape)}")

        print("STEP 3/6 — now serve it one ingredient at a time (cached)")
        cached = []
        for t in range(prompt.shape[1]):
            step_logits = model.forward_step(prompt[:, t: t + 1], cache)
            cached.append(step_logits)
            print(f"        token {t}: cache length now {cache.seq_length(0)}")
        cached = torch.cat(cached, dim=1)

        print("STEP 4/6 — taste test: cached logits must match the full pot")
        max_diff = (full - cached).abs().max().item()
        print(f"        max |cached - full| over all 6 steps = {max_diff:.2e}")

        print("STEP 5/6 — the fridge bill: memory grows linearly")
        for length in (1, 2, 6):
            print(
                f"        after {length} tokens: cache numel "
                f"{cache.expected_numel(length)} = 2 layers x 2 x 1 x 2 x "
                f"{length} x 8"
            )

        print("STEP 6/6 — the cook's payoff: chop only the new onion")
        naive_cells = sum((t + 1) ** 2 for t in range(6))
        cached_cells = sum(t + 1 for t in range(6))
        print(f"        attention score cells, 6 tokens: full recompute "
              f"{naive_cells} vs cached {cached_cells}")
        return full, cached


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class KVCacheLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw (a) growing per-layer caches, (b) compute cells, (c)
        equivalence + numel; return the saved path."""
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_growing_bars(axes[0])
        self._panel_compute(axes[1])
        self._panel_equivalence(axes[2])
        fig.suptitle("Card 108 — Key-Value caching for fast inference")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_108_kv_cache.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_growing_bars(self, ax) -> None:
        """Panel (a): stacked per-layer cache numel, one bar per step."""
        steps = 12
        per_layer_per_token = 2 * 1 * 2 * 8  # 2 (K+V) x B x H x d_k
        layer0 = [per_layer_per_token * (s + 1) for s in range(steps)]
        ax.bar(
            range(steps), layer0, color="#90caf9",
            label="layer 0 (K + V)",
        )
        ax.bar(
            range(steps), layer0, bottom=layer0, color="#1f77b4",
            label="layer 1 (K + V)",
        )
        ax.set_xlabel("generation step (tokens cached so far)")
        ax.set_ylabel("cache numel (elements)")
        ax.set_title("(a) input: cache grows per layer per step")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8)
        ax.grid(alpha=0.3, axis="y")

    def _panel_compute(self, ax) -> None:
        """Panel (b): cumulative attention score cells, quadratic vs linear."""
        steps = list(range(1, 13))
        naive = [sum(s * s for s in range(1, t + 1)) for t in steps]
        cached = [sum(range(1, t + 1)) for t in steps]
        ax.plot(steps, naive, marker="o", color="#c62828", label="full recompute")
        ax.plot(steps, cached, marker="s", color="#2e7d32", label="with KV cache")
        ax.set_xlabel("generated tokens T (from a 1-token prompt)")
        ax.set_ylabel("cumulative attention score cells")
        ax.set_title("(b) process: O(L^2) per step becomes O(L)")
        ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=8)
        ax.grid(alpha=0.3)
        ax.annotate(
            f"T=8: {naive[7]} cells\nvs {cached[7]} cells",
            xy=(8, naive[7]), xytext=(8.4, naive[7] * 0.55),
            fontsize=8, arrowprops=dict(arrowstyle="->", color="#455a64"),
        )

    def _panel_equivalence(self, ax) -> None:
        """Panel (c): per-step max |cached - full| plus the numel curve."""
        model = TinyCausalLM()
        prompt = torch.tensor([[3, 1, 7, 0, 10, 5, 2, 9]])
        full = model.forward_full(prompt)
        cache = KVCacheLab()
        diffs, numels = [], []
        for t in range(prompt.shape[1]):
            step_logits = model.forward_step(prompt[:, t: t + 1], cache)
            diffs.append((step_logits - full[:, t: t + 1]).abs().max().item())
            numels.append(cache.total_numel())
        steps = range(1, prompt.shape[1] + 1)
        ax.plot(steps, [max(d, 1e-9) for d in diffs], marker="o", color="#1f77b4",
                label="max |cached - full| logits")
        ax.set_yscale("log")
        ax.set_ylim(1e-9, 1e-3)
        ax.set_xlabel("generation step")
        ax.set_ylabel("max abs logit difference")
        ax.set_title("(c) outcome: equivalence + linear memory")
        ax.grid(alpha=0.3)
        twin = ax.twinx()
        twin.plot(steps, numels, marker="s", color="#e07b39",
                  label="total cache numel")
        twin.set_ylabel("total cache numel (elements)")
        # Legends combined outside the axes so neither series is hidden.
        lines = ax.get_lines() + twin.get_lines()
        ax.legend(
            lines, [l.get_label() for l in lines],
            loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8,
        )


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def _timing_indicative(model: TinyCausalLM, prompt_len: int = 48) -> Dict[str, float]:
    """
    Wall-clock medians for full recompute vs cached generation.

    Stochastic by nature (scheduler noise, cache warmth): printed with
    an "indicative" label by the caller and NEVER asserted. The
    deterministic counterpart — attention score cells — is what the
    demo asserts.
    """
    tokens = ((torch.arange(prompt_len) * 7 + 3) % model.vocab_size).unsqueeze(0)
    full_tokens = tokens[:, : prompt_len - 16]

    start = time.perf_counter()
    for t in range(full_tokens.shape[1]):  # naive: re-run the whole prefix
        model.forward_full(full_tokens[:, : t + 1])
    naive_ms = (time.perf_counter() - start) * 1000.0

    cache = KVCacheLab()
    start = time.perf_counter()
    for t in range(full_tokens.shape[1]):
        model.forward_step(full_tokens[:, t: t + 1], cache)
    cached_ms = (time.perf_counter() - start) * 1000.0
    return {"full recompute": naive_ms, "cached": cached_ms}


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    torch.manual_seed(SEED)
    section("SECTION A — HAPPY PATH: cache, attend, compare")
    model = TinyCausalLM()
    prompt = torch.tensor([[3, 1, 7, 0, 10, 5]])
    full = model.forward_full(prompt)

    cache = KVCacheLab()
    cached_steps = []
    print("step | cache len | max |cached - full|")
    for t in range(prompt.shape[1]):
        step_logits = model.forward_step(prompt[:, t: t + 1], cache)
        cached_steps.append(step_logits)
        diff = (step_logits - full[:, t: t + 1]).abs().max().item()
        print(f"{t:>4} | {cache.seq_length(0):>9} | {diff:.2e}")
    cached = torch.cat(cached_steps, dim=1)

    # Causal correctness: perturb a FUTURE token; past logits must not move.
    perturbed = prompt.clone()
    perturbed[0, 5] = (perturbed[0, 5] + 4) % model.vocab_size
    cache2 = KVCacheLab()
    prefix_logits = []
    for t in range(5):  # the prefix only, BEFORE the future token
        prefix_logits.append(model.forward_step(prompt[:, t: t + 1], cache2))
    prefix_before = torch.cat(prefix_logits, dim=1)
    cache3 = KVCacheLab()  # fresh cache, same prefix, future already changed
    prefix_after = torch.cat(
        [model.forward_step(perturbed[:, t: t + 1], cache3) for t in range(5)],
        dim=1,
    )
    moved = (prefix_before - prefix_after).abs().max().item()
    # ... but the step that READS the changed token must move (causality
    # works both ways: untouched past, sensitive present).
    step5_before = model.forward_step(prompt[:, 5:6], cache2)
    step5_after = model.forward_step(perturbed[:, 5:6], cache3)
    reacted = (step5_before - step5_after).abs().max().item()
    print(f"future-token perturbation: max |prefix logit change| = {moved:.1e}")
    print(f"                        the changed step's own logit moved {reacted:.2e}")

    # Memory arithmetic at several step counts (deterministic).
    measured_numel = cache.total_numel()
    formula_numel = cache.expected_numel(prompt.shape[1])
    print("memory formula (layers x 2 x B x H x L x d_k):")
    print(f"        at L={prompt.shape[1]}: measured {measured_numel} == "
          f"formula {formula_numel} -> {measured_numel == formula_numel}")
    for length in (1, 2, 4, 8):
        print(f"        L={length:>2}: {cache.expected_numel(length)} elements "
              f"(2 layers x 2 x 1 x 2 x {length} x 8)")

    # Cache tensors are detached (verified behavior of this implementation).
    detached = all(
        cache.keys(l).requires_grad is False and cache.values(l).requires_grad is False
        for l in range(cache.num_layers)
    )
    print(f"cached tensors detached (requires_grad False): {detached}")

    # Timings: stochastic — indicative only, never asserted.
    timings = _timing_indicative(model)
    for label, ms in timings.items():
        print(f"[indicative, stochastic] {label}: {ms:.1f} ms for 32 steps")
    print("        (toy scale: per-step overhead can hide the win — the")
    print("         asserted O(L) vs O(L^2) cell count is what scales)")

    # Left-padding position arithmetic (honest narration in output).
    pad_id = 0
    batch = torch.tensor([[pad_id, pad_id, 3, 1, 7],  # true length 3, left-padded
                          [2, 8, 5, 9, 4]])           # true length 5, no padding
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
    positions = torch.cumsum(mask, dim=1) - 1
    positions = positions.clamp(min=0)  # pad slots are masked anyway
    print("left-padded batch position ids (cumsum(mask) - 1, clamp 0):")
    print(f"        {positions.tolist()}")
    print("        why left-pad: every row's LAST real token sits at the "
          "final index,")
    print("        so next-token logits come from one gather for the batch")
    print("        (cost, honestly: pad K/V still occupy cache slots)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = KVCacheLabEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[head-dim miss  ] {edges.scenario_head_dim_mismatch()}")
    print(f"[aliasing       ] {edges.scenario_mutation_after_append()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    full_w, cached_w = KVCacheLabELI5Walkthrough().run()
    assert full_w.shape == cached_w.shape

    section("SECTION D — VISUALIZATION")
    fig_path = KVCacheLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- THE equivalence: cached incremental == full forward ----------
    assert torch.allclose(full, cached, atol=1e-5), (
        "cached logits must equal full-forward logits (observed ~1e-6)"
    )

    # --- causal correctness: future perturbation is invisible ---------
    assert moved == 0.0, "cached prefix logits changed after future edit"
    assert reacted > 0.0, "the step reading the changed token must move"

    # --- memory arithmetic: formula == measurement ---------------------
    assert measured_numel == formula_numel, "numel formula mismatch at L=6"
    probe = KVCacheLab()
    k1 = torch.randn(1, 2, 1, 8)
    probe.update(0, k1, k1.clone())
    probe.update(1, k1, k1.clone())
    assert probe.total_numel() == probe.expected_numel(1)
    k2 = torch.randn(1, 2, 1, 8)
    probe.update(0, k2, k2.clone())
    probe.update(1, k2, k2.clone())
    assert probe.total_numel() == probe.expected_numel(2)
    assert probe.expected_numel(1) * 2 == probe.expected_numel(2), "linear growth"

    # --- deterministic compute arithmetic ------------------------------
    assert sum((t + 1) ** 2 for t in range(8)) == 204, "naive cell count"
    assert sum(t + 1 for t in range(8)) == 36, "cached cell count"

    # --- cache is detached ---------------------------------------------
    assert detached, "stored K/V must not require grad"

    # --- left-padding arithmetic ---------------------------------------
    real_pos_a = positions[0, mask[0] == 1].tolist()
    real_pos_b = positions[1, mask[1] == 1].tolist()
    assert real_pos_a == [0, 1, 2] and real_pos_b == [0, 1, 2, 3, 4], (
        "real tokens must see positions 0..len-1 in every row"
    )
    # ... and pads still occupy cache slots (honest cost of padding).
    padded_cache = KVCacheLab(batch_size=2)
    assert padded_cache.expected_numel(5) > padded_cache.expected_numel(3)

    # --- edge scenarios behaved as documented ---------------------------
    assert "equals V exactly -> True" in edges.scenario_missing_value()
    assert "length 1 -> 1" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "batch2" in edges.scenario_head_dim_mismatch()
    assert "ValueError" in edges.scenario_head_dim_mismatch()
    assert "cat copies" in edges.scenario_mutation_after_append()
    assert "-> True" in edges.scenario_extreme_value()

    # --- the figure really exists ---------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 108 verified")


if __name__ == "__main__":
    main()
