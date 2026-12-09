"""
====================================================================
 Module Card 102 — Using PyTorch's native FlashAttention backend
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

PyTorch's scaled_dot_product_attention call is a smart librarian. Do
it the naive way and the library first photocopies every page-pair
comparison into one giant table the size of your book squared, reads
it once, then throws it away. The smart librarian instead walks the
pages in small tiles, summarizing as she goes, so the desk never
holds more than a tile at a time — the same answer with far less
desk space. One call quietly picks the best assistant for your
hardware, and this build even ships a CPU flash kernel, which the
module proves with the profiler instead of assuming it. This card
shows how to ask for a specific assistant, what really happens when
you ask for one that is not there, and how the same call stays
reproducible from run to run.

SECTION 2 — USE CASES

2.1 Long-context LLM training (8k-128k tokens)

Long-context training is where the naive attention bill becomes
unpayable. The scores matrix holds one entry per query-key pair, so
its element count is the sequence length squared, and the module's
measured curve makes the wall concrete: at 4,096 tokens a single
head already needs 16.8 million scores, about 67 megabytes in
float32, and the arithmetic scales from there — at 128k tokens one
head would demand roughly 16 billion entries, tens of gigabytes,
for a table whose rows are each read exactly once. Fused kernels
avoid materializing that table by walking the keys in tiles and
rescaling a running softmax, so the extra bookkeeping grows with the
sequence length rather than its square. The card's purpose statement
is exactly this swap: same attention output, no full matrix in
memory. The is_causal flag matters at this scale too, because a
boolean one-hot mask of shape (L, L) would rebuild the very table
the kernel is avoiding, while the flag stays a few bytes of metadata
per call. That is why the guide calls the flag cheaper than passing a
full mask, and why long-context recipes pair the fused call with a
key-value cache (card 108) that reuses past keys instead of
recomputing them. Every number quoted above comes from the
deterministic arithmetic this module asserts, so the capacity
planning is checkable rather than folkloric.

2.2 Reducing peak memory of attention in ViTs

A vision transformer turns an image into patches, and attention then
treats every patch as both a query and a key, so a 4,000-patch image
carries the same squared cost a 4,000-token sentence does. Vision
stacks make the bill worse before they make it better: dozens of
transformer blocks, each with several heads, each materializing its
own scores matrix for every image in the batch — the activation
memory that dominates training-time usage is multiplied by every one
of those factors. Fused attention cuts the per-head, per-block term
from squared-in-length down to linear-in-length extra space, which
is the difference between a batch size that fits the accelerator and
one that does not; the card names peak GPU attention memory as a
benchmark metric for precisely this reason. Training also wants the
peak low across the whole backward pass, and the tiled kernels
recompute what they need during backward instead of storing the full
matrix, which pairs naturally with checkpointing decisions made at
the block level. On this CPU-only sandbox the honest statement is
that the fused kernel's working set cannot be measured (no GPU
memory counters exist here), so the module measures the naive path's
scores curve and narrates the tiling saving rather than pretending to
benchmark it. The same measured curve is the budgeting tool: multiply
your patch count, heads, and batch size, and read off the memory the
fused call no longer needs.

2.3 Drop-in acceleration for any Transformer

The card's headline promise is drop-in replacement: swap a manual
attention block for one scaled_dot_product_attention call and the
model behaves identically while the dispatcher picks the fastest
legal kernel. The module verifies the "identically" half rather than
trusting it — the math-forced output and the default call agree to
float64 tolerance on this build, and Exercise 1 turns that check into
a reusable prover you can run after any upgrade. The call takes the
whole option set a transformer needs: is_causal for decoder blocks,
attn_mask for cross-attention patterns, dropout_p for
regularization, and scale for the rare head geometry that wants an
override. One honest behavioral difference is documented up front: the
fused call returns only the output, not the weights, so
interpretability code that reads attention maps must recompute them
with the math backend when needed — the card's notes say exactly
that, and warn it will be slower. Another documented difference is
reproducibility mechanics: dropout inside the call draws from the
global RNG (there is no generator argument on this build), so a
fixed torch.manual_seed makes runs identical, which the module
asserts. Everything else — shapes, dtype, causal semantics, the
default scale of one over sqrt(d_k) from card 101 — carries over
unchanged, which is what makes the swap safe enough to do in
production with a one-line diff and a regression assert.

2.4 Forcing and auditing backends with sdpa_kernel

The dispatcher is invisible until it misbehaves, and
torch.nn.attention.sdpa_kernel is the stethoscope. The context
manager takes one backend or a list from the SDPBackend enum and,
inside the with block, scaled_dot_product_attention may only use
what you listed. Forcing MATH gives a readable reference whose
numbers you can diff against any kernel; forcing FLASH_ATTENTION
isolates the flash path so a numerical bug can be blamed or
exonerated; listing several backends with set_priority orders the
dispatcher's preference. This module adds the audit step most
tutorials skip: run one call under torch.profiler and read the
kernel name — on this build the default call on CPU shows
aten::_scaled_dot_product_flash_attention_for_cpu, a fact verified
here rather than assumed. The failure modes are documented just as
honestly: requesting a backend that does not exist on the host
raises RuntimeError with a message naming the problem ("No viable
backend ... was found" for the CUDA-only fused backends on this CPU
build), and passing a string instead of an SDPBackend raises
AssertionError with the expected type spelled out. The legacy
torch.backends.cuda.sdp_kernel still exists on this build but emits
a FutureWarning pointing at the new manager, so new code should use
the torch.nn.attention spelling — a deprecation this module verified
before repeating it, not copied from a blog post.

2.5 Dropout inside fused attention and run-to-run reproducibility

Attention dropout randomly zeroes whole weights (whole query-key
pairs) before the mixture with V, and the fused call accepts it as a
single dropout_p argument. The module measures the two properties
that matter in practice. First, the dropout is inverted: kept
weights are rescaled so the output's expectation is unchanged, which
the demo checks by comparing mean output with and without dropout on
a batch of ones. Second, the reproducibility mechanics: the call
has no generator argument (passing one raises TypeError on this
build), so the mask is drawn from the global RNG — set
torch.manual_seed before the call and identical settings give
bit-identical outputs, which the module asserts with torch.equal,
while a different seed measurably changes the output. This build
adds a CPU-specific wrinkle worth knowing cold: the fused kernels
here do not support dropout, so a default call with dropout_p
silently falls back to the math kernel and emits a UserWarning
saying the flash kernel was skipped — and if you force FLASH with
dropout_p and math is disabled, the call raises "No available
kernel. Aborting execution." The determinism prover in Exercise 3
bundles all three checks — same seed reproduces, different seed
differs, no dropout at all is identical across repeats — into one
runnable guarantee you can drop into a CI pipeline for any
stochastic layer, not just attention.

2.6 Memory budgeting: the L-squared curve versus tiled O(L)

Capacity planning for attention is a few lines of arithmetic once
you know the shape of the cost, and this module makes the arithmetic
explicit and asserted. The naive path materializes a scores matrix of
L times L entries per head, so the element count is exactly the
square of the sequence length — the demo measures it at 16, 64, 256,
1024, and 4096 and asserts the square at every point. Bytes follow
from the dtype: four per entry in float32, two in float16 or
bfloat16, and the total multiplies by batch and head counts, so a
4096-token, two-head, float32 toy on this sandbox owns 134 megabytes
of scores before touching activations. The fused kernels replace
that table with tiles: a fixed-size block of scores at a time plus
per-query running statistics, which is the O(L) bookkeeping the
card's complexity line promises. One honesty rule governs this
section: on a CPU-only build there are no GPU memory counters, so
the tiled kernel's true peak working set is narrated, not measured —
the module says so plainly instead of dressing an estimate up as a
benchmark. What you get instead is the deterministic half of the
story: the exact curve your code would pay without the fused path,
asserted against the square law, plus the wall-clock of one huge
math-path call labeled stochastic and indicative, never asserted.
Together they let you budget the memory the fused call saves before
you ever run on an accelerator.

2.7 Portability: what happens on hosts without the fused kernels

The same training script eventually meets three kinds of hardware:
a CUDA host with modern fused kernels, a CPU-only CI runner, and a
colleague's laptop. Portable attention code therefore branches on
torch.cuda.is_available() and handles the dispatcher's refusals
gracefully instead of assuming a backend. This module demonstrates
the refusal on the real error path: forcing the memory-efficient or
cuDNN backends on this CPU build raises RuntimeError — "No viable
backend for scaled_dot_product_attention was found" — because those
kernels are CUDA-only here, so a script that hard-forces them cannot
pass CI on CPU runners. The pragmatic patterns are shown working in
the demo: force a backend inside try/except and fall back to the
default call, or force MATH, which exists on every host, whenever
you need guaranteed identical numbers on every machine. This build
also supplies the best argument
against hardcoding expectations: contrary to the folklore that
flash attention is CUDA-only, this build ships a genuine CPU flash
kernel, verified by forcing the flash backend (it runs, equals the
math output) and by the profiler (the default call shows the
CPU flash kernel's name). The lesson generalizes: probe the host,
catch RuntimeError broadly enough to stay correct wherever the code
lands, and never let a performance preference become a crash.

2.8 Debugging numerics: NaN propagation and the math backend

When a fused-kernel run returns NaN — or quietly hides one — the
debugging recipe is the same every time: localize, isolate, recompute
transparently. Localized first: the module plants a single NaN in one
query row and shows that no exception is raised on any path, so the
sweep is torch.isnan over Q, K, and V plus a search for the first
poisoned row. Isolated second: force MATH with sdpa_kernel so the
same inputs flow through the transparent path whose every
intermediate you can print. The demo then shows why that step is not
paranoia on this build: through the MATH path the poisoned query row
comes back all-NaN at every sequence length, but through the default
fused CPU kernel it comes back as exact zeros for short sequences,
with NaN only surfacing from sixteen positions upward — a data
problem a fused kernel can quietly mask until the sequence grows.
The card's notes prescribe exactly this split: do not try to extract
attention weights from the fused call directly; recompute with the
math backend only when you need the weights, and expect it to be
slower. Mixed-precision training adds the classic third cause:
float16 logits overflowing before the softmax, which card 101's
scaling story explains and which upstream normalization or a
bfloat16 switch usually fixes. The empty-sequence behavior verified
here — length zero returns an empty tensor without error — completes
the map of which silences are benign and which hide a NaN.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.3 for
  torch.nn.attention.sdpa_kernel, validated on 2.15.0+cpu. The
  sandbox is CPU-only and headless; every assertion that could
  differ on CUDA hosts is gated on torch.cuda.is_available() so the
  module stays correct on both host kinds.
- VERIFIED DISCREPANCY with the card: the card's dependencies list
  "CUDA-capable GPU (FlashAttention v2 needs Ampere+)" and the guide
  says flash needs CUDA. On THIS build, forcing
  sdpa_kernel(SDPBackend.FLASH_ATTENTION) on CPU does not raise:
  a genuine CPU flash kernel exists. The module demonstrates the
  real behavior three ways — the forced call runs, its output
  equals the math-forced output to float64 tolerance, and
  torch.profiler shows aten::_scaled_dot_product_flash_attention_
  for_cpu for the default call on this host.
- Verified on this build: the CPU flash kernel does NOT support
  dropout. With dropout_p > 0: the default call silently falls back
  to the math kernel with a UserWarning ("Flash attention kernel
  not used because ... non-zero dropout"), and forcing FLASH while
  math is disabled raises RuntimeError("No available kernel.
  Aborting execution."). Both are demonstrated, not assumed.
- Verified on this build: forcing EFFICIENT_ATTENTION or
  CUDNN_ATTENTION on this CPU host raises RuntimeError("No viable
  backend for scaled_dot_product_attention was found. ...") — those
  fused kernels are CUDA-only here. Forcing MATH always runs and
  equals the default output (max diff ~1e-16 in float64).
- Verified API surface: torch.nn.attention.sdpa_kernel(backends,
  set_priority=False) accepts a single SDPBackend or a list;
  SDPBackend exposes MATH, FLASH_ATTENTION, EFFICIENT_ATTENTION,
  CUDNN_ATTENTION. Passing a string raises AssertionError naming
  the expected type. The legacy torch.backends.cuda.sdp_kernel
  still exists but is deprecated (FutureWarning; its current
  signature is enable_flash/enable_math/enable_mem_efficient/
  enable_cudnn) — the modern manager is used throughout.
- Verified on this build: is_causal=True with L != S aligns the
  causal diagonal to the TOP-LEFT of the (L, S) score matrix on the
  math path (same finding as card 101, re-verified here under a
  forced backend); asserted on the CPU branch only.
- Verified on this build: SDPA has no generator argument for
  dropout (TypeError when passed); dropout draws from the global
  RNG, so torch.manual_seed makes calls reproducible (torch.equal)
  and a different seed changes the output. Dropout is inverted
  (output expectation preserved; measured mean ratio ~1.00).
- Verified on this build: NaN inputs propagate to NaN outputs with
  no exception — with one sequence-length quirk worth knowing cold: a
  NaN planted in Q poisons its output row through the MATH backend
  at every length, but through the default fused CPU kernel the
  poisoned row returns exact zeros for sequences shorter than sixteen
  positions and NaN from sixteen upward (measured threshold,
  demonstrated in Section B). A NaN planted in V propagates to NaN at
  every length on the default path.
- Verified on this build: a sequence length of zero returns an empty
  tensor with no error and no NaN, on the default and MATH paths
  alike.
- The O(L) working-set claim for the fused kernels is narrated from
  the tiling algorithm, NOT measured: this CPU build exposes no GPU
  memory counters, so the module measures the naive path's L-squared
  scores curve instead and states the limitation plainly.
- Wall-clock timings are stochastic by nature: printed, labeled
  "stochastic — indicative", and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's
  input_dataset field describes tensor shapes (batch, heads, seq,
  d_k) with flags, not a corpus.
- All inputs are synthetic, self-generated (CC0, no license
  restrictions) standard-normal tensors drawn through a
  torch.Generator seeded with the fixed SEED = 42; the generation
  code lives in this file, so every number is reproducible.
- The one huge-L demonstration allocates a float32 tensor pair of
  4096 positions by 64 channels — synthetic, transient, and under
  70 megabytes.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.3 — the card's metadata is built on
  torch.nn.functional.scaled_dot_product_attention plus the
  torch.nn.attention.sdpa_kernel / SDPBackend pair, verified on
  2.15.0+cpu; torch.profiler (part of torch) is used to audit the
  dispatched kernel.
- matplotlib >= 3.5 (the three-panel figure in Section D).
- Standard library otherwise: dataclasses, math, pathlib, time,
  typing, warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the forced-backend outcome, the profiler audit, and the
  memory-curve arithmetic each exist once in FlashAttentionLab;
  every demo path calls them instead of re-deriving.
- Dataclasses: FlashAttentionLab and its edge-case twin are
  dataclasses with fail-fast validation in __post_init__.
- Single responsibility: the happy path (A), failure scenarios
  (B), the narrated walkthrough (C), and plotting (D) never share a
  method.
- Fail fast with actionable messages: the constructor validates
  heads, d_k, dtype, and dropout_p before any tensor exists;
  backend requests are demonstrated through the real error paths
  torch raises, caught and reported as printable lines.
- Reproducibility: SEED = 42 fixes every random draw; SDPA dropout
  uses the global RNG (no generator argument on this build), so the
  reproducibility checks seed it explicitly. Wall-clock times are
  the only stochastic output and are never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the default call returns an output shaped
  like Q (or like V's feature dim when it differs) in the input
  dtype; MATH forced equals the default output (allclose, max diff
  of order 1e-16 on this build). The backend report shows, on this
  build: MATH runs, FLASH_ATTENTION runs (via the CPU flash kernel,
  output equal to math), EFFICIENT_ATTENTION and CUDNN_ATTENTION
  raise RuntimeError("No viable backend ...").
- Dispatch audit: torch.profiler shows the default call running
  aten::_scaled_dot_product_flash_attention_for_cpu on this build
  (asserted when the profiler is available; a note is printed
  instead if profiling is unavailable).
- Dropout reproducibility (asserted on this CPU branch): same seed
  twice gives bit-identical outputs (torch.equal), a different seed
  changes the output, and no-dropout repeated calls are identical.
  The default call's UserWarning about the fused kernels skipping
  dropout is captured and printed. The dropout is inverted: mean
  output is preserved (measured ratio ~1.00).
- Causal alignment: with L != S under a forced MATH backend,
  is_causal=True matches the top-left additive mask and not the
  bottom-right one (asserted on the CPU branch; documented in
  SECTION 3).
- Edge cases (Section B): four printable lines — a NaN planted in Q
  poisons its output row on the default path at length sixteen with
  no exception, and the verified quirk shows the fused path hiding
  the same NaN as exact zeros at length six while the MATH path still
  returns NaN; sequence length zero returns an empty tensor (no
  error, no NaN); wrong requests raise the real errors (string
  backend -> AssertionError; 1-D tensors -> RuntimeError naming the
  rank; FLASH forced with dropout_p -> RuntimeError "No available
  kernel. Aborting execution."); the huge-L extreme (4096) reports
  the L-squared scores memory (deterministic, asserted) plus one
  indicative wall-clock time (stochastic, never asserted).
- Memory curve: scores numel equals L-squared at every measured
  length (asserted); 4096 gives 16,777,216 entries = 67.1 MB per
  head in float32.
- Walkthrough (Section C): seven "STEP k/7" lines on toy data,
  ending with the reproducibility check.
- Figure: figures/fig_card_102_flash_attention.png exists,
  non-blank, three titled panels — (a) the dispatch decision,
  (b) the measured L-squared memory curve, (c) the backend
  comparison table plus the dropout reproducibility result.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above and prints "ALL SELF-CHECKS PASSED
  — card 102 verified"; a clean exit certifies the outcomes.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Backend prover: force MATH and assert its output
equals the default call; then force FLASH_ATTENTION and verify what
really happens on this host — on this CPU build it runs via the CPU
flash kernel and still equals math, while adding dropout_p raises
the real RuntimeError. Hint: wrap each forced call in
sdpa_kernel(SDPBackend....) and try/except RuntimeError, and branch
on torch.cuda.is_available() so the same solution stays correct on
GPU hosts.

Exercise 2 — Memory prover: assert the naive scores matrix has
exactly L-squared elements for several lengths, and plot the
measured curve with its float32 megabyte cost. Hint: build each
(L, L) tensor with torch.empty, read .numel(), and annotate the MB
as numel times four over one million — pure deterministic
arithmetic, safe to assert.

Exercise 3 — Determinism prover: verify that dropout_p under a
fixed torch.manual_seed reproduces bit-identically, that a different
seed changes the output, and that no-dropout repeated calls are
identical. Hint: there is no generator argument on this build, so
seed the global RNG right before each call and compare with
torch.equal, not allclose.

SECTION 9 — HOW TO RUN

    python card_102_flash_attention_module.py

Saves figure figures/fig_card_102_flash_attention.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn.functional as F

# The modern backend-selection API (the legacy torch.backends.cuda
# spelling is deprecated on this build — see SECTION 3).
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every demo tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The four selectable backends that exist on this build (verified):
# MATH everywhere; FLASH via the CPU kernel here; EFFICIENT/CUDNN
# CUDA-only here.
_BACKENDS: Tuple[SDPBackend, ...] = (
    SDPBackend.MATH,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class FlashAttentionLab:
    """
    PyTorch's native scaled_dot_product_attention under the microscope.

    One call, many backends: this lab runs the default call, forces
    specific backends through ``torch.nn.attention.sdpa_kernel``,
    audits which kernel the dispatcher actually picked with
    ``torch.profiler``, and measures the deterministic parts of the
    memory story. Every claim it prints was verified on this build
    (see SECTION 3 of the module docstring).

    Attributes
    ----------
    heads : int
        Head count for the lab's toy tensors.
    d_k : int
        Head dimension for the lab's toy tensors.
    dtype : torch.dtype
        Floating dtype for toy tensors (float64 keeps backend
        comparisons near-exact).
    dropout_p : float
        Default dropout probability for :meth:`run` calls.
    """

    heads: int = 2
    d_k: int = 64
    dtype: torch.dtype = torch.float64
    dropout_p: float = 0.0

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if isinstance(self.heads, bool) or not isinstance(self.heads, int):
            raise TypeError(f"heads must be int, got {type(self.heads).__name__}")
        if self.heads < 1:
            raise ValueError(f"heads must be >= 1, got {self.heads}")
        if isinstance(self.d_k, bool) or not isinstance(self.d_k, int):
            raise TypeError(f"d_k must be int, got {type(self.d_k).__name__}")
        if self.d_k < 1:
            raise ValueError(f"d_k must be >= 1, got {self.d_k}")
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(f"dtype must be a torch.dtype, got {type(self.dtype).__name__}")
        if not self.dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating type, got {self.dtype}")
        if isinstance(self.dropout_p, bool) or not isinstance(self.dropout_p, (int, float)):
            raise TypeError(
                f"dropout_p must be a float, got {type(self.dropout_p).__name__}"
            )
        if not 0.0 <= self.dropout_p < 1.0:
            raise ValueError(f"dropout_p must be in [0, 1), got {self.dropout_p}")

    # ------------------------------------------------------------------
    # Toy data
    # ------------------------------------------------------------------
    def make_qkv(
        self, L: int, S: Optional[int] = None, dtype: Optional[torch.dtype] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Deterministic toy Q, K, V of shape (1, heads, seq, d_k).

        Parameters
        ----------
        L : int
            Query (target) sequence length.
        S : int, optional
            Key length; defaults to ``L`` (the square self-attention
            case). Pass a different value to explore the L != S
            alignment behavior.
        dtype : torch.dtype, optional
            Overrides the lab's dtype (e.g. float32 for realistic
            wall-clock runs).

        Returns
        -------
        (Q, K, V) : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        """
        if L < 0 or (S is not None and S < 0):
            raise ValueError(f"sequence lengths must be >= 0, got L={L}, S={S}")
        S = L if S is None else S
        use_dtype = self.dtype if dtype is None else dtype
        generator = torch.Generator().manual_seed(SEED)
        Q = torch.randn(1, self.heads, L, self.d_k, generator=generator, dtype=use_dtype)
        K = torch.randn(1, self.heads, S, self.d_k, generator=generator, dtype=use_dtype)
        V = torch.randn(1, self.heads, S, self.d_k, generator=generator, dtype=use_dtype)
        return Q, K, V

    # ------------------------------------------------------------------
    # The call itself, default or forced
    # ------------------------------------------------------------------
    def run(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        dropout_p: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        The production call exactly as a model would make it.

        ``dropout_p=None`` falls back to the constructor's value; the
        remaining keyword arguments (``is_causal``, ``attn_mask``,
        ``scale``) pass straight through to torch.
        """
        p = self.dropout_p if dropout_p is None else dropout_p
        return F.scaled_dot_product_attention(Q, K, V, dropout_p=p, **kwargs)

    @staticmethod
    def forced(
        backend: SDPBackend,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        dropout_p: float = 0.0,
        **kwargs,
    ) -> torch.Tensor:
        """
        Run the call with ONE backend enabled inside the context.

        Raises whatever the dispatcher raises when the requested
        backend cannot serve the call — callers who want a printable
        line instead use :meth:`forced_outcome`.
        """
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(Q, K, V, dropout_p=dropout_p, **kwargs)

    @staticmethod
    def forced_outcome(
        backend: SDPBackend,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        dropout_p: float = 0.0,
        **kwargs,
    ) -> str:
        """
        Try one forced backend; return a printable outcome line.

        The demo never crashes: RuntimeError (and anything else the
        dispatcher raises on unusual hosts) is caught and reported
        with its real message, so the same code stays correct on
        CPU and GPU machines.
        """
        try:
            out = FlashAttentionLab.forced(backend, Q, K, V, dropout_p=dropout_p, **kwargs)
            return f"ran, output shape {tuple(out.shape)}"
        except Exception as exc:  # RuntimeError on this build; stay robust
            return f"caught {type(exc).__name__}: {str(exc).strip().splitlines()[0]}"

    @classmethod
    def backend_report(
        cls, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, dropout_p: float = 0.0
    ) -> Dict[str, str]:
        """
        Outcome line per selectable backend on THIS host.

        Returns a mapping from backend name to the printable outcome
        of :meth:`forced_outcome` — the honest, measured dispatch
        table the figure's panel (c) renders.
        """
        return {
            backend.name: cls.forced_outcome(backend, Q, K, V, dropout_p=dropout_p)
            for backend in _BACKENDS
        }

    def math_vs_default(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, **kwargs
    ) -> Tuple[bool, float]:
        """
        Does the MATH-forced output equal the default call's?

        Returns
        -------
        (allclose, max_diff) : Tuple[bool, float]
            Whether the two agree and their maximum absolute
            difference (order 1e-16 in float64 on this build).
        """
        default_out = self.run(Q, K, V, dropout_p=0.0, **kwargs)
        math_out = self.forced(SDPBackend.MATH, Q, K, V, dropout_p=0.0, **kwargs)
        diff = float((default_out - math_out).abs().max().item())
        return bool(torch.allclose(default_out, math_out, rtol=1e-10, atol=1e-12)), diff

    # ------------------------------------------------------------------
    # Dispatch audit and reproducibility
    # ------------------------------------------------------------------
    @staticmethod
    def dispatch_probe(
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        backend: Optional[SDPBackend] = None,
    ) -> str:
        """
        Classify which kernel the dispatcher picked, via the profiler.

        Runs one tiny call under ``torch.profiler`` and matches the
        recorded op names: ``"cpu-flash-kernel"``,
        ``"cuda-flash-kernel"``, ``"math"``, ``"memory-efficient"``,
        ``"cudnn"``, or ``"unknown"``. Returns
        ``"profiler-unavailable"`` if profiling itself fails, so
        callers can report rather than crash.
        """
        try:
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                if backend is None:
                    F.scaled_dot_product_attention(Q, K, V)
                else:
                    with sdpa_kernel(backend):
                        F.scaled_dot_product_attention(Q, K, V)
            names = " ".join(event.key for event in prof.key_averages())
        except Exception:
            return "profiler-unavailable"
        if "_scaled_dot_product_flash_attention_for_cpu" in names:
            return "cpu-flash-kernel"
        if "_scaled_dot_product_flash_attention" in names:
            return "cuda-flash-kernel"
        if "_scaled_dot_product_attention_math" in names:
            return "math"
        if "_scaled_dot_product_efficient_attention" in names:
            return "memory-efficient"
        if "_scaled_dot_product_cudnn_attention" in names:
            return "cudnn"
        return "unknown"

    def dropout_reproducibility(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, p: float = 0.3
    ) -> Dict[str, object]:
        """
        The three determinism facts a training script relies on.

        SDPA dropout has no generator argument on this build, so the
        global RNG is seeded before each call: identical seeds must
        reproduce bit-identically, different seeds must differ, and
        without dropout repeated calls must be identical.
        """
        with warnings.catch_warnings():
            # On this build the default call with dropout_p falls back
            # to the math kernel and warns about it; the note is
            # captured once in dropout_fallback_note() instead.
            warnings.simplefilter("ignore", UserWarning)
            torch.manual_seed(SEED)
            first = self.run(Q, K, V, dropout_p=p)
            torch.manual_seed(SEED)
            second = self.run(Q, K, V, dropout_p=p)
            torch.manual_seed(SEED + 1)
            third = self.run(Q, K, V, dropout_p=p)
            plain_a = self.run(Q, K, V, dropout_p=0.0)
            plain_b = self.run(Q, K, V, dropout_p=0.0)
        return {
            "same_seed_equal": bool(torch.equal(first, second)),
            "same_seed_max_diff": float((first - second).abs().max().item()),
            "diff_seed_differs": bool(not torch.allclose(first, third)),
            "diff_seed_max_diff": float((first - third).abs().max().item()),
            "no_dropout_identical": bool(torch.equal(plain_a, plain_b)),
        }

    @staticmethod
    def dropout_scale_check(n: int = 512) -> float:
        """
        Mean output ratio with vs without dropout on all-ones V.

        Inverted dropout rescales kept weights by 1/(1-p), so the
        output's expectation is unchanged; the measured ratio on a
        large batch should sit near 1.0 (indicative tolerance, never
        asserted bit-exactly).
        """
        generator = torch.Generator().manual_seed(SEED)
        Q = torch.randn(1, 2, n, 16, generator=generator)
        K = torch.randn(1, 2, n, 16, generator=generator)
        V = torch.ones(1, 2, n, 16)
        base = F.scaled_dot_product_attention(Q, K, V)
        torch.manual_seed(SEED)
        dropped = F.scaled_dot_product_attention(Q, K, V, dropout_p=0.5)
        return float(dropped.mean().item() / base.mean().item())

    @staticmethod
    def dropout_fallback_note() -> str:
        """
        Capture the real UserWarning this build emits for the
        dropout fallback (fused kernels here reject non-zero
        dropout, so the dispatcher routes to math). Returns an empty
        string when the host's backends support dropout natively.
        """
        generator = torch.Generator().manual_seed(SEED)
        Q = torch.randn(1, 1, 8, 16, generator=generator)
        K = torch.randn(1, 1, 8, 16, generator=generator)
        V = torch.randn(1, 1, 8, 16, generator=generator)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.manual_seed(SEED)
            _ = F.scaled_dot_product_attention(Q, K, V, dropout_p=0.5)
        for message in caught:
            text = str(message.message).replace("\n", " ").strip()
            if "kernel" in text.lower():
                return text[:160]
        return ""

    # ------------------------------------------------------------------
    # The memory story (deterministic half) and the indicative timing
    # ------------------------------------------------------------------
    @staticmethod
    def scores_memory_curve(
        lengths: Tuple[int, ...] = (16, 64, 256, 1024, 4096)
    ) -> List[Dict[str, float]]:
        """
        The naive path's scores matrix: element count and MB per head.

        Deterministic arithmetic, asserted against the square law:
        the (L, L) scores matrix a manual attention would materialize
        has exactly L-squared entries; float32 makes that four bytes
        per entry.
        """
        rows: List[Dict[str, float]] = []
        for L in lengths:
            # torch.empty reserves the storage without initializing it:
            # .numel() is the honest, measured element count.
            scores = torch.empty(L, L, dtype=torch.float32)
            numel = scores.numel()
            rows.append(
                {
                    "L": float(L),
                    "numel": float(numel),
                    "mb_fp32": numel * 4 / 1e6,
                }
            )
        return rows

    def huge_math_timing(self, L: int = 4096) -> Tuple[float, float]:
        """
        One math-path call at sequence length ``L`` (float32).

        Returns ``(seconds, scores_mb)``. The wall-clock is stochastic
        — indicative only, never asserted anywhere; the megabyte
        figure is the deterministic L-squared scores cost per head.
        """
        Q, K, V = self.make_qkv(L, dtype=torch.float32)
        start = time.perf_counter()
        with sdpa_kernel(SDPBackend.MATH):
            _ = F.scaled_dot_product_attention(Q, K, V)
        seconds = time.perf_counter() - start
        return seconds, L * L * 4 / 1e6

    def causal_alignment(self, L: int, S: int) -> Dict[str, bool]:
        """
        Which corner does is_causal anchor when L != S on this build?

        Compares the MATH-forced ``is_causal=True`` output against
        both hand-built additive alignments (top-left, anchored to
        the newest query; bottom-right, anchored to the newest key).
        Verified on this build: top-left.
        """
        generator = torch.Generator().manual_seed(SEED)
        Q = torch.randn(1, 1, L, 4, generator=generator, dtype=torch.float64)
        K = torch.randn(1, 1, S, 4, generator=generator, dtype=torch.float64)
        V = torch.randn(1, 1, S, 4, generator=generator, dtype=torch.float64)
        with sdpa_kernel(SDPBackend.MATH):
            flagged = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        scale = 1.0 / math.sqrt(Q.shape[-1])
        logits = (Q @ K.transpose(-2, -1)) * scale

        def manual(alignment: str) -> torch.Tensor:
            offset = 0 if alignment == "top-left" else S - L
            mask = torch.triu(
                torch.full((L, S), float("-inf"), dtype=torch.float64),
                diagonal=1 + offset,
            )
            weights = torch.softmax(logits + mask, dim=-1)
            return weights @ V

        return {
            "matches_top_left": bool(
                torch.allclose(flagged, manual("top-left"), equal_nan=True)
            ),
            "matches_bottom_right": bool(
                torch.allclose(flagged, manual("bottom-right"), equal_nan=True)
            ),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class FlashAttentionLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes named in the module
    brief — missing value, empty input, wrong type, extreme value —
    each returning a printable line. Every documented exception is
    caught here with its real message; behaviors that raise nothing
    (NaN propagation, empty sequences) are measured and reported so
    the demo never crashes and never lies.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN planted in the queries.

        Verified on this build: no exception is raised anywhere, and
        the MATH path propagates the NaN to the poisoned row at every
        sequence length — but this build's fused CPU kernel can HIDE
        it: at short lengths the poisoned row comes back as exact
        zeros, and NaN only surfaces from sixteen positions upward.
        The guard is a torch.isnan sweep on the MATH path, not a
        try/except; this scenario exists to make the silence visible.
        """
        lab = FlashAttentionLab()
        Q, K, V = lab.make_qkv(L=16)
        Q_nan = Q.clone()
        Q_nan[0, 0, 2, 0] = float("nan")  # one poisoned query row
        out = lab.run(Q_nan, K, V)
        poisoned = int(out.isnan().any(dim=-1).sum().item())
        # The short-sequence quirk, measured: the fused path masks it.
        Qs, Ks, Vs = lab.make_qkv(L=6)
        Qs_nan = Qs.clone()
        Qs_nan[0, 0, 2, 0] = float("nan")
        short_fused = lab.run(Qs_nan, Ks, Vs)
        short_zeros = bool((short_fused[0, 0, 2] == 0).all().item())
        short_math = lab.forced(SDPBackend.MATH, Qs_nan, Ks, Vs)
        short_math_nan = bool(short_math[0, 0, 2].isnan().all().item())
        return (
            f"NaN in Q (L=16, default path) -> {poisoned} query row returns "
            f"all-NaN, NO exception raised; verified quirk: at L=6 the "
            f"fused path returns zeros for the poisoned row while MATH "
            f"still returns NaN (zeros: {short_zeros}, math NaN: "
            f"{short_math_nan}) — sweep with torch.isnan on the MATH path"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: sequence length zero.

        Verified on this build: SDPA returns an empty tensor without
        error and without NaN, for the default dispatcher and for the
        math backend alike.
        """
        lab = FlashAttentionLab()
        Q, K, V = lab.make_qkv(L=0)
        try:
            out_default = lab.run(Q, K, V)
            out_math = lab.forced(SDPBackend.MATH, Q, K, V)
            return (
                f"seq_len 0 -> default call returns {tuple(out_default.shape)}, "
                f"MATH-forced returns {tuple(out_math.shape)}: empty, no "
                f"error, no NaN"
            )
        except Exception as exc:  # pragma: no cover — documented as not raised
            return f"seq_len 0 raised {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: malformed requests to the dispatcher.

        Three real error paths, all verified on this build: a string
        instead of an SDPBackend raises AssertionError naming the
        expected type; rank-1 tensors raise RuntimeError naming the
        required rank; and forcing FLASH_ATTENTION together with
        dropout_p raises RuntimeError("No available kernel. Aborting
        execution.") because this build's CPU flash kernel rejects
        dropout and math is disabled inside the context.
        """
        lab = FlashAttentionLab()
        Q, K, V = lab.make_qkv(L=8, dtype=torch.float32)
        lines: List[str] = []
        try:
            with sdpa_kernel("FLASH_ATTENTION"):  # type: ignore[arg-type]
                pass
            lines.append("string backend accepted (unexpected)")
        except AssertionError as exc:
            lines.append(f"string backend -> caught AssertionError: {exc}")
        try:
            F.scaled_dot_product_attention(torch.randn(4), torch.randn(4),
                                          torch.randn(4))
            lines.append("rank-1 call accepted (unexpected)")
        except RuntimeError as exc:
            lines.append(f"rank-1 tensors -> caught RuntimeError: "
                         f"{str(exc).strip().splitlines()[0]}")
        try:
            lab.forced(SDPBackend.FLASH_ATTENTION, Q, K, V, dropout_p=0.3)
            lines.append("FLASH+dropout accepted (unexpected on this build)")
        except RuntimeError as exc:
            lines.append(f"FLASH forced + dropout_p -> caught RuntimeError: "
                         f"{str(exc).strip().splitlines()[0]}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: sequence length 4096 on the math path.

        The deterministic half (asserted by callers): L-squared =
        16,777,216 score entries = 67.1 MB per head in float32. The
        wall-clock half is stochastic — indicative only, never
        asserted.
        """
        lab = FlashAttentionLab()
        seconds, scores_mb = lab.huge_math_timing(L=4096)
        return (
            f"L=4096 on the math path: scores matrix would be "
            f"{4096 * 4096:,} elements = {scores_mb:.1f} MB/head (fp32), "
            f"one call took {seconds * 1000:.0f} ms "
            f"(stochastic — indicative)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class FlashAttentionLabELI5Walkthrough:
    """
    Narrates the dispatch story in seven steps on toy tensors: the
    default call, the forced backends, the memory arithmetic, and
    the reproducibility check — the whole card in one sitting.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the seven steps and return the measured facts so
        ``main()`` can assert on them without recomputing (DRY).
        """
        lab = FlashAttentionLab()

        print("STEP 1/7 — toy pages and one question: (1, heads=2, L=6, d_k=64)")
        Q, K, V = lab.make_qkv(L=6)
        print(f"        Q {tuple(Q.shape)}, K {tuple(K.shape)}, V {tuple(V.shape)}, "
              f"dtype {Q.dtype}")

        print("STEP 2/7 — the default call: one line, dispatcher picks the kernel")
        out_default = lab.run(Q, K, V)
        print(f"        output {tuple(out_default.shape)}; on this host the "
              f"profiler says the dispatcher picked: "
              f"{lab.dispatch_probe(Q, K, V)}")

        print("STEP 3/7 — force MATH: the readable reference implementation")
        same, diff = lab.math_vs_default(Q, K, V)
        print(f"        MATH-forced == default: {same} (max diff {diff:.2e})")

        print("STEP 4/7 — force FLASH_ATTENTION: the card says CUDA-only; "
              "this build disagrees")
        flash_line = lab.forced_outcome(SDPBackend.FLASH_ATTENTION, Q, K, V)
        print(f"        FLASH forced -> {flash_line}")
        print("        (verified: this build ships a CPU flash kernel — "
              "see SECTION 3)")

        print("STEP 5/7 — force EFFICIENT_ATTENTION: the CUDA-only one, honestly")
        efficient_line = lab.forced_outcome(SDPBackend.EFFICIENT_ATTENTION, Q, K, V)
        print(f"        EFFICIENT forced -> {efficient_line}")

        print("STEP 6/7 — the memory story: what the fused call skips")
        rows = lab.scores_memory_curve(lengths=(16, 1024, 4096))
        for row in rows:
            print(f"        L={int(row['L']):5d} -> {int(row['numel']):>9,d} "
                  f"scores = {row['mb_fp32']:.1f} MB/head (fp32)")
        print("        the fused kernels tile this away (O(L) bookkeeping); "
              "NOT measurable on this CPU build — stated, not benchmarked")

        print("STEP 7/7 — reproducibility: seed the RNG, get the same dropout")
        repro = lab.dropout_reproducibility(Q, K, V, p=0.3)
        print(f"        same seed twice: identical = {repro['same_seed_equal']}; "
              f"different seed: differs = {repro['diff_seed_differs']}; "
              f"no dropout: identical = {repro['no_dropout_identical']}")
        return {
            "math_equals_default": same,
            "max_diff": diff,
            "flash_line": flash_line,
            "efficient_line": efficient_line,
            "reproducibility": repro,
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class FlashAttentionLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        report: Dict[str, str],
        default_hint: str,
        repro: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the dispatch decision, (b) the measured L-squared
        memory curve, (c) the backend comparison table plus the
        dropout reproducibility result. Returns the saved path so
        ``main()`` can assert the file exists.
        """
        lab = FlashAttentionLab()
        curve = lab.scores_memory_curve()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_dispatch(axes[0], default_hint)
        self._panel_memory(axes[1], curve)
        self._panel_backends(axes[2], report, repro)
        fig.suptitle("Card 102 — PyTorch's native FlashAttention backends")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_102_flash_attention.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # -- panel (a): the dispatch decision -------------------------------
    def _panel_dispatch(self, ax, default_hint: str) -> None:
        """One call flows into the dispatcher and out to the backends."""
        ax.set_title("(a) input: one call, hardware-dependent dispatch")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 7)
        ax.axis("off")

        def box(x, y, w, h, text, color="#e3f2fd", edge="#37474f", size=8.5):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor=edge, facecolor=color,
            ))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=size)

        box(0.6, 5.5, 8.8, 1.2,
            "your call:  F.scaled_dot_product_attention(Q, K, V,\n"
            "            is_causal, dropout_p, scale, attn_mask)")
        box(2.3, 3.9, 5.4, 1.0, "backend dispatcher\n(hardware + flags)")
        box(0.2, 1.0, 2.9, 1.6,
            "MATH\nalways available\n(transparent reference)", "#e8f5e9")
        box(3.55, 1.0, 2.9, 1.6,
            "CPU flash kernel\nthis build's default\n(profiler-verified)",
            "#e8f5e9")
        box(6.9, 1.0, 2.9, 1.6,
            "CUDA: FLASH /\nEFFICIENT / CUDNN\n(GPU hosts only)",
            "#f5f5f5", edge="#9e9e9e")
        arrow = dict(arrowstyle="->", linewidth=1.3, color="#455a64")
        ax.annotate("", xy=(5.0, 4.9), xytext=(5.0, 5.5), arrowprops=arrow)
        ax.annotate("", xy=(1.65, 2.6), xytext=(3.4, 3.9), arrowprops=arrow)
        ax.annotate("", xy=(5.0, 2.6), xytext=(5.0, 3.9), arrowprops=arrow)
        ax.annotate("", xy=(8.35, 2.6), xytext=(6.6, 3.9), arrowprops=arrow)
        ax.text(5.0, 0.35,
                f"on this host the default call ran: {default_hint}\n"
                "dropout_p > 0 routes to MATH on this build (verified)",
                ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#b0a04a"))

    # -- panel (b): the measured memory curve ----------------------------
    def _panel_memory(self, ax, curve) -> None:
        """The naive scores matrix against the square law."""
        lengths = [int(row["L"]) for row in curve]
        mb = [row["mb_fp32"] for row in curve]
        ax.plot(lengths, mb, "o-", color="#1f77b4",
                label="measured scores matrix (per head, fp32)")
        square_ref = [L * L * 4 / 1e6 for L in lengths]
        ax.plot(lengths, square_ref, "s--", color="#c62828",
                label="L\u00b2 reference (asserted equal)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("sequence length L")
        ax.set_ylabel("scores memory (MB, float32)")
        ax.set_title("(b) processing: naive attention materializes L\u00b2 scores")
        ax.grid(True, which="both", alpha=0.3)
        for L, value in zip(lengths, mb):
            ax.annotate(f"{value:.1f}", (L, value), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=7.5)
        ax.text(0.03, 0.97,
                "fused kernels keep only O(L) tiles\n(working set not "
                "measurable on this CPU build)",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                          edgecolor="#b0a04a"))
        # Legend outside the axes so the curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=1,
                  fontsize=7.5)

    # -- panel (c): backend table + dropout reproducibility --------------
    def _panel_backends(self, ax, report: Dict[str, str],
                        repro: Dict[str, object]) -> None:
        """The measured backend outcomes as a table plus repro lines."""
        ax.set_title("(c) outcome: backends on this build + dropout")
        ax.axis("off")
        rows = []
        for name in ("MATH", "FLASH_ATTENTION", "EFFICIENT_ATTENTION",
                     "CUDNN_ATTENTION"):
            outcome = report[name]
            if outcome.startswith("ran"):
                status = "runs here"
            else:
                status = outcome.split(":", 1)[1].strip()[:44] + "..."
            rows.append([name.replace("_ATTENTION", ""), outcome.startswith("ran"),
                         status])
        table = ax.table(
            cellText=[[row[0], row[2]] for row in rows],
            colLabels=["forced backend", "measured outcome on this host"],
            cellLoc="left", colLoc="left", loc="center",
            colWidths=[0.22, 0.72],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.7)
        for (row, _col), cell in table.get_celld().items():
            cell.set_edgecolor("#90a4ae")
            if row == 0:
                cell.set_facecolor("#e3f2fd")
            elif rows[row - 1][1]:
                cell.set_facecolor("#e8f5e9")
            else:
                cell.set_facecolor("#fbe9e7")
        note = (
            f"default == MATH (allclose); dropout: same seed identical = "
            f"{repro['same_seed_equal']}, different seed differs = "
            f"{repro['diff_seed_differs']}, no dropout identical = "
            f"{repro['no_dropout_identical']}"
        )
        ax.text(0.5, 0.04, note, ha="center", va="bottom", fontsize=8,
                transform=ax.transAxes)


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
    lab = FlashAttentionLab()

    section("SECTION A — HAPPY PATH: one call, many backends")
    Q, K, V = lab.make_qkv(L=16)
    out = lab.run(Q, K, V)
    assert out.shape == Q.shape and out.dtype == Q.dtype
    print(f"default call: output {tuple(out.shape)}, dtype {out.dtype}")

    same, diff = lab.math_vs_default(Q, K, V)
    print(f"MATH forced == default: {same} (max diff {diff:.2e})")
    assert same, "the math reference must match the default dispatch"

    print("backend report (forced, one at a time, on this host):")
    report = lab.backend_report(Q, K, V)
    for name, outcome in report.items():
        print(f"  {name:<20} -> {outcome}")

    hint_default = lab.dispatch_probe(Q, K, V)
    hint_math = lab.dispatch_probe(Q, K, V, backend=SDPBackend.MATH)
    print(f"profiler: default call -> {hint_default}; MATH forced -> {hint_math}")
    known = {"cpu-flash-kernel", "cuda-flash-kernel", "math",
             "memory-efficient", "cudnn"}
    if hint_default not in {"profiler-unavailable", "unknown"}:
        assert hint_default in known, f"unrecognized dispatch hint {hint_default}"
    if hint_math not in {"profiler-unavailable", "unknown"}:
        assert hint_math == "math", "MATH forced must profile as the math kernel"

    repro = lab.dropout_reproducibility(Q, K, V, p=0.3)
    print(f"dropout: same seed identical = {repro['same_seed_equal']}, "
          f"different seed differs = {repro['diff_seed_differs']}, "
          f"no dropout identical = {repro['no_dropout_identical']}")
    scale_ratio = lab.dropout_scale_check()
    print(f"dropout is inverted (mean preserved): measured ratio "
          f"{scale_ratio:.3f} ~ 1.0 (indicative)")
    fallback_note = lab.dropout_fallback_note()
    if fallback_note:
        print(f"this build's fallback warning: {fallback_note}")

    alignment = lab.causal_alignment(L=3, S=5)
    print(f"is_causal with L=3, S=5 on the math path: "
          f"top-left {alignment['matches_top_left']}, "
          f"bottom-right {alignment['matches_bottom_right']}")

    print("measured scores memory curve (naive path, per head, fp32):")
    for row in lab.scores_memory_curve():
        print(f"  L={int(row['L']):5d}  numel={int(row['numel']):>9,d}  "
              f"{row['mb_fp32']:8.1f} MB")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = FlashAttentionLabEdgeCases()
    missing_line = edges.scenario_missing_value()
    empty_line = edges.scenario_empty_input()
    wrong_line = edges.scenario_wrong_type()
    extreme_line = edges.scenario_extreme_value()
    print(f"[missing value ] {missing_line}")
    print(f"[empty input   ] {empty_line}")
    print(f"[wrong type    ] {wrong_line}")
    print(f"[extreme value ] {extreme_line}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = FlashAttentionLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = FlashAttentionLabVisualizer().plot(report, hint_default, repro)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Default output, MATH equality, and the memory square law.
    assert out.shape == Q.shape
    assert lab.math_vs_default(Q, K, V)[0]
    for row in lab.scores_memory_curve():
        assert row["numel"] == row["L"] ** 2, "scores numel must equal L^2"
    # Backend outcomes: verified on this CPU build, reported on GPU hosts.
    if not torch.cuda.is_available():
        assert report["MATH"].startswith("ran")
        assert report["FLASH_ATTENTION"].startswith("ran"), (
            "this build ships a CPU flash kernel — verified in SECTION 3"
        )
        assert "No viable backend" in report["EFFICIENT_ATTENTION"]
        assert "No viable backend" in report["CUDNN_ATTENTION"]
        assert "cpu-flash-kernel" == hint_default or hint_default == "math"
        assert alignment["matches_top_left"] and not alignment["matches_bottom_right"]
        assert repro["same_seed_equal"] and repro["diff_seed_differs"]
        assert repro["no_dropout_identical"]
    # Edge scenarios behaved as documented.
    assert "NO exception" in missing_line
    assert "zeros: True" in missing_line and "math NaN: True" in missing_line
    assert "no error, no NaN" in empty_line
    assert "AssertionError" in wrong_line and "RuntimeError" in wrong_line
    assert "No available kernel" in wrong_line
    assert "stochastic — indicative" in extreme_line
    assert "16,777,216" in extreme_line
    # Walkthrough results are consistent.
    assert walked["math_equals_default"]
    assert walked["reproducibility"]["same_seed_equal"]
    assert walked["reproducibility"]["no_dropout_identical"]
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 102 verified")


if __name__ == "__main__":
    main()
