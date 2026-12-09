"""
====================================================================
 Module Card 107 — Implementing RMSNorm and SwiGLU activation
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

RMSNorm is a volume knob: it turns every token's vector up or down so
its loudness (root-mean-square) lands at a target level, but it never
changes the pitch (the mean stays where it was — unlike LayerNorm,
card 76, which re-centers first). SwiGLU is a smart gate: the same
input is sent through two corridors, one corridor's signal is squashed
by SiLU — x times sigmoid(x), card 57's smooth cousin of ReLU — and
the two are multiplied, so the gate can silence unhelpful parts
before everything is mixed back down by a final matrix. A modern
Llama-style block is exactly this pair: RMSNorm where the classic
block had LayerNorm, and SwiGLU where it had a GELU feed-forward
network. This module builds both from first principles, proves the
arithmetic against torch's own F.rms_norm and F.silu on this build,
and shows the honest boundaries: what eps really does at tiny and
zero inputs, what the gate does when it slams shut, and what the
extra parameter matrix costs.

SECTION 2 — USE CASES

2.1 Building Llama-style LLMs

Llama, Mistral, Gemma and most open-weight large language models
share a recipe: pre-norm blocks whose normalization is RMSNorm and
whose feed-forward network is a SwiGLU — the exact pair this card
implements. RMSNorm normalizes each token's vector by its
root-mean-square only: y = x / sqrt(mean(x^2) + eps) * weight, with
no mean subtraction and no bias term, which removes a reduction and
an addition from every layer and every training step. SwiGLU
replaces the classic two-matrix FFN with three: SwiGLU(x) =
SiLU(x @ W_g) ⊙ (x @ W_v), then a down-projection W_out — the gate
path (W_g through SiLU, card 57's activation family) learns to
silence unhelpful hidden dimensions while the value path carries the
content. This module builds both exactly as those codebases do: no
bias on the projections, eps around 1e-6, weights drawn
deterministically for the demos. The verification story matters for
anyone porting weights: the manual RMSNorm here is asserted allclose
against torch's own F.rms_norm on this build (agreement exact, max
diff 0.0, when the eps matches), so a from-scratch port can be
trusted entry by entry. The module also demonstrates the structural
facts an implementer must know cold: shape preservation — (batch,
seq, d_model) in and out for both modules — and the fact that
RMSNorm, unlike LayerNorm, leaves the output's mean untouched: it
scales, never re-centers, which is why pre-norm blocks place it
before the residual add.

2.2 Optimizing Transformer FFN throughput

The card's benchmark list is honest about what modern blocks
optimize: training throughput in tokens per second and FLOPs per
token, alongside downstream perplexity. RMSNorm's pitch is
arithmetic: LayerNorm (card 76) computes a mean AND a variance per
token before normalizing; RMSNorm computes one reduction — the mean
of squares — and is done. At the scale of a seventy-billion-parameter
model, removing one reduction pass and its memory traffic from every
normalization in every layer, times billions of tokens, is a
measurable win in both compute and bandwidth; the card's pros list
states it plainly: faster than LayerNorm, no mean. This module
demonstrates the mechanism rather than the marketing: the manual
implementation is literally one rsqrt, one multiply, one scale —
asserted equal to torch's F.rms_norm — while a LayerNorm twin is
built beside it for contrast, showing that the RMS path never
touches the mean. For the FFN half, throughput shows up as matrix
shape: SwiGLU's three projections (W_g, W_v, W_out) are three matmuls
instead of the plain block's two, which is why any throughput table
needs the 2/3 hidden-width compensation rule — the subject of its
own use case — to compare like with like. The wall-clock angle is
deliberately out of scope here: timing numbers are hardware-specific
and stochastic, so this module asserts deterministic arithmetic and
leaves benchmarking to real runs on real hardware, the same
discipline the profiling card (card 50) teaches for measurements
that have to survive review.

2.3 Replacing LayerNorm + GeLU with modern equivalents

The most common migration in modern model code is swapping a
classic block — LayerNorm (card 76) before, GELU (card 57) inside the
FFN — for its modern pair, RMSNorm and SwiGLU. The swap is
line-for-line, but each half changes behavior in a way this module
pins down with numbers. Normalization: LayerNorm re-centers (output
mean zero) and re-scales (unit variance); RMSNorm only re-scales to
unit root-mean-square and leaves the mean where it was — measured
here on the same input row: LayerNorm's output mean is 0.0 to float
precision, while RMSNorm's output keeps its input's mean. Feed-
forward: the plain block is GELU(x @ W_1) @ W_2, two matrices;
SwiGLU is SiLU(x @ W_g) ⊙ (x @ W_v) @ W_out, three — the gate
applies multiplicative silence rather than the softer, always-mostly-
positive shaping GELU applies. The SiLU-versus-GELU-versus-ReLU
curves are drawn side by side in the figure so the difference is
visible: SiLU passes a small negative lobe and saturates smoothly,
GELU hugs it closely but differs in the shoulder, ReLU hard-clips at
zero. What the swap buys, per the card's pros list, is perplexity at
matched compute (Shazeer's GLU-variants result) and a faster norm;
what it costs is the extra parameter matrix and a new hyperparameter
— the hidden width — which the next use case turns into arithmetic.
The module asserts both implementations against torch references
(F.rms_norm, F.silu) so the migrated code is verified, not just
re-typed.

2.4 Matching parameter budgets with the 2/3 hidden-dim rule

SwiGLU's third matrix is not free, and the standard fix is to shrink
the hidden width so the parameter count stays put. The arithmetic a
config needs: a plain GELU FFN of width H has d*H + H*d = 2*d*H
parameters; a SwiGLU FFN of width h has three matrices, 3*d*h.
Setting 3*d*h = 2*d*H gives h = 2H/3 — the "use two-thirds of the
usual hidden size" rule from the Llama lineage. Concretely, at
d_model = 96 with the classic 4x expansion (H = 384), the matched
SwiGLU width is 256, and both blocks have exactly 73,728 parameters —
an identity this module asserts. Rounding
matters in practice: 2/3 of 384 lands exactly on 256, but a width
like 100 under the same rule would need 266.67 hidden units, and real
configs round — usually to a hardware-friendly multiple — accepting a
small budget drift. This module turns the rule into a checker: it
computes plain and SwiGLU parameter counts for a configuration,
asserts the shape arithmetic behind the equality, and quantifies the
mismatch you get when you naively keep the same hidden width: fifty
percent more parameters, silently bought while "upgrading". Parameter
count is the budget proxy for memory and FLOPs per token, so a
config that accidentally enlarges the FFN by half has not upgraded
the block; it has paid more for a different one. The assertion set
makes the rule a checked invariant of the config, and the mismatch
a loud, printed number.

2.5 Numerical stability: eps and the fp32-upcast practice

The eps in RMSNorm's denominator — x / sqrt(mean(x^2) + eps) — looks
like a rounding detail and is load-bearing in two places. First, the
zero input: with eps = 0 a zero vector gives 0/0 and the layer returns
NaN; with eps = 1e-6 the denominator is sqrt(1e-6) = 1e-3 and the
output is a clean zero — demonstrated and asserted in this module,
for the manual path and torch's F.rms_norm alike. Second, the
tiny-input regime: the output's root-mean-square tracks |weight| only
while mean(x^2) dominates eps — measured here, inputs at scale 1e-2
and above normalize to RMS about 1.0 (0.994 at exactly 1e-2 with
eps 1e-6), while at scale 1e-3 the eps floor visibly damps the output
to about 0.70 — a soft boundary, not a cliff, and the module prints
the whole curve instead of asserting a false universal. The related
ecosystem practice: autocast users normalize in fp32. Half-precision
squares lose precision exactly where the mean of squares is computed,
so production Llama-style code casts the activation to float32 around
the rsqrt and casts back — stated here as the documented practice it
is, without a mixed-precision demo, because this build is CPU-only.
One version note, verified on this build: F.rms_norm's default eps is
not a constant 1e-5 — leaving eps unset selects the dtype's machine
epsilon (about 1.19e-7 for float32 here) — so portable code passes
eps explicitly, always. This module does, everywhere.

2.6 Verifying F.rms_norm availability across torch versions

RMSNorm only entered PyTorch in version 2.4 — nn.RMSNorm and the
functional F.rms_norm together — which means every codebase that
still supports older torch ships a manual fallback, and every claim
about "the torch version" needs a probe rather than a citation. This
module verifies the facts on THIS build (2.15.0+cpu): both
nn.RMSNorm and F.rms_norm exist, F.rms_norm's signature is (input,
normalized_shape, weight=None, eps=None), and the manual
implementation x * rsqrt(mean(x^2) + eps) * weight matches it exactly
— max abs diff 0.0 when the eps matches. The default-eps trap from
the previous use case is part of the same story: with eps unset the
functional call picks the dtype's machine epsilon, not 1e-5, so a
port that "felt equivalent" silently changes numerics. The
wrong-shape errors are version facts too, verified here: nn.RMSNorm
(16) fed a last dimension of 20 raises RuntimeError ("Given
normalized_shape=[16], expected input with shape [*16], but got input
with size[4, 20]"), and nn.Linear on a mismatched last dim raises its
own RuntimeError ("addmm: mat1 and mat2 shapes cannot be multiplied
..."). The defensive pattern this module models: check hasattr(F,
"rms_norm") once, compare against the manual path when it exists,
and catch shape errors broadly enough (RuntimeError, not a specific
message) to stay correct on hosts whose wording differs. The
exercise set makes the reader run the comparison; the module's own
self-checks assert the agreement every run.

2.7 Gated activation debugging: when the gate kills the signal

SwiGLU's gate is its superpower and its debugging trap. The function
is SiLU(x @ W_g) ⊙ (x @ W_v): whenever the gate pre-activation x @
W_g is strongly negative, SiLU saturates near zero and the product
goes to zero with it — that hidden dimension is switched off for that
token, no matter what the value path carries. This module
demonstrates the extremes with hand-built weights: a gate
pre-activation of -5 leaves about three percent of the signal
(SiLU(-5) is about -0.033), and -30 leaves about 3e-12 — asserted
below 1e-6, which is to say: dead. Used well, this is content-
dependent routing — the model learns which dimensions matter for
which tokens. Used badly, it is a silent killer: a learning rate or
initialization that pushes gate pre-activations strongly negative
can progressively switch hidden dimensions off, and the loss curve
shows a slow degrade with no error anywhere. The debugging
discipline the module models: measure the fraction of dead hidden
units — gate pre-activations below, say, -10 — alongside the loss,
and treat a rising dead fraction as a smoke alarm. The contrast with
the plain GELU FFN (card 57) explains why the trap is new: GELU
bottoms out at about -0.17 and never fully switches a dimension off,
so the two-matrix block cannot develop this particular failure mode.
The saturation demo here is deterministic — crafted weights, fixed
inputs — so every number in the narration reproduces exactly on every
run.

2.8 Grad-flow audits through gate and value paths

A SwiGLU block has two parallel input paths, and an audit question
follows immediately: does the gradient actually reach both? The
product structure makes the answer non-obvious. For the value path,
the gradient with respect to W_v flows through the elementwise
product directly. For the gate path the gradient carries an extra
factor — the SiLU derivative — which vanishes exactly where the gate
is saturated, so dead gates (the previous use case) are also dark
gates: weights upstream of a saturated gate receive almost no
learning signal. This module runs the audit concretely: a
deterministic forward pass, a backward pass, and hard assertions that
both W_g and W_v have non-None gradients with non-zero magnitude —
the failure being caught is real, since a wiring bug that detaches
one path (a stray .detach(), a wrong variable name) still trains,
still produces plausible loss curves, and quietly learns half a
block. The audit generalizes to the whole family: any gated
architecture — GLU variants, mixture-of-experts routers — multiplies
paths, and every multiplied path is a chance for gradient
starvation. The module prints both gradient magnitudes alongside the
forward numbers so the reader can see the asymmetry the saturation
demo predicts: a partially closed gate passes less gradient than an
open one, by design. For a full model the same audit scales up to a
one-liner over named_parameters; here it is spelled out step by
step because the habit, not the one-liner, is the deliverable.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. CPU-only, headless sandbox; no expected outcome below
  depends on a GPU, and every tensor stays on the host's default
  device.
- VERIFIED on this build: torch.nn.functional.rms_norm exists —
  signature (input, normalized_shape: list[int], weight=None,
  eps=None) — and torch.nn.RMSNorm exists. The manual implementation
  x * rsqrt(mean(x^2, dim=-1) + eps) * weight matches F.rms_norm
  EXACTLY (max abs diff 0.0) when the same eps is passed.
- VERIFIED version trap: F.rms_norm's default eps is the dtype's
  machine epsilon (about 1.19e-7 for float32 on this build), NOT
  1e-5 — this module always passes eps explicitly. The code guards
  with hasattr(F, "rms_norm") and falls back to the manual path, so
  it also runs on torch < 2.4 hosts.
- VERIFIED: zero input through RMSNorm gives a finite zero output
  (0/sqrt(0 + eps) = 0) for the manual path and F.rms_norm alike.
- VERIFIED scale behavior: with weight = ones and eps = 1e-6, input
  scales 1e-2, 1, 1e3, 1e8 all yield output RMS within 1 percent of
  1.0; scale 1e-3 yields about 0.70 and 1e-8 about 9e-6 — the eps
  floor, printed honestly and asserted only where it holds.
- VERIFIED: with d_model = 1, RMS = |x| exactly, so the output is
  sign(x) * weight to within the eps correction (measured magnitude
  0.9999999); the sign structure is reported honestly.
- VERIFIED: nn.RMSNorm(16) on input whose last dim is 20 raises
  RuntimeError "Given normalized_shape=[16], expected input with
  shape [*16], but got input with size[4, 20]"; nn.Linear on a wrong
  last dim raises RuntimeError "addmm: mat1 and mat2 shapes cannot be
  multiplied ...". Edge demos catch RuntimeError broadly.
- VERIFIED: empty (batch, 0, d_model) inputs pass through manual
  RMSNorm, F.rms_norm and the full SwiGLU unchanged in shape, with
  no error.
- VERIFIED: manual SiLU (x * sigmoid(x)) matches F.silu within
  5e-7 in float32 (asserted with atol 1e-6); SiLU(-30) is about
  -2.8e-12 — effectively zero, the gate-saturation floor.
- The fp32-upcast statement (autocast users normalize in fp32) is
  documented ecosystem practice, stated as such, not demonstrated —
  this host is CPU-only.
- The 2/3 hidden-dim rule requires the plain hidden width to be
  divisible by 3 (for the 4x classic expansion: d_model divisible
  by 3); the lab raises ValueError when the matched width is not an
  integer, and the demos use d_model = 96 (H = 384, h = 256).
- matplotlib uses the non-interactive Agg backend; figures are
  files, never displayed.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is "a
  tensor of shape (batch, seq, d_model)". All inputs are synthetic,
  self-generated (CC0 — no license restrictions) and fully specified
  by the code in this file: activation batches from torch.randn with
  a torch.Generator seeded with the fixed SEED = 42, plus hand-crafted
  weights (identity-based matrices for the gate-saturation demo,
  seeded random matrices elsewhere). No dataset name, URL, or license
  is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (F.silu, F.gelu,
  F.layer_norm, and F.rms_norm when the build has it, 2.4+); the
  manual paths keep everything runnable on older torch as well.
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the RMS reduction and the SiLU gate exist exactly once each,
  and every demo — walkthrough, figure, exercises — reuses the same
  methods rather than re-deriving formulas.
- Dataclasses: RMSNormSwiGLULab is a @dataclass so a configuration
  is trivially constructible, inspectable, and comparable; the edge
  and exercise classes follow suit.
- Single responsibility: computing (Section A), demonstrating
  failures (Section B), teaching (Section C), and plotting (Section
  D) never share a method.
- Fail fast with actionable messages: the constructor validates
  types, positivity and eps before any tensor exists; rms_norm checks
  the last dimension, swiglu checks rank and width before any matmul,
  and matched_ffn_width refuses non-integer matched widths.
- Reproducibility: every random tensor uses a torch.Generator seeded
  from SEED; the saturation demo uses hand-built weights so its
  numbers are exactly reproducible on every machine.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): rms_norm preserves shape (2, 5, 16) and
  matches F.rms_norm exactly (max diff 0.0 with matched eps); the
  LayerNorm twin centers its output while RMSNorm does not (measured
  mean gap ~0.0 vs ~0.6); zero input returns a finite zero; the
  scale sweep yields output RMS within 1 percent of 1.0 at scales
  1e-2..1e8 with the eps floor printed at 1e-3 and 1e-8; d_model=1
  yields sign(x) * weight; manual SiLU matches F.silu within 1e-6;
  swiglu preserves (batch, seq, d_model); the saturation demo shows
  SiLU(-5) ~ -0.033 and |out| < 1e-6 at pre-activation -30; both
  W_g and W_v receive non-zero gradients; the parameter story gives
  plain 2*96*384 = 73728 == SwiGLU 3*96*256 = 73728.
- Edge cases (Section B): seven printed lines — missing value
  (d_model=None -> TypeError), empty input ((2, 0, 16) legal through
  everything), wrong type (x as a nested list -> TypeError), extreme
  value (1e8-scale input: output RMS ~ 1, bounded by the weight
  scale), wrong rank (lab ValueError; nn.RMSNorm RuntimeError with
  the exact verified message; nn.Linear RuntimeError), single dim
  (d=1 -> sign(x)*w), zero vector (0/sqrt(0+eps) = 0, finite).
- ELI5 walkthrough: eight "STEP k/8" lines narrate the volume-knob
  and smart-gate metaphors on a (2, 4, 8) toy batch.
- Figure: figures/fig_card_107_rmsnorm_swiglu.png exists, non-blank,
  with (a) RMSNorm vs LayerNorm side by side, (b) the SwiGLU gate
  path drawn, (c) the SiLU/GELU/ReLU curves plus the 3-matrix
  parameter table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — RMSNorm prover: assert the manual formula matches
F.rms_norm allclose across shapes and weights, and that a zero input
produces a finite zero. Hint: torch.allclose(manual, F.rms_norm(x,
(d,), weight=w, eps=eps), atol=1e-6) — pass eps explicitly (the
default is the machine epsilon on this build, verified).

Exercise 2 — SwiGLU prover: assert manual SiLU matches F.silu, and
that a strongly negative gate pre-activation zeroes the output.
Hint: silu = z * torch.sigmoid(z); build W_g = -30 * eye so the
pre-activation is -30, then assert out.abs().max() < 1e-6.

Exercise 3 — Param prover: assert the 2/3 rule makes the SwiGLU FFN
match the plain GELU FFN's parameter count, and that the naive
same-width port does not. Hint: plain = 2*d*H, swiglu = 3*d*h with
h = 2*H//3; check 2*96*384 == 3*96*256 == 73728.

SECTION 9 — HOW TO RUN

    python card_107_rmsnorm_swiglu_module.py

Saves figure figures/fig_card_107_rmsnorm_swiglu.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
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
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: identical activations and weights every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class RMSNormSwiGLULab:
    """
    RMSNorm and SwiGLU, built from first principles.

    The volume knob and the smart gate: RMSNorm rescales each token's
    vector to unit root-mean-square — no mean subtraction, no bias,
    the direct contrast with LayerNorm (card 76) — and SwiGLU runs the
    input through a gated pair of projections before mixing it back:

        RMSNorm(x)  = x / sqrt(mean(x^2, dim=-1) + eps) * weight
        SiLU(z)     = z * sigmoid(z)
        SwiGLU(x)   = ( SiLU(x @ W_g) ⊙ (x @ W_v) ) @ W_out

    Attributes
    ----------
    d_model : int
        Model width; the last dimension of the input.
    hidden : int
        Hidden width of the SwiGLU FFN (see matched_ffn_width for the
        budget-matching choice).
    eps : float
        The denominator floor; guards the zero input and damps tiny
        inputs (documented honestly in the scale demo).
    seed : int
        Seed for the local weight generator — never global RNG state.
    """

    d_model: int = 16
    hidden: int = 32
    eps: float = 1e-6
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        # bool is a subclass of int, so exclude it explicitly: True is a
        # bug here, not a width or an epsilon.
        if isinstance(self.d_model, bool) or not isinstance(self.d_model, int):
            raise TypeError(
                f"d_model must be int, got {type(self.d_model).__name__}"
            )
        if isinstance(self.hidden, bool) or not isinstance(self.hidden, int):
            raise TypeError(
                f"hidden must be int, got {type(self.hidden).__name__}"
            )
        if isinstance(self.eps, bool) or not isinstance(self.eps, (int, float)):
            raise TypeError(
                f"eps must be int or float, got {type(self.eps).__name__}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.hidden < 1:
            raise ValueError(f"hidden must be >= 1, got {self.hidden}")
        if not 0.0 < float(self.eps) < 1.0:
            raise ValueError(
                f"eps must lie in (0, 1) — 0 returns NaN on zero inputs, "
                f"got {self.eps}"
            )

    # ------------------------------------------------------------------
    # RMSNorm — the volume knob
    # ------------------------------------------------------------------
    def _validate_last_dim(self, tensor: object, name: str) -> None:
        """Check tensor type, floating dtype, and last dim == d_model."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if not tensor.is_floating_point():
            raise TypeError(
                f"{name} must be a floating-point tensor, got dtype {tensor.dtype}"
            )
        if tensor.shape[-1] != self.d_model:
            raise ValueError(
                f"{name}'s last dimension must equal d_model={self.d_model}, "
                f"got {tensor.shape[-1]} (shape {tuple(tensor.shape)})"
            )

    def rms_norm(
        self, x: torch.Tensor, weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Manual RMSNorm: one reduction, no mean, no bias.

        Works on any rank whose last dimension is d_model, mirroring
        torch's own semantics; the output keeps the input's shape and,
        unlike LayerNorm, its mean.
        """
        self._validate_last_dim(x, "x")
        if weight is not None and tuple(weight.shape) != (self.d_model,):
            raise ValueError(
                f"weight must have shape ({self.d_model},), got "
                f"{tuple(weight.shape)}"
            )
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if weight is None:
            return x * scale
        return x * scale * weight

    def torch_rms_norm(
        self, x: torch.Tensor, weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, bool]:
        """
        torch's own F.rms_norm, with a manual fallback.

        VERIFIED on this build: F.rms_norm exists (torch 2.4+) and
        matches the manual path exactly when eps is passed explicitly.
        Returns (output, used_reference) so callers can report which
        path answered.
        """
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.d_model,), weight=weight, eps=self.eps), True
        return self.rms_norm(x, weight), False

    def layernorm_twin(
        self, x: torch.Tensor, weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        The LayerNorm contrast (card 76): same scale, but re-centered.

        (x - mean) / sqrt(var + eps) * weight — built here only to
        show what RMSNorm deliberately leaves out.
        """
        self._validate_last_dim(x, "x")
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        if weight is None:
            return (x - mean) * torch.rsqrt(var + self.eps)
        return (x - mean) * torch.rsqrt(var + self.eps) * weight

    # ------------------------------------------------------------------
    # SiLU and SwiGLU — the smart gate
    # ------------------------------------------------------------------
    def silu(self, z: torch.Tensor) -> torch.Tensor:
        """Manual SiLU: z * sigmoid(z) — card 57's smooth ReLU cousin."""
        if not isinstance(z, torch.Tensor):
            raise TypeError(
                f"z must be a torch.Tensor, got {type(z).__name__}"
            )
        return z * torch.sigmoid(z)

    def make_ffn_weights(
        self, hidden: Optional[int] = None, requires_grad: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        SwiGLU's three matrices: W_g, W_v (d, h) and W_out (h, d).

        No biases — the Llama convention the card's guide states.
        Scaled by 1/sqrt(d_model) so activations stay well-behaved.
        """
        width = self.hidden if hidden is None else hidden
        if isinstance(width, bool) or not isinstance(width, int):
            raise TypeError(f"hidden must be int, got {type(width).__name__}")
        if width < 1:
            raise ValueError(f"hidden must be >= 1, got {width}")
        generator = torch.Generator().manual_seed(self.seed)
        scale = 1.0 / math.sqrt(self.d_model)
        weights = {
            "W_g": torch.randn((self.d_model, width), generator=generator),
            "W_v": torch.randn((self.d_model, width), generator=generator),
            "W_out": torch.randn((width, self.d_model), generator=generator),
        }
        if requires_grad:
            return {name: tensor.requires_grad_(True)
                    for name, tensor in weights.items()}
        return {name: tensor * scale for name, tensor in weights.items()}

    def _validate_ffn_input(self, tensor: object, name: str) -> None:
        """The FFN contract: exactly (batch, seq, d_model), floating."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.dim() != 3:
            raise ValueError(
                f"{name} must have shape (batch, seq, d_model={self.d_model}); "
                f"got {tuple(tensor.shape)} (rank {tensor.dim()})"
            )
        if tensor.shape[-1] != self.d_model:
            raise ValueError(
                f"{name}'s last dimension must equal d_model={self.d_model}, "
                f"got {tensor.shape[-1]}"
            )
        if not tensor.is_floating_point():
            raise TypeError(
                f"{name} must be a floating-point tensor, got dtype {tensor.dtype}"
            )

    def swiglu(
        self, x: torch.Tensor, weights: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        The gated FFN: SiLU(x @ W_g) ⊙ (x @ W_v), then W_out.

        Shape contract: (batch, seq, d_model) in, (batch, seq,
        d_model) out — three matrices where the plain GELU block
        needs two.
        """
        self._validate_ffn_input(x, "x")
        w = weights if weights is not None else self.make_ffn_weights()
        gate = self.silu(x @ w["W_g"])  # the gate can silence dimensions
        value = x @ w["W_v"]            # the content path
        return (gate * value) @ w["W_out"]

    def gelu_mlp(
        self, x: torch.Tensor, weights: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        """
        The plain two-matrix block for comparison (cards 56/57):
        GELU(x @ W_1) @ W_2 — no gate, no third matrix.
        """
        self._validate_ffn_input(x, "x")
        if weights is None:
            generator = torch.Generator().manual_seed(self.seed)
            scale = 1.0 / math.sqrt(self.d_model)
            weights = {
                "W_1": torch.randn(
                    (self.d_model, 4 * self.d_model), generator=generator
                ) * scale,
                "W_2": torch.randn(
                    (4 * self.d_model, self.d_model), generator=generator
                ) * scale,
            }
        return F.gelu(x @ weights["W_1"]) @ weights["W_2"]

    # ------------------------------------------------------------------
    # The parameter story
    # ------------------------------------------------------------------
    @staticmethod
    def matched_ffn_width(d_model: int, plain_multiple: int = 4) -> Tuple[int, int]:
        """
        The 2/3 rule: the SwiGLU width that matches the plain FFN's
        parameter count. plain 2*d*H params == swiglu 3*d*h -> h = 2H/3.
        """
        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError(f"d_model must be int, got {type(d_model).__name__}")
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        plain_hidden = plain_multiple * d_model
        if (2 * plain_hidden) % 3 != 0:
            raise ValueError(
                f"the 2/3 rule needs plain_hidden={plain_hidden} divisible "
                f"by 3 (d_model={d_model} x {plain_multiple}); pick a "
                f"d_model divisible by 3 for the classic expansion"
            )
        return plain_hidden, 2 * plain_hidden // 3

    def param_counts(
        self, d_model: int = 96, plain_multiple: int = 4
    ) -> Dict[str, object]:
        """
        Plain vs SwiGLU parameter arithmetic, including the naive-port
        mismatch (same hidden width = fifty percent more parameters).
        """
        plain_hidden, matched_hidden = self.matched_ffn_width(
            d_model, plain_multiple
        )
        plain_params = 2 * d_model * plain_hidden
        swiglu_params = 3 * d_model * matched_hidden
        naive_params = 3 * d_model * plain_hidden  # same width, three matrices
        return {
            "d_model": d_model,
            "plain_hidden": plain_hidden,
            "swiglu_hidden": matched_hidden,
            "plain_params": plain_params,
            "swiglu_params": swiglu_params,
            "budgets_match": plain_params == swiglu_params,
            "naive_same_width_params": naive_params,
            "naive_overhead": naive_params / plain_params,
        }

    # ------------------------------------------------------------------
    # Deterministic demos
    # ------------------------------------------------------------------
    def zero_input_demo(self) -> Dict[str, object]:
        """Zero input: 0/sqrt(0 + eps) = 0 — finite, for both paths."""
        zeros = torch.zeros((2, 3, self.d_model))
        manual = self.rms_norm(zeros)
        reference, used_reference = self.torch_rms_norm(zeros)
        return {
            "manual_finite": bool(torch.isfinite(manual).all()),
            "manual_all_zero": bool(torch.equal(manual, zeros)),
            "reference_finite": bool(torch.isfinite(reference).all()),
            "reference_agrees": bool(torch.allclose(manual, reference)),
            "used_reference": used_reference,
        }

    def scale_demo(
        self, scales: Tuple[float, ...] = (1e-8, 1e-3, 1e-2, 1.0, 1e3, 1e8)
    ) -> Dict[str, float]:
        """
        Output RMS versus input magnitude, with weight = ones.

        Above the eps floor the output RMS is ~1.0 (asserted for the
        ends of the honest range); below it eps damps — printed, never
        hidden.
        """
        generator = torch.Generator().manual_seed(self.seed)
        ones = torch.ones((self.d_model,))
        out: Dict[str, float] = {}
        for scale in scales:
            sample = torch.randn((4, self.d_model), generator=generator) * scale
            normalized = self.rms_norm(sample, weight=ones)
            rms = float(normalized.pow(2).mean(dim=-1).sqrt().mean())
            out[f"{scale:.0e}"] = rms
        return out

    def single_dim_demo(self) -> Dict[str, object]:
        """
        d_model = 1: mean over one element is x^2, so RMS = |x| and
        the output is sign(x) * weight (to the eps correction).
        """
        tiny = RMSNormSwiGLULab(d_model=1, eps=self.eps)
        values = torch.tensor([[[-3.0], [0.5], [2.0]]])
        weight = torch.ones((1,))
        out = tiny.rms_norm(values, weight=weight)
        return {
            "inputs": values.flatten().tolist(),
            "outputs": out.flatten().tolist(),
            "abs_is_one": bool(
                torch.allclose(out.abs(), torch.ones_like(out), atol=1e-5)
            ),
            "signs_preserved": bool(
                torch.equal(torch.sign(out), torch.sign(values))
            ),
        }

    def gate_saturation_demo(self) -> Dict[str, object]:
        """
        The gate slamming shut: crafted weights (identity-based) drive
        the gate pre-activation to a chosen value; the output dies
        with it. Deterministic — hand-built weights, fixed inputs.
        """
        d = 4
        crafted = {
            "W_g": -30.0 * torch.eye(d),  # pre-activation = -30 * x
            "W_v": torch.eye(d),
            "W_out": torch.eye(d),
        }
        mid = {
            "W_g": -5.0 * torch.eye(d),
            "W_v": torch.eye(d),
            "W_out": torch.eye(d),
        }
        lab = RMSNormSwiGLULab(d_model=d, hidden=d, eps=self.eps)
        ones = torch.ones((1, 2, d))  # every gate unit sees exactly -30 (or -5)
        dead = lab.swiglu(ones, weights=crafted)
        weak = lab.swiglu(ones, weights=mid)
        return {
            "silu_minus30": float(self.silu(torch.tensor(-30.0))),
            "silu_minus5": float(self.silu(torch.tensor(-5.0))),
            "dead_max_abs": float(dead.abs().max()),
            "weak_max_abs": float(weak.abs().max()),
            "gate_dead": bool(dead.abs().max() < 1e-6),
        }

    def grad_flow_demo(self) -> Dict[str, object]:
        """
        The audit: after backward, BOTH paths carry non-zero gradient.
        """
        weights = self.make_ffn_weights(requires_grad=True)
        generator = torch.Generator().manual_seed(self.seed)
        x = torch.randn((2, 5, self.d_model), generator=generator)
        out = self.swiglu(x, weights=weights)
        out.sum().backward()
        return {
            "gate_grad_nonzero": bool(
                weights["W_g"].grad is not None
                and float(weights["W_g"].grad.abs().sum()) > 0.0
            ),
            "value_grad_nonzero": bool(
                weights["W_v"].grad is not None
                and float(weights["W_v"].grad.abs().sum()) > 0.0
            ),
            "out_grad_nonzero": bool(
                weights["W_out"].grad is not None
                and float(weights["W_out"].grad.abs().sum()) > 0.0
            ),
            "gate_grad_l1": float(weights["W_g"].grad.abs().sum()),
            "value_grad_l1": float(weights["W_v"].grad.abs().sum()),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class RMSNormSwiGLULabEdgeCases:
    """
    Demonstrates the failure shapes of RMSNorm and SwiGLU.

    Four canonical scenarios (missing value, empty input, wrong type,
    extreme value) plus three card-specific ones (wrong rank, single
    dim, zero vector). Every scenario catches its documented exception
    and returns a printable line — the demo shows the failure, it
    never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: d_model=None is not a width at all."""
        try:
            RMSNormSwiGLULab(d_model=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError (missing d_model): {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-length sequence (L=0), verified on this
        build to pass through everything — manual RMSNorm, F.rms_norm,
        and the full SwiGLU — unchanged in shape, no error.
        """
        lab = RMSNormSwiGLULab(d_model=16, hidden=32)
        empty = torch.zeros((2, 0, 16))
        manual = lab.rms_norm(empty)
        reference, _ = lab.torch_rms_norm(empty)
        gated = lab.swiglu(empty)
        return (
            f"L=0 is legal on this build: manual RMS {tuple(manual.shape)}, "
            f"F.rms_norm {tuple(reference.shape)}, SwiGLU {tuple(gated.shape)} "
            "(no error)"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: a nested Python list is not an activation tensor."""
        try:
            RMSNormSwiGLULab(d_model=16).rms_norm(
                [[1.0, 2.0], [3.0, 4.0]]  # type: ignore[arg-type]
            )
        except TypeError as exc:
            return f"caught TypeError (x is not a tensor): {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 1e8-magnitude input — far beyond what most
        networks see — normalizes cleanly: output RMS ~ 1, bounded by
        the weight scale, everything finite (no overflow: x^2 at 1e16
        is well inside float32 range).
        """
        lab = RMSNormSwiGLULab(d_model=16)
        generator = torch.Generator().manual_seed(SEED)
        huge = torch.randn((4, 16), generator=generator) * 1e8
        out = lab.rms_norm(huge, weight=torch.ones((16,)))
        rms = float(out.pow(2).mean(dim=-1).sqrt().mean())
        assert torch.isfinite(out).all() and 0.9 < rms < 1.1
        return (
            f"1e8-scale input: output RMS {rms:.6f} ~ |weight|=1, all "
            f"finite: {bool(torch.isfinite(out).all())} (mean(x^2) ~ 1e16, "
            "far below float32 overflow)"
        )

    def scenario_wrong_rank(self) -> str:
        """
        Wrong rank/shape: three real refusals, all caught. The lab's
        fail-fast ValueError on a rank-2 input; torch's own
        nn.RMSNorm RuntimeError on a mismatched last dim (verified
        message); nn.Linear's matmul-shape RuntimeError.
        """
        lab = RMSNormSwiGLULab(d_model=16, hidden=32)
        lines: List[str] = []
        try:
            lab.swiglu(torch.randn((4, 16)))  # rank 2: no batch/seq axis
        except ValueError as exc:
            lines.append(f"lab ValueError: {exc}")
        try:
            nn.RMSNorm(16)(torch.randn((4, 20)))
        except (RuntimeError, ValueError) as exc:
            lines.append(f"nn.RMSNorm {type(exc).__name__}: {exc}")
        try:
            nn.Linear(16, 32)(torch.randn((8, 16, 5)))
        except RuntimeError as exc:
            lines.append(f"nn.Linear RuntimeError: {exc}")
        return " | ".join(lines)

    def scenario_single_dim(self) -> str:
        """
        Extreme config: d_model = 1 — the mean over one element is
        x^2, so RMS = |x| and the output is sign(x) * weight (to the
        eps correction), stated honestly.
        """
        demo = RMSNormSwiGLULab(d_model=1).single_dim_demo()
        pairs = ", ".join(
            f"{x:+.1f}->{y:+.6f}" for x, y in zip(demo["inputs"], demo["outputs"])
        )
        assert demo["abs_is_one"] and demo["signs_preserved"]
        return (
            f"d_model=1: RMS=|x|, output = sign(x)*weight (|y| within "
            f"1e-5 of 1): {pairs}"
        )

    def scenario_zero_vector(self) -> str:
        """
        The zero vector: 0/sqrt(0 + eps) = 0 — finite exactly because
        eps is in the denominator; with eps = 0 it would be 0/0.
        """
        zeros = torch.zeros((2, 3, 8))
        manual = RMSNormSwiGLULab(d_model=8).rms_norm(zeros)
        reference, _ = RMSNormSwiGLULab(d_model=8).torch_rms_norm(zeros)
        assert torch.isfinite(manual).all() and torch.equal(manual, zeros)
        return (
            f"zero input -> zero output (finite): manual "
            f"{bool(torch.isfinite(manual).all())}, F.rms_norm agrees: "
            f"{bool(torch.allclose(manual, reference))} — eps is what "
            "keeps 0/0 away"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class RMSNormSwiGLULabELI5Walkthrough:
    """
    Narrates the volume knob and the smart gate in eight plain-language
    steps on a tiny toy batch: two sentences, four tokens, width 8.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the eight steps and return the facts the
        self-checks re-assert.
        """
        lab = RMSNormSwiGLULab(d_model=8, hidden=16)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 4, 8), generator=generator) * torch.tensor(
            [[[1.0]], [[50.0]]]  # batch 0 quiet, batch 1 LOUD — the knob's job
        )
        weight = torch.ones((8,))

        print("STEP 1/8 — a toy activation row: batch 0 is quiet, batch 1 "
              "is LOUD (50x)")
        print(f"        x {tuple(x.shape)}; row 0 of each batch: "
              f"[{', '.join(f'{v:+.2f}' for v in x[0, 0].tolist())}] vs "
              f"[{', '.join(f'{v:+.1f}' for v in x[1, 0].tolist())}]")

        print("STEP 2/8 — LayerNorm's way (card 76): subtract the mean, "
              "divide by std — re-centers AND re-scales")
        ln = lab.layernorm_twin(x)
        print(f"        LN output means ~ {float(ln.mean(dim=-1).abs().max()):.1e} "
              "(centered)")

        print("STEP 3/8 — RMSNorm's way: ONE reduction — rms = "
              "sqrt(mean(x^2) + eps), no mean subtraction, no bias")
        manual = lab.rms_norm(x, weight=weight)
        reference, used_ref = lab.torch_rms_norm(x, weight=weight)
        print(f"        rms of batch 1 row 0: "
              f"{float(x[1, 0].pow(2).mean().sqrt()):.1f} -> "
              f"{float(manual[1, 0].pow(2).mean().sqrt()):.3f} after the knob")

        print("STEP 4/8 — the result: loudness set to |weight|=1, pitch "
              "untouched (mean NOT re-centered)")
        print(f"        output mean magnitudes: "
              f"{float(manual.mean(dim=-1).abs().max()):.3f} (LayerNorm "
              "would have forced 0); F.rms_norm agrees: "
              f"{torch.allclose(manual, reference, atol=1e-6)} "
              f"(reference used: {used_ref})")

        print("STEP 5/8 — the smart gate begins: two parallel corridors "
              "x @ W_g (gate) and x @ W_v (value)")
        w = lab.make_ffn_weights()
        gate_pre = x @ w["W_g"]
        value = x @ w["W_v"]
        print(f"        gate pre-activation {tuple(gate_pre.shape)}, value "
              f"{tuple(value.shape)} (hidden width {w['W_g'].shape[1]})")

        print("STEP 6/8 — squash the gate with SiLU: g * sigmoid(g) "
              "(card 57's family; F.silu is the same, verified)")
        gate = lab.silu(gate_pre)
        ref_silu = F.silu(gate_pre)
        print(f"        manual SiLU == F.silu: "
              f"{torch.allclose(gate, ref_silu, atol=1e-6)} "
              f"(max diff {float((gate - ref_silu).abs().max()):.1e})")

        print("STEP 7/8 — multiply: an elementwise product — wherever the "
              "gate is ~0, that hidden unit is switched off")
        gated = gate * value
        print(f"        gated {tuple(gated.shape)}; per-token gate "
              f"strength range [{float(gate.min()):+.3f}, {float(gate.max()):+.3f}]")

        print("STEP 8/8 — mix back down with W_out: three matrices where "
              "the plain GELU block needs two (the 2/3 rule)")
        out = gated @ w["W_out"]
        print(f"        final {tuple(out.shape)} — shape preserved "
              "(batch, seq, d_model)")
        return {
            "input_shape": tuple(x.shape),
            "output_shape": tuple(out.shape),
            "ln_centered": bool(ln.mean(dim=-1).abs().max() < 1e-5),
            "rms_not_centered": bool(manual.mean(dim=-1).abs().max() > 0.1),
            "torch_reference_agrees": bool(
                torch.allclose(manual, reference, atol=1e-6)
            ),
            "silu_agrees": bool(torch.allclose(gate, ref_silu, atol=1e-6)),
            "gated_shape": tuple(gated.shape),
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class RMSNormSwiGLULabVisualizer:
    """
    Renders the card's story in three labelled panels: (a) the input —
    RMSNorm's formula beside LayerNorm's, with the same row through
    both; (b) the processing — the SwiGLU gate path; (c) the outcome —
    the SiLU/GELU/ReLU curves plus the 3-matrix parameter table.
    """

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw the panels and return the saved path for main()'s assert."""
        lab = RMSNormSwiGLULab(d_model=16, hidden=32)
        fig = plt.figure(figsize=(13.5, 4.8), constrained_layout=True)
        grid = fig.add_gridspec(2, 6)
        self._panel_formulas(fig.add_subplot(grid[:, 0:2]), lab)
        self._panel_gate_path(fig.add_subplot(grid[:, 2:4]))
        self._panel_curves_and_table(fig, grid[:, 4:6])
        fig.suptitle(
            "Card 107 — RMSNorm (the volume knob) and SwiGLU (the smart gate)"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_107_rmsnorm_swiglu.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target

    # ------------------------------------------------------------------
    def _panel_formulas(self, ax, lab: RMSNormSwiGLULab) -> None:
        """Panel (a): the two formulas side by side, one row through both."""
        ax.set_title("(a) input: RMSNorm vs LayerNorm", fontsize=9)
        ax.axis("off")
        ax.text(0.02, 0.93,
                r"$\mathrm{RMSNorm}(x)=\dfrac{x}{\sqrt{\mathrm{mean}(x^2)+\epsilon}}"
                r"\cdot w$",
                fontsize=11, va="top", transform=ax.transAxes)
        ax.text(0.02, 0.80, "one reduction, no mean, no bias",
                fontsize=8, style="italic", transform=ax.transAxes)
        ax.text(0.02, 0.70,
                r"$\mathrm{LayerNorm}(x)=\dfrac{x-\mathrm{mean}(x)}"
                r"{\sqrt{\mathrm{var}(x)+\epsilon}}\cdot w + b$",
                fontsize=11, va="top", transform=ax.transAxes)
        ax.text(0.02, 0.57, "re-centers AND re-scales (card 76)",
                fontsize=8, style="italic", transform=ax.transAxes)
        # One toy row through both — the visible difference.
        tiny = RMSNormSwiGLULab(d_model=8)  # the toy row's width
        generator = torch.Generator().manual_seed(SEED)
        row = torch.randn((8,), generator=generator) + 2.0  # offset mean
        dims = range(8)
        ax.plot([0.06, 0.06], [0.0, 0.44], transform=ax.transAxes,
                color="#cccccc", linewidth=0.8)
        inset = ax.inset_axes([0.06, 0.04, 0.9, 0.4])
        inset.plot(dims, row.tolist(), marker="o", label="x (mean ~ 2)",
                   color="#455a64")
        inset.plot(dims, tiny.rms_norm(row).tolist(), marker="s",
                   label="RMSNorm: scaled, NOT centered", color="#4C72B0")
        inset.plot(dims, tiny.layernorm_twin(row).tolist(), marker="^",
                   label="LayerNorm: scaled AND centered", color="#DD8452")
        inset.axhline(0.0, color="#aaaaaa", linewidth=0.8)
        inset.set_xticks(list(dims))
        inset.tick_params(labelsize=6)
        inset.set_xlabel("dimension", fontsize=7)
        inset.set_ylabel("value", fontsize=7)
        # Legend kept outside so the lines are never covered.
        inset.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30),
                     fontsize=6.5)

    # ------------------------------------------------------------------
    def _panel_gate_path(self, ax) -> None:
        """Panel (b): the SwiGLU gate path, drawn as a flow diagram."""
        ax.set_title("(b) processing: the SwiGLU gate path", fontsize=9)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (8.6, 0.6, 8.8, 1.3, f"x (B, L, d)", "#e3f2fd"),
            (6.6, 0.6, 3.4, 1.3, "x @ W_g", "#fff3e0"),
            (6.6, 4.6, 3.4, 1.3, "x @ W_v", "#fff3e0"),
            (4.9, 0.6, 2.4, 1.3, "SiLU", "#e8f5e9"),
            (4.9, 4.6, 2.4, 1.3, "(pass through)", "#f5f5f5"),
            (3.2, 2.4, 2.2, 1.6, "multiply", "#f3e5f5"),
            (1.3, 2.4, 2.4, 1.6, "@ W_out", "#fffde7"),
            (1.3, 0.4, 1.0, 1.0, "y", "#fce4ec"),
        ]
        for y, x, w, h, label, face in boxes:
            box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                 linewidth=1.2, edgecolor="#455a64",
                                 facecolor=face)
            ax.add_patch(box)
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=8)
        for xy, xytext in (
            ((5.1, 9.2), (5.1, 8.0)),   # x -> W_g
            ((8.6, 7.9), (8.6, 6.0)),   # x -> W_v
            ((5.1, 6.6), (5.1, 6.0)),   # W_g -> SiLU
            ((8.6, 6.0), (8.6, 6.0)),
            ((5.1, 6.6), (5.1, 6.2)),
            ((4.2, 7.2), (3.6, 4.0)),  # SiLU -> multiply
            ((8.6, 4.6), (5.6, 3.6)),   # value -> multiply
            ((4.3, 3.2), (3.7, 3.2)),   # multiply -> W_out
            ((2.5, 3.2), (1.8, 1.4)),   # W_out -> y
        ):
            ax.annotate("", xy=xy, xytext=xytext,
                        arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                        color="#455a64"))
        ax.text(5.1, 5.6, "the gate can\nsilence units", fontsize=7,
                ha="center", color="#C44E52")

    # ------------------------------------------------------------------
    def _panel_curves_and_table(self, fig, sub) -> None:
        """Panel (c): activation curves plus the parameter table."""
        rows_spec = sub.subgridspec(2, 1, height_ratios=[1.5, 1.0])
        ax = fig.add_subplot(rows_spec[0])
        z = torch.linspace(-6, 6, 200)
        ax.plot(z.tolist(), F.relu(z).tolist(), label="ReLU",
                color="#8172B4", linewidth=1.6)
        ax.plot(z.tolist(), F.gelu(z).tolist(), label="GELU (card 57)",
                color="#55A868", linewidth=1.6)
        ax.plot(z.tolist(), F.silu(z).tolist(), label="SiLU",
                color="#4C72B0", linewidth=1.9)
        ax.axhline(0.0, color="#aaaaaa", linewidth=0.8)
        ax.set_xlabel("pre-activation z")
        ax.set_ylabel("activation(z)")
        ax.set_title("(c) outcome: the activation curves + the parameter "
                     "table", fontsize=9)
        # Legend kept outside the plot area so the curves stay visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=7.5, ncol=3)
        table_ax = fig.add_subplot(rows_spec[1])
        table_ax.axis("off")
        counts = RMSNormSwiGLULab(d_model=96).param_counts(d_model=96)
        table = table_ax.table(
            cellText=[
                ["plain GELU FFN", "2 matrices", "d, 4d",
                 f"{counts['plain_params']}"],
                ["SwiGLU FFN (2/3 rule)", "3 matrices", "d, 8d/3",
                 f"{counts['swiglu_params']}"],
                ["SwiGLU, naive same width", "3 matrices", "d, 4d",
                 f"{counts['naive_same_width_params']} (+50%)"],
            ],
            colLabels=["block", "matrices", "hidden widths",
                       "params at d=96"],
            loc="center", cellLoc="left", colWidths=[0.32, 0.18, 0.2, 0.3],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.0, 1.3)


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
    section("SECTION A — HAPPY PATH: RMSNorm and SwiGLU from scratch")
    lab = RMSNormSwiGLULab(d_model=16, hidden=32)
    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn((2, 5, 16), generator=generator)
    weight = torch.randn((16,), generator=generator)

    manual = lab.rms_norm(x, weight=weight)
    reference, used_ref = lab.torch_rms_norm(x, weight=weight)
    diff = float((manual - reference).abs().max())
    print(f"rms_norm: manual vs F.rms_norm max diff {diff:.1e} "
          f"(reference used: {used_ref}); shape {tuple(manual.shape)}")

    ln = lab.layernorm_twin(x)
    print(f"centering contrast: LayerNorm mean {float(ln.mean(-1).abs().max()):.1e} "
          f"vs RMSNorm keeps mean {float(manual.mean(-1).abs().max()):.3f}")

    zero = lab.zero_input_demo()
    print(f"zero input: finite={zero['manual_finite']}, all-zero="
          f"{zero['manual_all_zero']}, F.rms_norm agrees="
          f"{zero['reference_agrees']}")

    scales = lab.scale_demo()
    print("scale sweep (output RMS at weight=1): " + ", ".join(
        f"{scale}->{rms:.4f}" for scale, rms in scales.items()))

    single = lab.single_dim_demo()
    print(f"d_model=1: outputs {[f'{v:+.6f}' for v in single['outputs']]} "
          "(sign(x)*weight to the eps correction)")

    silu_diff = float(
        (lab.silu(torch.linspace(-8, 8, 101)) - F.silu(torch.linspace(-8, 8, 101))).abs().max()
    )
    print(f"manual SiLU vs F.silu: max diff {silu_diff:.1e}")

    out = lab.swiglu(x)
    print(f"swiglu: x {tuple(x.shape)} -> out {tuple(out.shape)} (three "
          "matrices; plain block would use two)")

    saturation = lab.gate_saturation_demo()
    print(f"gate saturation: SiLU(-5)={saturation['silu_minus5']:+.4f} "
          f"(~3% left), SiLU(-30)={saturation['silu_minus30']:.1e} -> "
          f"|out| max {saturation['dead_max_abs']:.1e} < 1e-6")

    grads = lab.grad_flow_demo()
    print(f"grad flow: W_g non-zero={grads['gate_grad_nonzero']} "
          f"(L1 {grads['gate_grad_l1']:.2f}), W_v non-zero="
          f"{grads['value_grad_nonzero']} (L1 {grads['value_grad_l1']:.2f})")

    counts = lab.param_counts(d_model=96)
    print(f"param story (d=96): plain 2*{counts['plain_hidden']}="
          f"{counts['plain_params']} vs SwiGLU 3*{counts['swiglu_hidden']}="
          f"{counts['swiglu_params']} (match: {counts['budgets_match']}); "
          f"naive same-width port: {counts['naive_same_width_params']} "
          f"(+{int((counts['naive_overhead'] - 1) * 100)}%)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = RMSNormSwiGLULabEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")
    print(f"[wrong rank     ] {edges.scenario_wrong_rank()}")
    print(f"[single dim     ] {edges.scenario_single_dim()}")
    print(f"[zero vector    ] {edges.scenario_zero_vector()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = RMSNormSwiGLULabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = RMSNormSwiGLULabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- manual == torch reference, on several shapes and weights ------
    for shape in ((2, 5, 16), (7, 16), (3, 1, 16)):
        sample = torch.randn(shape, generator=generator)
        manual_i = lab.rms_norm(sample, weight=weight)
        reference_i, flag = lab.torch_rms_norm(sample, weight=weight)
        assert flag, "F.rms_norm must exist on this build (torch 2.4+)"
        assert torch.allclose(manual_i, reference_i, atol=1e-6), \
            f"manual != F.rms_norm at shape {shape}"
    assert diff == 0.0, "matched-eps comparison should be exact"
    # --- RMSNorm scales but never re-centers ------------------------------
    ones_out = lab.rms_norm(x, weight=torch.ones((16,)))
    assert torch.allclose(
        ones_out.pow(2).mean(dim=-1).sqrt().mean(
            dim=0), torch.ones((5,)), atol=0.05
    ), "output RMS must track |weight| (here 1) at scale-1 inputs"
    assert ln.mean(-1).abs().max() < 1e-5 and \
        manual.mean(-1).abs().max() > 0.1, "centering contrast broken"
    # --- zero, scale, single-dim, saturation, grads ------------------------
    assert zero["manual_finite"] and zero["manual_all_zero"]
    assert zero["reference_agrees"] and zero["used_reference"]
    assert abs(scales["1e-02"] - 1.0) < 0.02 and abs(scales["1e+08"] - 1.0) < 0.02
    assert scales["1e-03"] < 0.9, "eps floor must show at 1e-3"
    assert single["abs_is_one"] and single["signs_preserved"]
    assert silu_diff < 1e-6
    assert saturation["gate_dead"] and saturation["weak_max_abs"] > 1e-3
    assert grads["gate_grad_nonzero"] and grads["value_grad_nonzero"]
    assert grads["out_grad_nonzero"]
    # --- the parameter story -------------------------------------------------
    assert counts["budgets_match"], "the 2/3 rule must match budgets"
    assert counts["plain_params"] == counts["swiglu_params"] == 73728
    assert counts["naive_overhead"] == 1.5, "naive port must cost +50%"
    # --- the walkthrough's claims ----------------------------------------------
    assert walked["input_shape"] == (2, 4, 8)
    assert walked["output_shape"] == (2, 4, 8)
    assert walked["gated_shape"] == (2, 4, 16)
    assert walked["ln_centered"] and walked["rms_not_centered"]
    assert walked["torch_reference_agrees"] and walked["silu_agrees"]
    # --- edge scenarios returned their documented lines -------------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "legal on this build" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "output RMS" in edges.scenario_extreme_value()
    rank_line = edges.scenario_wrong_rank()
    assert "lab ValueError" in rank_line
    assert "Given normalized_shape=[16]" in rank_line, "verified nn message"
    assert "addmm: mat1 and mat2 shapes cannot be multiplied" in rank_line
    single_line = edges.scenario_single_dim()
    assert "sign(x)*weight" in single_line
    assert "eps is what keeps 0/0 away" in edges.scenario_zero_vector()
    # --- the guards fire before any tensor exists ---------------------------------
    try:
        RMSNormSwiGLULab(d_model=8, eps=0.0)
        raise AssertionError("eps 0 accepted")
    except ValueError:
        pass
    try:
        RMSNormSwiGLULab.matched_ffn_width(100)  # 400 not divisible by 3
        raise AssertionError("non-integer matched width accepted")
    except ValueError:
        pass
    # --- figure exists -----------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 107 verified")


if __name__ == "__main__":
    main()
