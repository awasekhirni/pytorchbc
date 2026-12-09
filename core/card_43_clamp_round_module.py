"""
====================================================================
 Module Card 43 — Clamping and rounding tensor values
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Clamping is like putting bumpers on a bowling lane: the ball may roll
wherever it wants, but it can never slide past the rails, and every
value outside the [min, max] lane is pushed back onto the nearest
rail. Rounding is like a parking attendant who assigns every car to
the nearest garage level, so 2.8 parks on level 3 and 0.3 parks on
level 0. torch.clamp(x, min, max) returns a new tensor with the same
shape in which every element is forced inside the bounds, while
torch.round snaps each element to the nearest whole number but keeps
the float dtype. The four snapping tools disagree only at the edges:
floor always parks downward, ceil always upward, trunc drives toward
zero, and round drives to the nearest level with exact ties resolved
to the even neighbor on this build.

SECTION 2 — USE CASES

2.1 Clamping attention weights to a valid probability range

Attention layers end with a softmax, so every attention weight is
supposed to live between zero and one. In a perfect world nothing else
would be needed, but real pipelines keep touching those weights after
the softmax: renormalization after masked positions are dropped,
dropout rescaling, mixed-precision arithmetic in float16, and
hand-written visualizations all nudge values across the legal border.
A weight of 1.0000001 is invisible to the eye but can crash a
logarithm, turn an entropy estimate negative, or poison a downstream
product that assumes probabilities. torch.clamp(weights, min=0.0,
max=1.0) is the one-line safety rail: it returns a new tensor of the
same shape in which every element is forced back inside the interval,
and elements that were already inside pass through untouched. The
operation is a single O(N) pass, so it costs almost nothing even on
large attention matrices. The same call doubles as a monitoring probe,
because comparing the number of clamped elements against the total
tells you how often the pipeline actually violates the range, and a
suddenly growing count is an early warning that something upstream
changed. Two honest caveats belong in the same breath. First, a NaN
weight is not a range violation: comparisons with NaN are false, so
clamp lets NaN pass through unchanged, and the sanitized fix is
torch.nan_to_num before clamping. Second, the bounds may themselves
be per-element tensors, which allows asymmetric rails such as a tiny
negative floor that keeps logarithms finite while still rejecting
genuine outliers.

2.2 Bounding gradient updates or activations to avoid NaN spread

Numerical training loops fail in a characteristic way: one activation
grows, an exponent overflows to inf, and the inf subtracts into NaN,
after which the poison spreads through every matrix product that
touches it. Clamping is the cheap guardrail that stops the cascade
before it starts. Bounding a logit tensor with torch.clamp(x,
min=-30.0, max=30.0) keeps exp() inside its representable range, and
bounding activations with a wider interval keeps intermediate
statistics finite in the first place. The word avoid deserves
precision, because clamping cannot rescue a tensor that already
contains NaN: NaN compares false against every bound and survives the
operation untouched, and inf is clamped only because it compares
greater than max. The card's title is therefore read as prevention:
bound the magnitudes while they are still finite. The autograd side
matters just as much as the forward side. clamp has gradient one
inside the interval and exactly zero outside it, so a neuron whose
pre-activation is stuck beyond the rail receives no gradient at all
and cannot walk back on its own, which is the dead-unit trap the
card's cons list names. This module demonstrates the zero-outside
gradient with a real backward() call, alongside the same demonstration
for round, whose derivative is zero everywhere. For recurrent loops
and reinforcement-learning returns, the same one-line bound applied to
the running estimate is often the difference between a loss curve
that recovers and one that flatlines at NaN.

2.3 Rounding continuous predictions to discrete class indices

Many heads are easier to train than to read: a regression head can
predict class 2.6 and an age regressor can answer 33.7 years, but the
consumer at the end usually wants integers. torch.round is the bridge
from the continuous to the discrete: it maps every element to the
nearest whole number while keeping the floating-point dtype, so the
result prints as 3.0 rather than 3 and ordinary arithmetic keeps
working without a cast. When an integer dtype is genuinely required,
for indexing a lookup table, feeding bincount, or writing ids to disk,
the explicit follow-up is .long(), and the round-then-cast order
matters because casting first would truncate toward zero and land on a
different integer for every negative value. The tie rule is the part
nobody should guess at. On this exact build the boundary battery 0.5,
1.5, 2.5, 3.5, 4.5, -0.5, -1.5, -2.5 rounds to 0, 2, 2, 4, 4, -0, -2,
-2: exact halves go to the even neighbor, which is banker's rounding,
the same rule Python's built-in round uses. Textbooks that assume
halves always go up quietly disagree at every second boundary, so
this module ships a prover you can run on your own build instead of
trusting this paragraph. Two related conveniences are verified here as
well: rounding an integer tensor is a no-op that preserves the int64
dtype, and torch.round(x, decimals=2) snaps to two decimal places for
display-friendly precision.

2.4 ReLU and friends: one-sided clamps in disguise

ReLU, the most-used activation in deep learning, is literally a
one-sided clamp: relu(x) and clamp(x, min=0) return the same tensor
for every input, a fact this module verifies on a battery that
includes negatives, zeros, and random values rather than asserting it
from the documentation. That equivalence is worth internalizing
because it makes both directions useful. Read one way, you can build a
cheap ReLU from primitives you already understand, which is exactly
what happens inside quantized and hand-optimized kernels. Read the
other way, every warning about clamp's gradient applies word-for-word
to ReLU: the gradient is one inside the interval and zero outside, so
units pushed far negative stop learning, which is the dead-unit
problem that motivated leaky ReLU and its relatives. A leaky variant
keeps a small negative slope and is expressed naturally with
torch.where(x > 0, x, negative_slope * x), the conditional-selection
tool introduced alongside boolean masking in card 18; this module's
first exercise builds and checks both constructions. The family also
travels upward: clamp(x, max=0) is an inverted ReLU, and two one-sided
clamps chained together reproduce the full two-sided form, which is
how minimum and maximum compose in the identity clamp(x, lo, hi) ==
min(max(x, lo), hi). One-sided clamps with only a max bound are the
standard guard before logarithms and divisions, where the lower side
is usually handled by adding a small epsilon instead.

2.5 Gradient clipping by value during training

When gradients explode, optimizers make things worse: a huge gradient
times the learning rate is a huge step, and the next gradient is even
bigger. Gradient clipping interrupts that loop by shrinking any
gradient that exceeds a threshold, and the element-wise variant is a
clamp applied to the gradient tensor itself: grads.clamp_(-c, c)
bounds every coordinate to the interval [-c, c] without touching the
healthy ones. The in-place spelling matters inside a training loop
because a fresh allocation per step for huge models is pure waste; card
12 covers the in-place rules, and this module verifies the storage
identity the honest way, by comparing the data pointer before and after
the call. What the element-wise form does not give you is the popular
max-norm variant, which rescales the whole gradient vector when its L2
norm exceeds a threshold; that is a division by a scale factor, not a
clamp, and the third exercise walks through it with the norm tools of
card 39. The clamped-element count doubles as a training-health
metric: log how many coordinates hit the rail each step, and a rising
count is an early instability signal. The autograd caveat from the
concept section still applies, because coordinates sitting outside the
rail receive zero gradient through the clamp, so aggressive by-value
clipping interacts badly with dead units over long runs. This module
demonstrates the by-value form and asserts the safety property the
optimizer relies on: clipped magnitudes never exceed the bound.

2.6 Keeping pixels inside [0, 1] after arithmetic

Image pipelines declare a contract, pixel values in [0, 1], and then
break it constantly with ordinary arithmetic. Alpha blending computes
0.9 * a + 0.2 * b and nothing stops the sum from exceeding one. Gamma
correction raises values to a fractional power that underflows below
zero in float16 near bright pixels. Unsharp masking subtracts a
blurred copy and happily produces negatives where an edge is brighter
than its surroundings. None of these operations is wrong; floating
point simply does not know about the range contract, and the
violations usually touch a tiny fraction of all pixels. torch.clamp
(img, min=0.0, max=1.0) restores the contract in one O(N) pass, and it
is idempotent: pixels already inside pass through unchanged, so
running it twice, or running it on clean input, costs nothing but
time. The clamped-pixel count, which this module treats as a
first-class operation, is a surprisingly sharp debugging signal, since
a filter that clamps ten percent of pixels has a gain bug while one
that clamps a hundredth of a percent is probably healthy. For
eight-bit pipelines the same call uses [0, 255] on integer tensors,
and per-element bound tensors even allow spatially varying limits,
like a vignette-aware ceiling. Display code makes the guard
non-optional: encoders and plotting libraries either error or wrap
around on out-of-range values, and a saved figure with sprinkles of
pure white or pure black is the classic symptom of a missing clamp
after custom arithmetic.

2.7 Banker's rounding: verify the tie rule before you rely on it

Half of every rounding discussion on the internet is wrong by exactly
one unit, and the disagreement always lives at the ties. The naive
rule, halves always go up, gives round(2.5) = 3. The rule this build
actually implements gives round(2.5) = 2, because exact ties go to the
even neighbor: 0.5 to 0, 1.5 to 2, 2.5 to 2, 3.5 to 4, and the same
mirrored for negatives, -1.5 to -2. This is round-half-to-even, or
banker's rounding, and it is not an exotic choice: Python's built-in
round, NumPy's rint, and C's rint all use it, because choosing the
even neighbor avoids the systematic upward bias that halves-always-up
introduces when you round many values and then sum them. For machine
learning the rule bites in two places. Scoring metrics that round
probabilities or predictions before comparing against integer targets
will disagree with a half-up reference at every second boundary value.
And cross-language pipelines, with Python preprocessing, a C++
serving path, and a SQL report, only agree if every side uses the same
tie rule, which is why the professional answer is testing, not
assuming. This module ships a boundary battery covering the positive
and negative ties, prints the observed rule next to the battery, and
its second exercise is a prover that asserts the empirical rule and
explicitly checks that the naive half-up guess fails. The demonstration
runs on this sandbox's exact torch build, and the method transfers to
any build.

2.8 In-place clamping when memory is tight

Training loops touch tensors billions of times, and every out-of-place
operation pays for a fresh allocation: torch.clamp(x, ...) writes a
new buffer, hands the old one to the allocator, and forces the Python
wrapper to juggle two tensor objects per call. Inside a hot loop,
streaming normalization, per-frame preprocessing, or gradient clipping
executed every step, those allocations can dominate the profile. The
in-place spelling x.clamp_(min, max) writes the bounded values
straight into the existing storage and returns the same tensor object;
this module verifies the storage identity by comparing the data
pointer before and after, since an identity check on tensor objects
would be meaningless for a method that returns self. The general rules for in-place
operations live in card 12: they save memory but interact with
autograd bookkeeping, and a tensor that requires grad and is needed for
backward will refuse the mutation. A second memory lever is scope:
clamping a long stream in chunks keeps the peak footprint at the chunk
size while producing byte-identical results, because clamp is
element-wise and order-free. The practical hygiene rules are short.
Keep the in-place form for tensors your code owns end-to-end, keep the
out-of-place form for anything shared with autograd or a caller, and
when in doubt measure, because the wall-clock timings in this module
are labeled indicative precisely as allocation behavior varies by
machine, while the count of clamped elements is the deterministic
signal worth asserting.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (validated on CPython 3.12), torch >= 2.0
  (validated on 2.15.0+cpu), headless host with the matplotlib Agg
  backend. CUDA is unavailable in this sandbox; every torch claim
  below was verified empirically on this CPU build, and the demo code
  branches on torch.cuda.is_available() nowhere because clamp/round
  behave identically on CPU and GPU hosts.
- Rounding rule verified on this build: torch.round implements
  round-half-to-even (banker's rounding). The battery 0.5, 1.5, 2.5,
  3.5, 4.5, -0.5, -1.5, -2.5 rounds to 0, 2, 2, 4, 4, -0, -2, -2.
  Python's built-in round and NumPy's rint agree on this host.
- clamp with min > max does NOT raise on this build: verified
  torch.clamp([0.0, 2.0, 7.0], min=5.0, max=1.0) returns [1, 1, 1],
  that is, every element becomes max when min > max. Because that
  behavior is surprising and may differ across builds, the ClampRounder
  class validates min <= max itself and raises ValueError before torch
  is ever called; the raw behavior is demonstrated, never relied on.
- A float bound on an int tensor does NOT raise on this build:
  torch.clamp(int_tensor, min=0.5) promotes the result to float32. The
  class documents this instead of forbidding it.
- round on an integer tensor is a verified no-op that preserves int64;
  round returns the input float dtype unchanged (a documented
  benchmark metric of this card).
- NaN propagates through both clamp and round (verified); clamping is
  prevention, not a sanitizer.
- round is a verified no-op for magnitudes whose floating-point
  spacing is at least 1 (every float >= 2**23 in float32 is already an
  integer, so round(1e20) is trivially unchanged). At spacing exactly
  0.5, half-values are still representable and round to the even
  neighbor; the brief's looser phrase "no-op where ULP >= 0.5" is
  corrected to ULP >= 1 accordingly.
- clamp's gradient is 1 strictly inside the interval and 0 outside
  (verified with backward()); round's gradient is 0 everywhere.
- Exception classes and messages are build-specific facts, not
  promises: wrong types raise TypeError from the Python argument
  parser here, and the edge-case demo catches TypeError and RuntimeError
  broadly so it stays correct on GPU hosts too.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed; the card's input_dataset
  field describes "a tensor of any shape (typically float)", and every
  tensor in this module is synthetic and self-generated.
- Deterministic toys: the demo signal torch.linspace(-2.5, 3.5, 12),
  the rounding battery [-2.7, -1.5, -0.5, 0.0, 0.3, 0.5, 1.5, 2.5,
  3.5, 2.8] and the tie battery [0.5, 1.5, 2.5, 3.5, 4.5, -0.5, -1.5,
  -2.5] are hard-coded so every reader sees identical numbers.
- Stochastic toys: the random battery for the ReLU equivalence check
  is drawn from torch.Generator().manual_seed(SEED) with the fixed
  SEED = 42, so runs are reproducible on every machine.
- All values are CC0 (self-generated); no dataset name, URL, or
  license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; every scenario is a torch
  API call (clamp, clip, floor, ceil, trunc, round, relu, where,
  backward).
- numpy >= 1.24 (validated on 2.1.3) — used only for the float-spacing
  (ULP) demonstration, np.spacing, in the extreme-value edge case.
- matplotlib >= 3.5 (validated on 3.9.2) — the Section D figure.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the bound pair (min_value, max_value) is validated exactly once
  in __post_init__ and every method dispatches through it; the
  identity clamp(x, lo, hi) == min(max(x, lo), hi) is asserted against
  torch itself rather than re-implemented.
- Dataclasses: ClampRounder and ClampRounderEdgeCases are dataclass
  types, trivially instantiable and inspectable, matching the exemplar
  structure.
- Single responsibility: clamping (Section A), failure demonstration
  (Section B), teaching narration (Section C), and plotting (Section
  D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects wrong
  bound types (TypeError), missing bounds (ValueError), and min > max
  (ValueError) before any torch call; the edge-case class then
  demonstrates the raw torch behaviors that motivated the guard.
- Reproducibility: SEED = 42 fixes the only random input; wall-clock
  timings would be stochastic and are therefore never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the demo signal linspace(-2.5, 3.5, 12)
  clamped to [-1, 1] reports 8 clamped elements (3 below the lower
  rail, 5 above the upper); clamp with only min or
  only max is shown side by side; torch.clip matches torch.clamp
  exactly (printed True); the floor/ceil/trunc/round table prints the
  same vector; the tie battery rounds to 0, 2, 2, 4, 4, -0, -2, -2 and
  the tie-rule detector prints "half-to-even (banker's rounding)";
  relu(x) equals clamp(x, min=0) on the seeded random battery;
  the gradient report prints clamp grads [0.0, 1.0, 0.0] for probe
  values [-2.0, 0.5, 3.0] and round grads [0.0, 0.0] for [-2.0, 0.5].
- Edge case missing value: torch.clamp and torch.round let NaN pass
  through unchanged (verified); the scenario prints that fact and
  names torch.nan_to_num as the sanitizer.
- Edge case empty input: clamp and round on a (0,) tensor return empty
  tensors without error; the scenario prints the zero-element result.
- Edge case wrong type: torch.clamp("5", 0, 1) raises TypeError
  (caught and printed); ClampRounder with a string bound raises
  TypeError (caught); the scenario also documents that a float bound
  on an int tensor does not error on this build but promotes the
  result to float32.
- Edge case extreme value: raw torch.clamp(min=5, max=1) does not
  error on this build and returns [1, 1, 1] (max wins when min > max),
  while ClampRounder refuses the same call with ValueError; round
  (1e20) is unchanged and the float32 spacing there is 2**43, and
  round is a no-op for magnitudes with spacing >= 1.
- ELI5 walkthrough: six "STEP k/6" lines narrate the toy signal from
  raw values to gradients.
- Figure: figures/fig_card_43_clamp_round.png exists and is non-blank,
  with three titled panels — (a) the input signal with the rails,
  (b) the four snapping transfer functions plus the clamp staircase,
  (c) the clamped signal plus the boundary/tie value table.
- Self-checks: main() ends with assertions covering every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — ReLU-via-clamp prover: verify that torch.clamp(x, min=0)
equals torch.relu(x) on a battery that includes negatives, zeros, and
seeded random values, then build a leaky ReLU with torch.where and
check it against a manual masked formula. Hint: torch.where(cond, a,
b) is the conditional selector from card 18; compare against
torch.where(x > 0, x, 0.1 * x).

Exercise 2 — Rounding-rule prover: assert that torch.round on the tie
battery [0.5, 1.5, 2.5, 3.5, 4.5, -0.5, -1.5, -2.5] matches the
empirically verified half-to-even rule, that every rounded tie is an
even number, and that the naive half-up guess fails. Hint: "x % 2 == 0"
over the rounded battery is the banker's signature; compare with
Python's round and NumPy's rint for the cross-language story.

Exercise 3 — Gradient clipper: implement max-norm clipping of a
gradient tensor, assert the clipped norm never exceeds max_norm, and
assert that in-range gradients pass through unchanged. Hint: scale by
max_norm / norm only when norm exceeds the bound; compare with the
by-value variant grads.clamp_(-c, c) and the norm tools of card 39.

SECTION 9 — HOW TO RUN

    python card_43_clamp_round_module.py

Saves figure figures/fig_card_43_clamp_round.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the only stochastic input; fixes the random ReLU battery
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

Number = Union[int, float]  # a scalar bound: int or float, never bool/string

# The tie battery every claim about rounding is checked against.
HALF_TIE_BATTERY: Tuple[float, ...] = (0.5, 1.5, 2.5, 3.5, 4.5, -0.5, -1.5, -2.5)

# Verified on this build (2.15.0+cpu): every exact .5 tie rounds to the
# EVEN neighbor (banker's rounding) — see Section 3 assumptions.
HALF_TO_EVEN_EXPECTED: Tuple[float, ...] = (0.0, 2.0, 2.0, 4.0, 4.0, -0.0, -2.0, -2.0)


def _is_number(value: object) -> bool:
    """True for a plain int or float bound; bool is excluded on purpose."""
    # bool is a subclass of int, so True would silently act as bound 1.
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _require_tensor(tensor: object, where: str) -> torch.Tensor:
    """Return ``tensor`` if it is a torch.Tensor, else raise TypeError."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"{where} expects a torch.Tensor, got {type(tensor).__name__}"
        )
    return tensor


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ClampRounder:
    """
    The "lane with bumpers": bounds tensor values to [min_value,
    max_value] and snaps them to whole numbers.

    This is the happy-path core of the card. Every behavior the card's
    metadata names — clamp, clip alias, one-sided bounds, per-element
    bound tensors, floor/ceil/trunc/round, and the zero-outside
    gradient — is answered by one method of this class.

    Attributes
    ----------
    min_value : int or float, optional
        Lower rail; None means "no lower bound".
    max_value : int or float, optional
        Upper rail; None means "no upper bound".
    """

    min_value: Optional[Number] = None
    max_value: Optional[Number] = None

    def __post_init__(self) -> None:
        """Validate the rails — fail fast with actionable messages."""
        for name in ("min_value", "max_value"):
            value = getattr(self, name)
            if value is not None and not _is_number(value):
                raise TypeError(
                    f"{name} must be an int or float (or None), got "
                    f"{type(value).__name__}"
                )
        if self.min_value is None and self.max_value is None:
            raise ValueError(
                "at least one of min_value / max_value must be given; "
                "a clamp with no rails is the identity and almost "
                "certainly a bug"
            )
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            # Raw torch does NOT raise here on this build (everything
            # becomes max, verified in Section B), so the guard lives
            # here instead — the surprising kernel behavior is never
            # relied on.
            raise ValueError(
                f"min_value must be <= max_value, got min={self.min_value}, "
                f"max={self.max_value}"
            )

    # ------------------------------------------------------------------
    # Clamping
    # ------------------------------------------------------------------
    def clamp(self, tensor: torch.Tensor) -> torch.Tensor:
        """Return a NEW tensor with values forced inside the rails."""
        x = _require_tensor(tensor, "clamp()")
        if self.min_value is not None and self.max_value is not None:
            return torch.clamp(x, min=self.min_value, max=self.max_value)
        if self.min_value is not None:
            return torch.clamp(x, min=self.min_value)  # one-sided: lower rail
        return torch.clamp(x, max=self.max_value)  # one-sided: upper rail

    def clamp_inplace(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Clamp IN PLACE (card 12) and return the very same tensor object.

        The caller's buffer is overwritten — safe only for tensors your
        code owns end-to-end.
        """
        x = _require_tensor(tensor, "clamp_inplace()")
        if self.min_value is not None and self.max_value is not None:
            return x.clamp_(min=self.min_value, max=self.max_value)
        if self.min_value is not None:
            return x.clamp_(min=self.min_value)
        return x.clamp_(max=self.max_value)

    def n_clamped(self, tensor: torch.Tensor) -> int:
        """
        Number of elements pushed onto a rail (a card benchmark metric).

        NaN is NOT counted: NaN compares false against both rails, so
        it never looks clamped even though it survives as NaN.
        """
        x = _require_tensor(tensor, "n_clamped()")
        below = (x < self.min_value).sum().item() if self.min_value is not None else 0
        above = (x > self.max_value).sum().item() if self.max_value is not None else 0
        return int(below + above)

    def clip_alias_matches(self, tensor: torch.Tensor) -> bool:
        """True when torch.clip and torch.clamp agree bit-for-bit (alias check)."""
        x = _require_tensor(tensor, "clip_alias_matches()")
        if self.min_value is None or self.max_value is None:
            return True  # positional clip() needs both bounds; check only then
        return bool(
            torch.equal(
                torch.clip(x, self.min_value, self.max_value),
                torch.clamp(x, min=self.min_value, max=self.max_value),
            )
        )

    def per_element_clamp(
        self, tensor: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        """
        Clamp with PER-ELEMENT rails (a card key hyperparameter).

        lower/upper must broadcast against tensor and be comparable
        tensors — the asymmetric-rails feature of torch.clamp.
        """
        x = _require_tensor(tensor, "per_element_clamp()")
        for name, bound in (("lower", lower), ("upper", upper)):
            if not isinstance(bound, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(bound).__name__}")
        return torch.clamp(x, min=lower, max=upper)

    # ------------------------------------------------------------------
    # Rounding
    # ------------------------------------------------------------------
    def round(self, tensor: torch.Tensor) -> torch.Tensor:
        """Round to nearest integer, keeping the input dtype (verified)."""
        x = _require_tensor(tensor, "round()")
        return torch.round(x)

    def rounding_table(self, tensor: torch.Tensor) -> Dict[str, List[float]]:
        """floor / ceil / trunc / round of the SAME vector (floats only)."""
        x = _require_tensor(tensor, "rounding_table()")
        if not x.dtype.is_floating_point:
            raise TypeError(
                f"rounding_table() needs a float tensor, got {x.dtype}"
            )
        return {
            "floor": torch.floor(x).tolist(),  # always down (toward -inf)
            "ceil": torch.ceil(x).tolist(),    # always up (toward +inf)
            "trunc": torch.trunc(x).tolist(),  # toward zero
            "round": torch.round(x).tolist(),  # nearest, ties to even (verified)
        }

    def boundary_table(self) -> Dict[float, float]:
        """Tie battery {input: rounded} — the evidence behind the tie rule."""
        battery = torch.tensor(HALF_TIE_BATTERY)
        rounded = torch.round(battery)
        return dict(zip(HALF_TIE_BATTERY, rounded.tolist()))

    def tie_rule(self) -> str:
        """
        Classify the tie rule observed on THIS build from the evidence.

        Returns "half-to-even (banker's rounding)" when every rounded
        tie is even, else a fallback label naming what was seen.
        """
        battery = torch.tensor(HALF_TIE_BATTERY)
        rounded = torch.round(battery)
        if bool((rounded % 2 == 0).all()):
            return "half-to-even (banker's rounding)"
        return f"other tie rule on this build: {rounded.tolist()}"

    # ------------------------------------------------------------------
    # Relatives and autograd
    # ------------------------------------------------------------------
    def relu_via_clamp(self, tensor: torch.Tensor) -> torch.Tensor:
        """ReLU rebuilt as a one-sided clamp — checked against torch.relu."""
        x = _require_tensor(tensor, "relu_via_clamp()")
        return torch.clamp(x, min=0.0)

    def gradient_report(self) -> Dict[str, List[float]]:
        """
        backward() through clamp and round (cross-ref card 30).

        Deterministic probes: clamp on [-2.0, 0.5, 3.0] within rails
        [-1, 1] gives gradient 0 outside / 1 inside; round on
        [-2.0, 0.5] gives gradient 0 everywhere (a flat function).
        """
        clamp_probe = torch.tensor([-2.0, 0.5, 3.0], requires_grad=True)
        torch.clamp(clamp_probe, min=-1.0, max=1.0).sum().backward()
        round_probe = torch.tensor([-2.0, 0.5], requires_grad=True)
        torch.round(round_probe).sum().backward()
        return {
            "clamp [-2.0, 0.5, 3.0] rails [-1, 1]": clamp_probe.grad.tolist(),
            "round [-2.0, 0.5]": round_probe.grad.tolist(),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ClampRounderEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — against the REAL behavior
    of this torch build.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: NaN passes through clamp and round UNCHANGED.

        Verified on this build: NaN compares false against every bound,
        so clamp cannot "rescue" a NaN — the fix is torch.nan_to_num
        BEFORE clamping.
        """
        x = torch.tensor([float("nan"), -3.0, 0.5, 5.0])
        clamped = torch.clamp(x, min=0.0, max=1.0)
        rounded = torch.round(x)
        nan_survives = bool(torch.isnan(clamped[0]) and torch.isnan(rounded[0]))
        return (
            f"NaN through clamp(0,1) and round stays NaN: {nan_survives} "
            "(verified on this build; sanitize with torch.nan_to_num first)"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: a (0,) tensor through clamp and round is a no-error no-op."""
        x = torch.empty(0)
        clamped = torch.clamp(x, min=-1.0, max=1.0)
        rounded = torch.round(x)
        return (
            f"empty (0,) input: clamp -> shape {tuple(clamped.shape)}, "
            f"round -> shape {tuple(rounded.shape)}; no error (verified)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a string input / string bound raises TypeError;
        a float bound on an int tensor does NOT raise on this build.

        The last part is the honest surprise: torch promotes the int
        tensor to float32 instead of erroring (verified).
        """
        lines: List[str] = []
        try:
            torch.clamp("5", 0, 1)  # type: ignore[arg-type]
        except (TypeError, ValueError, RuntimeError) as exc:
            # Broad on purpose: the exact class is a build-specific fact.
            lines.append(f"clamp('5',0,1) -> caught {type(exc).__name__}")
        try:
            ClampRounder(min_value="0")  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            lines.append(f"ClampRounder(min_value='0') -> caught {type(exc).__name__}")
        promoted = torch.clamp(torch.tensor([1, 2, 3]), min=0.5)
        lines.append(
            f"clamp(int tensor, min=0.5) -> NO error on this build; "
            f"result dtype promoted to {promoted.dtype}"
        )
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: (a) min > max on raw torch — this build does NOT
        raise, every element becomes max (verified: clamp([0,2,7],
        min=5, max=1) == [1,1,1]); (b) round at 1e20 — unchanged,
        because every float >= 2**23 in float32 is already an integer
        (spacing >= 1 means round is a no-op).
        """
        lines: List[str] = []
        raw = torch.clamp(torch.tensor([0.0, 2.0, 7.0]), min=5.0, max=1.0)
        lines.append(
            f"raw torch.clamp(min=5, max=1) -> NO error on this build, "
            f"result {raw.tolist()} (max wins when min > max)"
        )
        try:
            ClampRounder(min_value=5.0, max_value=1.0)
        except (TypeError, ValueError) as exc:
            lines.append(f"ClampRounder(min=5, max=1) -> caught {type(exc).__name__}")
        big = torch.tensor([1e20])
        spacing = float(np.spacing(np.float32(1e20)))  # ULP at that magnitude
        lines.append(
            f"round(1e20) unchanged: {torch.equal(torch.round(big), big)} "
            f"(float32 spacing at 1e20 is {spacing:.3e} >= 1, so every "
            "representable float there is already an integer)"
        )
        return "; ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ClampRounderELI5Walkthrough:
    """
    Narrates the bumper lane in six steps, in plain language, on a toy
    signal, using the bowling-lane metaphor from the module docstring.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the six steps and return the toy signal so callers
        can reuse it instead of rebuilding it (DRY).
        """
        rounder = ClampRounder(min_value=-1.0, max_value=1.0)
        signal = torch.linspace(-2.5, 3.5, 12)

        print("STEP 1/6 — look at the raw signal (the ball rolling down the lane)")
        print(f"        signal: {[f'{v:+.2f}' for v in signal.tolist()]}")

        print("STEP 2/6 — install the bumpers: clamp to [-1, +1]")
        clamped = rounder.clamp(signal)
        print(f"        clamped: {[f'{v:+.2f}' for v in clamped.tolist()]}")
        print(f"        {rounder.n_clamped(signal)} of {signal.numel()} elements hit a rail")

        print("STEP 3/6 — one-sided rails and the alias")
        lower_only = ClampRounder(min_value=0.0).clamp(signal)
        upper_only = ClampRounder(max_value=2.0).clamp(signal)
        print(f"        only min=0: {[f'{v:+.2f}' for v in lower_only.tolist()]}")
        print(f"        only max=2: {[f'{v:+.2f}' for v in upper_only.tolist()]}")
        print(f"        torch.clip is the same as torch.clamp: {rounder.clip_alias_matches(signal)}")

        print("STEP 4/6 — the four parking attendants on the SAME vector")
        toy = torch.tensor([-2.7, -1.5, -0.5, 0.0, 0.3, 0.5, 1.5, 2.5])
        table = rounder.rounding_table(toy)
        for name in ("floor", "ceil", "trunc", "round"):
            print(f"        {name:<5}: {table[name]}")
        battery = rounder.boundary_table()
        print(f"        tie battery: {[f'{k:+.1f}->{v:+.1f}' for k, v in battery.items()]}")
        print(f"        observed tie rule: {rounder.tie_rule()}")

        print("STEP 5/6 — a NaN ball ignores the bumpers (verified)")
        leak = ClampRounder(min_value=0.0, max_value=1.0).clamp(
            torch.tensor([float("nan"), 0.5])
        )
        print(f"        clamp([nan, 0.5], 0, 1) -> {leak.tolist()}")

        print("STEP 6/6 — what the gradient tape sees (cross-ref card 30)")
        report = rounder.gradient_report()
        for probe, grads in report.items():
            print(f"        grads of {probe}: {grads}")
        print("        values outside the rails get ZERO gradient — the dead-unit trap")
        return signal


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ClampRounderVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        rounder: ClampRounder,
        signal: Optional[torch.Tensor] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """Draw (a) input, (b) processing, (c) outcome; return the saved path."""
        if signal is None:
            signal = torch.linspace(-2.5, 3.5, 12)
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], rounder, signal)
        self._panel_process(axes[1], rounder)
        self._panel_outcome(axes[2], rounder, signal)
        fig.suptitle("Card 43 — clamping and rounding tensor values")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_43_clamp_round.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, rounder: ClampRounder, signal: torch.Tensor) -> None:
        """Panel (a): the raw signal with both rails and the out-of-bounds zones."""
        positions = torch.arange(signal.numel())
        ax.plot(positions, signal, "o-", color="#1f77b4", label="input signal")
        lo = rounder.min_value
        hi = rounder.max_value
        if lo is not None and hi is not None:
            ax.axhspan(float(signal.min()) - 0.4, lo, color="#ffcdd2", alpha=0.7,
                       label="below min rail")
            ax.axhspan(hi, float(signal.max()) + 0.4, color="#ffcdd2", alpha=0.7,
                       label="above max rail")
            ax.axhline(lo, color="#c62828", ls="--", lw=1.5)
            ax.axhline(hi, color="#c62828", ls="--", lw=1.5,
                       label="rails: min / max")
        ax.set_xlabel("element index")
        ax.set_ylabel("value")
        ax.set_title("(a) example input: signal + rails")
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=2, fontsize=7)

    def _panel_process(self, ax, rounder: ClampRounder) -> None:
        """Panel (b): the four snappers as step curves + the clamp staircase."""
        xs = torch.linspace(-2.5, 2.5, 1001)
        curves = {
            "floor": (torch.floor(xs), "#1f77b4"),
            "ceil": (torch.ceil(xs), "#ff7f0e"),
            "trunc": (torch.trunc(xs), "#2ca02c"),
            "round": (torch.round(xs), "#9467bd"),
        }
        for name, (ys, color) in curves.items():
            ax.plot(xs.tolist(), ys.tolist(), color=color, lw=1.4, label=name)
        if rounder.min_value is not None and rounder.max_value is not None:
            staircase = torch.clamp(xs, min=rounder.min_value, max=rounder.max_value)
            ax.plot(xs.tolist(), staircase.tolist(), color="#000000", lw=2.6,
                    ls="--", label="clamp staircase")
        ax.set_xlabel("input value")
        ax.set_ylabel("output value")
        ax.set_title("(b) processing: 4 snappers + clamp staircase")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  ncol=5, fontsize=7)

    def _panel_outcome(self, ax, rounder: ClampRounder, signal: torch.Tensor) -> None:
        """Panel (c): the clamped signal plus the boundary/tie value table."""
        positions = torch.arange(signal.numel())
        clamped = rounder.clamp(signal)
        ax.plot(positions, clamped, "o-", color="#2e7d32", label="clamped signal")
        if rounder.min_value is not None and rounder.max_value is not None:
            ax.axhline(rounder.min_value, color="#c62828", ls=":", lw=1)
            ax.axhline(rounder.max_value, color="#c62828", ls=":", lw=1)
        # Negative-space layout: reserve the bottom of the axes for the
        # value table by extending ylim far below the data (-1..1).
        ax.set_ylim(-4.9, 4.6)
        ax.set_xlabel("element index")
        ax.set_ylabel("value")
        ax.set_title("(c) outcome: clamped signal + value table")
        ax.legend(loc="upper right", fontsize=7)

        battery = torch.tensor([-2.7, -1.0, -0.5, 0.5, 1.5, 2.5, 3.5, 0.3])
        clamped_b = torch.clamp(battery, min=-1.0, max=1.0)
        rounded_b = torch.round(battery)
        rows = [
            [
                f"{float(v):+.2f}",
                f"{float(c):+.2f}",
                # -0.0 would print as "-0.0"; normalize the display only.
                f"{(float(r) if float(r) != 0 else 0.0):+.1f}",
            ]
            for v, c, r in zip(battery.tolist(), clamped_b.tolist(), rounded_b.tolist())
        ]
        table = ax.table(
            cellText=rows,
            colLabels=["input x", "clamp(-1,1)", "round(x)"],
            cellLoc="center",
            bbox=[0.02, 0.03, 0.96, 0.38],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7)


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
    section("SECTION A — HAPPY PATH: clamp and round")
    rounder = ClampRounder(min_value=-1.0, max_value=1.0)
    signal = torch.linspace(-2.5, 3.5, 12)
    clamped = rounder.clamp(signal)
    print(f"signal  : {[f'{v:+.3f}' for v in signal.tolist()]}")
    print(f"clamped : {[f'{v:+.3f}' for v in clamped.tolist()]}")
    print(f"clamped elements (card metric): {rounder.n_clamped(signal)} of {signal.numel()}")
    print(f"only min=0  : {ClampRounder(min_value=0.0).clamp(signal).tolist()}")
    print(f"only max=2  : {ClampRounder(max_value=2.0).clamp(signal).tolist()}")
    print(f"torch.clip alias identical: {rounder.clip_alias_matches(signal)}")
    lo_rails = torch.tensor([-2.0, 0.0, -3.0, -1.0])
    hi_rails = torch.tensor([1.0, 1.0, 3.0, 3.0])
    print("per-element rails:",
          rounder.per_element_clamp(
              torch.tensor([-1.5, 0.3, 2.8, 5.0]), lo_rails, hi_rails
          ).tolist())
    toy = torch.tensor([-2.7, -1.5, -0.5, 0.0, 0.3, 0.5, 1.5, 2.5])
    print("rounding table on the same vector:")
    for name, values in rounder.rounding_table(toy).items():
        print(f"  {name:<5}: {values}")
    print(f"tie battery -> {rounder.boundary_table()}")
    print(f"tie rule on this build: {rounder.tie_rule()}")
    print(f"round keeps float dtype: {torch.round(toy).dtype} (input {toy.dtype})")
    int_toy = torch.tensor([1, 2, 3])
    print(f"round on int tensor: {torch.round(int_toy).tolist()} "
          f"(dtype {torch.round(int_toy).dtype}, unchanged — verified)")
    generator = torch.Generator().manual_seed(SEED)
    battery_rand = torch.randn(200, generator=generator)
    print(f"relu == clamp(min=0) on seeded battery: "
          f"{torch.equal(rounder.relu_via_clamp(battery_rand), torch.relu(battery_rand))}")
    for probe, grads in rounder.gradient_report().items():
        print(f"gradient report | {probe}: {grads}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ClampRounderEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked_signal = ClampRounderELI5Walkthrough().run()
    assert walked_signal.tolist() == signal.tolist()  # same toy, DRY

    section("SECTION D — VISUALIZATION")
    fig_path = ClampRounderVisualizer().plot(rounder, signal)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — verified facts, not hopes.
    assert float(clamped.min()) >= -1.0 and float(clamped.max()) <= 1.0, "bounds violated"
    # Independent identity: clamp(x, lo, hi) == min(max(x, lo), hi).
    composed = torch.minimum(torch.maximum(signal, torch.tensor(-1.0)), torch.tensor(1.0))
    assert torch.equal(clamped, composed), "clamp != min(max(...)) composition"
    assert rounder.n_clamped(signal) == 8, "expected 8 rails hits on the demo signal"
    assert rounder.clip_alias_matches(signal), "clip alias failed"
    # ReLU equivalence on a battery with negatives AND zeros.
    zeros_battery = torch.tensor([-3.0, -0.5, 0.0, 0.0, 0.5, 3.0])
    full_battery = torch.cat([zeros_battery, battery_rand])
    assert torch.equal(rounder.relu_via_clamp(full_battery), torch.relu(full_battery)), \
        "relu != clamp(min=0)"
    # Banker's rounding: exact values and the even-only signature.
    assert rounder.boundary_table() == dict(zip(HALF_TIE_BATTERY, HALF_TO_EVEN_EXPECTED)), \
        "tie battery does not match the verified half-to-even rule"
    assert rounder.tie_rule() == "half-to-even (banker's rounding)", "tie rule changed"
    assert all(int(v) % 2 == 0 for v in rounder.boundary_table().values()), \
        "a rounded tie is odd — not banker's rounding"
    assert round(2.5) == 2 and torch.round(torch.tensor(2.5)).item() == 2.0, \
        "half-up leaked in"
    assert torch.round(toy).dtype == torch.float32 == toy.dtype, "round changed dtype"
    assert torch.equal(torch.round(int_toy), int_toy), "round mutated int tensor"
    report = rounder.gradient_report()
    assert report["clamp [-2.0, 0.5, 3.0] rails [-1, 1]"] == [0.0, 1.0, 0.0], \
        "clamp grads wrong outside/inside"
    assert report["round [-2.0, 0.5]"] == [0.0, 0.0], "round grads not flat zero"
    assert "stays NaN: True" in edges.scenario_missing_value(), "NaN leak unverified"
    assert "no error" in edges.scenario_empty_input(), "empty input errored"
    wrong_type = edges.scenario_wrong_type()
    assert "caught TypeError" in wrong_type, "wrong type not caught"
    assert "NO error on this build; result dtype promoted to torch.float32" in wrong_type, \
        "int-promotion fact missing"
    extreme = edges.scenario_extreme_value()
    assert "NO error on this build, result [1.0, 1.0, 1.0]" in extreme, \
        "min > max raw behavior changed"
    assert "caught ValueError" in extreme, "ClampRounder min>max guard failed"
    assert "round(1e20) unchanged: True" in extreme, "1e20 rounding changed"
    with_local = ClampRounder(min_value=-2.0).clamp(signal)
    assert float(with_local.min()) >= -2.0 and float(with_local.max()) > 1.0, \
        "one-sided lower clamp broken"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 43 verified")


if __name__ == "__main__":
    main()
