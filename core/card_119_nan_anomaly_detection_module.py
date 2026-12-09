"""
====================================================================
 Module Card 119 — Detecting NaNs and anomalies in the autograd graph
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A smoke detector does not fix fires; it beeps the moment smoke
appears and tells you which room it came from. PyTorch's anomaly
mode is that detector for the backward pass (card 30): with
torch.autograd.detect_anomaly enabled, any backward computation
that produces a NaN raises an error naming the function responsible,
and a traceback points back at the forward line that created it.
But before you install a detector you need to know what smoke is:
this module first builds the taxonomy — log of zero, square root of
a negative, zero over zero, infinity minus infinity, and float32
overflow — and verifies each value empirically on this build. Then
it watches the poison spread (one NaN ruins every sum, mean, max
and min it touches), cleans up with nanmean and nan_to_num, catches
a poisoned backward in the act, and finishes with the cheapest
safety device of all: a one-line torch.isfinite(loss).all()
tripwire that stops a training loop at the first bad step.

SECTION 2 — USE CASES

2.1 Debugging NaN loss in deep training

The first time a training run reports a NaN loss, the honest
reaction is betrayal: the same code ran fine yesterday. The causes
are almost embarrassingly ordinary — a learning rate one step too
large, an unprotected logarithm fed a zero, a normalization
statistic divided by an empty batch, one corrupted sample in a data
pipeline. This card turns the panic into a checklist. First,
classify the poison with the taxonomy this module verifies live:
log of zero gives minus infinity, the square root of a negative
gives NaN, zero divided by zero gives NaN, and multiplication that
overflows float32 gives infinity. Second, remember that NaN is
contagious in the cruelest way: one NaN entry poisons every sum,
mean, maximum, and minimum computed over the tensor (verified on
this build), so the loss turns NaN even when ninety-nine percent of
the batch was healthy. Third, install the tripwire this module
demonstrates: assert torch.isfinite(loss).all() inside the training
loop (card 66) so the run stops at the first bad step, where the
difference between the last good step and the failure is still
visible. The deterministic demo builds loops whose losses go
non-finite at known steps and shows the guard firing exactly there.
Once the failing step is caught, the heavy tools come out — anomaly
mode for the backward pass, hooks from card 118 for the forward
side — and the debugging becomes archaeology with a map instead of
a guess.

2.2 Tracking down a single bad custom op

A custom autograd.Function from card 116 is a beautiful thing: full
control over the backward formula. It is also the classic source of
a NaN that appears only during training, because the forward can be
perfect while the backward quietly divides by zero. Symptom first:
the model evaluates cleanly under no_grad (card 31) and collapses
the moment backward() runs. Tool second:
torch.autograd.set_detect_anomaly(True) — or its context-manager
form detect_anomaly() — turns the backward pass into an
investigation: when a backward output contains NaN, the engine
raises a RuntimeError naming the function, and on this build it
also emits a warning carrying the traceback of the forward call
that created the node, pointing at the exact line. This module
demonstrates with a deliberately poisoned custom Function whose
backward multiplies the gradient by tensor zero-over-zero: the
clean graph passes, the poisoned one raises, the message names the
function, and the warning names the call site — all caught and
asserted. The honest fine print, verified on this build: the check
triggers on NaN, not on infinity — a backward that returns only
infinite gradients proceeds silently, so anomaly mode must be
paired with the isfinite tripwire rather than trusted alone. Cost
matters too: anomaly mode re-runs the forward pass to keep
tracebacks, roughly doubling forward cost, so the professional
pattern is enable-during-debugging, disable-after, with the
context manager guaranteeing the flag cannot leak into production
runs.

2.3 Validating mixed-precision stability

Mixed-precision training (float16 or bfloat16 activations with
float32 master weights) buys speed and pays for it in dynamic
range: float16 tops out near 65504, so one badly scaled layer can
overflow to infinity in the forward pass, and an aggressive
gradient can underflow to zero in the backward. This build is
float32, so the module is honest about its stand-in: the
multiplication 1e38 times 10 overflows float32 to infinity
exactly the way a large activation overflows float16, while the
same product in float64 is a perfectly finite 1e39 — a live
demonstration that overflow is a property of the dtype, not of the
math. The same session builds the habits that keep reduced
precision healthy: a clamp before a logarithm (card 43), a checked
loss scaler, an isfinite assertion on the loss each step, and
anomaly mode in reserve for the backward pass. The float32 story
also explains why NaN checks and infinity checks differ: isfinite
catches both, isnan catches only NaN, and anomaly mode on this
build raises only on NaN — a distinction that matters when you are
hunting an overflow that never becomes NaN until two infinities
meet and subtract. Testing the exact same crafted tensors in each
dtype, as the taxonomy here does, shows the pattern to expect: the
values that are safe in float64 are exactly the ones that need a
guard in the reduced-precision world, and the guard is the same
one-line tripwire either way.

2.4 Reading the float32 taxonomy: where NaN and infinity come from

Debugging numerical code is reading comprehension: the value tells
you the story. Minus infinity almost always means a logarithm of
zero or a division that produced it — both common in losses that
forget a clamp (card 43) or an epsilon. NaN is the more mysterious
symbol, but it has exactly two routine origins: the square root or
logarithm of a negative number, and the indeterminate forms — zero
over zero, infinity minus infinity. Infinity itself is plain
overflow: the product exceeded the dtype's largest finite value.
This module computes each source live and asserts the observed
values, including a contrast that surprises beginners: in Python,
0.0/0.0 raises ZeroDivisionError, while in torch a tensor 0/0
produces NaN silently — the same symbol, opposite philosophies,
because torch follows the IEEE floating-point convention for
tensors while Python raises for scalar floats. Knowing the
taxonomy converts a mysterious NaN in a loss curve into a short
suspect list: which logarithms exist, which square roots, which
statistics could hit zero. The detectors complete the vocabulary:
isnan for NaN, isinf for infinity, and isfinite for a healthy real
number — finite means neither NaN nor infinity. On this build,
denormal-tiny values like 1e-45 still count as finite, which
surprises people who expect anything that small to be broken, and
the smallest normal float32 is about 1.18e-38, the frontier between
normal and denormal territory.

2.5 Building a training-loop tripwire with isfinite

A smoke detector only helps if it is installed. The training-loop
tripwire is one line: after computing the loss, assert
torch.isfinite(loss).all() — and let it crash the run the moment
the loss is NaN or infinity. Stopping at the first bad step is the
entire value: at that step the offending batch is still in memory,
the gradients before the failure are still finite, and the
difference between the last healthy step and the broken one is one
iteration, not three hundred. This module demonstrates with
deterministic constructions. In the first, the loss deliberately
goes non-finite at a known step — a logarithm whose argument hits
zero — and the guard fires exactly at that step, asserted. In the
second, a learning-rate explosion (a deliberately absurd value)
blows a weight across float32's maximum and the loss overflows to
infinity at a predictable step, again caught by the same one-line
guard. The tripwire extends naturally to gradients: after
backward(), torch.isfinite(tensor.grad).all() catches poisoned
gradients that a healthy-looking loss would hide, and this module
shows exactly that on a poisoned graph whose loss stays finite
while its gradients are already NaN. The habit to build is
proportional to cost: the tripwire is a single reduction on a
scalar, cheap enough to leave on permanently in research code,
while anomaly mode is expensive enough to enable only after the
tripwire has fired and you need the culprit named. Between them,
hardly anything escapes.

2.6 NaN-aware data cleaning with nanmean and nan_to_num

Sometimes NaN is not a bug but a fact: sensors drop readings,
questionnaires have skipped fields, and a real dataset arrives
sprinkled with missing values encoded as NaN. Torch has a small,
well-defined toolkit for working around them. torch.nanmean
computes the mean ignoring NaN entries (verified on this build:
nanmean of 1, NaN, 3 gives 2.0 where plain mean gives NaN);
torch.nan_to_num replaces NaN and infinities with finite
stand-ins, by default zero for NaN and the dtype's largest finite
magnitude for the infinities. This module demonstrates both, plus
the honest edge the documentation glosses over: on this build,
nanmean of an ALL-NaN tensor returns NaN, not a finite number —
there is nothing left to average — so "just use nanmean" is not a
complete cleaning strategy; pair it with nan_to_num for the
residue, which turns the all-NaN tensor into clean zeros. The
same session covers the subtleties that bite in practice: min and
max propagate NaN on this build, so a guard must use isfinite
rather than a comparison; a NaN element wins argmax, quietly
pointing at itself; and per-column maxima stay healthy in every
column the NaN did not touch. The disciplined pattern for a real
pipeline: count NaNs per feature with isnan().sum(), decide per
column whether to drop, fill, or ignore, and assert the cleaning
invariant — zero unexpected NaN — before the tensor reaches the
model.

2.7 Knowing the detector's blind spots honestly

Anomaly mode is a great tool with a label that deserves reading.
First, the overhead: it re-runs the forward pass to keep a
traceback for every op, roughly doubling forward cost, which is
why the card's guidance says to enable it during debugging and
disable it afterward — the context-manager form keeps the flag
from leaking into production runs. Second, the coverage: on this
build the raise triggers on NaN in a backward output; a backward
that returns only infinite gradients proceeds silently (verified),
so anomaly mode must be paired with the isfinite tripwire rather
than assumed to catch everything. Third, the known blind spots the
card itself admits: in-place operations can defeat the traceback
machinery because the original input tensor is already gone by the
time the anomaly is detected, and a forward pass that produces NaN
or infinity silently keeps them until a reduction or a backward
touches them. Fourth, what the message actually names: the
RuntimeError names the backward node — a custom Function's name
plus Backward, or a native node like the matmul's MmBackward0 —
and a separate warning carries the forward traceback pointing at
the source line; two artifacts, both worth reading before forming
a hypothesis. The professional habit this module trains: tripwire
always, anomaly mode on demand, hooks (card 118) for per-layer
forensics, and gradcheck (card 117) before shipping any custom
backward.

2.8 CI gates for numerical hygiene

A NaN that reaches production is a bug that escaped every net.
The cheap defense is turning this module's checks into
continuous-integration gates that run on every commit, on CPU, in
seconds. Gate one: the taxonomy assertions — log(0), sqrt(-1),
0/0, infinity minus infinity, overflow — pinned to their observed
values on the build, so an environment change (a different torch,
a different default dtype) fails loudly at the door instead of
silently changing training behavior. Gate two: the propagation
invariants — a poisoned tensor poisons sum, mean, max and min; a
NaN element wins argmax; per-column maxima stay clean outside the
poisoned column — the semantics future code will rely on whether
it knows it or not. Gate three: the tripwire itself — a minimal
loop whose loss goes non-finite at a known step must have its
isfinite guard fire at exactly that step, proving the guard, not
just the bug. Gate four: anomaly mode must catch a poisoned
backward and name it, so the debugging tooling is itself under
test. The nanmean and nan_to_num semantics get pinned too,
including the all-NaN edge that returns NaN on this build — a
behavior a naive cleaning routine would love to assume away. Each
of these is one assert in a test file (this module's own test
suite is exactly that suite in miniature), and together they catch
the numerical regressions that accuracy metrics happily sleep
through, at a cost of a few seconds per commit.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0
  (validated on 2.15.0+cpu, a CUDA-unavailable build). Every
  version-dependent claim below was verified empirically on this
  exact build before being documented; the demos catch exceptions
  broadly enough to stay correct on CPU and GPU hosts alike.
- The module brief expects an all-NaN tensor under nanmean to stay
  finite. REAL behavior on this build (verified): nanmean of an
  all-NaN tensor returns NaN — there is nothing left to average —
  so the demo documents the real value, states the discrepancy
  here, and shows nan_to_num turning the residue into zeros. It
  DOES stay well-defined in the sense that it does not crash.
- The card's outcome field promises "a Python traceback pointing
  at the forward op". REAL shape on this build (verified): the
  backward raises RuntimeError ("Function 'NaNBackwardBackward'
  returned nan values in its 0th output." for this module's
  poisoned Function) AND the engine emits a UserWarning whose
  text begins "Error detected in ... Traceback of forward call
  that caused the error:" followed by the source lines of the
  forward call. Both artifacts are captured and asserted.
- Verified: anomaly mode raises on NaN backward outputs but NOT
  on inf-only backward outputs (a tensor divided by the scalar 0
  gives inf and completes silently) — the tripwire covers inf.
- Verified on this build: torch.max / torch.min over a tensor
  containing NaN return NaN; per-dimension maxima are NaN only in
  the columns the NaN touches; argmax lands on the NaN position;
  torch.nanmean exists ([1, NaN, 3] -> 2.0); torch.nan_to_num
  defaults replace NaN with 0 and the infinities with the dtype's
  largest finite magnitudes (float32 max about 3.40e38).
- Verified: torch.log(0) -> -inf, torch.sqrt(-1) -> NaN, tensor
  0/0 -> NaN silently (while Python scalar 0.0/0.0 raises
  ZeroDivisionError), inf - inf -> NaN, float32 1e38 * 10 -> inf
  while float64 1e38 * 10 -> 1e39 (finite) — the overflow story is
  dtype-specific; this build's default dtype is float32 and the
  fp16 narrative is told in prose with the fp32 overflow as its
  verified stand-in.
- Verified: empty-tensor reductions — sum(empty) is 0.0; max of
  an empty tensor raises RuntimeError ("max(): Expected reduction
  dim to be specified for input.numel() == 0 ..."); max(empty,
  dim=0) raises IndexError; mean(empty) returns NaN silently; and
  denormal values (1e-45 in float32) are still isfinite.
- Verified: wrong types — isnan/isfinite on a str raises
  TypeError; nanmean on an integer tensor raises
  NotImplementedError; nan_to_num on a Python list raises
  TypeError.
- set_detect_anomaly(mode, check_nan=True) and the detect_anomaly
  context manager exist on this build. The sandbox is headless:
  matplotlib uses the Agg backend; figures go to files.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. All inputs are synthetic
  and self-generated (CC0 — no license restrictions): the crafted
  taxonomy constants, the poisoned tensor [1, NaN, 3], the
  deliberately broken custom Function, the log-of-zero network,
  and the tripwire loops (a logarithm schedule, a square-root
  schedule, and an exploding learning-rate run whose weight
  evolves by pure deterministic arithmetic under SEED = 42
  conventions). No randomness is needed anywhere except as fixed
  constants; every value reported is deterministic.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: anomaly mode,
  isnan/isinf/isfinite, nanmean, nan_to_num and autograd.Function
  are the subject.
- matplotlib >= 3.5 — the three-panel figure in Section D only.
- Standard library otherwise: warnings, dataclasses, pathlib,
  typing, math.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the poisoned custom Function, the tripwire guard
  (isfinite(loss).all()) and the exception capture helper each
  exist exactly once and are reused by every demo and the
  solutions file.
- Dataclasses: NanAnomalyLab and NanAnomalyLabEdgeCases are
  dataclass types, trivially instantiable and configurable.
- Single responsibility: Section A computes, Section B
  demonstrates failure modes, Section C teaches, Section D draws,
  Section E drives.
- Fail fast with actionable messages: the constructor validates the
  tripwire horizon; the poisoned Function is the only prop allowed
  to produce NaN, and every other method asserts the values it
  observes rather than printing them unchecked.
- Reproducibility: no stochastic component exists at all — every
  poisoned value, firing step and error message below is a
  deterministic function of constants, stable on CPU and GPU
  hosts alike.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): taxonomy() reports log(0) -> -inf,
  sqrt(-1) -> NaN, tensor 0/0 -> NaN (vs Python 0.0/0.0 ->
  ZeroDivisionError), inf - inf -> NaN, float32 1e38*10 -> inf
  (float64: finite 1e39); detectors() reports the elementwise
  isnan/isinf/isfinite pattern; propagation() reports sum, mean,
  max, min all NaN on the poisoned tensor, per-column maxima clean
  outside the poisoned column, argmax landing on the NaN position,
  nanmean 2.0 vs mean NaN; nan_tools() reports nan_to_num's
  defaults (NaN -> 0, inf -> +/-3.40e38) and the all-NaN edge
  (nanmean -> NaN, nan_to_num -> zeros); anomaly_check() runs the
  clean graph without error and raises on the poisoned backward
  with "returned nan values" naming NaNBackwardBackward, plus the
  forward-traceback warning; inf_backward_check() shows the
  inf-only backward completing silently (the honest gap);
  poisoned_native_module() raises naming MmBackward0 after a log(0)
  forward; gradient_nan_detection() shows backward completing with
  NaN gradients (isfinite False) when anomaly mode is off;
  training_tripwire() fires the guard at the verified steps (log
  at 2, sqrt at 3, learning-rate explosion at 6).
- Edge cases (Section B): each scenario returns a printable line —
  missing value (all-NaN tensor: nanmean -> NaN, the real behavior,
  cleaned by nan_to_num), empty input (empty-tensor reductions:
  sum 0, max RuntimeError, dim-max IndexError, mean NaN), wrong
  type (isnan on str TypeError, nanmean on int NotImplementedError,
  nan_to_num on list TypeError), extreme value (denormal 1e-45
  still finite; fp32 overflow to inf; fp64 1e39 finite).
- ELI5 walkthrough: five "STEP k/5" lines narrate from meeting the
  poisons to the tripwire firing.
- Figure: figures/fig_card_119_nan_anomaly_detection.png exists
  and is non-blank with three titled panels — (a) the taxonomy
  tree, (b) the propagation demo, (c) the anomaly story plus the
  tripwire timeline.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Taxonomy prover: compute each poison live and assert
its documented value — log(0) is -inf, sqrt(-1) is NaN, tensor 0/0
is NaN (while Python's 0.0/0.0 raises ZeroDivisionError), inf minus
inf is NaN, and float32 1e38*10 is inf while the same product in
float64 stays finite. Hint: compare with torch.isinf / torch.isnan
rather than == for the special values, and use .item().

Exercise 2 — Propagation prover: on the poisoned tensor [1, NaN, 3]
assert that sum, mean, max and min all return NaN; then assert the
real max/min behavior this build shows — per-column maxima survive
outside the poisoned column, argmax lands on the NaN position, and
nanmean returns 2.0 while mean returns NaN. Hint:
torch.max(t, dim=0).values for the column view, torch.isnan on
every reduction result.

Exercise 3 — Tripwire prover: build a deterministic loop whose loss
becomes non-finite at a known step, assert the
torch.isfinite(loss).all() guard fires exactly there, then wrap a
poisoned backward in detect_anomaly and assert it raises and names
the offending function. Hint: break the loop at the first
non-finite loss; catch RuntimeError and check "returned nan values"
and the function name appear in the message;
warnings.catch_warnings(record=True) captures the forward
traceback warning.

SECTION 9 — HOW TO RUN

    python card_119_nan_anomaly_detection_module.py

Saves figure figures/fig_card_119_nan_anomaly_detection.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import warnings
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

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the fixed seed: the tripwire loops use SEED-conventions
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# float32's largest finite value — nan_to_num's default bound for infinities.
FP32_MAX = float(torch.finfo(torch.float32).max)


class NaNBackward(torch.autograd.Function):
    """
    forward identity whose backward multiplies by tensor 0/0 -> NaN.

    The card's smoke-source prop: a forward that behaves perfectly
    (clone) and a backward that poisons every gradient it touches.
    Card 116 covers building such Functions on purpose; this one
    exists to be caught by anomaly mode. The NaN is produced with a
    TENSOR division (zeros/zeros), because Python's scalar 0.0/0.0
    raises ZeroDivisionError instead — a contrast this card teaches.
    """

    @staticmethod
    def forward(ctx, t: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """A perfect forward: clone the input unchanged."""
        ctx.save_for_backward(t)
        return t.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """POISONED on purpose: tensor 0/0 is NaN, so every grad is NaN."""
        return grad_output * (torch.zeros(1) / torch.zeros(1))


class LogZeroNet(nn.Module):
    """
    A real nn.Module whose forward computes log(linear(x)).

    Fed zeros, the linear output is zero and log(0) is -inf in the
    FORWARD pass; the backward of the matmul then computes 0 * inf,
    which is NaN — the native-op version of the poisoned story.
    """

    def __init__(self) -> None:
        super().__init__()
        # bias=False keeps the forward a single matmul node (MmBackward0)
        self.layer = nn.Linear(2, 2, bias=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.log(self.layer(t))


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class NanAnomalyLab:
    """
    The "smoke detector" lab: classifies NaN/inf poisons, watches them
    propagate, cleans them, catches poisoned backwards with anomaly
    mode, and installs a training-loop tripwire.
    """

    seed: int = SEED
    tripwire_horizon: int = 20

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if isinstance(self.tripwire_horizon, bool) or not isinstance(
            self.tripwire_horizon, int
        ):
            raise TypeError(
                f"tripwire_horizon must be int, got {type(self.tripwire_horizon).__name__}"
            )
        if self.tripwire_horizon < 5:
            raise ValueError(
                f"tripwire_horizon must be >= 5 to reach the known firing steps, "
                f"got {self.tripwire_horizon}"
            )

    # ------------------------------------------------------------------
    # The taxonomy: where NaN and infinity come from
    # ------------------------------------------------------------------
    @staticmethod
    def taxonomy() -> Dict[str, object]:
        """
        Compute the five canonical poisons live and report their values.

        Every entry is computed (never hard-coded), so the taxonomy
        doubles as a build check: if an environment changes the
        observed semantics, this method says so.
        """
        python_scalar = "ZeroDivisionError (Python raises for scalars)"
        try:
            0.0 / 0.0  # noqa: B018 — deliberately demonstrating the contrast
        except ZeroDivisionError:
            pass  # expected on this build
        return {
            "log(0)": torch.log(torch.tensor(0.0)).item(),          # -inf
            "sqrt(-1)": torch.sqrt(torch.tensor(-1.0)).item(),      # nan
            "tensor 0/0": (torch.zeros(1) / torch.zeros(1)).item(),  # nan
            "python 0.0/0.0": python_scalar,
            "inf - inf": (torch.tensor(float("inf")) - torch.tensor(float("inf"))).item(),
            "fp32 1e38*10": (torch.tensor(1e38, dtype=torch.float32) * 10).item(),  # inf
            # The honest dtype contrast: the same product is FINITE in float64.
            "fp64 1e38*10": (torch.tensor(1e38, dtype=torch.float64) * 10).item(),
        }

    @staticmethod
    def detectors() -> Dict[str, List[bool]]:
        """
        isnan / isinf / isfinite on a crafted tensor, elementwise.

        The crafted row is [0, NaN, +inf, -inf, 1.5]: every detector
        pattern appears at least once (finite, NaN, +inf, -inf).
        """
        crafted = torch.tensor([0.0, float("nan"), float("inf"),
                                -float("inf"), 1.5])
        return {
            "crafted": crafted.tolist(),
            "isnan": torch.isnan(crafted).tolist(),
            "isinf": torch.isinf(crafted).tolist(),
            "isfinite": torch.isfinite(crafted).tolist(),
        }

    # ------------------------------------------------------------------
    # Propagation: how the poison spreads
    # ------------------------------------------------------------------
    @staticmethod
    def poisoned_tensor() -> torch.Tensor:
        """The canonical poisoned row [1, NaN, 3]."""
        return torch.tensor([1.0, float("nan"), 3.0])

    @staticmethod
    def propagation() -> Dict[str, object]:
        """
        One NaN poisons the reductions — and the real max/min story.

        Verified on this build: sum, mean, max and min all return NaN;
        per-column maxima stay clean outside the poisoned column
        (max(dim=0) of [[1, NaN], [3, 4]] is [3, NaN]); argmax lands
        on the NaN position; nanmean skips the poison (2.0).
        """
        t = torch.tensor([1.0, float("nan"), 3.0])
        columns = torch.tensor([[1.0, float("nan")], [3.0, 4.0]])
        return {
            "sum": t.sum().item(),
            "mean": t.mean().item(),
            "max": torch.max(t).item(),
            "min": torch.min(t).item(),
            "max_dim0_values": torch.max(columns, dim=0).values.tolist(),
            "argmax": int(t.argmax().item()),
            "nanmean": torch.nanmean(t).item(),
        }

    # ------------------------------------------------------------------
    # The cleanup toolkit
    # ------------------------------------------------------------------
    @staticmethod
    def nan_tools() -> Dict[str, object]:
        """
        nanmean vs mean, nan_to_num's defaults, and the all-NaN edge.

        The honest edge this build shows: nanmean of an ALL-NaN tensor
        is NaN (not a finite number — there is nothing left to
        average); nan_to_num then turns that residue into zeros.
        """
        t = torch.tensor([1.0, float("nan"), 3.0])
        all_nan = torch.tensor([float("nan")] * 3)
        cleaned = torch.nan_to_num(
            torch.tensor([float("nan"), float("inf"), -float("inf"), 2.0])
        )
        return {
            "mean": t.mean().item(),          # nan
            "nanmean": torch.nanmean(t).item(),  # 2.0
            "nan_to_num_defaults": cleaned.tolist(),  # [0, +max, -max, 2]
            "default_bounds": (FP32_MAX, -FP32_MAX),
            "nanmean_all_nan": torch.nanmean(all_nan).item(),  # nan (real)
            "nan_to_num_all_nan": torch.nan_to_num(all_nan).tolist(),  # zeros
        }

    # ------------------------------------------------------------------
    # The detector: anomaly mode
    # ------------------------------------------------------------------
    @staticmethod
    def anomaly_check() -> Dict[str, object]:
        """
        A clean graph passes; a poisoned backward is caught and named.

        Returns the verified pair of artifacts: the RuntimeError message
        ("Function 'NaNBackwardBackward' returned nan values in its 0th
        output." on this build) and the forward-traceback warning ("Error
        detected in ... Traceback of forward call that caused the
        error:") that points at the call site.
        """
        findings: Dict[str, object] = {}

        # Clean graph: anomaly mode changes nothing when nothing is wrong.
        x_clean = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        with torch.autograd.detect_anomaly():
            (x_clean * x_clean).sum().backward()
        findings["clean_grads_finite"] = bool(torch.isfinite(x_clean.grad).all())

        # Poisoned graph: caught, named, and traced back to the call.
        poisoned: Dict[str, object] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = torch.tensor([1.0, 2.0], requires_grad=True)
            try:
                with torch.autograd.detect_anomaly():
                    y = NaNBackward.apply(x)  # the line the traceback will name
                    y.sum().backward()
                poisoned["raised"] = None
            except Exception as exc:  # broad: report whatever this build does
                poisoned["raised"] = f"{type(exc).__name__}: {exc}"
        # Several warnings can fire during the poisoned backward; join them
        # all so the forward-traceback warning is never missed by ordering.
        warning_text = "\n".join(str(w.message) for w in caught)
        findings["poisoned"] = poisoned
        findings["forward_traceback_warning"] = warning_text
        return findings

    @staticmethod
    def inf_backward_check() -> Dict[str, object]:
        """
        The honest gap: inf-only gradients do NOT trip anomaly mode.

        Verified on this build: a backward whose gradients are +inf
        (a tensor divided by the scalar 0) completes silently even
        with anomaly detection enabled — the engine's check targets
        NaN, so the isfinite tripwire covers the inf half.
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        with torch.autograd.detect_anomaly():
            (x / 0.0).sum().backward()
        return {
            "grads": x.grad.tolist(),
            "grads_finite": bool(torch.isfinite(x.grad).all()),
            "anomaly_raised": False,  # verified: the inf-only backward passed
        }

    @staticmethod
    def poisoned_native_module() -> Dict[str, object]:
        """
        log(0) inside a real nn.Module: the matmul's backward goes NaN.

        Verified on this build: the engine raises naming the native
        backward node (MmBackward0) whose output turned NaN, and the
        forward-traceback warning points at the torch.log line.
        """
        net = LogZeroNet()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with torch.autograd.detect_anomaly():
                    out = net(torch.zeros(1, 2))  # zeros -> linear 0 -> log(0)
                    out.sum().backward()
                raised = None
            except Exception as exc:
                raised = f"{type(exc).__name__}: {exc}"
            warning_text = "\n".join(str(w.message) for w in caught)
        return {"raised": raised, "warning": warning_text}

    # ------------------------------------------------------------------
    # Gradient detection without anomaly mode
    # ------------------------------------------------------------------
    @staticmethod
    def gradient_nan_detection() -> Dict[str, object]:
        """
        Without anomaly mode the poisoned backward completes — silently.

        The gradients are already NaN while nothing raised: the tripwire
        on the GRADIENTS (isfinite) is what catches this case.
        """
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = NaNBackward.apply(x)
        y.sum().backward()  # no anomaly mode: completes without error
        return {
            "grads": x.grad.tolist(),
            "grads_nan": bool(torch.isnan(x.grad).any()),
            "grads_finite": bool(torch.isfinite(x.grad).all()),
        }

    # ------------------------------------------------------------------
    # The training-loop tripwire
    # ------------------------------------------------------------------
    def training_tripwire(self) -> Dict[str, object]:
        """
        Deterministic loops whose losses go bad at KNOWN steps.

        Three constructions, all guarded by the same one-liner
        (torch.isfinite(loss).all()): a log(0) that hits -inf at step 2,
        a sqrt of a negative that hits NaN at step 3, and a
        learning-rate explosion whose loss overflows float32 to inf at
        step 6 (the weight grows by a fixed factor each step, and its
        square crosses float32's maximum exactly there — pure
        deterministic arithmetic).
        """
        # (a) log(0): arguments 2, 1, 0, 0 -> -inf at step 2.
        fired_log = None
        for step in range(self.tripwire_horizon):
            value = max(2 - step, 0)
            loss = torch.log(torch.tensor(float(value)))
            if not torch.isfinite(loss).all():
                fired_log = step
                break

        # (b) sqrt(negative): arguments 2, 1, 0, -1 -> NaN at step 3.
        fired_sqrt = None
        for step in range(self.tripwire_horizon):
            value = 2 - step
            loss = torch.sqrt(torch.tensor(float(value)))
            if not torch.isfinite(loss).all():
                fired_sqrt = step
                break

        # (c) Learning-rate explosion: w <- w * (1 - 2*lr) each step; with
        # lr = 1e3 the magnitude grows by ~1999x per step and w^2 overflows
        # float32 at step 6 (verified deterministic on this build).
        weight = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([weight], lr=1e3)
        fired_lr = None
        loss_values: List[float] = []
        for step in range(self.tripwire_horizon):
            optimizer.zero_grad()
            loss = (weight * weight).sum()
            loss_values.append(loss.item() if torch.isfinite(loss) else float("inf"))
            if not torch.isfinite(loss).all():
                fired_lr = step
                break
            loss.backward()
            optimizer.step()

        return {
            "log_zero_fired_at": fired_log,
            "sqrt_negative_fired_at": fired_sqrt,
            "lr_explosion_fired_at": fired_lr,
            "lr_explosion_losses": loss_values,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class NanAnomalyLabEdgeCases:
    """
    Demonstrates the canonical failure shapes of NaN handling —
    missing value, empty input, wrong type, extreme value — each
    catching its documented exception and returning a printable
    line: the demo shows the failure, it never *is* the failure.
    """

    lab: NanAnomalyLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default to a plainly configured lab when none is injected."""
        if self.lab is None:
            self.lab = NanAnomalyLab()

    def scenario_missing_value(self) -> str:
        """
        Missing value: the all-NaN tensor (every entry is missing).

        REAL behavior on this build (verified): nanmean of an all-NaN
        tensor returns NaN — not a finite number — because there is
        nothing left to average; nan_to_num then cleans the residue to
        zeros. The module brief expected "still finite"; this build
        says otherwise, and the discrepancy is documented, not hidden.
        """
        all_nan = torch.tensor([float("nan")] * 3)
        nan_mean = torch.nanmean(all_nan).item()
        cleaned = torch.nan_to_num(all_nan)
        return (
            f"all-NaN tensor -> nanmean = {nan_mean} (NaN: the real behavior "
            f"on this build, not finite); nan_to_num cleans it to "
            f"{cleaned.tolist()} (finite zeros)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: reductions of an empty tensor, each with its real
        behavior on this build — sum is 0.0, max raises RuntimeError,
        max(dim=0) raises IndexError, and mean returns NaN silently.
        """
        empty = torch.empty(0)
        results = [f"sum = {empty.sum().item()}"]
        try:
            torch.max(empty)
            results.append("max = no error (unexpected)")
        except Exception as exc:
            results.append(f"max -> caught {type(exc).__name__}: {exc}")
        try:
            torch.max(empty, dim=0)
            results.append("max(dim=0) = no error (unexpected)")
        except Exception as exc:
            results.append(f"max(dim=0) -> caught {type(exc).__name__}")
        results.append(f"mean = {empty.mean().item()} (silent NaN)")
        return "empty tensor: " + "; ".join(results)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: the NaN toolkit refuses non-floating inputs.

        Verified on this build: isnan raises TypeError on a str;
        nanmean raises NotImplementedError on an integer tensor;
        nan_to_num raises TypeError on a Python list.
        """
        parts = []
        for label, call in (
            ("isnan('x')", lambda: torch.isnan("x")),
            ("nanmean(int tensor)", lambda: torch.nanmean(torch.tensor([1, 2]))),
            ("nan_to_num(list)", lambda: torch.nan_to_num([1.0, float("nan")])),
        ):
            try:
                call()
                parts.append(f"{label} -> no error (unexpected)")
            except Exception as exc:
                parts.append(f"{label} -> caught {type(exc).__name__}")
        return "; ".join(parts)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: both ends of the float32 range.

        Verified on this build: the denormal-tiny 1e-45 is still
        isfinite; the underflow 1e-45 / 2 rounds to 0.0; the overflow
        1e38 * 10 is inf in float32 but a perfectly finite 1e39 in
        float64 — the fp16 story told with fp32 as its stand-in.
        """
        denormal = torch.tensor(1e-45, dtype=torch.float32)
        underflow = denormal / 2
        return (
            f"denormal 1e-45 -> isfinite {bool(torch.isfinite(denormal).all())} "
            f"(still a legal real number); 1e-45/2 -> {underflow.item()} "
            f"(underflow); fp32 1e38*10 -> "
            f"{(torch.tensor(1e38, dtype=torch.float32) * 10).item()} while "
            f"fp64 gives {(torch.tensor(1e38, dtype=torch.float64) * 10).item()}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class NanAnomalyLabELI5Walkthrough:
    """
    Narrates the smoke-detector metaphor in five steps, in plain
    language, from meeting the poisons to the tripwire firing.
    """

    def run(self) -> NanAnomalyLab:
        """Walk through the five steps and return the lab for reuse."""
        lab = NanAnomalyLab()

        print("STEP 1/5 — meet the poisons (the taxonomy of NaN and inf)")
        tax = lab.taxonomy()
        for name in ("log(0)", "sqrt(-1)", "tensor 0/0", "inf - inf",
                     "fp32 1e38*10"):
            print(f"        {name:<12} -> {tax[name]}")

        print("STEP 2/5 — test the smoke sensor (isnan / isinf / isfinite)")
        det = lab.detectors()
        for key in ("isnan", "isinf", "isfinite"):
            print(f"        {key:<9} of {det['crafted']} -> {det[key]}")

        print("STEP 3/5 — watch the smoke spread (one NaN poisons reductions)")
        prop = lab.propagation()
        print(f"        [1, nan, 3] -> sum={prop['sum']}, mean={prop['mean']}, "
              f"max={prop['max']}, min={prop['min']}")
        print(f"        but nanmean skips the poison -> {prop['nanmean']}")

        print("STEP 4/5 — install the smoke detector (anomaly mode)")
        check = lab.anomaly_check()
        print(f"        clean graph: grads finite = {check['clean_grads_finite']}")
        print(f"        poisoned graph -> {str(check['poisoned']['raised'])[:80]}")
        print(f"        the traceback warning names the forward line: "
              f"{'Traceback of forward call' in str(check['forward_traceback_warning'])}")

        print("STEP 5/5 — put a tripwire in the training loop (isfinite guard)")
        trip = lab.training_tripwire()
        print(f"        log(0) loss: guard fires at step {trip['log_zero_fired_at']}")
        print(f"        sqrt(neg) loss: guard fires at step {trip['sqrt_negative_fired_at']}")
        print(f"        LR explosion: guard fires at step {trip['lr_explosion_fired_at']}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class NanAnomalyLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: NanAnomalyLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the taxonomy tree, (b) the propagation demo,
        (c) the anomaly story plus the tripwire timeline.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_taxonomy(axes[0])
        self._panel_propagation(axes[1], lab)
        self._panel_anomaly(axes[2], lab)
        fig.suptitle("Card 119 — Detecting NaNs and anomalies in the autograd graph")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_119_nan_anomaly_detection.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_taxonomy(self, ax) -> None:
        """Panel (a): sources -> values -> detectors, as a flow tree."""
        ax.set_title("(a) input: the NaN/inf taxonomy")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        sources = [
            (9.0, "log(0)"), (7.6, "sqrt(-1)"), (6.2, "0/0 (tensor)"),
            (4.8, "inf - inf"), (3.4, "fp32 1e38*10"),
        ]
        for y, label in sources:
            box = FancyBboxPatch((0.2, y - 0.55), 2.6, 1.1,
                                 boxstyle="round,pad=0.08", linewidth=1.3,
                                 edgecolor="#37474f", facecolor="#eceff1")
            ax.add_patch(box)
            ax.text(1.5, y, label, ha="center", va="center", fontsize=8.5)
        values = [(7.7, "-inf", "#ffe0b2"), (5.6, "NaN", "#ffcdd2"), (3.3, "inf", "#ffe0b2")]
        for y, label, color in values:
            box = FancyBboxPatch((5.4, y - 0.75), 1.9, 1.5,
                                 boxstyle="round,pad=0.08", linewidth=1.3,
                                 edgecolor="#37474f", facecolor=color)
            ax.add_patch(box)
            ax.text(6.35, y, label, ha="center", va="center",
                    fontsize=11, fontweight="bold")
        for y in (9.0, 7.6, 6.2, 4.8):
            ax.annotate("", xy=(5.35, 5.6), xytext=(2.85, y),
                        arrowprops=dict(arrowstyle="->", lw=1.0, color="#90a4ae"))
        ax.annotate("", xy=(5.35, 3.3), xytext=(2.85, 3.4),
                    arrowprops=dict(arrowstyle="->", lw=1.0, color="#90a4ae"))
        for y, label in ((8.6, "isnan -> NaN"), (6.2, "isinf -> +/-inf"),
                          (3.0, "isfinite -> real")):
            box = FancyBboxPatch((8.0, y - 0.55), 1.9, 1.1,
                                 boxstyle="round,pad=0.08", linewidth=1.3,
                                 edgecolor="#2e7d32", facecolor="#c8e6c9")
            ax.add_patch(box)
            ax.text(8.95, y, label, ha="center", va="center", fontsize=8)
        for y in (7.7, 5.6, 3.3):
            ax.annotate("", xy=(7.95, y - 1.6), xytext=(7.35, y),
                        arrowprops=dict(arrowstyle="->", lw=1.0, color="#66bb6a"))
        ax.text(1.5, 1.7, "sources", ha="center", fontsize=9, style="italic")
        ax.text(6.35, 1.7, "values", ha="center", fontsize=9, style="italic")
        ax.text(8.95, 1.7, "detectors", ha="center", fontsize=9, style="italic")

    def _panel_propagation(self, ax, lab: NanAnomalyLab) -> None:
        """Panel (b): observed reductions on clean vs poisoned tensors."""
        prop = lab.propagation()
        clean = torch.tensor([1.0, 2.0, 3.0])
        rows = [
            ("sum", clean.sum().item(), prop["sum"]),
            ("mean", clean.mean().item(), prop["mean"]),
            ("max", torch.max(clean).item(), prop["max"]),
            ("min", torch.min(clean).item(), prop["min"]),
            ("argmax", int(clean.argmax().item()), prop["argmax"]),
            ("nanmean", clean.mean().item(), prop["nanmean"]),
        ]
        ax.axis("off")
        ax.set_title("(b) processing: one NaN poisons the reductions")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        headers = ("op", "[1, 2, 3]", "[1, NaN, 3]")
        for j, h in enumerate(headers):
            ax.text(0.02 + j * 0.33, 0.93, h, ha="center",
                    fontsize=9, fontweight="bold")
        for i, (op, good, bad) in enumerate(rows):
            y = 0.80 - i * 0.125
            ax.add_patch(plt.Rectangle((0.02, y - 0.05), 0.30, 0.11,
                                       facecolor="#f1f8e9", edgecolor="#bdbdbd"))
            ax.text(0.17, y, op, ha="center", va="center", fontsize=9)
            ax.add_patch(plt.Rectangle((0.35, y - 0.05), 0.30, 0.11,
                                       facecolor="#e8f5e9", edgecolor="#bdbdbd"))
            ax.text(0.50, y, f"{good:g}", ha="center", va="center",
                    fontsize=9, color="#1b5e20")
            is_bad = str(bad) == "nan"
            ax.add_patch(plt.Rectangle((0.68, y - 0.05), 0.30, 0.11,
                                       facecolor="#ffebee" if is_bad else "#e8f5e9",
                                       edgecolor="#bdbdbd"))
            ax.text(0.83, y, str(bad), ha="center", va="center", fontsize=9,
                    color="#b71c1c" if is_bad else "#1b5e20",
                    fontweight="bold" if is_bad else "normal")
        ax.text(0.5, 0.02, "nanmean alone skips the poison: 2.0",
                ha="center", fontsize=8, style="italic")

    def _panel_anomaly(self, ax, lab: NanAnomalyLab) -> None:
        """Panel (c): clean vs poisoned verdicts + the tripwire timeline."""
        ax.set_title("(c) outcome: anomaly mode + the isfinite tripwire")
        check = lab.anomaly_check()
        verdicts = [
            ("clean graph", "no error", "#c8e6c9"),
            ("poisoned backward",
             str(check["poisoned"]["raised"]).split(":")[0] + ": names\n"
             "'NaNBackwardBackward'", "#ffcdd2"),
        ]
        for i, (name, verdict, color) in enumerate(verdicts):
            y = 0.86 - i * 0.22
            ax.add_patch(plt.Rectangle((0.03, y - 0.09), 0.55, 0.17,
                                       facecolor="#f5f5f5", edgecolor="#9e9e9e",
                                       transform=ax.transAxes))
            ax.text(0.05, y, name, va="center", fontsize=8.5, transform=ax.transAxes)
            ax.add_patch(plt.Rectangle((0.42, y - 0.09), 0.32, 0.17,
                                       facecolor=color, edgecolor="#616161",
                                       transform=ax.transAxes))
            ax.text(0.58, y, verdict, ha="center", va="center", fontsize=7,
                    transform=ax.transAxes)
        trip = lab.training_tripwire()
        losses = trip["lr_explosion_losses"]
        steps = list(range(len(losses)))
        log_losses = [math.log10(v) if math.isfinite(v) else float("nan")
                      for v in losses]
        (line,) = ax.plot(steps, log_losses, "o-", color="#1f77b4", lw=2)
        fired = trip["lr_explosion_fired_at"]
        ax.plot([fired], [max(v for v in log_losses if math.isfinite(v)) + 1.5],
                "*", color="#d81b60", ms=18)
        ax.annotate("loss = inf\ntripwire FIRES",
                    xy=(fired, max(v for v in log_losses if math.isfinite(v)) + 1.5),
                    xytext=(-14, 14), textcoords="offset points", fontsize=8,
                    color="#b71c1c", fontweight="bold")
        ax.set_xlabel(f"training step (LR explosion; guard fires at step {fired})")
        ax.set_ylabel("log10(loss)")
        ax.set_ylim(-1, max(v for v in log_losses if math.isfinite(v)) + 4)
        ax.legend([line], ["finite steps only (indicative shape)"],
                  loc="lower right", fontsize=7)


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
    lab = NanAnomalyLab()

    section("SECTION A — HAPPY PATH: poisons, propagation, cleanup")
    tax = lab.taxonomy()
    print(f"log(0)        -> {tax['log(0)']}")
    print(f"sqrt(-1)      -> {tax['sqrt(-1)']}")
    print(f"tensor 0/0    -> {tax['tensor 0/0']}  (python scalar 0.0/0.0 -> {tax['python 0.0/0.0']})")
    print(f"inf - inf     -> {tax['inf - inf']}")
    print(f"fp32 1e38*10  -> {tax['fp32 1e38*10']}   (fp64 -> {tax['fp64 1e38*10']}, finite)")
    det = lab.detectors()
    print(f"crafted {det['crafted']}")
    for key in ("isnan", "isinf", "isfinite"):
        print(f"    {key:<9} -> {det[key]}")
    prop = lab.propagation()
    print(f"poisoned [1, nan, 3]: sum={prop['sum']}, mean={prop['mean']}, "
          f"max={prop['max']}, min={prop['min']}")
    print(f"    column view [[1,nan],[3,4]]: max(dim=0) -> {prop['max_dim0_values']}")
    print(f"    argmax -> {prop['argmax']} (the NaN position); "
          f"nanmean -> {prop['nanmean']}")
    tools = lab.nan_tools()
    print(f"nan_to_num defaults -> {tools['nan_to_num_defaults']} "
          f"(bounds +/-{tools['default_bounds'][0]:.3e})")
    print(f"all-NaN edge: nanmean -> {tools['nanmean_all_nan']} (real behavior), "
          f"nan_to_num -> {tools['nan_to_num_all_nan']}")

    section("SECTION A2 — THE DETECTOR AND THE TRIPWIRE")
    check = lab.anomaly_check()
    print(f"clean graph in anomaly mode: grads finite = {check['clean_grads_finite']}")
    print(f"poisoned backward -> {check['poisoned']['raised']}")
    print(f"    forward traceback warning: {'Traceback of forward call' in str(check['forward_traceback_warning'])}")
    inf_check = lab.inf_backward_check()
    print(f"inf-only backward: anomaly raised = {inf_check['anomaly_raised']} "
          f"(grads {inf_check['grads']} — the honest gap, covered by isfinite)")
    native = lab.poisoned_native_module()
    print(f"log(0) in a real nn.Module -> {str(native['raised'])[:76]}")
    grads = lab.gradient_nan_detection()
    print(f"without anomaly mode: backward completes, grads = {grads['grads']}")
    trip = lab.training_tripwire()
    print(f"tripwire: log(0) fires at step {trip['log_zero_fired_at']}, "
          f"sqrt(neg) at step {trip['sqrt_negative_fired_at']}, "
          f"LR explosion at step {trip['lr_explosion_fired_at']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = NanAnomalyLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = NanAnomalyLabELI5Walkthrough().run()
    assert walked is lab or walked.tripwire_horizon == lab.tripwire_horizon

    section("SECTION D — VISUALIZATION")
    fig_path = NanAnomalyLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every value below was verified on
    # this build with margin, stable on CPU and GPU hosts alike.
    assert tax["log(0)"] == float("-inf")
    assert math.isnan(float(tax["sqrt(-1)"]))
    assert math.isnan(float(tax["tensor 0/0"]))
    assert tax["python 0.0/0.0"] == "ZeroDivisionError (Python raises for scalars)"
    assert math.isnan(float(tax["inf - inf"]))
    assert tax["fp32 1e38*10"] == float("inf")
    assert tax["fp64 1e38*10"] == 1e39  # finite: overflow is dtype-specific
    assert det["isnan"] == [False, True, False, False, False]
    assert det["isinf"] == [False, False, True, True, False]
    assert det["isfinite"] == [True, False, False, False, True]
    for key in ("sum", "mean", "max", "min"):
        assert math.isnan(float(prop[key])), f"{key} must be poisoned"
    # the real column story: [3.0, nan] — compare nan-aware (nan != nan)
    column_values = prop["max_dim0_values"]
    assert column_values[0] == 3.0 and math.isnan(float(column_values[1]))
    assert prop["argmax"] == 1  # NaN wins argmax
    assert prop["nanmean"] == 2.0
    assert tools["nan_to_num_defaults"] == [0.0, FP32_MAX, -FP32_MAX, 2.0]
    assert math.isnan(float(tools["nanmean_all_nan"])), "the REAL all-NaN behavior"
    assert tools["nan_to_num_all_nan"] == [0.0, 0.0, 0.0]
    assert check["clean_grads_finite"] is True
    raised = str(check["poisoned"]["raised"])
    assert "RuntimeError" in raised and "returned nan values" in raised
    assert "NaNBackwardBackward" in raised  # anomaly mode names the function
    assert "Traceback of forward call" in str(check["forward_traceback_warning"])
    assert "NaNBackward.apply" in str(check["forward_traceback_warning"])
    assert inf_check["anomaly_raised"] is False and not inf_check["grads_finite"]
    native_raised = str(native["raised"])
    assert "RuntimeError" in native_raised and "returned nan values" in native_raised
    assert "MmBackward0" in native_raised  # the native backward node is named
    assert "Traceback of forward call" in str(native["warning"])
    assert grads["grads_nan"] is True and grads["grads_finite"] is False
    assert trip["log_zero_fired_at"] == 2
    assert trip["sqrt_negative_fired_at"] == 3
    assert trip["lr_explosion_fired_at"] == 6  # verified deterministic
    assert len(trip["lr_explosion_losses"]) == 7
    assert edges.scenario_missing_value().startswith("all-NaN tensor -> nanmean = nan")
    assert "nan_to_num cleans it to [0.0, 0.0, 0.0]" in edges.scenario_missing_value()
    assert "sum = 0.0" in edges.scenario_empty_input()
    assert "RuntimeError" in edges.scenario_empty_input()
    assert "IndexError" in edges.scenario_empty_input()
    assert "mean = nan" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type() == (
        "isnan('x') -> caught TypeError; nanmean(int tensor) -> caught "
        "NotImplementedError; nan_to_num(list) -> caught TypeError"
    )
    assert "isfinite True" in edges.scenario_extreme_value()
    assert "1e-45/2 -> 0.0" in edges.scenario_extreme_value()
    assert "fp64 gives 1e+39" in edges.scenario_extreme_value()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 119 verified")


if __name__ == "__main__":
    main()
