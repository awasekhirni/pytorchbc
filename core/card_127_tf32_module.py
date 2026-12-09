"""
====================================================================
 Module Card 127 — Enabling TensorFloat-32 (TF32) on Ampere+ GPUs
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

TensorFloat-32 is the hotel keycard of the precision world: it is
cut in the shape of a float32 (the same eight exponent bits, so it
opens every door float32 opens), but it only carries ten fraction
bits, so the room numbers are printed coarser than the original
nineteen. On Ampere and newer NVIDIA GPUs the matmul hardware
(card 13) accepts these 19-bit keycards directly and multiplies
them far faster than full float32 — a speedup this CPU-only module
reports but cannot measure. This module verifies what CAN be
verified on a CUDA-less build: the flags exist, their initial
values, the set/get round-trips, the accepted precision strings,
and — honestly labelled as a simulation of the precision effect,
not the hardware mode — a bit-mask that reproduces TF32's ten
mantissa bits in plain CPU arithmetic, showing exactly how much
accuracy is spent and why the range is never the problem.

SECTION 2 — USE CASES

2.1 Accelerating fp32 training without code changes

The most attractive property of TF32 is that it requires zero
changes to a working fp32 pipeline. Instead of wrapping the model
in an autocast context (cards 125 and 126) or casting tensors to a
smaller dtype (card 08), you flip one global setting and every
float32 matmul and convolution on the accelerator quietly starts
running through the tensor cores with TF32's reduced internal
precision — while every tensor in your code remains an ordinary
float32. The card's pros list calls this "zero code
change", and it is the reason TF32 is often the first optimization
applied to a legacy training script: no dtype audits, no checkpoint
conversion, no data-loader edits, just a call to
torch.set_float32_matmul_precision('high') at startup. The
reported hardware payoff is large — vendor and community
benchmarks for A100-class GPUs quote up to roughly eight times
matmul throughput, a figure this CPU-only module narrates as
reported and never measures. The accuracy cost is equally
well-characterized: TF32 keeps ten mantissa bits where float32
keeps twenty-three, so each internal rounding spends a little
precision, which for training workloads is usually invisible next
to stochastic-gradient noise. The card's benchmark metrics name
the exact contract: faster matmul and conv, accuracy parity with
float32 for most workloads, tensors that stay float32 in user
code. This module verifies the knob behavior on a CUDA-less build
and demonstrates the precision effect with an honestly-labelled
CPU simulation, so the zero-code-change story rests on verified
API facts rather than folklore.

2.2 Recovering speed after disabling AMP

Mixed precision and TF32 overlap, and a common operational
sequence is moving from one to the other. A team that adopted
fp16 or bf16 autocast for speed sometimes has to disable it — a
custom kernel that misbehaves in 16-bit, a numerical bug that is
easier to diagnose at full precision, or a dependency that rejects
mixed dtypes — and the moment autocast turns off, training slows
back to full fp32 and the throughput dashboard goes red. TF32 is
the standard way to claw most of the speed back while keeping
every tensor float32: flipping matmul precision to 'high' and
enabling the cuDNN flag restores tensor-core execution for the
matmul and convolution dominated workloads without reintroducing
any 16-bit dtype into the pipeline. The recovery is partial —
TF32 accelerates matmuls and convolutions, not elementwise ops or
reductions — so the card's cons list is careful to say it "does
not affect non-matmul ops". The debugging scenario is where this
pattern shines: reproduce a numerical issue at 'highest' (full
fp32) with bitwise-identical kernels, fix it, then flip back to
'high' for speed. The module demonstrates the flip itself — the
set/get round-trip and the flag interaction — verified end-to-end
on this CPU-only build, with the hardware speedup narrated as the
reported fact it is. Profiling before and after (card 50) is the
companion skill: measure where the time actually goes before
assuming matmuls are the bottleneck worth a precision trade.

2.3 Research where bf16 is unavailable

Hardware generations decide which fast formats exist. bfloat16
(card 126) needs Ampere or newer NVIDIA GPUs or modern CPU matrix
extensions; fp16 tensor cores need Volta or newer; TF32 needs the
same Ampere generation but — critically — it accelerates code that
is already written in float32, which every GPU generation
executes. A research group on mixed hardware therefore reaches
for TF32 precisely where bf16 is off the table: older Ampere
data-center nodes where the ops team will not certify 16-bit
kernels, shared clusters where the job must run unchanged on
every node, or numerical-methods research where the deliverable is
a float32 pipeline and the precision knob must stay conservative.
TF32 also occupies a useful middle ground in the precision family
this trio of cards builds: its ten mantissa bits give it fp16-level
precision with the full float32 exponent range, so a workload that
needs the range of float32 but only the precision of fp16 can run
at tensor-core speed without any dtype changes. The comparison
table in this module — range, precision, and typical use for fp32,
fp16, bf16, and TF32, all from verified torch.finfo values — is
the decision aid for exactly that choice. Where the research
constraint is bit-exact reproducibility rather than speed, the
answer is the 'highest' setting this module verifies, which keeps
every matmul at full float32 precision at the cost of the
tensor-core path.

2.4 Configuring matmul precision explicitly for reproducible
experiments

Reproducible research needs reproducible arithmetic, and
matmul precision is an arithmetic setting most experiment trackers
never record. This module verifies the API surface that makes the
setting explicit: torch.set_float32_matmul_precision accepts
exactly three strings — 'highest' for full float32 matmuls, 'high'
for TF32, 'medium' for an even looser internal mode — and
torch.get_float32_matmul_precision reads the choice back, with the
round-trip asserted for every accepted string on this build. The
interaction with the older per-backend flag is also verified here:
setting 'high' or 'medium' flips
torch.backends.cuda.matmul.allow_tf32 to True, and 'highest'
flips it back to False, which is the same relationship the
documentation describes for CUDA hosts. The reproducibility
caution is worth stating plainly: TF32 changes bitwise results.
Two runs that differ only in the matmul precision setting produce
different low-order bits in every matmul output, so a pipeline
doing bit-exact comparisons — regression tests against golden
outputs, hash-based dataset checks, distributed runs comparing
parameter checksums — must pin 'highest' and say so. Recording the
precision string next to the random seed (card 37) in every
experiment log closes the gap. The module also documents the real
error behavior of an invalid setting, verified on this build: an
unknown string such as 'turbo' does not raise — it emits a
UserWarning that the call "has no effect" and leaves the setting
unchanged — while a non-string argument does raise RuntimeError.
Knowing which failures are loud and which are silent is half of
configuration hygiene.

2.5 Auditing numerical settings before strict tests ship

Before a numerics-sensitive product ships — a physics simulator,
a financial model, a medical-imaging pipeline — someone must
audit every knob that can change results. This module is that
audit for the TF32 family, and its verified findings on this
CUDA-less build read like a checklist. The two backend flags
exist and are readable without a GPU:
torch.backends.cuda.matmul.allow_tf32 reads False by default
(PyTorch changed this default away from True in the 1.12 era), and
torch.backends.cudnn.allow_tf32 reads True by default, meaning a
fresh process is already in a mixed state — convolutions may use
TF32 while matmuls may not, a asymmetry that surprises anyone who
assumes one switch governs everything. Both flags are settable
with the round-trip verified here, and torch's own precision
knob drives the matmul flag as described above. The audit's
 sharpest tool is the honest simulation: because the CPU build
cannot trigger the hardware mode, the module quantizes operands to
ten mantissa bits with an int32 bit-mask and shows the resulting
matmul error directly — worst observed relative error well under
one part in a thousand for the verified matrix size — which is the
same rounding TF32 performs internally on the tensor cores. A
strict test suite can then decide with numbers: if a one-in-a-
thousand per-matmul deviation breaks a golden-file comparison,
pin 'highest'; if the tolerance is one percent, TF32's cost is
two orders of magnitude inside budget.

2.6 Understanding what TF32 does to the bits

Precision settings are best understood at the bit level, and this
module teaches TF32's bits by direct manipulation. A float32
spends one sign bit, eight exponent bits, and twenty-three
fraction bits; TF32 keeps the sign and all eight exponent bits but
keeps only ten of the fraction bits, discarding the low thirteen —
which is exactly what the module's simulation does: view the
float32 tensor as int32, mask off the low thirteen bits with a
bitwise and, and view it back. The consequences fall out of the
arithmetic and are each verified here. Range is untouched: the
exponent field is intact, so a value like 1e-30 survives the mask
with its magnitude intact (about one part in a thousand off), and
even a float32 subnormal survives as nonzero — no underflow cliff
of the kind that kills fp16 (card 125). Precision is spent: the
masked matmul differs from the full-precision matmul by a small
relative error whose observed scale the module reports and bounds.
And specials pass through: inf and NaN keep their bit patterns,
since masking mantissa bits cannot disturb an exponent-only
encoding. The three-way family table — fp16 with five exponent and
ten fraction bits, bf16 with eight and seven, TF32 with eight and
ten, fp32 with eight and twenty-three — completes the picture and
is asserted cell by cell from the formats' machine-epsilon values,
giving a beginner the whole precision family on one axis: range
from the exponent, accuracy from the fraction.

2.7 Deciding when TF32's precision loss is acceptable

The decision framework for TF32 is a trade between three
quantities: how much precision the workload can spare, how much
speed the hardware offers, and how much scrutiny the results will
face. For training, the accepted answer is permissive: gradients
are already noisy, an error of a few parts in ten thousand per
matmul vanishes into the stochastic noise, and reported practice
across the community is to enable TF32 ('high') for training
matmuls and convolutions — the setting this module's decision
panel recommends. For evaluation and strict numerical testing the
answer flips: golden-file comparisons and bit-exact regression
tests see TF32's rounding as a failure even when the model is
fine, so those runs pin 'highest'. Between the extremes sit the
judgment calls, and the module's simulation gives the numbers that
decide them — if a downstream computation amplifies matmul error
(a matrix inverse, an eigensolver, an accumulation over millions
of rows), budget for the observed error scale before enabling
anything. Two structural caveats complete the table. TF32 only
touches matmul and convolution, so elementwise-heavy workloads
gain nothing and lose nothing. And bitwise determinism across
configurations is gone the moment TF32 is on: rerunning with a
different precision setting produces different low-order bits,
so any workflow that compares outputs bitwise must record the
setting alongside the seed. The module's decision panel encodes
exactly this guidance, with every hardware claim labelled
reported and every CPU-observed claim labelled verified.

2.8 Verifying hardware-conditional speedups honestly on CPU-only
builds

This card is fundamentally about a CUDA hardware mode, and the
build demonstrating it has no CUDA device — a tension this
module resolves by splitting every claim into verified and
reported bins and refusing to blur the line. Verified on this
build: the flags exist and read initial values of False
(cuda.matmul.allow_tf32) and True (cudnn.allow_tf32); both are
settable with clean round-trips; the three precision strings
round-trip through get_float32_matmul_precision; 'high' and
'medium' flip the matmul flag to True while 'highest' restores
False; an unknown string warns and does nothing while a non-string
raises RuntimeError; and CPU matmuls are bitwise identical with
the flag on or off — the honest proof that the hardware effect
cannot trigger here. Reported, never measured: the up-to-roughly
eight-times matmul throughput on A100-class hardware, the
Ampere-or-newer requirement, and production accuracy-parity
experience. The simulation bridges the two bins: it is clearly
labelled a simulation of the precision effect, not the hardware
mode, and it demonstrates the one thing a CPU can genuinely show —
what ten mantissa bits do to a matmul — while conceding what it
cannot: speed. This honesty pattern generalizes to every
hardware-conditional feature (cards 1 and 50 set it up): verify
the API surface, simulate the semantics, narrate the hardware
claims, and never let a demo imply a measurement that never
happened.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (validated on this
  build), CPU-only and headless; torch.cuda.is_available() is
  False here. Code branches on CUDA availability and never
  assumes a GPU.
- THE CENTRAL HONESTY RULE OF THIS CARD: TF32 is a CUDA matmul
  and convolution mode that CANNOT trigger on this CPU-only
  build. Verified here: CPU matmul results are bitwise identical
  with torch.backends.cuda.matmul.allow_tf32 True or False. All
  hardware effects (tensor cores, the reported up-to-roughly-8x
  A100-class matmul throughput, the Ampere+ requirement) are
  REPORTED facts, narrated and never measured or asserted.
- Verified on this build (torch 2.15.0+cpu, CUDA absent):
  torch.backends.cuda.matmul.allow_tf32 exists, initial value
  False, settable True/False with read-back;
  torch.backends.cudnn.allow_tf32 exists, initial value True,
  settable. The initial values are recorded, restored after every
  demonstration, and reported (they may differ on other hosts).
- Verified: torch.set_float32_matmul_precision accepts exactly
  'highest', 'high', 'medium'; torch.get_float32_matmul_precision
  reads each back (round-trip asserted); default on this build is
  'highest'; 'high'/'medium' set matmul.allow_tf32 True and
  'highest' sets it False (the documented interaction, verified
  here at the context level).
- Verified real error behavior: an INVALID precision string
  ('turbo') does NOT raise on this build — it emits a UserWarning
  ("... is not one of 'highest', 'high', or 'medium'; the current
  setFloat32MatmulPrecision call has no effect") and leaves the
  setting unchanged; a NON-STRING argument (None) raises
  RuntimeError ("expects a str"). Both are documented as observed;
  the card's implied "invalid string raises" is corrected in
  SECTION 7 accordingly.
- The SIMULATION: quantizing fp32 operands to 10 mantissa bits
  (view as int32, mask the low 13 bits with ~0x1FFF, view back)
  is a simulation of TF32's precision effect, NOT the hardware
  mode; it is labelled as such everywhere it appears. Verified
  margin: worst relative Frobenius error over 12 seeded trials at
  matrix size 64 is about 7.8e-4, asserted below 2e-3; for other
  inner dimensions the bound scales by sqrt(size/64).
- Verified format facts (asserted): fp32 mantissa bits 23 (eps
  1.19e-7), bf16 7 (eps 7.81e-3), fp16 10 (eps 9.77e-4); TF32 =
  1+8+10 = 19 bits with the same 8-bit exponent as fp32, so its
  standalone max (2 - 2**-10) * 2**127 is within 0.1 percent of
  fp32's max; a small-but-normal value (1e-30) survives the mask
  nonzero with its magnitude intact (ratio within [0.5, 2]);
  inf and NaN pass through the mask unchanged.
- All flag mutations in this module restore initial values
  (try/finally), so running it leaves the process as it found it.
- No network access and no external datasets; every module run
  stays well under 60 seconds.

SECTION 4 — SOURCE DATASETS

- No dataset exists or is needed. The card's input_dataset field
  states "None - this is a global setting affecting matmul/conv
  precision".
- All data is synthetic and self-generated (CC0): pairs of random
  matrices from torch.Generator().manual_seed(1000 + trial) for
  the simulation trials, plus constant probe tensors for the bit
  demos. Fully specified by the code in this file; no dataset
  name, URL, or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card is a torch.backends / precision-knob
  card; validated on 2.15.0+cpu.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: dataclasses, math, pathlib, typing,
  warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the TF32 bit-mask exists in exactly one function
  (mask_tf32_precision); every demo, the walkthrough, the figure,
  and the solutions call it rather than re-implementing it.
- Dataclasses: TF32Lab and its edge-case class are dataclass
  types, trivially instantiable, inspectable, and comparable.
- Single responsibility: format facts, the API audit, the
  simulation, edge failures, teaching, and plotting never mix in
  one method.
- Fail fast: the constructor validates matrix_size, trials, and
  mask_low_bits with actionable TypeError / ValueError messages.
- Leave no trace: every global-flag mutation runs inside
  try/finally and restores the initial values, because a module
  that audits settings must not silently change them.
- Reproducibility: SEED-derived per-trial generators fix every
  matrix; the simulation's error bound is asserted with the
  verified margin; hardware speedups are never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): format_table returns the three-format
  finfo facts plus TF32's 19-bit layout (1+8+10, mantissa bits
  derived from eps and asserted: fp32 23, bf16 7, fp16 10; TF32
  eps == 2**-10 == fp16 eps; TF32 standalone max within 0.1
  percent of fp32 max). api_surface_report returns the observed
  initial values (on this build matmul.allow_tf32 False,
  cudnn.allow_tf32 True), verifies the set/read round-trip for
  both flags and all three precision strings, verifies the
  'high'/'medium' -> True and 'highest' -> False interaction, and
  restores every initial value (asserted). cpu_invariance_check
  reports (and on this CPU-only build asserts) that CPU matmul is
  bitwise identical with the flag on and off. simulate_tf32_matmul
  returns per-trial relative errors (worst about 7.8e-4 at size
  64, all below the verified 2e-3 bound, asserted) plus the range
  story: 1e-30 survives the mask nonzero with ratio within
  [0.5, 2.0], and the same value is exactly 0.0 in fp16 (the
  card 125 contrast). mask_behavior shows inf, NaN and ordinary
  values passing through the mask unchanged (asserted).
- Edge cases (Section B): missing value — the CUDA-less read of
  both flags with their real initial values, reported (no
  exception: the flags exist without a GPU); empty input —
  TF32Lab(matrix_size=0) raises ValueError (caught, printed);
  wrong type — set_float32_matmul_precision(None) raises
  RuntimeError (caught, printed) and the invalid string 'turbo'
  emits a UserWarning with no effect and no exception (the real
  behavior on this build, caught and printed); extreme value —
  the mask passes +-inf and NaN through unchanged (asserted,
  printed).
- Walkthrough (Section C): five "STEP k/5" lines narrate the
  19-bit layout, the verified knob surface, the honest simulation,
  the observed error and range behavior, and the decision.
- Figure: figures/fig_card_127_tf32.png — (a) TF32's bit layout
  drawn against fp32/bf16/fp16, (b) the honest simulation's error
  distribution with the observed scale and verified bound
  (labelled a simulation), (c) the decision table (knobs, observed
  on this build, and the narrated GPU meaning). Non-blank, dpi=150.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 127 verified" only if
  all of them hold.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — API prover: verify the precision-knob surface —
set_float32_matmul_precision round-trips for each accepted string,
and the real behavior of bad arguments. Hint: use
torch.get_float32_matmul_precision for the read-back, catch the
UserWarning (not an exception) for an unknown string, and catch
RuntimeError for a non-string argument.

Exercise 2 — Simulation prover: quantize fp32 operands to 10
mantissa bits with the int32 bit-mask, assert the masked-matmul
relative error stays within the verified bound, and assert
small-but-normal values survive the mask. Hint: the module's
mask_tf32_precision does the masking; the bound at matrix size 64
is 2e-3, scaled by sqrt(size/64) for other sizes.

Exercise 3 — Bit-layout prover: derive each format's mantissa-bit
count from its machine epsilon and assert the three-way table
matches — fp32 23, bf16 7, fp16 10, TF32 10 with 8 exponent bits.
Hint: eps == 2**-mantissa_bits for these binary formats; TF32's
eps equals fp16's because both keep 10 fraction bits.

SECTION 9 — HOW TO RUN

    python card_127_tf32_module.py

Saves figure figures/fig_card_127_tf32.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike; on GPU hosts the hardware effects this
module narrates become measurable, but this module never measures
them.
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

matplotlib.use("Agg")  # must run before pyplot is imported
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: the trial matrices are identical every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The accepted precision strings, verified on this build.
PRECISION_STRINGS: Tuple[str, ...] = ("highest", "high", "medium")

# The verified error bound of the simulation at matrix size 64
# (worst observed over 12 seeded trials: about 7.8e-4).
SIMULATION_BOUND_AT_64 = 2e-3


def mask_tf32_precision(tensor: torch.Tensor,
                        low_bits: int = 13) -> torch.Tensor:
    """
    Quantize an fp32 tensor to TF32's 10 mantissa bits — A
    SIMULATION OF THE PRECISION EFFECT, NOT THE HARDWARE MODE.

    TF32 keeps fp32's sign and 8 exponent bits but only the top 10
    of fp32's 23 fraction bits; zeroing the low 23 - 10 = 13 bits
    with an int32 view reproduces that rounding in plain CPU
    arithmetic. The hardware mode itself only exists on Ampere+
    CUDA devices.

    Parameters
    ----------
    tensor : torch.Tensor
        A float32 tensor (any shape).
    low_bits : int
        How many low mantissa bits to zero (13 for TF32).

    Returns
    -------
    torch.Tensor
        A new float32 tensor with the low mantissa bits cleared.
    """
    if tensor.dtype != torch.float32:
        raise TypeError(
            f"tensor must be float32, got {tensor.dtype}"
        )
    # ~((1 << low_bits) - 1) keeps every bit except the low ones.
    keep_mask = ~((1 << low_bits) - 1)
    return (tensor.view(torch.int32) & keep_mask).view(torch.float32)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TF32Lab:
    """
    The "keycard cutter" lab: verifies the TF32 API surface on
    whatever build it runs on, proves the hardware effect cannot
    trigger on a CPU-only build, and demonstrates the precision
    semantics with an honestly-labelled bit-mask simulation.

    Attributes
    ----------
    matrix_size : int
        Side length of the square matrices in the simulation.
    trials : int
        Number of seeded simulation trials (more = a fuller error
        distribution, all deterministic).
    mask_low_bits : int
        Low mantissa bits zeroed by the simulation (13 = TF32).
    """

    matrix_size: int = 64
    trials: int = 12
    mask_low_bits: int = 13

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with clear messages."""
        for name in ("matrix_size", "trials", "mask_low_bits"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
        if not 2 <= self.matrix_size <= 4096:
            raise ValueError(
                f"matrix_size must be within [2, 4096], got "
                f"{self.matrix_size}"
            )
        if self.trials < 1:
            raise ValueError(f"trials must be >= 1, got {self.trials}")
        if not 0 <= self.mask_low_bits <= 23:
            # 0 keeps all mantissa bits; 23 keeps none (sign+exponent
            # only) — both extremes are legitimate teaching cases.
            raise ValueError(
                f"mask_low_bits must be within [0, 23], got "
                f"{self.mask_low_bits}"
            )

    # ------------------------------------------------------------------
    # Format facts (the precision family)
    # ------------------------------------------------------------------
    def format_table(self) -> Dict[str, Dict[str, float]]:
        """
        The three real formats from torch.finfo plus TF32's 19-bit
        layout, with mantissa bits derived from each machine epsilon.

        TF32 has no torch dtype, so its facts are computed from its
        definition: sign + 8 exponent bits + 10 fraction bits.
        """
        rows: Dict[str, Dict[str, float]] = {}
        for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16),
                         ("fp16", torch.float16)):
            info = torch.finfo(dt)
            mantissa_bits = int(round(-math.log2(info.eps)))
            rows[name] = {
                "bits": float(info.bits),
                "max": float(info.max),
                "eps": float(info.eps),
                "mantissa_bits": float(mantissa_bits),
                "exponent_bits": float(info.bits - 1 - mantissa_bits),
            }
        # TF32: 1 sign + 8 exponent + 10 fraction = 19 bits; the same
        # exponent field as fp32, so nearly fp32's max; eps equal to
        # fp16's (both keep 10 fraction bits).
        tf32_max = (2.0 - 2.0 ** -10) * 2.0 ** 127
        rows["tf32"] = {
            "bits": 19.0,
            "max": tf32_max,
            "eps": 2.0 ** -10,
            "mantissa_bits": 10.0,
            "exponent_bits": 8.0,
        }
        return rows

    # ------------------------------------------------------------------
    # The API surface, verified on this build (and left unchanged)
    # ------------------------------------------------------------------
    def api_surface_report(self) -> Dict[str, object]:
        """
        Audit every TF32-related knob: initial values, set/read
        round-trips, the precision-string interaction — restoring
        every initial value before returning (leave no trace).
        """
        initial_matmul = torch.backends.cuda.matmul.allow_tf32
        initial_cudnn = torch.backends.cudnn.allow_tf32
        initial_precision = torch.get_float32_matmul_precision()
        try:
            # Both backend flags are settable and read back, verified.
            torch.backends.cuda.matmul.allow_tf32 = True
            matmul_reads_true = (
                torch.backends.cuda.matmul.allow_tf32 is True
            )
            torch.backends.cuda.matmul.allow_tf32 = False
            matmul_reads_false = (
                torch.backends.cuda.matmul.allow_tf32 is False
            )
            torch.backends.cudnn.allow_tf32 = False
            cudnn_reads_false = torch.backends.cudnn.allow_tf32 is False
            torch.backends.cudnn.allow_tf32 = True
            cudnn_reads_true = torch.backends.cudnn.allow_tf32 is True

            # The precision knob: round-trip for each accepted string,
            # and the interaction with the matmul flag.
            roundtrips: Dict[str, bool] = {}
            interaction: Dict[str, bool] = {}
            for level in PRECISION_STRINGS:
                torch.set_float32_matmul_precision(level)
                roundtrips[level] = (
                    torch.get_float32_matmul_precision() == level
                )
                interaction[level] = (
                    torch.backends.cuda.matmul.allow_tf32 is True
                )
            torch.set_float32_matmul_precision("highest")
            interaction["highest"] = (
                torch.backends.cuda.matmul.allow_tf32 is False
            )
            return {
                "matmul_allow_tf32_initial": initial_matmul,
                "cudnn_allow_tf32_initial": initial_cudnn,
                "precision_initial": initial_precision,
                "matmul_settable": matmul_reads_true and matmul_reads_false,
                "cudnn_settable": cudnn_reads_true and cudnn_reads_false,
                "precision_roundtrips": roundtrips,
                "interaction_high_medium_sets_true": (
                    interaction["high"] and interaction["medium"]
                ),
                "interaction_highest_sets_false": interaction["highest"],
                "cuda_available": torch.cuda.is_available(),
            }
        finally:
            # A module that audits settings must not silently change
            # them: restore everything this method touched.
            torch.set_float32_matmul_precision(initial_precision)
            torch.backends.cuda.matmul.allow_tf32 = initial_matmul
            torch.backends.cudnn.allow_tf32 = initial_cudnn

    def cpu_invariance_check(self) -> Dict[str, object]:
        """
        The honest proof that the hardware effect cannot fire on
        CPU: the same matmul is bitwise identical with the TF32 flag
        on and off. (On CUDA hosts the flag genuinely changes kernel
        selection, so only the CPU branch asserts equality.)
        """
        generator = torch.Generator().manual_seed(SEED)
        a = torch.randn(self.matrix_size, self.matrix_size,
                        generator=generator)
        b = torch.randn(self.matrix_size, self.matrix_size,
                        generator=generator)
        initial = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.no_grad():
                off = a @ b
            torch.backends.cuda.matmul.allow_tf32 = True
            with torch.no_grad():
                on = a @ b
        finally:
            torch.backends.cuda.matmul.allow_tf32 = initial
        bitwise_equal = bool(torch.equal(off, on))
        return {
            "bitwise_equal": bitwise_equal,
            "cuda_available": torch.cuda.is_available(),
            "explanation": (
                "CPU matmul ignores the TF32 flag: the hardware mode "
                "needs Ampere+ CUDA tensor cores"
            ),
        }

    # ------------------------------------------------------------------
    # The honest simulation (labelled everywhere as a simulation)
    # ------------------------------------------------------------------
    def simulation_bound(self) -> float:
        """
        The verified error bound of the simulation, scaled by the
        square root of the inner dimension (the error of a
        random-sign dot product grows with sqrt of its length).
        """
        return SIMULATION_BOUND_AT_64 * math.sqrt(self.matrix_size / 64.0)

    def simulate_tf32_matmul(self) -> Dict[str, object]:
        """
        A SIMULATION OF TF32'S PRECISION EFFECT (not the hardware
        mode): quantize both operands to 10 mantissa bits with the
        int32 bit-mask and compare the matmul against full fp32.

        Verified margin at size 64: worst relative Frobenius error
        over 12 seeded trials is about 7.8e-4, well under the 2e-3
        bound asserted here.
        """
        errors: List[float] = []
        for trial in range(self.trials):
            generator = torch.Generator().manual_seed(1000 + trial)
            a = torch.randn(self.matrix_size, self.matrix_size,
                            generator=generator)
            b = torch.randn(self.matrix_size, self.matrix_size,
                            generator=generator)
            reference = a @ b
            masked = (mask_tf32_precision(a, self.mask_low_bits)
                      @ mask_tf32_precision(b, self.mask_low_bits))
            rel = ((masked - reference).norm()
                    / reference.norm()).item()
            errors.append(rel)
        worst = max(errors)
        # The range story: the mask touches only mantissa bits, so a
        # small-but-normal value survives with its magnitude intact —
        # no fp16-style underflow cliff (card 125's contrast).
        tiny = torch.tensor([1e-30, 1e-20, 2.0 ** -100])
        masked_tiny = mask_tf32_precision(tiny, self.mask_low_bits)
        ratios = (masked_tiny / tiny)
        return {
            "errors": errors,
            "worst_error": worst,
            "bound": self.simulation_bound(),
            "within_bound": bool(worst <= self.simulation_bound()),
            "error_is_nonzero": bool(worst > 0.0),
            "tiny_values": tiny.tolist(),
            "masked_tiny_values": masked_tiny.tolist(),
            "tiny_all_nonzero": bool((masked_tiny != 0).all()),
            "tiny_ratios_within_half_and_two": bool(
                ((ratios >= 0.5) & (ratios <= 2.0)).all()
            ),
            "tiny_in_fp16": float(
                torch.tensor(1e-30).to(torch.float16).item()
            ),
            "label": ("simulation of the precision effect — not the "
                      "hardware mode (which needs Ampere+ CUDA)"),
        }

    def mask_behavior(self) -> Dict[str, object]:
        """
        What the bit-mask does to special values: inf and NaN keep
        their bit patterns (their encodings live in the exponent
        field, which the mask never touches); ordinary values lose
        only low mantissa bits.
        """
        specials = torch.tensor([float("inf"), float("-inf"),
                                 float("nan"), 1.0, -2.5])
        masked = mask_tf32_precision(specials, self.mask_low_bits)
        return {
            "inf_stays_inf": bool(torch.isinf(masked[0]).item()),
            "neg_inf_stays_inf": bool(torch.isinf(masked[1]).item()),
            "nan_stays_nan": bool(torch.isnan(masked[2]).item()),
            "one_unchanged": bool(masked[3].item() == 1.0),
            "minus_two_point_five_unchanged": bool(
                masked[4].item() == -2.5
            ),
            "original": specials.tolist(),
            "masked": masked.tolist(),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TF32LabEdgeCases:
    """
    The four canonical failure shapes, adapted to this card: reading
    the flags on a CUDA-less build, an empty matmul request, bad
    precision arguments, and the mask applied to extreme values.

    Every scenario either catches its documented exception or
    reports its verified observed behavior as a printable line.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the GPU is missing. Both TF32 flags still
        exist and read their real initial values on this CUDA-less
        build (verified: matmul False, cudnn True here) — but they
        are inert, because CPU matmul is unaffected by them.
        """
        report = TF32Lab().api_surface_report()
        invariance = TF32Lab().cpu_invariance_check()
        return (
            f"no CUDA device, yet the flags read: matmul.allow_tf32="
            f"{report['matmul_allow_tf32_initial']}, "
            f"cudnn.allow_tf32={report['cudnn_allow_tf32_initial']} "
            f"(initial values on this build); CPU matmul bitwise "
            f"unchanged with the flag on/off="
            f"{invariance['bitwise_equal']} — inert without a GPU "
            "[verified]"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: a zero-size matmul request is rejected early."""
        try:
            TF32Lab(matrix_size=0)  # type: ignore[arg-type]
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type, two shapes, both verified on this build: a
        non-string precision argument (None) RAISES RuntimeError;
        an invalid precision string ('turbo') does NOT raise — it
        warns that the call has no effect and leaves the setting
        unchanged.
        """
        lines: List[str] = []
        try:
            torch.set_float32_matmul_precision(None)  # type: ignore[arg-type]
            lines.append("set_float32_matmul_precision(None): no error "
                         "(unexpected)")
        except RuntimeError as exc:
            lines.append(f"caught RuntimeError: {exc}")
        before = torch.get_float32_matmul_precision()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.set_float32_matmul_precision("turbo")
        after = torch.get_float32_matmul_precision()
        warned = any("no effect" in str(w.message) for w in caught)
        lines.append(
            f"invalid string 'turbo': warns={warned}, setting unchanged "
            f"({'yes' if before == after else 'NO'}), no exception on "
            "this build [verified]"
        )
        torch.set_float32_matmul_precision("highest")  # polite restore
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the mask applied to +-inf and NaN. The
        specials pass through unchanged (their encodings live in
        the exponent field, which the mask never touches) —
        verified.
        """
        result = TF32Lab().mask_behavior()
        return (
            f"mask(inf) is inf: {result['inf_stays_inf']}, "
            f"mask(-inf) is inf: {result['neg_inf_stays_inf']}, "
            f"mask(NaN) is NaN: {result['nan_stays_nan']}, "
            f"mask(1.0)==1.0: {result['one_unchanged']}, "
            f"mask(-2.5)==-2.5: {result['minus_two_point_five_unchanged']} "
            "[verified]"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TF32ELI5Walkthrough:
    """
    Narrates the TF32 story in five steps on toy data, in plain
    language: the 19-bit keycard, the verified knobs, the honest
    simulation, the observed error and range behavior, and the
    decision.
    """

    def run(self) -> Dict[str, object]:
        """Walk the five steps and return the verified results."""
        lab = TF32Lab()
        facts = lab.format_table()

        print("STEP 1/5 — the keycard: TF32's 19 bits")
        for name in ("fp32", "tf32", "bf16", "fp16"):
            row = facts[name]
            print(f"        {name}: 1 + {row['exponent_bits']:.0f} + "
                  f"{row['mantissa_bits']:.0f} = {row['bits']:.0f} bits "
                  f"(eps {row['eps']:.2e}, max {row['max']:.3e})")

        print("STEP 2/5 — the knobs, verified on this build")
        report = lab.api_surface_report()
        print(f"        matmul.allow_tf32 initial "
              f"{report['matmul_allow_tf32_initial']}, cudnn.allow_tf32 "
              f"initial {report['cudnn_allow_tf32_initial']}; "
              f"'{report['precision_initial']}' default; "
              "set/get round-trips: "
              f"{report['precision_roundtrips']}")

        print("STEP 3/5 — the honest simulation: mask 13 low mantissa bits")
        sim = lab.simulate_tf32_matmul()
        print(f"        {sim['label']}")
        print(f"        masked matmul vs full fp32, worst relative error "
              f"over {lab.trials} trials: {sim['worst_error']:.2e} "
              f"(bound {sim['bound']:.1e}, within="
              f"{sim['within_bound']})")

        print("STEP 4/5 — what survives: the range is intact")
        print(f"        1e-30 after the mask: {sim['masked_tiny_values'][0]:.3e}"
              f" (nonzero={sim['tiny_all_nonzero']}, ratios in [0.5, 2]: "
              f"{sim['tiny_ratios_within_half_and_two']}); the same value "
              f"in fp16: {sim['tiny_in_fp16']:.1f} (card 125's cliff)")

        print("STEP 5/5 — the decision (narrated for GPU, verified for CPU)")
        invariance = lab.cpu_invariance_check()
        print(f"        on this build: CPU matmul bitwise unchanged "
              f"={invariance['bitwise_equal']} — the speedup needs "
              "Ampere+ tensor cores (reported, up to ~8x on A100-class "
              "hardware; never measured here)")
        return {"facts": facts, "report": report, "simulation": sim,
                "invariance": invariance}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TF32LabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self,
             simulation: Dict[str, object],
             report: Dict[str, object],
             facts: Dict[str, Dict[str, float]],
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) TF32's bit layout against the family, (b) the
        honest simulation's error distribution, (c) the decision
        table. Returns the saved path.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4),
                                 constrained_layout=True)
        self._panel_bits(axes[0], facts)
        self._panel_simulation(axes[1], simulation)
        self._panel_decision(axes[2], report)
        fig.suptitle("Card 127 — TensorFloat-32: API verified on this "
                     "CPU-only build; hardware speedups reported, never "
                     "measured")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_127_tf32.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_bits(self, ax, facts: Dict[str, Dict[str, float]]) -> None:
        """Panel (a): the four bit layouts, TF32 highlighted."""
        ax.set_title("(a) input: TF32's 19 bits vs the family")
        ax.set_xlim(0, 34)
        ax.set_ylim(0, 5.8)
        ax.axis("off")
        layouts = [
            ("fp32", facts["fp32"]["exponent_bits"],
             facts["fp32"]["mantissa_bits"], False),
            ("TF32", facts["tf32"]["exponent_bits"],
             facts["tf32"]["mantissa_bits"], True),
            ("bf16", facts["bf16"]["exponent_bits"],
             facts["bf16"]["mantissa_bits"], False),
            ("fp16", facts["fp16"]["exponent_bits"],
             facts["fp16"]["mantissa_bits"], False),
        ]
        colors = {"sign": "#ef9a9a", "exp": "#ffe082", "man": "#a5d6a7"}
        for row, (name, e_bits, m_bits, highlighted) in enumerate(
                layouts):
            y = 4.4 - row * 1.05
            x = 5.5
            edge = "#d84315" if highlighted else "#37474f"
            width_line = 2.2 if highlighted else 0.8
            for width, kind in ((1, "sign"), (e_bits, "exp"),
                               (m_bits, "man")):
                ax.add_patch(Rectangle((x, y), width, 0.7,
                                       facecolor=colors[kind],
                                       edgecolor=edge,
                                       linewidth=width_line))
                if width >= 3:
                    ax.text(x + width / 2, y + 0.35, str(width),
                            ha="center", va="center", fontsize=8)
                x += width
            ax.text(5.0, y + 0.35, name, ha="right", va="center",
                    fontsize=10, fontweight="bold" if highlighted
                    else "normal", color=edge)
        handles = [Rectangle((0, 0), 1, 1, facecolor=colors[k],
                             edgecolor="#37474f")
                   for k in ("sign", "exp", "man")]
        ax.legend(handles, ["sign", "exponent (range)",
                            "fraction (precision)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  fontsize=8, ncol=3)
        ax.text(17, 0.32, "TF32 = fp32's exponent + fp16's fraction:\n"
                         "fp32 range, fp16-level precision",
                ha="center", fontsize=8, style="italic")

    def _panel_simulation(self, ax, simulation: Dict[str, object]) -> None:
        """Panel (b): the honestly-labelled simulation's error scale."""
        ax.set_title("(b) process: the honest simulation")
        errors = simulation["errors"]  # type: ignore
        positions = range(1, len(errors) + 1)
        ax.bar(positions, errors, color="#1565c0",
               label="relative error per trial")
        ax.axhline(simulation["worst_error"], color="#ef6c00",
                   linestyle=":", linewidth=1.4,
                   label=f"worst {simulation['worst_error']:.2e}")
        ax.axhline(simulation["bound"], color="#b71c1c",
                   linestyle="--", linewidth=1.4,
                   label=f"verified bound {simulation['bound']:.1e}")
        ax.set_xlabel("seeded trial")
        ax.set_ylabel("masked vs full matmul, relative error")
        ax.grid(True, axis="y", alpha=0.3)
        ax.text(0.5, 0.96,
                str(simulation["label"]),
                transform=ax.transAxes, ha="center", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round", facecolor="#fffde7"))
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  fontsize=7.5)

    def _panel_decision(self, ax, report: Dict[str, object]) -> None:
        """Panel (c): the decision table (GPU effects narrated)."""
        ax.set_title("(c) outcome: the decision table")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        rows = [
            ("knob", "observed on this build", "on Ampere+ GPUs "
             "(narrated)"),
            ("matmul.allow_tf32 = False", "initial value here (verified)",
             "full-precision fp32 matmuls"),
            ("matmul.allow_tf32 = True", "settable, reads back "
             "(verified)", "TF32 matmuls, reported speedup"),
            ("set_float32_matmul_precision\n('highest')",
             "round-trips; flag -> False (verified)",
             "full fp32 — use for strict tests"),
            ("set_float32_matmul_precision\n('high' / 'medium')",
             "round-trips; flag -> True (verified)",
             "TF32 / looser matmuls for training"),
            ("cudnn.allow_tf32 = True", "initial value here (verified)",
             "TF32 convolutions on Ampere+"),
        ]
        col_x = (0.2, 3.6, 6.9)
        col_w = (3.3, 3.2, 2.9)
        for r, row in enumerate(rows):
            y = 8.6 - r * 1.45
            for c, cell in enumerate(row):
                face = "#e3f2fd" if r == 0 else "#ffffff"
                ax.add_patch(Rectangle((col_x[c], y), col_w[c], 1.3,
                                       facecolor=face,
                                       edgecolor="#37474f",
                                       linewidth=0.7))
                ax.text(col_x[c] + col_w[c] / 2, y + 0.65, cell,
                        ha="center", va="center", fontsize=6.3,
                        linespacing=1.25)
        ax.text(5.0, 0.4, "speedups are reported vendor/community figures "
                          "requiring\nAmpere+ CUDA hardware — never measured "
                          "on this CPU-only build",
                ha="center", fontsize=7, style="italic", color="#b71c1c")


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
    """Run every section and finish with self-checks (clean exit = pass)."""
    section("SECTION A — HAPPY PATH: the format, the verified API surface, "
            "the honest simulation")
    lab = TF32Lab()
    facts = lab.format_table()
    print("the precision family (finfo + TF32's 19-bit definition):")
    for name in ("fp32", "tf32", "bf16", "fp16"):
        row = facts[name]
        print(f"  {name:<5} bits {row['bits']:.0f} "
              f"(1+{row['exponent_bits']:.0f}+{row['mantissa_bits']:.0f}), "
              f"max {row['max']:.4e}, eps {row['eps']:.2e}")

    report = lab.api_surface_report()
    print(f"API audit (all values restored afterwards): matmul.allow_tf32 "
          f"initial {report['matmul_allow_tf32_initial']}, "
          f"cudnn.allow_tf32 initial {report['cudnn_allow_tf32_initial']}, "
          f"precision initial '{report['precision_initial']}'")
    print(f"  settable: matmul={report['matmul_settable']}, "
          f"cudnn={report['cudnn_settable']}; round-trips "
          f"{report['precision_roundtrips']}; "
          f"'high'/'medium' -> True: "
          f"{report['interaction_high_medium_sets_true']}, 'highest' -> "
          f"False: {report['interaction_highest_sets_false']}")

    invariance = lab.cpu_invariance_check()
    print(f"CPU invariance: bitwise identical with flag on/off = "
          f"{invariance['bitwise_equal']} ({invariance['explanation']})")

    sim = lab.simulate_tf32_matmul()
    print(f"THE HONEST SIMULATION — {sim['label']}")
    print(f"  worst masked-vs-full relative error over {lab.trials} seeded "
          f"trials: {sim['worst_error']:.2e} <= bound "
          f"{sim['bound']:.1e} (within={sim['within_bound']})")
    print(f"  range intact: 1e-30 -> {sim['masked_tiny_values'][0]:.3e} "
          f"(nonzero={sim['tiny_all_nonzero']}, ratios in [0.5,2]: "
          f"{sim['tiny_ratios_within_half_and_two']}); the same value in "
          f"fp16: {sim['tiny_in_fp16']:.1f}")

    behavior = lab.mask_behavior()
    print(f"mask on specials: inf->{behavior['inf_stays_inf']}, "
          f"-inf->{behavior['neg_inf_stays_inf']}, "
          f"NaN->{behavior['nan_stays_nan']}, 1.0->"
          f"{behavior['one_unchanged']}, -2.5->"
          f"{behavior['minus_two_point_five_unchanged']}")
    print("NOTE: the reported up-to-~8x matmul throughput on A100-class "
          "hardware requires Ampere+ CUDA tensor cores — narrated, never "
          "measured on this CPU-only build.")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TF32LabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = TF32ELI5Walkthrough().run()
    assert isinstance(walked, dict) and "simulation" in walked

    section("SECTION D — VISUALIZATION")
    fig_path = TF32LabVisualizer().plot(sim, report, facts)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Format facts — the exact observed values and derived bit budgets.
    assert facts["fp32"]["mantissa_bits"] == 23, "fp32 keeps 23"
    assert facts["bf16"]["mantissa_bits"] == 7, "bf16 keeps 7"
    assert facts["fp16"]["mantissa_bits"] == 10, "fp16 keeps 10"
    assert facts["tf32"]["bits"] == 19, "TF32 is 19 bits"
    assert facts["tf32"]["mantissa_bits"] == 10, "TF32 keeps 10"
    assert facts["tf32"]["exponent_bits"] == 8, "TF32 keeps fp32's 8"
    assert facts["tf32"]["eps"] == facts["fp16"]["eps"], "TF32 eps == fp16"
    # TF32's standalone max: fp32's 8-bit exponent, so within 0.1 percent.
    assert 0.999 <= facts["tf32"]["max"] / facts["fp32"]["max"] <= 1.0
    # API surface — every verified round-trip and interaction.
    assert report["precision_roundtrips"] == {
        "highest": True, "high": True, "medium": True}
    assert report["matmul_settable"] and report["cudnn_settable"]
    assert report["interaction_high_medium_sets_true"]
    assert report["interaction_highest_sets_false"]
    # The audit left no trace (this build's initial values restored).
    assert torch.get_float32_matmul_precision() == report["precision_initial"]
    assert (torch.backends.cuda.matmul.allow_tf32
            == report["matmul_allow_tf32_initial"])
    assert torch.backends.cudnn.allow_tf32 == report["cudnn_allow_tf32_initial"]
    # CPU invariance — the honest proof the hardware mode cannot fire.
    if not torch.cuda.is_available():
        assert invariance["bitwise_equal"], "CPU matmul must be unchanged"
    # The simulation — verified margin and honest labels.
    assert sim["within_bound"], "simulation error must be within bound"
    assert sim["error_is_nonzero"], "precision must actually be spent"
    assert "not the hardware mode" in str(sim["label"])
    assert sim["tiny_all_nonzero"], "small normals must survive the mask"
    assert sim["tiny_ratios_within_half_and_two"], "magnitudes intact"
    assert sim["tiny_in_fp16"] == 0.0, "the fp16 contrast (card 125)"
    # Specials pass through the mask.
    assert behavior["inf_stays_inf"] and behavior["neg_inf_stays_inf"]
    assert behavior["nan_stays_nan"]
    assert behavior["one_unchanged"] and behavior[
        "minus_two_point_five_unchanged"]
    # Edge cases caught/documented as observed.
    missing = edges.scenario_missing_value()
    assert "inert without a GPU" in missing
    assert "matmul.allow_tf32=False" in missing, "real initial values"
    assert "cudnn.allow_tf32=True" in missing
    assert edges.scenario_empty_input().startswith("caught ValueError")
    wrong = edges.scenario_wrong_type()
    assert "caught RuntimeError" in wrong
    assert "no exception on this build" in wrong  # the honest real behavior
    assert "warns=True" in wrong
    extreme = edges.scenario_extreme_value()
    assert "mask(inf) is inf: True" in extreme
    assert "mask(NaN) is NaN: True" in extreme
    # Figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 127 verified")


if __name__ == "__main__":
    main()
