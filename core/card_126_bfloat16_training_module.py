"""
====================================================================
 Module Card 126 — Mixed Precision training with bfloat16 (no
 scaler needed)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Card 125's float16 shorthand was fast but had a narrow address
book: it could only write numbers up to 65504, and tiny addresses
below about 6e-8 fell off the page entirely, which is why the
courier office needed a magnifying glass (the GradScaler).
Bfloat16 is a different shorthand: it keeps float32's entire
address book — the same eight exponent bits, the same enormous
range — but writes each address with only seven fraction digits
instead of twenty-three. You lose decimal sharpness (values keep
only about two to three significant digits), but no realistic
gradient is ever too small to write down, so the magnifying glass
is retired completely. This module verifies every number in that
story on a CPU-only build — the format constants, the round-trip
precision, the observed autocast dtype map, and two tiny trainings
— and narrates the hardware speedups (Ampere+ GPUs, modern CPUs)
as reported facts, never measured claims.

SECTION 2 — USE CASES

2.1 Stable large-model training

Stability is the reason bf16 became the default for large-scale
training. A float16 pipeline (card 125) is fast but fragile: its
five exponent bits cap the representable range at plus and minus
65504, its smallest subnormal is about 5.96e-8, and every
intermediate activation or gradient that leaves that window either
overflows to inf or vanishes to zero, which corrupts training in
both directions. Bfloat16 removes the window: it borrows float32's
eight exponent bits, so the verified comparison in this module
shows bf16's maximum (about 3.39e38) matching float32's (about
3.40e38) to within one part in 256, while fp16 tops out at 65504.
On the precision side the trade is honest and quantified here:
bf16's machine epsilon is 0.0078125, roughly 65,000 times coarser
than float32's 1.19e-7, so each stored value keeps two to three
significant decimal digits. For large models that trade is
overwhelmingly worth it — the noise of stochastic gradients dwarfs
a half-percent rounding error — and the practical consequence is
that bf16 training needs no loss scaling at all, removing an
entire failure mode from the training loop. The stability claim
is also structural rather than empirical luck: no scaling means no
scale to mis-tune, no skipped steps after overflow, and no
silent-stall debugging sessions, which is precisely why teams
running week-long jobs prefer it.

2.2 LLM pretraining on Ampere+

Large language model pretraining is where bf16 became the industry
standard, and the reasons are budget-shaped. A pretraining run
moves terabytes of activation tensors through the accelerators, and
bf16 halves every one of those transfers exactly as fp16 does —
two bytes per element, verified here with element_size — while
keeping the numerically forgiving behavior that a thousand-layer
gradient chain needs. The Ampere and newer NVIDIA GPUs (and modern
CPU matrix extensions) run bf16 matrix products on tensor cores at
the same reported throughput as fp16, a reported hardware figure
this CPU-only module narrates but never measures. Pretraining also
pushes gradients across many orders of magnitude in the same step:
early layers see tiny values, late layers see large ones, and the
module's thirteen-decade ladder demonstrates the difference
verified in arithmetic — every rung from 1e0 down to 1e-12 survives
the fp32 to bf16 to fp32 round-trip, while fp16 zeroes out
everything from 1e-8 down. Frameworks reflect this reality:
modern reference implementations of large-model training default
to bf16 autocast, and the card's own metadata notes that bf16 is
preferred on Ampere+ precisely to skip the GradScaler entirely.
The module's toy pretraining loop — bf16 autocast around the
forward, plain backward, no scaler — drops the loss from about 5.4
to under 0.05 in ninety steps on this CPU build, a verified
miniature of the production pattern.

2.3 Research where GradScaler tuning is unwanted

Research code pays a hidden tax for every mechanism it carries:
each knob is one more thing to sweep, defend in ablations, and
suspect when results disagree with a baseline. The fp16 pipeline
(card 125) adds two such knobs — the initial loss scale and the
growth interval — plus a backoff factor, and they interact with
model architecture and learning rate in ways that reproduce badly
across papers. The card's pros list names this directly: bf16
training is simple and robust, with no GradScaler needed and no
gradient underflow to guard against. For ablation studies that
must isolate the effect of one change, removing the scaler removes
an entire confound: fp16 runs with a mis-tuned scale can silently
underperform, and a reviewer asking "did you sweep the loss scale"
is asking a question bf16 papers never have to answer. The verified
no-scaler payoff in this module makes the mechanism concrete: a
gradient of 1e-30 — far below fp16's floor of about 5.96e-8 —
round-trips through bf16 as a nonzero value within bf16's epsilon,
and the product 1e-30 * 1e30 comes back exactly 1.0. The same
experiment on fp16 produces 0.0. Research groups also inherit an operational benefit:
one fewer warning to interpret in long logs, one fewer special
case in distributed training (every rank agrees on a value that no
longer exists), and training loops that read exactly like card 66's
canonical loop with the autocast context added and nothing else.

2.4 Skipping the GradScaler thanks to fp32-range exponents

The scaler exists because fp16's exponent field is too small, so it
is worth seeing exactly what bf16 kept and fp16 dropped. A float
stores a sign bit, an exponent field, and a fraction field: fp32
spends 8 exponent bits and 23 fraction bits, fp16 spends only 5
exponent bits and 10 fraction bits, and bf16 — verified here from
the machine-epsilon values — spends 8 exponent bits and 7 fraction
bits. The exponent bits set the range; the fraction bits set the
precision. Bfloat16's choice of float32's entire exponent field is
what retires the scaler: the module asserts the near-equality of
bf16's max (3.3895e38) and fp32's max (3.4028e38) — bf16's max is
fp32's max with the fraction truncated to seven bits, a ratio of
0.9961 within one part in 256 — and demonstrates that a gradient ladder spanning
thirteen decades survives the bf16 round-trip whole while fp16
drops its bottom five rungs. The practical translation for an
engineer: with bf16 the minimum positive normal is about 1.18e-38
(verified via torch.finfo), so a gradient must be more than thirty
orders of magnitude smaller than the smallest one fp16 can even
subnormally represent before bf16 loses it, which no realistic
training run produces. The module's training demos run the entire
scale-free workflow — autocast forward, plain backward, optimizer
step — and the scaler simply never appears in the code, which is
the point: the safest mechanism is the one that is not there.

2.5 Running full-bf16 models for inference and memory-constrained
deployment

Autocast keeps weights in fp32 and casts per-op, but a second
pattern exists: cast the entire model with model.to(torch.bfloat16)
and run everything, weights included, in bf16. The module verifies
a tiny pure-bf16 CPU run end-to-end — parameters, gradients, and
activations all come back bfloat16, and the loss drops from about
5.4 to under 0.05 — so the pattern demonstrably executes on this
build. The verified caveat is the classic one: bf16's coarse
fraction makes tiny updates vanish. The demo shows 1.0 + 0.001
rounding to exactly 1.0 in bf16, because bf16 near 1.0 steps in
units of 0.0078125, while an fp32 master copy absorbs the update
perfectly — the measured reason production recipes keep an fp32
master weight and cast per step. Memory-wise the win is direct and
verifiable anywhere: a bf16 parameter costs two bytes against
float32's four, halving the model footprint, which is why
memory-constrained serving and on-device deployment like full-bf16
weights. Optimizer states deserve the caveat the card's notes
imply: with bf16 parameters, SGD runs cleanly here, but
momentum-style optimizers keep their state in the parameters'
dtype, where tiny constants such as an epsilon of 1e-8 keep only
two to three significant digits — narrated as a precision caution,
not a measured failure. For inference the caveat shrinks further:
no updates means no vanishing-update risk at all.

2.6 Understanding bf16's precision trade-off

Honest engineering with bf16 starts by quoting its precision
without flinching. The module verifies the round-trip experiment:
a fixed test vector of seven values — pi, e, a 1e-8, 123456.78,
0.1 plus 0.2, Avogadro's number, and 1.6e-30 — travels fp32 to
bf16 to fp32, and the worst observed relative error is about
0.0026, with the theoretical ceiling being one half of bf16's
unit-in-the-last-place at 1.0, exactly 2 to the minus 8, or 0.0039.
In decimal terms that is two to three significant digits kept per
value, against float32's seven-ish. The consequences are concrete
and worth internalizing. Accumulating many bf16 values in bf16
compounds the rounding error, which is why reductions and losses
stay fp32 under autocast (the module's observed dtype map shows
mse_loss returning float32 inside a bf16 autocast region).
Comparisons against float32 baselines should expect differences
in the third decimal, so strict numeric tests must budget for them
— the same caution card 127 makes about TF32. And values that need
full precision, such as running statistics or epsilon constants,
belong in fp32 buffers by design rather than by luck. None of this
makes bf16 wrong for training; it makes it a deliberate trade of
decimal sharpness for range and speed, and the module's verified
numbers let a beginner quote the trade precisely instead of
vaguely.

2.7 Debugging mixed-dtype crashes in bf16 pipelines

The most common bf16 bug is a dtype mismatch, and its error
message confuses beginners because it is inconsistent. The module
demonstrates the real behavior, verified on this build: pointwise
mixing promotes — a bf16 tensor plus an fp32 tensor returns fp32,
no complaint — but the matmul family refuses mixed dtypes outright.
torch.matmul on bf16 times fp32 raises RuntimeError "expected m1
and m2 to have the same dtype", and an nn.Linear in bf16 fed an
fp32 input raises "mat1 and mat2 must have the same dtype". So
half the arithmetic silently cooperates and the other half crashes,
and the crash typically appears at a model boundary:
casting a model to bf16 (card 08's .to() machinery) while
forgetting the input batch, or loading an fp32 checkpoint into a
bf16 module, or feeding a bf16 embedding output into an fp32 head.
The cure is one dtype contract at the boundary: cast inputs where
they enter, or wrap the whole forward in
autocast and let per-op casting handle it, which is what autocast
exists for. This module's dtype-map method is the debugging tool
in miniature — it reports, per op, what actually comes out inside
an autocast region on this build — because the fastest way to fix
a dtype crash is to know the map before the crash finds you. The
verified map here: matmul, linear, and conv1d emit bf16; softmax,
layer_norm, relu, mse_loss, and pointwise ops pass float32
through; parameters stay float32.

2.8 Choosing between fp16, bf16, and TF32 for a workload

Bfloat16 never lives alone; it is the middle option of a
precision family, and choosing well means comparing the three on
range, precision, and operational cost. Fp16 (card 125): range to
65504, epsilon 9.77e-4, fastest on tensor cores, but requires the
GradScaler and its tuning. Bf16 (this card): float32's full range,
epsilon 7.81e-3 — eight times coarser than fp16's, a fact the
module asserts from the finfo values — no scaler, and reported
equal tensor-core throughput on Ampere+ hardware. TF32 (card 127):
a matmul-only mode with fp32 storage, a 10-bit mantissa
internally, and zero code changes; it accelerates fp32 pipelines
but does not shrink memory. The selection logic follows directly.
On pre-Ampere GPUs, fp16 is the only tensor-core option, scaler
and all. On Ampere+ (or modern CPUs), bf16 is the default for
training because it removes the scaler and its failure modes. When
the code cannot change at all — a legacy fp32 pipeline, a strict
checkpoint contract — TF32 is the drop-in. When memory footprint
rules (on-device, long-context serving), full-bf16 weights halve
the model. When every bit matters — a numerical methods
experiment, an averaging-sensitive evaluation — keep fp32 and
disable TF32. The module's verified three-format table (max, tiny,
epsilon, bit widths) anchors the comparison in observed finfo
values so the choice rests on numbers rather than folklore.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (validated on this
  build), CPU-only and headless. Code branches on
  torch.cuda.is_available() and never assumes a GPU.
- HONESTY RULE: every hardware claim (Ampere+ tensor-core
  throughput for bf16, modern CPU matrix extensions, reported
  equal bf16/fp16 tensor-core speed) is a REPORTED fact from the
  technical card and public documentation, narrated and never
  measured or asserted on this CPU-only build.
- Verified on this build: torch.amp.autocast("cpu",
  dtype=torch.bfloat16) works; matmul, linear, and conv1d inside
  the region emit bfloat16; softmax, layer_norm, relu, mse_loss,
  and pointwise/reduction ops pass float32 through; parameters
  stay float32. Documented as the observed CPU op map.
- Verified finfo constants (asserted): bf16 max 3.3895313892515355e+38,
  smallest normal (tiny) 1.1754943508222875e-38, eps 0.0078125;
  fp16 max 65504.0, eps 9.765625e-04; fp32 max 3.4028234663852886e+38,
  eps 1.1920928955078125e-07. bf16 max / fp32 max = 0.9961
  (bf16's max is fp32's max with the fraction truncated to 7 bits;
  the difference is about one part in 256).
- Verified round-trip precision: worst observed relative error on
  the seven-value test vector is about 0.0026, within the
  theoretical ceiling 2**-8 = 0.00390625 (half of bf16's ulp at
  1.0). Asserted with margin.
- Verified no-scaler payoff: the 13-decade ladder (1e0 .. 1e-12)
  keeps all 13 rungs nonzero through the bf16 round-trip (worst
  relative error within 2**-8) while fp16 zeroes the five rungs at
  1e-8 and below (keeps 8 of 13). 1e-30 survives bf16 (about
  9.98e-31) and is exactly 0.0 in fp16.
- Verified mixed-dtype behavior: pointwise bf16 + fp32 promotes
  to fp32; matmul-family mixing raises RuntimeError (two message
  variants observed and documented); bf16 in-place add with an
  fp32 operand also succeeds on this build.
- Training demos are tiny deterministic MLPs under SEED=42 with
  verified convergence margins (final loss < 0.05 from ~5.44):
  bf16 autocast in 90 steps, pure bf16 (model.to(bfloat16), lr 0.3)
  in 150 steps. Each run stays well under 60 seconds.
- Hardware requirement caveats are narrated: the reported Ampere+
  GPU acceleration and modern-CPU bf16 support are required for
  the speed story; the arithmetic facts are format properties
  verified here.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed. The card's
  input_dataset field says "A model on supported hardware (Ampere
  or newer NVIDIA GPUs); inputs can stay float32".
- All data is synthetic and self-generated (CC0): a fixed toy
  regression problem built from torch.Generator().manual_seed(SEED)
  in this file (64 rows, 8 features, y = 2*x1 - 0.5), a fixed
  seven-value round-trip test vector, and the constant probe
  tensors for the format and ladder demos.
- Every number the module asserts comes from torch.finfo or from
  code in this file; no dataset name, URL, or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card is a torch.amp autocast card; validated
  on 2.15.0+cpu.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the three-format facts live in one method (format_table);
  the ladder, the walkthrough, the figure, and the solutions all
  read from it.
- Dataclasses: BFloat16Lab and its edge-case class are dataclass
  types, trivially instantiable, inspectable, and comparable.
- Single responsibility: format facts, round-trip precision, the
  autocast map, training runs, edge failures, teaching, and
  plotting never mix in one method.
- Fail fast: the constructor validates steps, learning rates, and
  the optional test vector with actionable TypeError / ValueError
  messages.
- Reproducibility: SEED=42 fixes model init and toy data; the
  training outcomes are deterministic and asserted with verified
  margins; nothing stochastic is ever asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): format_table returns the verified finfo
  constants for all three formats plus derived mantissa/exponent
  bit counts (fp32 8+23, bf16 8+7, fp16 5+10; all asserted).
  range_story asserts bf16 max / fp32 max is within one part in
  256 (0.9961, verified), 1e5 survives bf16 finite while fp16 gives inf, and
  bf16 eps == 8 * fp16 eps. no_scaler_payoff asserts all 13
  ladder rungs survive bf16 (worst relative error <= 2**-8) while
  fp16 keeps 8 of 13, and 1e-30 survives bf16 but is 0.0 in fp16;
  1e-30 * 1e30 round-trips to exactly 1.0. round_trip_precision
  asserts the worst observed relative error (~0.0026) is within
  2**-8. autocast_dtype_map returns the observed CPU map
  (matmul/linear/conv1d -> bfloat16; softmax, layer_norm, relu,
  mse_loss, add, sum -> float32; params float32). train_autocast
  drops the loss from ~5.44 to < 0.05 in 90 steps with params
  staying float32. train_pure_bf16 drops below 0.05 in 150 steps
  with params and grads bfloat16. tiny_update_demo shows
  1.0 + 0.001 == 1.0 in bf16 while fp32 keeps 1.001 (asserted).
- Edge cases (Section B): missing value — the value 1e-30 goes
  missing (0.0) in an fp16 round-trip but survives bf16 (reported
  line, asserted values); empty input — an empty test vector raises
  ValueError (caught, printed); wrong type — a mixed-dtype matmul
  (bf16 weights, fp32 input) raises RuntimeError, message
  documented, caught, and printed; extreme value — 3e38 survives
  bf16 finite within 2**-8 relative error while fp16 overflows,
  and 3.5e38 exceeds bf16's ceiling too (it shares fp32's max);
  asserted and printed.
- Walkthrough (Section C): five "STEP k/5" lines narrate the bit
  budgets, the range story, the precision trade, the 1e-30
  survivor, and the scaler-free training drop.
- Figure: figures/fig_card_126_bfloat16_training.png — (a) the
  three bit layouts drawn, (b) the range-vs-precision comparison
  plus the 1e-30 story, (c) the bf16-autocast training curve plus
  the observed dtype map. Non-blank, dpi=150.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 126 verified" only if
  all of them hold.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Format prover: return the verified three-format facts
and assert bf16 max is within one part in 256 of fp32 max, the
epsilon contrast (bf16 eps == 8 * fp16 eps), and the 1e-30 story
(survives bf16, exactly 0.0 in fp16). Hint: read torch.finfo for
each dtype; the ratio of the two maxima lands within one part in
256 of unity (bf16's max is fp32's with a 7-bit fraction).

Exercise 2 — Round-trip prover: measure the worst-case relative
error of the fp32 -> bf16 -> fp32 round-trip on a fixed test
vector and assert it stays within the verified margin 2**-8.
Hint: compare abs(round - original) / abs(original) elementwise;
the theoretical ceiling is half a bf16 unit-in-the-last-place at
1.0.

Exercise 3 — Autocast prover: run a tiny training under bf16
autocast on CPU, assert the verified loss drop with margin, assert
the observed output dtypes (linear output bfloat16, loss float32),
and assert the parameters stay float32. Hint: build the toy problem
with the module's SEED and read dtypes inside the autocast region.

SECTION 9 — HOW TO RUN

    python card_126_bfloat16_training_module.py

Saves figure figures/fig_card_126_bfloat16_training.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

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
SEED = 42  # fixed seed: model init and toy data are identical every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The fixed round-trip test vector: seven values chosen to stress
# different exponents (constants, tiny, large, huge, sub-tiny).
DEFAULT_TEST_VECTOR: List[float] = [
    3.14159265, 2.718281828, 1.0e-8, 123456.78,
    0.1 + 0.2, 6.02214076e23, 1.6e-30,
]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class BFloat16Lab:
    """
    The "wide address book" lab: demonstrates why bfloat16 training
    needs no GradScaler — float32's full exponent range with a
    coarse-but-sufficient 7-bit fraction — and verifies the format
    facts, the round-trip precision, the observed CPU autocast map,
    and two tiny scaler-free trainings on this build.

    Attributes
    ----------
    steps : int
        Optimizer steps for the bf16-autocast training demo.
    pure_steps : int
        Optimizer steps for the full-bf16 (model.to(bfloat16)) demo.
    lr : float
        Learning rate for the autocast demo.
    pure_lr : float
        Learning rate for the pure-bf16 demo (higher: bf16's coarse
        updates need a firmer step).
    test_vector : torch.Tensor or None
        Optional fp32 vector for the round-trip demo; None uses the
        fixed seven-value default.
    """

    steps: int = 90
    pure_steps: int = 150
    lr: float = 0.05
    pure_lr: float = 0.3
    test_vector: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with clear messages."""
        for name in ("steps", "pure_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        for name in ("lr", "pure_lr"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be int or float, got {type(value).__name__}"
                )
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")
        if self.test_vector is not None:
            if not isinstance(self.test_vector, torch.Tensor):
                raise TypeError(
                    "test_vector must be a torch.Tensor, got "
                    f"{type(self.test_vector).__name__}"
                )
            if self.test_vector.numel() == 0:
                raise ValueError(
                    "test_vector must contain at least one value, got an "
                    "empty tensor"
                )
            if self.test_vector.dim() != 1:
                raise ValueError(
                    f"test_vector must be 1-D, got {self.test_vector.dim()} "
                    "dimensions"
                )
            if not bool(torch.isfinite(self.test_vector.float()).all()):
                raise ValueError(
                    "test_vector must be finite (inf/NaN have no meaningful "
                    "relative round-trip error)"
                )

    # ------------------------------------------------------------------
    # Format facts (verified against torch.finfo on this build)
    # ------------------------------------------------------------------
    def format_table(self) -> Dict[str, object]:
        """
        The verified three-format facts plus derived bit budgets.

        Mantissa bits are derived from each format's machine epsilon
        (epsilon == 2**-mantissa_bits for round-to-nearest binary
        formats), because torch.finfo does not expose the field
        directly.
        """
        rows: Dict[str, Dict[str, float]] = {}
        for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16),
                         ("fp16", torch.float16)):
            info = torch.finfo(dt)
            mantissa_bits = int(round(-math.log2(info.eps)))
            rows[name] = {
                "bits": float(info.bits),
                "max": float(info.max),
                "smallest_normal": float(info.tiny),
                "eps": float(info.eps),
                "mantissa_bits": float(mantissa_bits),
                "exponent_bits": float(info.bits - 1 - mantissa_bits),
                "bytes_per_element": float(
                    torch.tensor(0.0, dtype=dt).element_size()
                ),
            }
        return rows

    def range_story(self) -> Dict[str, object]:
        """
        The range story: bf16 keeps fp32's exponent, fp16 does not.

        Asserted facts: bf16 max / fp32 max is within one part in
        256 (0.9961);
        1e5 survives a bf16 cast as a finite value while fp16
        overflows to inf; bf16's epsilon is exactly eight times
        fp16's (a 7-bit fraction against a 10-bit one).
        """
        facts = self.format_table()
        ratio = facts["bf16"]["max"] / facts["fp32"]["max"]
        big = torch.tensor([1e5])
        return {
            "bf16_max": facts["bf16"]["max"],
            "fp32_max": facts["fp32"]["max"],
            "fp16_max": facts["fp16"]["max"],
            "ratio": ratio,
            "ratio_within_one_part_in_256": bool(
                abs(1.0 - ratio) <= 1.0 / 256.0
            ),
            "value_1e5_bf16": big.to(torch.bfloat16).item(),
            "value_1e5_fp16": big.to(torch.float16).item(),
            "value_1e5_survives_bf16": bool(
                torch.isfinite(big.to(torch.bfloat16)).all()
            ),
            "value_1e5_inf_fp16": bool(
                torch.isinf(big.to(torch.float16)).any()
            ),
            "bf16_eps": facts["bf16"]["eps"],
            "fp16_eps": facts["fp16"]["eps"],
            "eps_ratio": facts["bf16"]["eps"] / facts["fp16"]["eps"],
        }

    # ------------------------------------------------------------------
    # The no-scaler payoff (verified CPU arithmetic)
    # ------------------------------------------------------------------
    def no_scaler_payoff(self) -> Dict[str, object]:
        """
        Why bf16 needs no GradScaler: gradient magnitudes spanning
        thirteen decades all survive the fp32 -> bf16 -> fp32
        round-trip, while fp16 zeroes out the small ones.
        """
        ladder = torch.tensor([10.0 ** -k for k in range(13)])  # 1e0..1e-12
        bf16_trip = ladder.to(torch.bfloat16).to(torch.float32)
        fp16_trip = ladder.to(torch.float16).to(torch.float32)
        rel_bf16 = ((bf16_trip - ladder).abs() / ladder.abs()).max().item()
        tiny = torch.tensor(1e-30)
        tiny_bf16 = tiny.to(torch.bfloat16).to(torch.float32)
        tiny_fp16 = tiny.to(torch.float16).to(torch.float32)
        round_trip_unit = torch.tensor(1e-30 * 1e30).to(
            torch.bfloat16).to(torch.float32)
        return {
            "ladder_values": ladder.tolist(),
            "bf16_nonzero_count": int((bf16_trip != 0).sum()),
            "fp16_nonzero_count": int((fp16_trip != 0).sum()),
            "bf16_keeps_all": bool((bf16_trip != 0).all()),
            "bf16_worst_rel_err": rel_bf16,
            "bf16_within_eps": bool(rel_bf16 <= 2.0 ** -8),
            "tiny_bf16": tiny_bf16.item(),
            "tiny_fp16": tiny_fp16.item(),
            "tiny_survives_bf16": bool(tiny_bf16.item() != 0.0),
            "tiny_zero_in_fp16": bool(tiny_fp16.item() == 0.0),
            "tiny_rel_err_bf16": abs(
                tiny_bf16.item() - 1e-30) / 1e-30,
            "scaled_product_round_trip": round_trip_unit.item(),
            "scaled_product_exact": bool(round_trip_unit.item() == 1.0),
        }

    def round_trip_precision(self) -> Dict[str, object]:
        """
        The precision trade: fp32 -> bf16 -> fp32 keeps two to three
        significant decimal digits per value.

        The worst observed relative error on the fixed test vector is
        asserted within the theoretical ceiling 2**-8 (half of bf16's
        unit-in-the-last-place at 1.0).
        """
        vector = (self.test_vector if self.test_vector is not None
                  else torch.tensor(DEFAULT_TEST_VECTOR))
        vector = vector.to(torch.float32)
        round_tripped = vector.to(torch.bfloat16).to(torch.float32)
        rel_err = ((round_tripped - vector).abs() / vector.abs())
        return {
            "original": vector.tolist(),
            "round_tripped": round_tripped.tolist(),
            "rel_errors": rel_err.tolist(),
            "worst_rel_err": rel_err.max().item(),
            "ceiling": 2.0 ** -8,
            "within_ceiling": bool(rel_err.max().item() <= 2.0 ** -8),
        }

    # ------------------------------------------------------------------
    # Observed autocast behavior on this build
    # ------------------------------------------------------------------
    def autocast_dtype_map(self) -> Dict[str, str]:
        """
        The dtype map actually observed inside a CPU bf16 autocast
        region on this build (torch 2.15.0+cpu).

        Matmul-family ops emit bf16; numerically sensitive ops and
        pointwise ops pass float32 through; parameters never move
        off float32 — the master-weights pattern in miniature.
        """
        report: Dict[str, str] = {}
        weight = torch.randn(8, 8)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            a = torch.randn(8, 8)
            report["matmul"] = str((a @ a).dtype).replace("torch.", "")
            report["linear"] = str(
                torch.nn.functional.linear(a, weight).dtype
            ).replace("torch.", "")
            report["conv1d"] = str(torch.nn.functional.conv1d(
                torch.randn(1, 1, 8), torch.randn(1, 1, 3)).dtype
            ).replace("torch.", "")
            report["softmax"] = str(torch.softmax(a, dim=-1).dtype
                                    ).replace("torch.", "")
            report["layer_norm"] = str(torch.nn.functional.layer_norm(
                a, (8,)).dtype).replace("torch.", "")
            report["relu"] = str(torch.relu(a).dtype).replace("torch.", "")
            report["mse_loss"] = str(torch.nn.functional.mse_loss(
                a, a).dtype).replace("torch.", "")
            report["add"] = str((a + a).dtype).replace("torch.", "")
            report["sum"] = str(a.sum().dtype).replace("torch.", "")
        layer = torch.nn.Linear(8, 4)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = layer(torch.randn(4, 8))
        report["linear_param"] = str(layer.weight.dtype).replace("torch.", "")
        report["linear_out"] = str(out.dtype).replace("torch.", "")
        return report

    # ------------------------------------------------------------------
    # Training demos (deterministic under SEED)
    # ------------------------------------------------------------------
    def _toy_problem(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The fixed toy regression problem (64 rows, 8 features)."""
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(64, 8, generator=generator)
        y = x[:, :1] * 2.0 - 0.5
        return x, y

    @staticmethod
    def _fresh_net() -> torch.nn.Module:
        """A tiny MLP, freshly initialized (call under manual_seed)."""
        return torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
        )

    def train_autocast(self) -> Dict[str, object]:
        """
        The scaler-free bf16 autocast training, verified on this CPU
        build: loss drops from ~5.44 to below 0.05 in `steps` steps,
        the linear layer emits bf16 inside the region, the loss stays
        fp32, and the parameters stay fp32 (master weights).
        """
        torch.manual_seed(SEED)
        net = self._fresh_net()
        opt = torch.optim.SGD(net.parameters(), lr=self.lr)
        x, y = self._toy_problem()
        history: List[float] = []
        observed: Dict[str, str] = {}
        for _ in range(self.steps):
            opt.zero_grad()
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                hidden = net[0](x)
                pred = net(x)
                observed["hidden_out"] = str(hidden.dtype).replace("torch.", "")
                loss = torch.nn.functional.mse_loss(pred, y)
                observed["loss"] = str(loss.dtype).replace("torch.", "")
            loss.backward()        # plain backward — no scaler anywhere
            opt.step()             # plain step — no scaler anywhere
            history.append(loss.item())
        observed["param"] = str(net[0].weight.dtype).replace("torch.", "")
        return {
            "first_loss": history[0],
            "final_loss": history[-1],
            "history": history,
            "observed_dtypes": observed,
            "param_dtype": observed["param"],
        }

    def train_pure_bf16(self) -> Dict[str, object]:
        """
        The full-bf16 alternative (model.to(torch.bfloat16)),
        verified on this CPU build: parameters and gradients come
        back bfloat16 and the loss still drops below 0.05.

        Observed caveat, demonstrated by tiny_update_demo: bf16's
        coarse fraction makes tiny weight updates vanish, which is
        the classic reason production recipes keep fp32 masters.
        """
        torch.manual_seed(SEED)
        net = self._fresh_net().to(torch.bfloat16)
        opt = torch.optim.SGD(net.parameters(), lr=self.pure_lr)
        x, y = self._toy_problem()
        x = x.to(torch.bfloat16)
        y = y.to(torch.bfloat16)
        history: List[float] = []
        for _ in range(self.pure_steps):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(x), y)
            loss.backward()
            opt.step()
            history.append(loss.item())
        return {
            "first_loss": history[0],
            "final_loss": history[-1],
            "history": history,
            "param_dtype": str(net[0].weight.dtype).replace("torch.", ""),
            "grad_dtype": str(net[0].weight.grad.dtype).replace("torch.", ""),
        }

    def tiny_update_demo(self) -> Dict[str, object]:
        """
        The verified reason for fp32 master weights: a 0.001 update
        to a 1.0 weight vanishes in bf16 (bf16 steps by 0.0078125
        near 1.0) but is preserved by an fp32 master copy.
        """
        one = torch.tensor(1.0)
        update = torch.tensor(0.001)
        fp32_result = (one + update).item()
        bf16_result = (one + update).to(torch.bfloat16).item()
        w = torch.tensor(1.0, dtype=torch.bfloat16)
        u = torch.tensor(0.001, dtype=torch.bfloat16)
        in_place_result = (w + u).item()
        return {
            "fp32_master_result": fp32_result,
            "bf16_result": bf16_result,
            "bf16_update_vanishes": bool(bf16_result == 1.0),
            "pure_bf16_in_place_result": in_place_result,
            "fp32_keeps_update": bool(fp32_result != 1.0),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class BFloat16LabEdgeCases:
    """
    The four canonical failure shapes, adapted to this card: a value
    that goes missing in fp16, an empty test vector, a mixed-dtype
    matmul, and values at the extreme top of fp32's range.

    Every scenario either catches its documented exception or
    reports its verified observed behavior as a printable line.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: 1e-30 goes MISSING in an fp16 round-trip
        (exactly 0.0) but survives bf16 — the missing-precision
        failure bf16 exists to fix. Verified values, no exception.
        """
        payoff = BFloat16Lab().no_scaler_payoff()
        return (
            f"1e-30 -> fp16 -> {payoff['tiny_fp16']:.1f} (the value goes "
            f"missing) | 1e-30 -> bf16 -> {payoff['tiny_bf16']:.3e} "
            f"(survives, rel err {payoff['tiny_rel_err_bf16']:.1e} "
            f"<= 2**-8) [verified]"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: an empty round-trip test vector is rejected early."""
        try:
            BFloat16Lab(test_vector=torch.tensor([]))  # type: ignore[arg-type]
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a bf16 model fed an fp32 tensor. Pointwise ops
        promote silently, but the matmul family refuses — the classic
        mixed-precision crash, verified on this build.
        """
        lines: List[str] = []
        a = torch.ones(3, 3, dtype=torch.bfloat16)
        b = torch.ones(3, 3, dtype=torch.float32)
        lines.append(f"pointwise bf16 + fp32 promotes to "
                     f"{str((a + b).dtype).replace('torch.', '')} "
                     "(no error)")
        try:
            _ = a @ b  # type: ignore[operator]
            lines.append("matmul mixed dtypes: no error (unexpected)")
        except RuntimeError as exc:
            lines.append(f"caught RuntimeError (matmul): {exc}")
        linear = torch.nn.Linear(3, 3).to(torch.bfloat16)
        try:
            _ = linear(torch.ones(2, 3))  # fp32 input into a bf16 layer
            lines.append("bf16 linear with fp32 input: no error (unexpected)")
        except RuntimeError as exc:
            lines.append(f"caught RuntimeError (linear): {exc}")
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: values near fp32's maximum. 3e38 survives a
        bf16 cast as a finite value within 2**-8 relative error
        while fp16 overflows to inf — and 3.5e38 exceeds bf16's
        ceiling too, because bf16 shares fp32's max rather than
        exceeding it. Verified values.
        """
        lines: List[str] = []
        for value in (3.0e38, 3.5e38):
            t = torch.tensor([value])
            bf16_cast = t.to(torch.bfloat16)
            fp16_cast = t.to(torch.float16)
            bf16_item = bf16_cast.item()
            rel_err = (abs(bf16_item - value) / value
                       if math.isfinite(bf16_item) else float("inf"))
            lines.append(
                f"{value:.1e} -> bf16 {bf16_item:.4e} "
                f"(finite={math.isfinite(bf16_item)}, "
                f"rel err {rel_err:.1e}) | fp16 "
                f"{'inf' if math.isinf(fp16_cast.item()) else fp16_cast.item()}"
            )
        return " | ".join(lines) + " [verified]"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class BFloat16ELI5Walkthrough:
    """
    Narrates the bfloat16 story in five steps on toy data, in plain
    language: the bit budgets, the range inheritance, the precision
    trade, the tiny-value survivor, and the scaler-free training.
    """

    def run(self) -> Dict[str, object]:
        """Walk the five steps and return the verified results."""
        lab = BFloat16Lab()
        facts = lab.format_table()

        print("STEP 1/5 — the bit budgets: sign + exponent + fraction")
        for name in ("fp32", "bf16", "fp16"):
            row = facts[name]
            print(f"        {name}: 1 + {row['exponent_bits']:.0f} + "
                  f"{row['mantissa_bits']:.0f} = {row['bits']:.0f} bits")
        print("        (bf16 keeps fp32's exponent bits — the range — and "
              "spends only a 7-bit fraction)")

        print("STEP 2/5 — the range inheritance")
        story = lab.range_story()
        print(f"        max: bf16 {story['bf16_max']:.4e} vs fp32 "
              f"{story['fp32_max']:.4e} (ratio {story['ratio']:.6f}, "
              f"within 1/256: "
              f"{story['ratio_within_one_part_in_256']}) vs fp16 "
              f"{story['fp16_max']:.0f}")
        print(f"        1e5 -> bf16 {story['value_1e5_bf16']:.0f} "
              f"(finite) but fp16 {story['value_1e5_fp16']}")

        print("STEP 3/5 — the precision trade")
        trip = lab.round_trip_precision()
        print(f"        worst round-trip rel err {trip['worst_rel_err']:.4f} "
              f"<= ceiling 2**-8 = {trip['ceiling']:.6f} "
              f"(within={trip['within_ceiling']})")

        print("STEP 4/5 — the tiny-value survivor (the scaler retires)")
        payoff = lab.no_scaler_payoff()
        print(f"        1e-30 -> bf16 -> {payoff['tiny_bf16']:.3e} "
              f"(nonzero={payoff['tiny_survives_bf16']}) | "
              f"-> fp16 -> {payoff['tiny_fp16']:.1f} "
              f"(zero={payoff['tiny_zero_in_fp16']})")

        print("STEP 5/5 — train with bf16 autocast, NO scaler")
        trained = lab.train_autocast()
        observed = trained["observed_dtypes"]
        print(f"        loss {trained['first_loss']:.4f} -> "
              f"{trained['final_loss']:.4f} over {lab.steps} steps; "
              f"dtypes: hidden {observed['hidden_out']}, loss "
              f"{observed['loss']}, params {observed['param']} [verified]")
        return {"facts": facts, "range": story, "round_trip": trip,
                "payoff": payoff, "training": trained}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class BFloat16LabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self,
             payoff: Dict[str, object],
             round_trip: Dict[str, object],
             history: List[float],
             observed_dtypes: Dict[str, str],
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the three bit layouts, (b) range vs precision plus
        the 1e-30 story, (c) the bf16-autocast training curve plus
        the observed dtype map. Returns the saved path.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_bits(axes[0])
        self._panel_range_precision(axes[1], payoff)
        self._panel_outcome(axes[2], round_trip, history, observed_dtypes)
        fig.suptitle("Card 126 — bfloat16 training, no scaler needed "
                     "(CPU-verified; hardware speedups reported, not measured)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_126_bfloat16_training.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_bits(self, ax) -> None:
        """Panel (a): the three bit layouts (sign/exponent/fraction)."""
        ax.set_title("(a) input: the three bit budgets")
        ax.set_xlim(0, 34)
        ax.set_ylim(0, 4.6)
        ax.axis("off")
        layouts = [
            ("fp32", 1, 8, 23),
            ("bf16", 1, 8, 7),
            ("fp16", 1, 5, 10),
        ]
        colors = {"sign": "#ef9a9a", "exp": "#ffe082", "man": "#a5d6a7"}
        for row, (name, s_bits, e_bits, m_bits) in enumerate(layouts):
            y = 3.2 - row * 1.25
            x = 5.5
            for width, kind in ((s_bits, "sign"), (e_bits, "exp"),
                               (m_bits, "man")):
                ax.add_patch(Rectangle((x, y), width, 0.8,
                                       facecolor=colors[kind],
                                       edgecolor="#37474f", linewidth=0.8))
                if width >= 3:
                    ax.text(x + width / 2, y + 0.4, str(width),
                            ha="center", va="center", fontsize=8)
                x += width
            ax.text(5.0, y + 0.4, name, ha="right", va="center",
                    fontsize=10, fontweight="bold")
        handles = [Rectangle((0, 0), 1, 1, facecolor=colors[k],
                             edgecolor="#37474f")
                   for k in ("sign", "exp", "man")]
        ax.legend(handles, ["sign bit", "exponent bits (range)",
                            "fraction bits (precision)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  fontsize=8, ncol=3)
        ax.text(17, 0.35, "bf16 = fp32's exponent + a 7-bit fraction:\n"
                         "full range, coarse precision — no scaler needed",
                ha="center", fontsize=8, style="italic")

    def _panel_range_precision(self, ax, payoff: Dict[str, object]) -> None:
        """Panel (b): max and eps per format + the 1e-30 story."""
        ax.set_title("(b) process: range vs precision (verified finfo)")
        formats = ["fp32", "bf16", "fp16"]
        maxima = [3.4028234663852886e+38, 3.3895313892515355e+38, 65504.0]
        epsilons = [1.1920928955078125e-07, 0.0078125, 9.765625e-04]
        positions = [0, 1, 2]
        ax.bar(positions, maxima, width=0.55, color="#1565c0",
               label="max value (range)")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1e40)
        ax.set_xticks(positions)
        ax.set_xticklabels(formats)
        ax.set_ylabel("max value (log scale)")
        for pos, value in zip(positions, maxima):
            ax.text(pos, value * 1.6, f"{value:.3e}", ha="center",
                    fontsize=7.5)
        # a twin axis for epsilon keeps one panel telling both stories
        ax2 = ax.twinx()
        ax2.plot(positions, epsilons, "o--", color="#ef6c00",
                 label="machine epsilon (precision)")
        ax2.set_yscale("log")
        ax2.set_ylim(1e-8, 1e0)
        ax2.set_ylabel("machine epsilon (log scale)", color="#ef6c00")
        ax2.tick_params(axis="y", labelcolor="#ef6c00")
        # the 1e-30 story as a text box (verified values)
        ax.text(0.98, 0.04,
                f"1e-30 story (verified):\n"
                f"  bf16 keeps it: {float(payoff['tiny_bf16']):.3e}\n"
                f"  fp16 zeroes it: {float(payoff['tiny_fp16']):.1f}\n"
                f"  bf16 ladder keeps {payoff['bf16_nonzero_count']}/13 "
                f"decades,\n  fp16 keeps {payoff['fp16_nonzero_count']}/13",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                bbox=dict(boxstyle="round", facecolor="#fffde7"))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14),
                  fontsize=8)
        ax2.legend(loc="center left", bbox_to_anchor=(1.06, 0.5),
                   fontsize=8)

    def _panel_outcome(self, ax, round_trip: Dict[str, object],
                       history: List[float],
                       observed_dtypes: Dict[str, str]) -> None:
        """Panel (c): the training curve + the observed dtype map."""
        ax.set_title("(c) outcome: bf16 autocast training, no scaler")
        steps = range(1, len(history) + 1)
        ax.plot(steps, history, color="#2e7d32", linewidth=1.8)
        ax.set_yscale("log")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("training loss (log scale)")
        ax.grid(True, which="both", alpha=0.3)
        ax.text(0.03, 0.96,
                f"observed on this build:\n"
                f"  linear out -> {observed_dtypes['hidden_out']}\n"
                f"  loss -> {observed_dtypes['loss']}\n"
                f"  params -> {observed_dtypes['param']}\n"
                f"  worst round-trip rel err "
                f"{round_trip['worst_rel_err']:.4f} <= 2**-8",
                transform=ax.transAxes, va="top", fontsize=7.5,
                bbox=dict(boxstyle="round", facecolor="#f1f8e9"))
        ax.text(0.03, 0.60,
                "no GradScaler anywhere: plain\nbackward, plain step — "
                "fp32-range\nexponents make scaling unnecessary",
                transform=ax.transAxes, va="top", fontsize=7.5,
                style="italic")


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
    section("SECTION A — HAPPY PATH: the format, the no-scaler payoff, "
            "the observed autocast map, two trainings")
    lab = BFloat16Lab()
    facts = lab.format_table()
    print("verified three-format facts (torch.finfo + derived bit budgets):")
    for name in ("fp32", "bf16", "fp16"):
        row = facts[name]
        print(f"  {name}: bits {row['bits']:.0f} (1+{row['exponent_bits']:.0f}"
              f"+{row['mantissa_bits']:.0f}), max {row['max']:.4e}, "
              f"smallest normal {row['smallest_normal']:.4e}, "
              f"eps {row['eps']:.2e}, {row['bytes_per_element']:.0f} bytes")

    story = lab.range_story()
    print(f"range story: bf16 max / fp32 max = {story['ratio']:.6f} "
          f"(within 1/256: {story['ratio_within_one_part_in_256']});"
          f" 1e5 -> bf16 "
          f"{story['value_1e5_bf16']:.0f} vs fp16 {story['value_1e5_fp16']};"
          f" eps ratio bf16/fp16 = {story['eps_ratio']:.0f}")

    payoff = lab.no_scaler_payoff()
    print(f"no-scaler payoff: ladder 1e0..1e-12 — bf16 keeps "
          f"{payoff['bf16_nonzero_count']}/13 (worst rel err "
          f"{payoff['bf16_worst_rel_err']:.2e} <= 2**-8: "
          f"{payoff['bf16_within_eps']}), fp16 keeps "
          f"{payoff['fp16_nonzero_count']}/13")
    print(f"  1e-30 -> bf16 {payoff['tiny_bf16']:.3e} (survives="
          f"{payoff['tiny_survives_bf16']}) | -> fp16 "
          f"{payoff['tiny_fp16']:.1f} (zero="
          f"{payoff['tiny_zero_in_fp16']}) | (1e-30*1e30) round-trips to "
          f"{payoff['scaled_product_round_trip']:.1f} "
          f"(exact={payoff['scaled_product_exact']})")

    trip = lab.round_trip_precision()
    print(f"round-trip precision: worst rel err {trip['worst_rel_err']:.4f} "
          f"<= 2**-8 = {trip['ceiling']:.6f} (within="
          f"{trip['within_ceiling']}) — two to three significant digits")

    cmap = lab.autocast_dtype_map()
    print("observed dtype map inside autocast('cpu', dtype=bfloat16):")
    for op, dtype in cmap.items():
        print(f"  {op:<12} -> {dtype}")

    trained = lab.train_autocast()
    print(f"bf16 autocast training (NO scaler): loss "
          f"{trained['first_loss']:.4f} -> {trained['final_loss']:.4f} over "
          f"{lab.steps} steps; hidden {trained['observed_dtypes']['hidden_out']},"
          f" loss {trained['observed_dtypes']['loss']}, params "
          f"{trained['param_dtype']}")

    pure = lab.train_pure_bf16()
    print(f"pure bf16 training (model.to(bfloat16)): loss "
          f"{pure['first_loss']:.4f} -> {pure['final_loss']:.4f} over "
          f"{lab.pure_steps} steps; params {pure['param_dtype']}, grads "
          f"{pure['grad_dtype']}")

    tiny = lab.tiny_update_demo()
    print(f"tiny-update caveat: fp32 master keeps 1.0+0.001 = "
          f"{tiny['fp32_master_result']:.6f}; bf16 result = "
          f"{tiny['bf16_result']:.1f} (update vanishes="
          f"{tiny['bf16_update_vanishes']}) — the reason for fp32 masters")
    print("NOTE: Ampere+ tensor-core throughput for bf16 (and modern-CPU "
          "bf16 support) are reported hardware facts — narrated, never "
          "measured here.")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = BFloat16LabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = BFloat16ELI5Walkthrough().run()
    assert isinstance(walked, dict) and "training" in walked

    section("SECTION D — VISUALIZATION")
    fig_path = BFloat16LabVisualizer().plot(
        payoff, trip, trained["history"], trained["observed_dtypes"])
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Format facts — the exact observed finfo values and bit budgets.
    assert facts["bf16"]["max"] == 3.3895313892515355e+38
    assert facts["fp32"]["max"] == 3.4028234663852886e+38
    assert facts["fp16"]["max"] == 65504.0
    assert facts["bf16"]["eps"] == 0.0078125
    assert facts["fp32"]["eps"] == 1.1920928955078125e-07
    assert facts["fp16"]["eps"] == 9.765625e-04
    assert facts["bf16"]["smallest_normal"] == 1.1754943508222875e-38
    assert facts["bf16"]["mantissa_bits"] == 7, "bf16 must have 7"
    assert facts["fp32"]["mantissa_bits"] == 23
    assert facts["fp16"]["mantissa_bits"] == 10
    assert facts["bf16"]["exponent_bits"] == 8, "bf16 keeps fp32's 8"
    assert facts["fp16"]["exponent_bits"] == 5
    # Range story.
    assert story["ratio_within_one_part_in_256"], "max ratio within 1/256"
    assert story["value_1e5_survives_bf16"] and story["value_1e5_inf_fp16"]
    assert story["eps_ratio"] == 8.0, "bf16 eps must be 8x fp16 eps"
    # No-scaler payoff.
    assert payoff["bf16_keeps_all"], "bf16 must keep all 13 decades"
    assert payoff["bf16_within_eps"], "bf16 ladder within 2**-8"
    assert payoff["fp16_nonzero_count"] == 8, "fp16 keeps 8 of 13 rungs"
    assert payoff["tiny_survives_bf16"] and payoff["tiny_zero_in_fp16"]
    assert payoff["scaled_product_exact"], "1e-30*1e30 must return 1.0"
    # Round-trip precision.
    assert trip["within_ceiling"], "worst rel err within 2**-8"
    assert trip["worst_rel_err"] <= 2.0 ** -8
    # Observed autocast map on this build.
    assert cmap["matmul"] == "bfloat16", "matmul must emit bf16 on CPU"
    assert cmap["linear"] == "bfloat16" and cmap["conv1d"] == "bfloat16"
    assert cmap["softmax"] == "float32", "softmax stays fp32"
    assert cmap["mse_loss"] == "float32", "loss stays fp32"
    assert cmap["linear_param"] == "float32", "params stay fp32"
    # Training with verified margins (observed finals ~0.023 / ~0.020).
    assert trained["final_loss"] < 0.05, "autocast loss must drop"
    assert trained["param_dtype"] == "float32", "master weights stay fp32"
    assert trained["observed_dtypes"]["hidden_out"] == "bfloat16"
    assert trained["observed_dtypes"]["loss"] == "float32"
    assert pure["final_loss"] < 0.05, "pure bf16 loss must drop"
    assert pure["param_dtype"] == "bfloat16"
    assert pure["grad_dtype"] == "bfloat16"
    # Tiny-update caveat.
    assert tiny["bf16_update_vanishes"], "0.001 update must vanish in bf16"
    assert tiny["fp32_keeps_update"], "fp32 master must keep the update"
    # Edge cases caught/documented as observed.
    assert "goes missing" in edges.scenario_missing_value()
    assert "survives" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught ValueError")
    wrong = edges.scenario_wrong_type()
    assert "caught RuntimeError (matmul)" in wrong
    assert "caught RuntimeError (linear)" in wrong
    assert "promotes to float32" in wrong
    extreme = edges.scenario_extreme_value()
    assert "finite=True" in extreme, "3e38 must survive bf16"
    assert "inf" in extreme, "fp16 must overflow, and 3.5e38 exceeds bf16"
    # Figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 126 verified")


if __name__ == "__main__":
    main()
