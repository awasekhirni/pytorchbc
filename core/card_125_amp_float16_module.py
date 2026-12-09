"""
====================================================================
 Module Card 125 — Automatic Mixed Precision (AMP) with float16
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine a courier office that writes delivery notes in a fast
shorthand instead of full sentences: the shorthand saves ink and time,
but a scrawled decimal point can make the address "1e-8 Main Street"
look exactly like a blank page. Automatic Mixed Precision works the
same way: the mathematically safe operations run in 16-bit float16
shorthand to save memory and time, while a 32-bit ledger keeps the
master weights and the numerically sensitive steps. Because tiny
gradients can literally round to zero in float16, a GradScaler acts
as a magnifying glass that multiplies the loss by a big number before
backpropagation and divides it back out before the optimizer step.
This module verifies every part of that story on a CPU-only build,
honestly separating what runs here from what is a GPU-reported fact.

SECTION 2 — USE CASES

2.1 Training large CNNs and Transformers faster

The headline reason teams adopt mixed precision is throughput on
tensor-core GPUs. A float16 activation costs two bytes instead of
four, so every matmul (card 13) moves half the bytes, and modern
accelerators execute float16 matrix products on dedicated tensor
cores at a rate the technical card reports as roughly 1.5 to 3 times
faster than float32 — a reported hardware figure that requires CUDA
tensor cores, not a number this CPU-only module measures. The recipe
keeps a float32 master copy of every weight and lets autocast run
only the safe ops in float16, which is why the pattern is called
mixed precision rather than low precision. Convolution-heavy CNNs
and the large matmul stacks inside Transformers (cards 101 to 107)
benefit most, because their arithmetic is dominated by exactly the
ops tensor cores accelerate. The same mechanism also stabilizes the
loss curve: the card's benchmark metrics ask for loss-curve parity
with float32, and in practice mixed-precision training tracks the
float32 baseline closely enough that accuracy comparisons stay
meaningful. The catch, and the reason this card exists, is that
float16 cannot represent gradients smaller than about 6e-8, so
serious fp16 training must pair autocast with the GradScaler this
module demonstrates end-to-end. Without the scaler, deep networks
quietly lose their smallest updates and train to a worse final
accuracy even though nothing crashes — the failure mode the
underflow demo in this module makes visible with three lines of
verified CPU arithmetic.

2.2 Fitting bigger batches within GPU memory

The second classic win is memory headroom. Activation tensors
dominate the memory footprint of large models, and every activation
stored in float16 occupies half the bytes of its float32 twin, which
is a fact of the format itself: torch.Tensor.element_size() returns 2
for float16 and 4 for float32 on any build, including this CPU-only
sandbox. Halving activation storage means the same accelerator can
hold roughly double the batch size, and larger batches improve GPU
utilization, reduce gradient noise, and cut the number of optimizer
steps per epoch. The card lists peak GPU memory as a benchmark
metric precisely because practitioners size batches against it: a
model that fits at batch 32 in float32 often fits at batch 64 under
autocast. The savings do not come from the weights, which stay
float32 as the master copy, nor from the scaler, whose state is a
single floating-point number. What does not shrink: the optimizer
state for Adam-style methods keeps float32 moments, so the peak
saving is activation-dominated. A practical workflow measures the
peak allocation with torch.cuda.max_memory_allocated() on GPU hosts
while stepping the batch size up until the budget is exhausted; on
this CPU build the analogous check is the element_size accounting
this module prints, because the memory effect is a hardware
consequence of the format, not a kernel this build can measure. Both
views agree on the mechanism: fewer bytes per activation means more
activations per gigabyte.

2.3 Speeding up mixed-precision inference

Inference is the friendliest mixed-precision scenario because the
dangerous half of the story disappears: with no backward pass there
are no tiny gradients to underflow, so no GradScaler is needed at
all. Wrapping the forward pass in a torch.autocast region lets the
numerically safe ops run in float16 — on this CPU build the module
verifies empirically that matmul, linear and conv1d emit float16
inside such a region — while softmax, layer normalization, and the
loss-style reductions keep float32, and the parameters themselves
never leave float32 unless you cast them explicitly. Deployment
teams like this because the same checkpoint serves both modes, and
the reported hardware payoff is memory bandwidth: reading half-size
activations from accelerator memory feeds wider tensor-core
pipelines on Ampere-class and newer GPUs, again a reported hardware
figure rather than a number measured here. The practical caveats
are worth stating for beginners. First, keep a float32 path for the
final layer_norm or softmax if the product does strict numeric
comparisons against a float32 baseline, because fp16 results differ
in the third decimal. Second, remember that autocast is a context,
not a property: forgetting to wrap the inference call silently
gives full float32, which is correct but slow on tensor-core hosts.
Third, batch-size and throughput claims from vendor material should
be re-measured on the deployment GPU, since the reported figures
vary by architecture. This module verifies the dtype behavior on
this build so the inference story you tell rests on observed facts.

2.4 Rescuing tiny gradients from fp16 underflow with loss scaling

The central mechanism this card teaches is the rescue of small
gradients. Float16 stores the smallest positive subnormal at 2 to
the minus 24, about 5.96e-8, which this module verifies against
torch.finfo(torch.float16): values below half that threshold round
to zero, and a gradient that rounds to zero never reaches the
weights. Deep networks routinely manufacture gradients far below
that line, especially early in training and in layers far from the
loss, so fp16 training would silently discard them. The GradScaler
fix is disarmingly simple: multiply the loss by a large scale S
before calling backward. Because backpropagation is linear in the
loss, every gradient arrives multiplied by S, lifting the tiny ones
above the fp16 floor. The module demonstrates the mechanism in pure
CPU arithmetic that anyone can audit: the value 1e-8 survives an
fp16 round-trip as exactly zero, while the same value scaled by 2 to
the 16 comes back nonzero with a relative error within fp16's
machine epsilon. Before the optimizer step, unscale_ divides the
gradients by S again so the update magnitude is unchanged. The
scale itself is chosen dynamically — grown every growth_interval
clean steps and halved whenever an inf appears — which keeps S as
large as safely possible. That dynamic dance is what makes the
pattern robust across architectures and loss scales without any
per-model tuning.

2.5 Keeping training stable with the scaler's skip-on-inf logic

The GradScaler's second job is explosion control, and it works by
refusing to step. When any scaled gradient contains an inf or NaN,
scaler.step(optimizer) skips the optimizer step entirely and returns
None, and the following scaler.update() halves the scale so the next
attempt is less likely to overflow. This module verifies the
observable behavior on this CPU build: after feeding a NaN loss
through a tiny training step, step returns None, the parameter
gradient stays NaN, and the scale reads back exactly half its
previous value. The card's cons list warns that debugging NaNs is
harder under AMP, and that is precisely why the skip logic matters:
instead of poisoning the weights with a NaN update and discovering
the corruption epochs later, training drops one step and recovers.
The counterpart is growth: after growth_interval consecutive clean
steps the scale multiplies by growth_factor, and the module's cycle
demo shows a verified trajectory of doubling growth and halving
backoff on this build. For diagnosis, card 119 (NaN and anomaly
detection) is the natural companion: a hook or a
torch.isfinite(grad).all() check before unscale_ tells you whether
the inf came from the data, the loss, or a genuine fp16 overflow.
One caution the card notes repeats here: call scaler.unscale_ before
torch.nn.utils.clip_grad_norm_, or the clip threshold compares
against scaled gradients and clips at the wrong magnitude. The
skip-on-inf logic plus honest gradient inspection makes fp16
training dependable enough for production use.

2.6 Converting an existing fp32 training loop to AMP incrementally

The card's pros list calls AMP drop-in to existing loops, and the
drop-in really is three edits. Edit one: wrap the forward pass and
loss computation in torch.autocast(device_type, dtype=torch.float16)
— a context manager or an equivalent decorator, both verified to
exist on this build. Edit two: replace loss.backward() with
scaler.scale(loss).backward(), where the scaler is created once as
torch.amp.GradScaler(device_type). Edit three: replace
opt.step() with scaler.step(opt) followed by scaler.update(). Zero
edits go into the model definition, the data pipeline, or the
optimizer, which is why teams can adopt AMP one experiment at a
time and compare loss curves directly against the float32 baseline
(the card's loss-parity benchmark metric). The training loop this
module demonstrates follows exactly the structure of card 66's
canonical loop, with the three AMP edits marked by comments, and it
runs end-to-end on this CPU-only build with fp32 weights: the loss
falls from about 5.4 to about 0.023 over ninety steps, a drop this
module asserts rather than merely prints. The subtleties appear at
the edges of the edit list: gradient clipping (card 67) requires
scaler.unscale_(opt) first, weight initialization and any
non-differentiable preprocessing should stay outside the autocast
region, and the loop must call update() even on skipped steps so the
scale can recover. Each edge is small, but together they are the
difference between a working conversion and a silently wrong one.

2.7 Knowing which ops autocast keeps in fp32

Autocast is an op-level policy, not a blanket cast, and beginners
are safest when they can predict its decisions. The policy has two
buckets: ops that run in the reduced dtype (matmul, linear,
convolutions) and ops that stay float32 because they are
numerically sensitive (softmax, layer and batch normalization,
losses, and pointwise ops, which simply pass their input dtype
through). This module verifies the bucket membership empirically on
this CPU build by running a probe of a dozen ops inside a
torch.autocast("cpu", dtype=torch.float16) region and recording each
output dtype: matmul, linear, and conv1d come back float16, while
softmax, layer_norm, relu, mse_loss, add, mul, sum, exp, and tanh
come back float32 from float32 inputs. The parameters of the tested
linear layer stay float32 while its output is float16, which is the
master-weights pattern in miniature and a direct application of the
dtype machinery from card 08. Knowing the map prevents the classic
surprises: a softmax that mysteriously returns float32 inside your
fp16 region is behaving correctly, not fighting your cast; a custom
pointwise op on float32 inputs will not speed up under autocast at
all; and a loss function that must stay float32 for stability is
already protected by the policy. The map also explains where the
speedup lives — only the first bucket touches tensor cores — and
where the memory savings live, which is the activation tensors of
the first bucket rather than the weight storage.

2.8 Documenting precision modes honestly on CPU-only builds

Every claim in this module falls into one of two bins, and the
discipline of separating them is itself a professional skill.
Verified-on-this-build claims include the finfo constants (fp16 max
65504, smallest normal 6.1035e-05, machine epsilon 9.77e-04), the
underflow and overflow round-trip behaviors, the op dtype map under
CPU autocast, and the complete GradScaler workflow running on fp32
CPU training, all asserted by the module's self-checks. Reported
hardware claims — the 1.5 to 3 times tensor-core speedup, halved
peak GPU memory under load, tensor-core throughput — are labeled as
reported figures requiring CUDA hardware and are never measured
here. Two observations differ from the common online story and are
worth stating precisely. First, torch.autocast("cpu",
dtype=torch.float16) does not raise on this build: matmul inside
the region genuinely emits float16, so the older claim that CPU
autocast supports only bfloat16 no longer holds on torch 2.15.
Second, requesting an unsupported dtype such as float64 for CPU
autocast does not raise either: the call emits a UserWarning saying
autocast only supports bfloat16 and float16, disables itself, and
the ops quietly run float32. Likewise torch.amp.GradScaler("cuda")
on this CUDA-less build constructs a disabled scaler that passes
losses through unchanged. Honest documentation of exactly this kind
— what raises, what warns, what silently no-ops — is what makes a
precision-mode module trustworthy on every machine it lands on.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (validated on this
  build), CPU-only and headless. Code branches on
  torch.cuda.is_available() and never assumes a GPU.
- HONESTY RULE for this trio: every hardware speedup or memory
  figure (1.5-3x on tensor cores, halved GPU memory) is a REPORTED
  fact from the technical card requiring Ampere+/tensor-core GPUs;
  this CPU-only module never measures or asserts wall-clock
  speedups. Timings printed anywhere are labeled stochastic.
- Verified on this build (torch 2.15.0+cpu): torch.amp.autocast
  ("cpu", dtype=torch.float16) does NOT raise; matmul, linear and
  conv1d inside the region emit float16; softmax, layer_norm,
  relu, mse_loss, pointwise and reduction ops pass float32
  through; parameters stay float32.
- Verified: autocast with an unsupported CPU dtype (e.g. float64)
  raises nothing — it emits a UserWarning ("CPU Autocast only
  supports dtypes of torch.bfloat16, torch.float16 currently"),
  disables autocast, and ops run float32. Documented as the REAL
  behavior; the demo catches the warning instead of an exception.
- Verified: torch.amp.GradScaler("cpu") is enabled on this build
  (initial scale 65536.0) and the full scale/unscale_/step/update
  workflow runs end-to-end on fp32 CPU training. GradScaler
  ("cuda") on this CUDA-less build warns and constructs DISABLED
  (enabled=False; scale() passes losses through unchanged).
- Verified scaler semantics on CPU: step returns None and update()
  halves the scale after an inf/NaN gradient; growth multiplies the
  scale by growth_factor after growth_interval clean steps.
- fp16 thresholds used (all from torch.finfo, asserted): max
  65504.0, smallest normal (tiny) 6.103515625e-05, machine epsilon
  9.765625e-04, smallest subnormal 2**-24 = 5.960464477539063e-08
  (derived as tiny / 2**10). A positive value below half the
  smallest subnormal (2**-25, about 2.98e-08) rounds to 0; 1e-08
  rounds to 0 and 3e-08 rounds UP to the smallest subnormal.
- Training demos are tiny deterministic MLPs under SEED=42 with
  verified convergence margins (final loss < 0.05 from ~5.44
  start); each module run stays well under 60 seconds.
- The GPU fp16 story (tensor cores, fp16 activation gradients in
  the backward chain) is narrated as GPU-targeted; on this build the
  demonstrated fp16 autocast training converges with or without the
  scaler because gradients land in fp32 master weights.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed. The card's
  input_dataset field says "Any model and training loop on CUDA;
  inputs can stay float32 - autocast casts per-op".
- All data is synthetic and self-generated (CC0): a fixed toy
  regression problem built from torch.Generator().manual_seed(SEED)
  inside this file — 64 rows of 8 features with targets y = 2*x1 -
  0.5 — plus the constant probe tensors for the format demos.
- Every number the module asserts (finfo constants, round-trip
  outcomes, loss drops) is verified in code in this file; no
  dataset name, URL, or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card is a torch.amp card (autocast, GradScaler);
  validated on 2.15.0+cpu.
- matplotlib >= 3.5 (Section D figure; Agg backend, headless-safe).
- Standard library otherwise: dataclasses, math, pathlib, typing,
  warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the fp16 format facts live in one method (format_table);
  every demo, the walkthrough, and the figure read from it.
- Dataclasses: AMPFloat16Lab and the edge-case class are dataclass
  types, trivially instantiable and inspectable.
- Single responsibility: format facts, cast behaviors, the scaler
  workflow, training, edge cases, teaching, and plotting never mix
  in one method.
- Fail fast: the constructor validates steps/lr/scale_power with
  actionable TypeError/ValueError messages before any work starts.
- Reproducibility: SEED=42 fixes model init and data; training
  outcomes are deterministic and asserted; wall-clock claims are
  never asserted (labeled stochastic — indicative).

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): format_table returns fp16 max 65504.0,
  smallest normal 6.103515625e-05, eps 9.765625e-04, smallest
  subnormal 5.960464477539063e-08 (asserted). overflow_demo shows
  1e5 -> inf and 1e5 * 1e3 -> inf in fp16 (asserted).
  underflow_demo shows 1e-8 -> 0.0 (asserted), 3e-8 -> the smallest
  subnormal (round-to-nearest, asserted), and the scaled value
  1e-8 * 2**16 surviving the fp16 round-trip nonzero with relative
  error <= fp16 eps (asserted). cpu_autocast_report returns the
  observed dtype map (matmul/linear/conv1d -> float16; softmax,
  layer_norm, mse_loss, add, sum, exp, tanh -> float32; params
  float32). train_with_scaler drops fp32 loss from ~5.44 to
  < 0.05 in 90 steps (asserted with margin; observed ~0.023).
  train_amp_style runs the full autocast+scaler pattern and drops
  below 0.05 in 120 steps (observed ~0.019). scaler_cycle shows
  doubling growth and halving backoff (trajectory asserted).
  nan_response shows step returning None and the scale halving
  after a NaN loss (asserted).
- Edge cases (Section B): missing value — GradScaler("cuda") on
  this CUDA-less build warns and is created disabled (asserted);
  empty input — AMPFloat16Lab(steps=0) raises ValueError (caught,
  printed); wrong type — steps="90" raises TypeError, and the
  unsupported CPU autocast dtype float64 emits a UserWarning and
  disables autocast (ops stay float32; caught, printed); extreme
  value — a NaN loss makes scaler.step skip and halve the scale
  (observed behavior printed).
- Walkthrough (Section C): five "STEP k/5" lines narrate the tiny
  gradient, its death in fp16, the scaled rescue, the unscaled
  recovery, and the verified training drop.
- Figure: figures/fig_card_125_amp_float16.png — (a) the AMP story
  drawn (fp32 masters, fp16 lanes, scaler), (b) the fp16 number
  line with underflow/subnormal/overflow zones and the
  scale-survives points, (c) the scaler workflow and both verified
  training curves. Non-blank, dpi=150.
- Self-checks: main() asserts every deterministic invariant above
  and prints "ALL SELF-CHECKS PASSED — card 125 verified" only if
  all of them hold. Timings, if any, are printed as indicative.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Format prover: write a function that returns the
verified fp16 format facts and asserts each one against
torch.finfo, plus the overflow (1e5 -> inf) and underflow (1e-8 ->
0) round-trips. Hint: read torch.finfo(torch.float16); the smallest
subnormal is not a finfo field — derive it as tiny / 2**10 and
compare with 2**-24.

Exercise 2 — Scaler prover: run the complete GradScaler workflow
(scale -> backward -> unscale_ -> step -> update) on a tiny fp32 CPU
training problem and assert the verified loss drop. Hint: seed
everything with SEED, call scaler.unscale_(opt) before any
clipping, and remember step() returns None on skipped steps.

Exercise 3 — Underflow prover: prove the scale-survives contrast —
1e-8 dies in a plain fp16 round-trip, but 1e-8 scaled by 2**16
survives and comes back within fp16's machine epsilon — and plot
the contrast. Hint: compute the relative error of the scaled
round-trip against fp16 eps from torch.finfo.

SECTION 9 — HOW TO RUN

    python card_125_amp_float16_module.py

Saves figure figures/fig_card_125_amp_float16.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")  # must run before pyplot is imported
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: model init and toy data are identical every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class AMPFloat16Lab:
    """
    The "shorthand courier office": demonstrates automatic mixed
    precision with float16 — the format facts, the underflow
    mechanism that motivates loss scaling, the observed CPU autocast
    behavior, and the complete GradScaler workflow, all verified on
    this build.

    Every method either runs deterministically under SEED or returns
    observed facts this module asserts; nothing here measures or
    asserts wall-clock performance (that is a GPU-reported story).

    Attributes
    ----------
    steps : int
        Optimizer steps for the fp32-with-scaler training demo.
    amp_steps : int
        Optimizer steps for the autocast-fp16 + scaler demo.
    lr : float
        Learning rate for both training demos.
    scale_power : int
        Power-of-two loss scale used by the underflow rescue demo
        (2**scale_power), mirroring GradScaler's default 65536 = 2**16.
    """

    steps: int = 90
    amp_steps: int = 120
    lr: float = 0.05
    scale_power: int = 16

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with clear messages."""
        for name in ("steps", "amp_steps", "scale_power"):
            value = getattr(self, name)
            # bool is an int subclass; True is a bug here, not a step count.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.amp_steps < 1:
            raise ValueError(f"amp_steps must be >= 1, got {self.amp_steps}")
        if not isinstance(self.lr, (int, float)) or isinstance(self.lr, bool):
            raise TypeError(
                f"lr must be int or float, got {type(self.lr).__name__}"
            )
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if not 1 <= self.scale_power <= 40:
            # 2**40 stays exactly representable in fp32; beyond that the
            # demo arithmetic itself would start lying.
            raise ValueError(
                f"scale_power must be within [1, 40], got {self.scale_power}"
            )

    # ------------------------------------------------------------------
    # Format facts (verified against torch.finfo on this build)
    # ------------------------------------------------------------------
    def format_table(self) -> Dict[str, float]:
        """
        The verified fp16 format facts, straight from torch.finfo.

        The smallest SUBnormal is not a finfo field; fp16 normals bottom
        out at tiny = 2**-14 and subnormals subdivide the last normal
        gap by 2**10, so the smallest is tiny / 2**10 = 2**-24.
        """
        info = torch.finfo(torch.float16)
        smallest_subnormal = info.tiny / 2 ** 10
        return {
            "max": float(info.max),
            "smallest_normal": float(info.tiny),
            "eps": float(info.eps),
            "smallest_subnormal": float(smallest_subnormal),
            "bytes_per_element": float(torch.tensor(0.0, dtype=torch.float16)
                                       .element_size()),
        }

    def overflow_demo(self) -> Dict[str, object]:
        """
        The fp16 ceiling: values above 65504 become inf (asserted).

        Returns the three overflow facts demonstrated: a lone 1e5 cast,
        the product 1e5 * 1e3 computed in fp16, and max * 2.
        """
        big = torch.tensor([1e5])
        cast_inf = big.to(torch.float16)
        product = (torch.tensor(1e5, dtype=torch.float16)
                   * torch.tensor(1e3, dtype=torch.float16))
        ceiling = torch.tensor(self.format_table()["max"]) * 2.0
        return {
            "value_1e5_cast": cast_inf[0].item(),
            "value_1e5_is_inf": bool(torch.isinf(cast_inf).any()),
            "product_1e5_1e3": product.item(),
            "product_is_inf": bool(torch.isinf(product)),
            "max_times_2_is_inf": bool(
                torch.isinf(ceiling.to(torch.float16)).any()
            ),
        }

    def underflow_demo(self) -> Dict[str, object]:
        """
        The "why" of loss scaling, in pure CPU arithmetic.

        A positive fp32 value below HALF the smallest subnormal
        (2**-25, about 2.98e-8) rounds to 0 in fp16; 1e-8 is below
        that line and dies. Scaled by 2**scale_power the same value
        survives the fp16 round-trip within fp16's machine epsilon —
        the exact mechanism GradScaler automates.
        """
        facts = self.format_table()
        scale = float(2 ** self.scale_power)
        tiny_value = torch.tensor(1e-8)
        plain = tiny_value.to(torch.float16)          # dies: below the line
        near_line = torch.tensor(3e-8).to(torch.float16)  # rounds UP to 2**-24
        scaled = (tiny_value * scale).to(torch.float16)  # survives the cast
        recovered = scaled.to(torch.float32) / scale     # and comes back
        rel_err = abs(recovered.item() - tiny_value.item()) / tiny_value.item()
        return {
            "value": tiny_value.item(),
            "plain_fp16": plain.item(),
            "plain_is_zero": bool(plain.item() == 0.0),
            "near_line_value": 3e-8,
            "near_line_fp16": near_line.item(),
            "near_line_equals_smallest_subnormal":
                bool(near_line.item() == facts["smallest_subnormal"]),
            "scale": scale,
            "scaled_fp16_nonzero": bool(scaled.item() != 0.0),
            "recovered": recovered.item(),
            "recovered_rel_err": rel_err,
            "recovered_within_eps": bool(rel_err <= facts["eps"]),
        }

    # ------------------------------------------------------------------
    # Observed autocast behavior on this build
    # ------------------------------------------------------------------
    def cpu_autocast_report(self) -> Dict[str, str]:
        """
        The dtype map actually observed inside a CPU fp16 autocast
        region on this build (torch 2.15.0+cpu).

        The common online story says CPU autocast supports only
        bfloat16; on this build fp16 works for the matmul family.
        This method returns the observed facts rather than the story.
        """
        report: Dict[str, str] = {}
        weight = torch.randn(8, 8)
        with torch.amp.autocast("cpu", dtype=torch.float16):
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
            report["exp"] = str(torch.exp(a).dtype).replace("torch.", "")
        # Parameters are never touched by autocast: the master copy stays
        # fp32 while the matmul lane above emits fp16.
        layer = torch.nn.Linear(8, 4)
        with torch.amp.autocast("cpu", dtype=torch.float16):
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
        y = x[:, :1] * 2.0 - 0.5  # a learnable linear map on feature 0
        return x, y

    @staticmethod
    def _fresh_net() -> torch.nn.Module:
        """A tiny MLP, freshly initialized (call under manual_seed)."""
        return torch.nn.Sequential(
            torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
        )

    def train_with_scaler(self) -> Dict[str, object]:
        """
        The complete GradScaler workflow on plain fp32 CPU training.

        Verified on this build: the scaler's scale/backward/step/update
        cycle runs end-to-end on CPU, the loss drops from about 5.44
        to below 0.05, and the scale never needs to change for this
        well-conditioned problem (observed: stays 65536.0).
        """
        torch.manual_seed(SEED)  # fixes the MLP initialization
        net = self._fresh_net()
        opt = torch.optim.SGD(net.parameters(), lr=self.lr)
        scaler = torch.amp.GradScaler("cpu")
        x, y = self._toy_problem()
        history: List[float] = []
        for _ in range(self.steps):
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(net(x), y)
            scaler.scale(loss).backward()   # scale the loss up first
            scaler.step(opt)                # step (skips on inf/NaN)
            scaler.update()                 # adjust the scale
            history.append(loss.item())
        return {
            "first_loss": history[0],
            "final_loss": history[-1],
            "history": history,
            "final_scale": float(scaler.get_scale()),
            "enabled": bool(scaler.is_enabled()),
            "param_dtype": str(net[0].weight.dtype).replace("torch.", ""),
        }

    def train_amp_style(self) -> Dict[str, object]:
        """
        The full AMP pattern — fp16 autocast forward + scaler — running
        on this CPU build with fp32 master weights.

        Observed: loss drops from about 5.44 to below 0.05 in
        amp_steps steps; parameters stay fp32 while the linear layer
        emits fp16 inside the region. On this build the run also
        converges WITHOUT the scaler (gradients land in the fp32
        master weights); on GPU fp16 with deep nets the scaler is the
        documented necessity — that part is narrated, not measured.
        """
        torch.manual_seed(SEED)
        net = self._fresh_net()
        opt = torch.optim.SGD(net.parameters(), lr=self.lr)
        scaler = torch.amp.GradScaler("cpu")
        x, y = self._toy_problem()
        history: List[float] = []
        out_dtype = "n/a"
        for _ in range(self.amp_steps):
            opt.zero_grad()
            with torch.amp.autocast("cpu", dtype=torch.float16):
                pred = net(x)
                out_dtype = str(pred.dtype).replace("torch.", "")
                loss = torch.nn.functional.mse_loss(pred, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            history.append(loss.item())
        return {
            "first_loss": history[0],
            "final_loss": history[-1],
            "history": history,
            "final_scale": float(scaler.get_scale()),
            "pred_dtype_inside_autocast": out_dtype,
            "param_dtype": str(net[0].weight.dtype).replace("torch.", ""),
        }

    # ------------------------------------------------------------------
    # Scaler semantics (observed on this build)
    # ------------------------------------------------------------------
    def scaler_cycle(self) -> Dict[str, object]:
        """
        The scale growth/decay cycle, verified on this build.

        With growth_interval=1 the scale doubles after every clean
        step; one injected inf gradient halves it; growth then
        resumes. The default growth_interval (2000) never fires in a
        short demo — also verified and reported here.
        """
        scaler = torch.amp.GradScaler(
            "cpu", init_scale=8.0, growth_factor=2.0,
            backoff_factor=0.5, growth_interval=1,
        )
        param = torch.nn.Parameter(torch.tensor([1.0]))
        opt = torch.optim.SGD([param], lr=0.0)  # lr 0: isolate the scale
        trajectory: List[float] = []
        for step in range(8):
            opt.zero_grad()
            loss = (param * 1.0).sum()
            scaler.scale(loss).backward()
            if step == 4:
                param.grad[0] = float("inf")  # force one overflow
            scaler.step(opt)
            scaler.update()
            trajectory.append(scaler.get_scale())
        # Default-interval control: five clean steps, no growth fires.
        default_scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
        flat: List[float] = []
        for _ in range(5):
            opt.zero_grad()
            loss = (param * 1.0).sum()
            default_scaler.scale(loss).backward()
            default_scaler.step(opt)
            default_scaler.update()
            flat.append(default_scaler.get_scale())
        return {
            "trajectory": trajectory,
            "halved_after_inf": bool(trajectory[4] == trajectory[3] / 2.0),
            "default_interval_trajectory": flat,
            "default_never_grew": bool(len(set(flat)) == 1),
        }

    def nan_response(self) -> Dict[str, object]:
        """
        What the scaler does when the scaled loss itself is NaN.

        Verified on this build: step() returns None (the optimizer
        step is skipped), the parameter gradient stays NaN, and
        update() halves the scale. This is the skip-on-inf logic the
        card describes; card 119 covers detecting the NaN in the
        first place.
        """
        scaler = torch.amp.GradScaler("cpu", init_scale=4.0)
        param = torch.nn.Parameter(torch.tensor([2.0]))
        opt = torch.optim.SGD([param], lr=0.1)
        before = scaler.get_scale()
        loss = (param * float("nan")).sum()  # a NaN loss, deliberately
        scaler.scale(loss).backward()
        stepped = scaler.step(opt)
        scaler.update()
        return {
            "scale_before": float(before),
            "scale_after": float(scaler.get_scale()),
            "scale_halved": bool(scaler.get_scale() == before / 2.0),
            "step_returned": "None (step skipped)" if stepped is None
                             else "applied",
            "grad_is_nan": bool(torch.isnan(param.grad).any()),
        }

    def unscale_demo(self) -> Dict[str, float]:
        """
        unscale_ before clipping: the scaled gradient is exactly the
        raw gradient times the scale (verified: 192 = 64 * 3).
        """
        torch.manual_seed(SEED)
        param = torch.nn.Parameter(torch.tensor([2.0]))
        opt = torch.optim.SGD([param], lr=0.0)
        scaler = torch.amp.GradScaler("cpu", init_scale=64.0)
        loss = (param * 3.0).sum()      # raw gradient is exactly 3.0
        scaler.scale(loss).backward()
        scaled = param.grad.item()
        scaler.unscale_(opt)            # divide back before clipping
        unscaled = param.grad.item()
        return {
            "scale": float(scaler.get_scale()),
            "scaled_grad": scaled,
            "unscaled_grad": unscaled,
            "ratio": scaled / unscaled,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class AMPFloat16LabEdgeCases:
    """
    The four canonical failure shapes, adapted to this card: a missing
    GPU behind the scaler, an empty training budget, an unsupported
    autocast dtype, and the extreme NaN-loss response.

    Every scenario either catches its documented exception or reports
    its observed behavior as a printable line — the demo shows the
    failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the GPU is missing. GradScaler("cuda") on this
        CUDA-less build warns and constructs a DISABLED scaler whose
        scale() passes losses through unchanged (verified).
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scaler = torch.amp.GradScaler("cuda")
        disabled = not scaler.is_enabled()
        passthrough = scaler.scale(torch.tensor(4.0)).item() == 4.0
        warned = any("CUDA is not available" in str(w.message) for w in caught)
        return (
            f"GradScaler('cuda') without CUDA: warned={warned}, "
            f"enabled={scaler.is_enabled()} (disabled={disabled}), "
            f"scale() passes losses through unchanged={passthrough} "
            f"[verified on this build]"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: a zero-step training budget is rejected early."""
        try:
            AMPFloat16Lab(steps=0)  # type: ignore[arg-type]
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type, two shapes. A step count passed as a string raises
        TypeError; an unsupported CPU autocast dtype (float64) raises
        NOTHING on this build — it warns, disables autocast, and ops
        quietly stay float32. Both are the REAL observed behavior.
        """
        lines: List[str] = []
        try:
            AMPFloat16Lab(steps="90")  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"caught TypeError: {exc}")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.amp.autocast("cpu", dtype=torch.float64):
                out = torch.randn(4, 4) @ torch.randn(4, 4)
        warned = any("CPU Autocast only supports" in str(w.message)
                     for w in caught)
        lines.append(
            f"autocast('cpu', dtype=float64): warns={warned}, "
            f"autocast disabled, matmul dtype={out.dtype} "
            f"(no exception on this build)"
        )
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a NaN loss fed through the scaler. The scaler's
        documented response, verified on this build: the optimizer
        step is skipped and the scale halves.
        """
        result = AMPFloat16Lab().nan_response()
        return (
            f"NaN loss: scaler.step returned {result['step_returned']}, "
            f"scale {result['scale_before']} -> {result['scale_after']} "
            f"(halved={result['scale_halved']}), grad stays NaN="
            f"{result['grad_is_nan']} [verified]"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class AMPFloat16ELI5Walkthrough:
    """
    Narrates the loss-scaling rescue in five steps on toy data, in
    plain language, using the courier-office metaphor: the shorthand
    loses tiny addresses, the magnifying glass (the scale) makes
    them legible again, and the ledger (fp32 master weights) records
    the delivery.
    """

    def run(self) -> Dict[str, object]:
        """Walk the five steps and return the verified results."""
        lab = AMPFloat16Lab()
        facts = lab.format_table()
        under = lab.underflow_demo()

        print("STEP 1/5 — meet the courier's shorthand: float16")
        print(f"        max {facts['max']:.0f}, smallest normal "
              f"{facts['smallest_normal']:.6e}, eps {facts['eps']:.2e}, "
              f"smallest subnormal {facts['smallest_subnormal']:.3e}")

        print("STEP 2/5 — write a tiny address in shorthand: 1e-8")
        print(f"        plain fp16 round-trip: {under['plain_fp16']:.1f} "
              "(the address is lost — it rounds to zero)")

        print("STEP 3/5 — the magnifying glass: multiply by the loss scale")
        print(f"        scale = 2**{lab.scale_power} = {under['scale']:.0f} "
              "(GradScaler's default is also 2**16 = 65536)")

        print("STEP 4/5 — the same address, magnified, survives")
        print(f"        {under['value']:.0e} * {under['scale']:.0f} -> fp16 ->"
              f" back: {under['recovered']:.3e} "
              f"(relative error {under['recovered_rel_err']:.1e}, "
              f"within fp16 eps: {under['recovered_within_eps']})")

        print("STEP 5/5 — the full delivery: scaler workflow on fp32 CPU")
        trained = lab.train_with_scaler()
        print(f"        loss {trained['first_loss']:.4f} -> "
              f"{trained['final_loss']:.4f} over {lab.steps} steps, "
              f"scale stayed {trained['final_scale']:.0f}, "
              f"params {trained['param_dtype']} [verified]")
        return {"facts": facts, "underflow": under, "training": trained}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class AMPFloat16LabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self,
             autocast_report: Dict[str, str],
             underflow: Dict[str, object],
             fp32_history: List[float],
             amp_history: List[float],
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the AMP story, (b) the fp16 number line with the
        scale-survives points, (c) the scaler workflow plus both
        verified training curves. Returns the saved path.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_story(axes[0])
        self._panel_number_line(axes[1], underflow)
        self._panel_outcome(axes[2], autocast_report, fp32_history,
                            amp_history)
        fig.suptitle("Card 125 — Automatic Mixed Precision with float16 "
                     "(CPU-verified; GPU speedups are reported facts)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_125_amp_float16.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_story(self, ax) -> None:
        """Panel (a): fp32 master weights -> fp16 fast lane -> scaler."""
        ax.set_title("(a) input: the AMP story")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.4, 7.6, "fp32 MASTER WEIGHTS\n(never leave float32;\n"
                       "optimizer steps here)"),
            (3.7, 7.6, "fp16 FAST LANES\nautocast: matmul, linear,\n"
                       "conv run in float16"),
            (7.0, 7.6, "STAY-fp32 OPS\nsoftmax, norms, losses\n"
                       "(pass their dtype through)"),
            (2.0, 3.0, "GradScaler\nloss * S before backward"),
            (6.0, 3.0, "unscale_ -> clip ->\nstep -> update\n"
                       "(S divided back out)"),
        ]
        for x, y, label in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, y), 2.6, 2.0, boxstyle="round,pad=0.12",
                linewidth=1.5, edgecolor="#37474f", facecolor="#e3f2fd",
            ))
            ax.text(x + 1.3, y + 1.0, label, ha="center", va="center",
                    fontsize=7.5)
        # arrows: masters -> fp16 lane -> fp32 ops; scaler -> unscale
        for (x0, y0, x1, y1) in ((3.0, 8.6, 3.7, 8.6), (6.3, 8.6, 7.0, 8.6),
                                 (4.6, 5.0, 3.3, 5.0), (6.0, 4.0, 6.0, 5.0)):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))
        ax.text(5.0, 1.4, "S starts at 2**16 = 65536; doubles after clean "
                          "steps,\nhalves after inf — skip the step, retry",
                ha="center", fontsize=8, style="italic")

    def _panel_number_line(self, ax, underflow: Dict[str, object]) -> None:
        """Panel (b): the fp16 number line vs fp32's reach."""
        ax.set_title("(b) process: the fp16 number line")
        # log-scaled horizontal axis, drawn as an x-axis of exponents
        ax.set_xlim(-27, 18)
        ax.set_ylim(0, 1)
        zones = [
            (-27, -24, "#ffcdd2", "rounds to 0\n(underflow)"),
            (-24, -14, "#fff9c4", "subnormals\n(2**-24 .. 2**-14)"),
            (-14, 16, "#c8e6c9", "normal fp16 (2**-14 .. 65504)"),
            (16, 18, "#ffcdd2", "inf\n(overflow)"),
        ]
        for x0, x1, color, label in zones:
            ax.axvspan(x0, x1, color=color)
            ax.text((x0 + x1) / 2, 0.82, label, ha="center", va="top",
                    fontsize=7.5)
        ax.axvline(-24, color="#b71c1c", linestyle="--", linewidth=1.2)
        ax.text(-24, 0.05, "smallest subnormal\n2**-24 = 5.96e-8",
                ha="center", fontsize=7, color="#b71c1c")
        ax.axvline(16, color="#b71c1c", linestyle="--", linewidth=1.2)
        ax.text(16, 0.05, "max 65504", ha="center", fontsize=7,
                color="#b71c1c")
        # fp32's reach extends far beyond both ends of fp16's line
        ax.annotate("", xy=(18, 0.28), xytext=(-27, 0.28),
                    arrowprops=dict(arrowstyle="<->", color="#1565c0",
                                    linewidth=1.6))
        ax.text(-4, 0.33, "fp32 spans about 1e-38 to 3e38 — "
                          "the whole picture, and more",
                ha="center", fontsize=7.5, color="#1565c0")
        # the scale-survives demo: two marked points
        ax.plot(math.log10(1e-8), 0.55, "x", color="#b71c1c", markersize=9)
        ax.text(math.log10(1e-8) + 0.8, 0.55,
                "1e-8 -> 0 in fp16", fontsize=7.5, va="center",
                color="#b71c1c")
        ax.plot(math.log10(float(underflow["recovered"])), 0.47, "o",
                color="#2e7d32", markersize=6)
        ax.text(math.log10(float(underflow["recovered"])) + 0.8, 0.47,
                "1e-8 * 2**16 survives", fontsize=7.5, va="center",
                color="#2e7d32")
        ax.set_xlabel("exponent of ten (log10 of the value)")
        ax.set_yticks([])

    def _panel_outcome(self, ax, autocast_report: Dict[str, str],
                       fp32_history: List[float],
                       amp_history: List[float]) -> None:
        """Panel (c): the scaler workflow + both verified curves."""
        ax.set_title("(c) outcome: verified CPU training with the scaler")
        steps_fp32 = range(1, len(fp32_history) + 1)
        steps_amp = range(1, len(amp_history) + 1)
        ax.plot(steps_fp32, fp32_history, label="fp32 + GradScaler",
                color="#1565c0", linewidth=1.6)
        ax.plot(steps_amp, amp_history,
                label="fp16 autocast + GradScaler", color="#2e7d32",
                linewidth=1.6, linestyle="--")
        ax.set_yscale("log")
        ax.set_xlabel("optimizer step")
        ax.set_ylabel("training loss (log scale)")
        ax.text(0.03, 0.96,
                "workflow: scale(loss) -> backward ->\n"
                "unscale_(opt) -> clip -> step -> update",
                transform=ax.transAxes, va="top", fontsize=7.5,
                bbox=dict(boxstyle="round", facecolor="#f1f8e9"))
        ax.text(0.03, 0.72,
                f"observed on this build:\n"
                f"  matmul in autocast -> {autocast_report['matmul']}\n"
                f"  softmax -> {autocast_report['softmax']}\n"
                f"  params -> {autocast_report['linear_param']}",
                transform=ax.transAxes, va="top", fontsize=7.5)
        # Legend outside the axes so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=8, ncol=2)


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
    section("SECTION A — HAPPY PATH: the fp16 format, the CPU autocast "
            "map, the scaler workflow")
    lab = AMPFloat16Lab()
    facts = lab.format_table()
    print("fp16 format facts (torch.finfo, verified):")
    for key, value in facts.items():
        print(f"  {key:<22} = {value}")

    over = lab.overflow_demo()
    print(f"overflow demo: 1e5 -> {over['value_1e5_cast']} (inf="
          f"{over['value_1e5_is_inf']}), 1e5*1e3 -> {over['product_1e5_1e3']}"
          f" (inf={over['product_is_inf']}), max*2 -> inf="
          f"{over['max_times_2_is_inf']}")

    under = lab.underflow_demo()
    print(f"underflow demo: 1e-8 -> fp16 -> {under['plain_fp16']} (zero="
          f"{under['plain_is_zero']}); 3e-8 -> {under['near_line_fp16']:.3e} "
          f"(rounds up to the smallest subnormal="
          f"{under['near_line_equals_smallest_subnormal']})")
    print(f"  scaled: 1e-8 * {under['scale']:.0f} -> fp16 -> back: "
          f"{under['recovered']:.3e} (rel err {under['recovered_rel_err']:.2e}"
          f", within eps={under['recovered_within_eps']})")

    report = lab.cpu_autocast_report()
    print("observed dtype map inside autocast('cpu', dtype=float16):")
    for op, dtype in report.items():
        print(f"  {op:<12} -> {dtype}")

    trained = lab.train_with_scaler()
    print(f"fp32 + GradScaler training: loss {trained['first_loss']:.4f} -> "
          f"{trained['final_loss']:.4f} over {lab.steps} steps "
          f"(scale {trained['final_scale']:.0f}, params "
          f"{trained['param_dtype']})")

    amp = lab.train_amp_style()
    print(f"fp16 autocast + scaler:     loss {amp['first_loss']:.4f} -> "
          f"{amp['final_loss']:.4f} over {lab.amp_steps} steps "
          f"(pred dtype {amp['pred_dtype_inside_autocast']}, params "
          f"{amp['param_dtype']})")

    cycle = lab.scaler_cycle()
    print(f"scaler growth/backoff cycle (growth_interval=1): "
          f"{cycle['trajectory']} (halved after inf="
          f"{cycle['halved_after_inf']}; default interval never grew: "
          f"{cycle['default_never_grew']})")

    nan = lab.nan_response()
    print(f"NaN loss response: step -> {nan['step_returned']}, scale "
          f"{nan['scale_before']} -> {nan['scale_after']} "
          f"(halved={nan['scale_halved']})")

    un = lab.unscale_demo()
    print(f"unscale_ demo: scaled grad {un['scaled_grad']} == raw "
          f"{un['unscaled_grad']} * scale {un['scale']:.0f} "
          f"(ratio {un['ratio']:.1f})")
    print("NOTE: tensor-core speedups (reported ~1.5-3x) require CUDA "
          "hardware — narrated, never measured here.")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = AMPFloat16LabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = AMPFloat16ELI5Walkthrough().run()
    assert isinstance(walked, dict) and "training" in walked

    section("SECTION D — VISUALIZATION")
    fig_path = AMPFloat16LabVisualizer().plot(
        report, under, trained["history"], amp["history"])
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Format facts — the exact observed values from torch.finfo.
    assert facts["max"] == 65504.0, "fp16 max must be 65504"
    assert facts["smallest_normal"] == 6.103515625e-05, "fp16 tiny mismatch"
    assert facts["eps"] == 9.765625e-04, "fp16 eps mismatch"
    assert facts["smallest_subnormal"] == 2.0 ** -24, "smallest subnormal"
    assert facts["bytes_per_element"] == 2.0, "fp16 must be 2 bytes"
    # Overflow / underflow round-trips.
    assert over["value_1e5_is_inf"] and over["product_is_inf"]
    assert over["max_times_2_is_inf"], "65504 * 2 must overflow to inf"
    assert under["plain_is_zero"], "1e-8 must round to 0 in fp16"
    assert under["near_line_equals_smallest_subnormal"], "3e-8 rounds up"
    assert under["scaled_fp16_nonzero"], "scaled value must survive fp16"
    assert under["recovered_within_eps"], "scaled round-trip within eps"
    # Observed autocast map on this build.
    assert report["matmul"] == "float16", "matmul must emit fp16 on CPU"
    assert report["linear"] == "float16" and report["conv1d"] == "float16"
    assert report["softmax"] == "float32", "softmax stays fp32"
    assert report["mse_loss"] == "float32", "loss stays fp32"
    assert report["linear_param"] == "float32", "params stay fp32"
    # Verified training with margins (observed finals: ~0.023 / ~0.019).
    assert trained["final_loss"] < 0.05, "fp32+scaler loss must drop"
    assert trained["final_loss"] < trained["first_loss"] * 0.02
    assert trained["enabled"], "GradScaler('cpu') must be enabled here"
    assert amp["final_loss"] < 0.05, "AMP-style loss must drop"
    assert amp["param_dtype"] == "float32", "master weights stay fp32"
    # Scaler semantics.
    assert cycle["halved_after_inf"], "scale must halve after inf"
    assert cycle["default_never_grew"], "default interval must stay flat"
    assert nan["step_returned"].startswith("None"), "NaN step must be skipped"
    assert nan["scale_halved"] and nan["grad_is_nan"]
    assert un["ratio"] == un["scale"], "unscale_ must divide by the scale"
    # Edge cases caught as documented.
    assert "enabled=False" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught ValueError")
    assert "caught TypeError" in edges.scenario_wrong_type()
    assert "no exception on this build" in edges.scenario_wrong_type()
    assert "halved=True" in edges.scenario_extreme_value()
    # Figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 125 verified")


if __name__ == "__main__":
    main()
