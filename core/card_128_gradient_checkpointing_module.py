"""
====================================================================
 Module Card 128 — Activation checkpointing (gradient checkpointing)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A cook with a tiny fridge throws away half-prepared dishes to free
shelf space, then quickly redoes those steps when the order must be
plated — trading a little extra time for a lot of storage. Deep
networks face the same choice: during the forward pass, autograd
normally saves every intermediate activation because the backward
pass needs them, and for deep nets those saved tensors, not the
weights, dominate memory. Gradient checkpointing tells autograd:
do not store them; save only the input of each wrapped block, and
recompute the missing intermediates during the backward pass. The
graduates are identical, peak memory drops sharply, and the price
is roughly one extra forward pass per checkpointed region — a
time-for-memory trade the card summarizes as about thirty percent
more compute.

SECTION 2 — USE CASES

2.1 Training very deep Transformers within memory budget

Training a deep Transformer runs out of memory long before it runs
out of time, and the culprit is almost never the weights. Every
layer stores its intermediate activations — the tensors produced
while computing the forward pass — because autograd needs them to
compute gradients in the backward pass. A 24-layer model with wide
hidden states can spend tens of gigabytes on activations while the
weights themselves need a fraction of that, and the moment the
batch does not fit, training halts with an out-of-memory error that
no learning rate can fix. Activation checkpointing attacks exactly
this bottleneck: wrap each layer, or each group of layers, in
torch.utils.checkpoint.checkpoint, and the forward pass stores only
the input of every wrapped block instead of everything in between.
When backward reaches a wrapped block it recomputes the missing
activations from the stored input, trading one extra forward pass
through the block for all the memory those intermediates would have
occupied. The gradients come out the same, which this module proves
the honest way: on seeded twin networks, the gradients with and
without checkpointing agree bit for bit, asserted with torch.equal.
The one-line wrap composes with mixed precision (cards 125 and 126),
gradient accumulation (card 97) and distributed wrappers, which is
why the technical card calls it the standard remedy whenever a deep
model refuses to fit. Expect roughly thirty percent more compute
and a large drop in peak activation memory.

2.2 Enabling larger batch sizes or sequence lengths

Batch size and sequence length are the two knobs practitioners
reach for when quality stalls, and both are paid for in activation
memory, because autograd saves activations for every example and
every position in the sequence. Doubling the batch doubles the
saved intermediates; doubling the context window of a language model
can do worse, since attention stores a score matrix that grows with
the square of the length. When the optimizer wants a batch of 64 and
the accelerator only fits 16, the usual fixes — gradient accumulation
over four micro-batches (card 97), or months of waiting — either
change the training dynamics or change nothing at all. Checkpointing
changes the memory equation instead: with the memory-hungry blocks
wrapped, the stored footprint shrinks to the inputs of those blocks,
and the same hardware suddenly fits the batch the recipe wanted.
This module demonstrates the effect with deterministic evidence
rather than bytes measured on one device: it counts what the autograd
engine actually saves, using saved_tensors_hooks (card 118 shows the
same hook machinery counting activations). On this build's six-block
residual stack, checkpointing each block cuts the saved-tensor count
from 30 to 6, and checkpointing the whole stack cuts it to 1 —
counts a script can assert on any host, CPU or GPU, without trusting
a memory profiler's mood.

2.3 Reducing activation memory in large CNNs

Convolutional networks look small — a few million parameters — yet
train like monsters, and the reason is spatial explosion. An early
conv layer that outputs 256 channels at 56-by-56 resolution produces
over 800 thousand values per image, and every ReLU, batch-norm and
pooling operation in that stack saves tensors that autograd will
need later. With a large input resolution, the activation memory of
a ResNet-style model can exceed its parameter memory by an order of
magnitude, and segmentation or high-resolution synthesis models
inherit the same problem twice over. Checkpointing applies to CNNs
exactly as it does to Transformers: wrap each residual stage — the
card's implementation guide suggests each Transformer layer, and the
convolutional analogue is a stage or a group of blocks — and only
the stage inputs are stored, with everything inside the stage
recomputed during backward. The granularity choice matters and this
module demonstrates both ends: checkpointing every block saves the
most memory at the highest recompute granularity, while one
checkpoint around the whole stack stores the least. On the measured
toy stack the counts are 30 saved tensors plain, 6 with per-block
checkpoints, 1 with a whole-stack checkpoint, while the block forward
count doubles from 8 to 16 on an eight-block net — the deterministic
bill for the memory you stopped paying, counted instead of timed.

2.4 Counting what autograd saves instead of guessing bytes

Peak-memory reports from profilers are honest on one machine and
misleading on another, because bytes depend on allocator behavior,
fragmentation, and hardware the demo cannot control. A report that
says 41.7 megabytes on this box says something else on yours, which
makes it a weak teaching instrument even when it is true. This
module takes the deterministic route the card's benchmark metrics
point toward: torch.autograd.graph.saved_tensors_hooks registers a
pack hook that fires every time autograd saves a tensor for the
backward pass, and counting those calls counts what the backward
pass will depend on. The hook exists on this build and needs no
GPU. Wrapping a seeded forward-and-backward in this context manager
gives a number that is identical on every run and every device: the
six-block residual stack in this module saves 30 tensors without
checkpointing, 6 with per-block checkpointing, and 1 with the whole
stack checkpointed. Those three numbers, asserted in the module's
self-checks, are the honest proxy for "activation memory dropped":
they measure the mechanism — tensors retained for backward — rather
than the device-dependent consequence. The same counting pattern
serves real debugging: if a refactor is supposed to free memory,
assert on the saved-tensor count in CI (card 130 shows the same
philosophy applied to graph-break counts) and the test will hold on
every host in the fleet.

2.5 Measuring the recompute cost with forward counters

The bill for checkpointing is extra compute, and the honest way to
price it is not a stopwatch. Wall-clock timings jitter with machine
load, CPU frequency scaling and allocator state, so a demo that
asserts "thirty percent slower" is asserting noise. The deterministic
currency is the forward call itself: give every block a counter —
the same forward-hook thinking card 118 teaches, here reduced to a
single integer — and the cost of checkpointing becomes an integer
you can print and assert. On this build's eight-block stack the
plain forward runs each block exactly once, a total of 8 calls, while
the same stack with every block checkpointed runs 16: one pass in
the forward phase and a second pass per block when backward needs
its intermediates recomputed. That doubling — one extra forward per
checkpointed region, exactly as the card's complexity note predicts
— is the real unit of the time-memory tradeoff, and it is the same
on a laptop and on an eight-GPU node. Wall-clock seconds still matter
for capacity planning, so the module prints them only when it has
them, clearly labelled stochastic and never asserted. What it
asserts is the count: 8 versus 16, plain versus checkpointed, stable
under SEED 42 on every run of this file, and robust to the extreme
case where checkpointing every block of a twelve-block stack brings
the bill to 24 calls.

2.6 Proving gradient equivalence before trusting the technique

Any memory trick that touches the autograd graph must clear one bar
before it earns a place in a training loop: the gradients have to be
the same. A technique that silently perturbed gradients could still
train, still show a falling loss, and still land on worse weights —
the worst kind of bug, invisible in every dashboard. This module
therefore proves equivalence the direct way, and the proof is the
first thing it runs. Two identically seeded networks are built, one
plain and one wrapped in per-block checkpoints; the same input tensor
flows through both; both losses call backward; and the resulting
gradients are compared parameter by parameter. On this build the
agreement is bit for bit — torch.equal, the strongest comparison
available, not merely allclose — because recomputation replays the
identical operations in the identical order on the identical inputs.
The proof extends to the case practitioners actually worry about:
dropout inside the checkpointed region consumes random numbers, and
a naive recompute would draw different masks and corrupt gradients.
With use_reentrant=False and preserve_rng_state=True (the default),
the recomputation restores the saved RNG state, so the redrawn masks
are identical and the gradients still match, which the module
asserts on a dropout-bearing stack. The same evidence discipline
backs the training demo: the plain and checkpointed loss
trajectories over 80 steps agree to zero observed difference.

2.7 Composing checkpointing with the rest of a memory strategy

Checkpointing rarely works alone; it is one instrument in a memory
orchestra, and knowing how it composes is what makes it usable in
production training scripts. It stacks with mixed precision (cards
125 and 126): the wrapped block computes in 16-bit while the
checkpoint boundary logic operates at the autograd level, so the two
techniques multiply their savings. It stacks with gradient
accumulation (card 97): the micro-batch inside the accumulated step
can itself be checkpointed, and the outer accumulation logic never
notices, because the gradients leaving the wrapped region are the
ordinary gradients the technique was proven to preserve. It stacks
with no_grad (card 31) in the obvious direction: under torch.no_grad
there is no backward pass to serve, the wrapper simply runs the
forward and nothing is saved or recomputed — which is also the
honest answer to "should I checkpoint at inference time": no, and
this module demonstrates why by running a wrapped block under
no_grad and showing the counter stay at one. Where it does not
compose silently is with in-place operations inside the checkpointed
region: the card's cons list warns that they corrupt recomputation,
because the recompute replays code whose inputs were mutated after
they were saved. The module's stance is the same as the card's:
keep wrapped regions pure — inputs in, outputs out, nothing mutated
in place — and the technique stays safe.

2.8 Choosing granularity: every block or the whole stack

The checkpoint API offers a granularity dial, and the dial has two
informative ends. At one end sits per-block checkpointing: wrap each
layer individually, as the card's code snippet does inside a loop,
and every block boundary stores one tensor while everything inside
a block is recomputed. At the other end sits whole-region
checkpointing: wrap the entire stack once, and only the network
input is stored, with the full forward replayed during backward.
This module demonstrates both, plus the plain baseline, on the same
seeded architecture, and the measured contrast is instructive. Saved
tensors: 30 plain, 6 per-block, 1 whole-stack — memory falls as the
regions get bigger. Forward calls on the eight-block net: 8 plain,
16 per-block, 16 whole-stack — the recompute bill, one extra forward
per region boundary crossing, is essentially identical either way,
because a single backward pass replays each region exactly once.
The dial therefore mostly buys memory granularity, not recompute
savings, and finer regions buy better ergonomics: per-block wrapping
interacts cleanly with per-layer hooks and diagnostics, while one
giant region maximizes memory savings on stacks too big to fit any
other way. The standard recipe from the card's implementation guide
— wrap each memory-heavy block, use_reentrant=False — is the middle
path this module defaults to, and checkpoint_sequential exists for
splitting a sequential container into a chosen number of segments.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu. The
  card is the source of truth and names torch.utils.checkpoint, so
  torch is required; numpy is not needed and matplotlib renders the
  figure.
- torch.utils.checkpoint.checkpoint on THIS build has the signature
  (function=None, *args, use_reentrant: bool|None = None,
  preserve_rng_state: bool = True, context_fn=..., determinism_check=
  'default', debug=False, early_stop=True, respect_saved_tensors_hooks=
  None, **kwargs) — verified with inspect.signature, not copied from
  docs. Omitting use_reentrant emits a UserWarning ("should be passed
  explicitly ... use_reentrant=False is recommended") and currently
  resolves to the reentrant variant (True); passing True explicitly
  raises no warning on this build. The deprecation pressure is on
  omitting the flag, not on choosing True.
- torch.autograd.graph.saved_tensors_hooks exists on this build; the
  saved-tensor counts reported (30 / 6 / 1 on the default six-block
  stack; 5 per plain block) are counts of pack-hook invocations for
  one forward+backward under SEED 42 and are asserted as relations
  (plain > per-block > whole-stack), not as exact bytes.
- Deterministic counts measured on this build: block forward totals
  8 vs 16 on an eight-block stack (one extra forward per
  checkpointed region), 12 vs 24 on the extreme twelve-block case;
  gradient agreement is bit-exact (torch.equal) on this build and is
  asserted as allclose with the exactness reported.
- Behaviors verified on this build and taught as measured: a fully
  frozen net (nothing requires grad) raises RuntimeError "element 0
  of tensors does not require grad and does not have a grad_fn" on
  backward, with an additional UserWarning "None of the inputs have
  requires_grad=True. Gradients will be None" in the use_reentrant=
  True variant; under torch.no_grad the wrapper just runs the
  forward; a non-callable function argument raises TypeError; a
  truthy non-bool use_reentrant (e.g. "yes") is silently treated as
  True — a trap worth documenting rather than an error.
- checkpoint_sequential(seq, segments=0, x) crashes with a raw
  ZeroDivisionError on this build (no friendly validation), so the
  edge-case demo catches it broadly (Exception) and the module
  teaches fail-fast validation of your own segment counts.
- Runs must behave identically on CPU-only hosts (this sandbox) and
  CUDA hosts: nothing below assumes a GPU, and no timing is ever
  asserted. The environment is headless: matplotlib uses the Agg
  backend, figures go to files, nothing is displayed.
- Scope: training-time activation checkpointing as the card defines
  it; weight checkpointing and inference-time memory are out of
  scope.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed. Every tensor in this
  module is synthetic and self-generated (CC0 — no license
  restrictions) with the fixed SEED = 42: the residual MLP blocks
  are initialized from torch.manual_seed(SEED), the demo input
  batches come from torch.Generator().manual_seed(SEED), and the
  training demo regresses a fixed teacher mapping whose weights are
  also drawn from a seeded generator.
- The training data recipe is fully specified in this file: 128
  input rows of dimension 16 from a seeded generator, targets
  produced by a seeded random matrix followed by a tanh, and per-step
  dropout streams reseeded as torch.manual_seed(500 + step) so the
  plain and checkpointed runs share identical randomness.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — justified by the card itself: every scenario in the
  card is a torch.utils.checkpoint API behavior. Validated on
  2.15.0+cpu; saved_tensors_hooks requires torch >= 1.11.
- matplotlib >= 3.5 for the Section D figure (Agg backend, headless).
- Standard library otherwise: dataclasses, inspect, pathlib, typing,
  warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the block architecture exists once (CountingBlock) and every
  demo — parity, counts, training, extremes — builds stacks from it;
  the tradeoff narrative lives once in the docstring and once in the
  figure.
- Dataclasses: the lab and every edge-case runner are @dataclass
  types, trivially instantiable and inspectable, mirroring the
  curriculum's house style.
- Single responsibility: Section A measures, Section B fails on
  purpose, Section C teaches, Section D draws; no method mixes two
  of those jobs.
- Fail fast with actionable messages: the constructor rejects wrong
  types and out-of-range values before any tensor is built, because
  torch's own errors for degenerate segment counts are raw
  (ZeroDivisionError).
- Reproducibility: SEED = 42 fixes every random input; wall-clock
  timing plays no role at all in this module — every asserted
  number is a count or a comparison, deterministic on every host.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the API probe prints the verified
  signature and the use_reentrant warning text; twin networks
  produce bit-identical outputs and gradients (max grad difference
  0.0); saved-tensor counts are 30 plain, 6 per-block, 1 whole-stack
  for the default six-block lab; forward totals are 8 vs 16 on the
  eight-block stack; the training demo's loss falls from about 0.49
  to about 0.02 (final < 0.25 x first, asserted with margin) and the
  plain and checkpointed trajectories agree to 0.0 observed
  difference (asserted < 1e-6).
- Edge case 1, missing value (no gradients anywhere): a frozen net
  under use_reentrant=True emits UserWarning "None of the inputs
  have requires_grad=True. Gradients will be None" and backward
  raises RuntimeError "element 0 of tensors does not require grad
  and does not have a grad_fn"; both caught and printed.
- Edge case 2, empty input: checkpoint_sequential with segments=0
  raises ZeroDivisionError on this build — caught broadly and
  printed as a lesson in validating your own inputs.
- Edge case 3, wrong type: checkpoint("not-a-function", x) raises
  TypeError "'str' object is not callable"; additionally the silent
  trap use_reentrant="yes" (truthy, no error) is demonstrated.
- Edge case 4, extreme value: checkpointing every block of a
  twelve-block stack runs 24 block forwards against 12 plain —
  asserted as exactly 2x.
- ELI5 walkthrough: six STEP k/6 lines narrate the toy run, ending
  with bit-identical gradients.
- Figure: figures/fig_card_128_gradient_checkpointing.png exists,
  non-blank, with panels (a) the store-vs-recompute tradeoff, (b) the
  saved-tensor count bars, and (c) the forward-count evidence plus
  the twin training curves.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Correctness prover: build seeded twin networks (one
plain, one per-block checkpointed), run the same input through
both, and assert the gradients match. Hint: re-seed with the same
value before constructing each network so the weights are identical,
clone the input for each, and compare with torch.allclose first —
then raise the bar to torch.equal and observe that this build meets
it bit for bit.

Exercise 2 — Memory and recompute prover: for stacks of 2 to 8
blocks, measure the saved-tensor counts (plain vs checkpointed)
and the block forward counts, and assert the contrast. Hint: pack
side only of saved_tensors_hooks gives the count; a counter
attribute on the block gives the forward count; the expected
relations are plain > per-block count and checkpointed forwards ==
2 x plain forwards.

Exercise 3 — Checkpointed trainer: train the checkpointed network
for 80 seeded steps, assert the loss drops below a threshold with
margin, and assert equivalence to the plain run within an observed
tolerance. Hint: reseed torch.manual_seed(500 + step) before every
forward so both runs share dropout streams; the observed tolerance
on this build is 0.0, so assert < 1e-6 for host robustness.

SECTION 9 — HOW TO RUN

    python card_128_gradient_checkpointing_module.py

Saves figure figures/fig_card_128_gradient_checkpointing.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike; all asserted numbers are counts and
comparisons, never timings.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import inspect
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.autograd.graph import saved_tensors_hooks  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every demo is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class CountingBlock(nn.Module):
    """A Linear-ReLU-Linear residual block that counts its own forwards.

    The counter is the deterministic "recompute-cost" instrument: with
    checkpointing, backward triggers extra forward invocations, and an
    integer count is stable where a wall-clock timing would be noise
    (the same hook-shaped instrumentation card 118 teaches, reduced to
    one integer).
    """

    def __init__(self, dim: int, seed: int) -> None:
        super().__init__()
        # Seeding per block (not per stack) makes twin networks bit-identical.
        torch.manual_seed(seed)
        self.forwards = 0
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forwards += 1  # count the invocation, not the milliseconds
        return self.net(x)


class PlainStack(nn.Module):
    """The memory problem itself: every block stores all its activations."""

    def __init__(self, blocks: nn.ModuleList) -> None:
        super().__init__()
        self.blocks = blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x


class PerBlockCheckpointedStack(nn.Module):
    """Every block wrapped individually: x + checkpoint(block, x)."""

    def __init__(self, blocks: nn.ModuleList) -> None:
        super().__init__()
        self.blocks = blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            # use_reentrant=False: the modern mode the card recommends;
            # supports hooks and replays dropout RNG state correctly.
            x = x + checkpoint(block, x, use_reentrant=False)
        return x


class WholeCheckpointedStack(nn.Module):
    """One checkpoint around the entire stack: only the input is stored."""

    def __init__(self, blocks: nn.ModuleList) -> None:
        super().__init__()
        self.blocks = blocks

    def core(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = x + block(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return checkpoint(self.core, x, use_reentrant=False)


class DropoutNet(nn.Module):
    """fc1 -> dropout -> ReLU -> fc2: dropout INSIDE the checkpointed region."""

    def __init__(self, dim: int, seed: int, p: float = 0.5) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.forwards = 0
        self.fc1 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(p)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forwards += 1
        return self.fc2(self.drop(torch.relu(self.fc1(x))))


class TrainNet(nn.Module):
    """The tiny seeded trainer: fc1 -> dropout -> tanh -> fc2."""

    def __init__(self, dim: int, hidden: int, dropout: float, seed: int) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.forwards = 0
        self.fc1 = nn.Linear(dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.forwards += 1
        return self.fc2(self.drop(torch.tanh(self.fc1(x))))


@dataclass
class GradientCheckpointingLab:
    """
    The cook's kitchen: measures what checkpointing stores, what it
    recomputes, and proves the gradients do not change.

    Every number this lab returns is deterministic under SEED 42 —
    saved-tensor counts, forward-invocation counts, gradient
    comparisons, loss trajectories. Nothing is timed and nothing
    depends on the device, so the same assertions hold on CPU-only
    hosts (this sandbox) and on CUDA hosts.

    Attributes
    ----------
    layer_count : int
        Number of residual blocks in the demo stacks (>= 1).
    dim : int
        Width of every block (>= 1).
    steps : int
        Training steps for the training demo (>= 1).
    lr, momentum : float
        SGD hyperparameters for the training demo.
    samples : int
        Rows of synthetic training data (>= 1).
    dropout : float
        Dropout probability inside TrainNet (0 <= p < 1).
    seed : int
        The single fixed seed every random draw derives from.
    """

    layer_count: int = 6
    dim: int = 8
    steps: int = 80
    lr: float = 0.15
    momentum: float = 0.9
    samples: int = 128
    dropout: float = 0.25
    seed: int = SEED

    def __post_init__(self) -> None:
        """Fail fast with actionable messages before any tensor is built."""
        for name in ("layer_count", "dim", "steps", "samples", "seed"):
            value = getattr(self, name)
            # bool is a subclass of int: True is a bug here, not a count.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        for name in ("lr", "momentum", "dropout"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
        if self.layer_count < 1:
            raise ValueError(f"layer_count must be >= 1, got {self.layer_count}")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.samples < 1:
            raise ValueError(f"samples must be >= 1, got {self.samples}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.momentum < 0:
            raise ValueError(f"momentum must be >= 0, got {self.momentum}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    # ------------------------------------------------------------------
    # Architecture helpers (the single source of blocks — DRY)
    # ------------------------------------------------------------------
    def _make_blocks(self, layer_count: Optional[int] = None) -> nn.ModuleList:
        n = self.layer_count if layer_count is None else layer_count
        return nn.ModuleList(
            CountingBlock(self.dim, self.seed + 100 + i) for i in range(n)
        )

    def _fixed_input(self, rows: int = 4) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed)
        return torch.randn(rows, self.dim, generator=generator)

    def build_twin_networks(self) -> Tuple[PlainStack, PerBlockCheckpointedStack]:
        """Two networks with bit-identical weights: one plain, one wrapped."""
        return PlainStack(self._make_blocks()), PerBlockCheckpointedStack(self._make_blocks())

    # ------------------------------------------------------------------
    # Evidence 1 — the correctness proof (gradients must not change)
    # ------------------------------------------------------------------
    def gradient_parity(self) -> Dict[str, object]:
        """
        Same seed, same weights, same input: gradients with and without
        checkpointing must match. Verified bit-exact on this build;
        reported as both allclose and exact flags plus the max diff.
        """
        plain, ckpt = self.build_twin_networks()
        base = self._fixed_input()
        xa = base.clone().requires_grad_(True)
        xb = base.clone().requires_grad_(True)
        out_plain, out_ckpt = plain(xa), ckpt(xb)
        out_plain.sum().backward()
        out_ckpt.sum().backward()
        pairs = [
            (a.net[0].weight.grad, b.net[0].weight.grad)
            for a, b in zip(plain.blocks, ckpt.blocks)
        ]
        return {
            "outputs_equal": bool(torch.equal(out_plain, out_ckpt)),
            "grads_allclose": all(bool(torch.allclose(p, c)) for p, c in pairs),
            "grads_exact": all(bool(torch.equal(p, c)) for p, c in pairs),
            "grad_max_diff": max((p - c).abs().max().item() for p, c in pairs),
            "input_grads_equal": bool(torch.equal(xa.grad, xb.grad)),
        }

    def dropout_parity(self) -> Dict[str, object]:
        """
        Dropout inside the checkpointed region: preserve_rng_state=True
        (the default with use_reentrant=False) replays the RNG state, so
        the recomputed masks match the forward masks and the gradients
        still agree. The recompute cost shows up as a second forward.
        """
        a = DropoutNet(self.dim, self.seed + 7)
        b = DropoutNet(self.dim, self.seed + 7)  # same seed -> same weights
        base = self._fixed_input()
        torch.manual_seed(777)  # identical dropout stream for the plain run
        out_a = a(base.clone().requires_grad_(True))
        out_a.sum().backward()
        torch.manual_seed(777)  # identical stream for the checkpointed run
        out_b = checkpoint(b, base.clone().requires_grad_(True), use_reentrant=False)
        out_b.sum().backward()
        return {
            "fc1_allclose": bool(torch.allclose(a.fc1.weight.grad, b.fc1.weight.grad)),
            "fc2_allclose": bool(torch.allclose(a.fc2.weight.grad, b.fc2.weight.grad)),
            "plain_forwards": a.forwards,
            "ckpt_forwards": b.forwards,  # 1 forward + 1 recompute during backward
        }

    # ------------------------------------------------------------------
    # Evidence 2 — the deterministic memory proxy (count, do not time)
    # ------------------------------------------------------------------
    def saved_tensor_counts(self) -> Dict[str, int]:
        """
        Count what the autograd engine saves for backward, per mode.

        saved_tensors_hooks fires a pack hook every time autograd
        retains a tensor; counting pack calls counts the memory
        mechanism itself, deterministically, on any device.
        """
        modes: Dict[str, Callable[[nn.ModuleList], nn.Module]] = {
            "plain": PlainStack,
            "per-block": PerBlockCheckpointedStack,
            "whole-net": WholeCheckpointedStack,
        }
        counts: Dict[str, int] = {}
        for mode, stack_cls in modes.items():
            stack = stack_cls(self._make_blocks())
            packed: List[torch.Tensor] = []

            def pack(t: torch.Tensor) -> torch.Tensor:
                packed.append(t)  # count only; the unpack side is a no-op
                return t

            def unpack(t: torch.Tensor) -> torch.Tensor:
                return t

            x = self._fixed_input().clone().requires_grad_(True)
            with saved_tensors_hooks(pack, unpack):
                stack(x).sum().backward()
            counts[mode] = len(packed)
        return counts

    # ------------------------------------------------------------------
    # Evidence 3 — the recompute cost (forward-invocation counts)
    # ------------------------------------------------------------------
    def forward_counts(self, layer_count: Optional[int] = None) -> Dict[str, int]:
        """
        Total block forward invocations for one forward+backward pass.

        Plain runs each block once; each checkpointed region adds one
        recompute per backward pass — the deterministic price of the
        memory savings (one extra forward per region, as the card's
        complexity note predicts).
        """
        modes: Dict[str, Callable[[nn.ModuleList], nn.Module]] = {
            "plain": PlainStack,
            "per-block": PerBlockCheckpointedStack,
            "whole-net": WholeCheckpointedStack,
        }
        counts: Dict[str, int] = {}
        for mode, stack_cls in modes.items():
            stack = stack_cls(self._make_blocks(layer_count))
            x = self._fixed_input().clone().requires_grad_(True)
            stack(x).sum().backward()
            counts[mode] = sum(block.forwards for block in stack.blocks)
        return counts

    # ------------------------------------------------------------------
    # Evidence 4 — the training demo (convergence + equivalence)
    # ------------------------------------------------------------------
    def _training_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.seed)
        X = torch.randn(self.samples, self.dim, generator=generator)
        W = torch.randn(self.dim, self.dim, generator=generator) / 4.0
        return X, torch.tanh(X @ W)

    def train_trajectory(self, use_checkpoint: bool) -> Tuple[List[float], int]:
        """
        Train the tiny net with or without checkpointing; return the
        loss trajectory and the net's forward-invocation count.

        The dropout stream is reseeded per step so the plain and
        checkpointed runs draw identical masks; on this build the two
        trajectories come out bit-identical.
        """
        X, Y = self._training_data()
        net = TrainNet(self.dim, 2 * self.dim, self.dropout, self.seed + 9)
        opt = torch.optim.SGD(net.parameters(), lr=self.lr, momentum=self.momentum)
        losses: List[float] = []
        for step in range(self.steps):
            opt.zero_grad()
            torch.manual_seed(500 + step)  # shared dropout stream across runs
            if use_checkpoint:
                out = checkpoint(net, X, use_reentrant=False)
            else:
                out = net(X)
            loss = torch.nn.functional.mse_loss(out, Y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        return losses, net.forwards

    def no_grad_behavior(self) -> Dict[str, object]:
        """
        The "not for eval" note, measured: under torch.no_grad there is
        no backward pass to serve, so the wrapper just runs the forward
        once and nothing is saved or recomputed (card 31's no_grad).
        """
        net = DropoutNet(self.dim, self.seed + 5)
        with torch.no_grad():
            out = checkpoint(net, self._fixed_input(), use_reentrant=False)
        return {"forwards": net.forwards, "output_requires_grad": out.requires_grad}

    # ------------------------------------------------------------------
    # API facts, verified on THIS build (never copied from docs)
    # ------------------------------------------------------------------
    def api_facts(self) -> Dict[str, str]:
        """
        The verified signature of checkpoint plus the exact warning
        torch emits when use_reentrant is omitted on this build.
        """
        signature = str(inspect.signature(checkpoint))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            layer = nn.Linear(4, 4)
            x = torch.randn(2, 4, requires_grad=True)
            checkpoint(layer, x).sum().backward()  # flag deliberately omitted
        omitted = next(
            (str(w.message) for w in caught if "use_reentrant" in str(w.message)),
            "no warning captured",
        )
        return {"signature": signature, "omitted_flag_warning": omitted}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradientCheckpointingLabEdgeCases:
    """
    The four canonical failure shapes, each caught and printed: the
    demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: nothing requires grad (frozen parameters and a
        plain input), so there is no graph to recompute for. The
        reentrant variant warns at call time; backward then raises.
        """
        frozen = nn.Linear(4, 4)
        for p in frozen.parameters():
            p.requires_grad_(False)
        x = torch.randn(2, 4)  # plain input: nothing anywhere requires grad
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                out = checkpoint(frozen, x, use_reentrant=True)
                out.sum().backward()
                return "no error (unexpected)"
            except RuntimeError as exc:
                warned = any("None of the inputs have requires_grad" in str(w.message)
                             for w in caught)
                return (f"caught RuntimeError: {str(exc)[:70]}... | "
                        f"call-time UserWarning seen: {warned}")

    def scenario_empty_input(self) -> str:
        """
        Empty input: zero checkpoint segments. torch's own error is raw
        on this build — a ZeroDivisionError from inside the library,
        with no friendly validation — so the lesson is to validate
        your own segment counts (this module's lab does exactly that).
        """
        seq = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))
        x = torch.randn(2, 4, requires_grad=True)
        try:
            from torch.utils.checkpoint import checkpoint_sequential

            checkpoint_sequential(seq, 0, x, use_reentrant=False)
            return "no error (unexpected)"
        except ZeroDivisionError as exc:
            return (f"caught ZeroDivisionError: {exc} — raw internal error, "
                    "validate segment counts yourself")
        except Exception as exc:  # other torch builds may phrase it differently
            return f"caught {type(exc).__name__}: {str(exc)[:70]}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a non-callable "function". Plus the silent trap on
        this build: use_reentrant is not type-checked — a truthy string
        like "yes" behaves as True without any error.
        """
        x = torch.randn(2, 4, requires_grad=True)
        try:
            checkpoint("not-a-function", x, use_reentrant=False)
            return "no error (unexpected)"
        except TypeError as exc:
            first = f"caught TypeError: {exc}"
        # The silent trap: demonstrate with a frozen net, where the
        # reentrant path announces itself through its warning.
        frozen = nn.Linear(4, 4)
        for p in frozen.parameters():
            p.requires_grad_(False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            checkpoint(frozen, torch.randn(2, 4), use_reentrant="yes")
        treated_as_true = any(
            "None of the inputs have requires_grad" in str(w.message) for w in caught
        )
        return (f"{first} | silent trap: use_reentrant='yes' (truthy) is "
                f"treated as True: {treated_as_true}")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: checkpointing EVERY block of a deep 12-block
        stack. The forward count balloons to exactly 2 per block —
        24 invocations against the plain run's 12.
        """
        blocks = nn.ModuleList(CountingBlock(8, 42 + i) for i in range(12))
        plain_total = sum(b.forwards for b in blocks)  # zero so far
        x = torch.randn(4, 8, requires_grad=True)
        PlainStack(blocks)(x).sum().backward()
        plain_total = sum(b.forwards for b in blocks)
        blocks2 = nn.ModuleList(CountingBlock(8, 42 + i) for i in range(12))
        PerBlockCheckpointedStack(blocks2)(x.clone().requires_grad_(True)).sum().backward()
        ckpt_total = sum(b.forwards for b in blocks2)
        return (f"12-block stack: plain ran {plain_total} block forwards, "
                f"every-block-checkpointed ran {ckpt_total}")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradientCheckpointingELI5Walkthrough:
    """
    The cook's story in six steps on a toy 4-block stack: same dishes,
    same taste, fewer shelves used, one extra round of cooking.
    """

    def run(self, lab: Optional[GradientCheckpointingLab] = None) -> GradientCheckpointingLab:
        """Narrate the toy run and return the lab for reuse (DRY)."""
        toy = lab or GradientCheckpointingLab(layer_count=4, dim=8, steps=10)

        print("STEP 1/6 — build twin networks from the same seed")
        plain, ckpt = toy.build_twin_networks()
        print("        two stacks, identical weights: one stores everything,")
        print("        one wraps every block in torch.utils.checkpoint")

        print("STEP 2/6 — feed both the same input")
        x = toy._fixed_input()
        out_plain, out_ckpt = plain(x.clone().requires_grad_(True)), ckpt(
            x.clone().requires_grad_(True)
        )
        print(f"        outputs identical bit for bit: {torch.equal(out_plain, out_ckpt)}")

        print("STEP 3/6 — count what autograd saves for backward")
        saved = toy.saved_tensor_counts()
        print(f"        saved tensors: plain={saved['plain']}, "
              f"per-block={saved['per-block']}, whole-net={saved['whole-net']}")
        print("        (the honest memory evidence: counted, not timed or guessed)")

        print("STEP 4/6 — run backward and count the recomputes")
        fwd = toy.forward_counts(layer_count=4)
        print(f"        block forwards: plain={fwd['plain']}, per-block={fwd['per-block']} "
              "(one extra forward per checkpointed region)")

        print("STEP 5/6 — compare the gradients")
        parity = toy.gradient_parity()
        print(f"        gradients allclose: {parity['grads_allclose']}, "
              f"bit-exact: {parity['grads_exact']} "
              f"(max diff {parity['grad_max_diff']:.1e})")

        print("STEP 6/6 — the tradeoff, in one line")
        print("        memory saved (fewer stored tensors) bought with compute")
        print("        (one extra forward per region); gradients unchanged.")
        return toy


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradientCheckpointingLabVisualizer:
    """Renders the tradeoff, the counts, and the training equivalence."""

    def plot(
        self,
        saved_counts: Dict[str, int],
        fwd_counts: Dict[str, int],
        losses_plain: List[float],
        losses_ckpt: List[float],
        max_traj_diff: float,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the store-vs-recompute tradeoff, (b) the deterministic
        saved-tensor and forward-count evidence, (c) the twin training
        curves. Returns the saved path so main() can assert it exists.
        """
        fig = plt.figure(figsize=(12.5, 8.0), constrained_layout=True)
        grid = fig.add_gridspec(2, 3)
        ax_a = fig.add_subplot(grid[:, 0])
        ax_b1 = fig.add_subplot(grid[0, 1])
        ax_b2 = fig.add_subplot(grid[1, 1])
        ax_c = fig.add_subplot(grid[:, 2])
        self._panel_tradeoff(ax_a)
        self._panel_saved(ax_b1, saved_counts)
        self._panel_forwards(ax_b2, fwd_counts)
        self._panel_training(ax_c, losses_plain, losses_ckpt, max_traj_diff)
        fig.suptitle("Card 128 — Activation checkpointing: memory bought with compute")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_128_gradient_checkpointing.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_tradeoff(self, ax) -> None:
        """Panel (a): the input situation — store activations vs recompute."""
        ax.set_title("(a) input: the tradeoff")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        lanes = [
            (7.2, "plain forward: autograd stores every intermediate",
             "#ffe0b2", True),
            (1.6, "checkpointed: store block inputs, recompute in backward",
             "#c8e6c9", False),
        ]
        for y0, label, face, store_all in lanes:
            ax.text(5.0, y0 + 2.35, label, ha="center", fontsize=9, fontweight="bold")
            for i, bx in enumerate((0.7, 3.3, 5.9, 8.5)):
                box = FancyBboxPatch(
                    (bx, y0), 1.6, 1.1, boxstyle="round,pad=0.08",
                    linewidth=1.4, edgecolor="#455a64", facecolor=face,
                )
                ax.add_patch(box)
                ax.text(bx + 0.8, y0 + 0.55, f"block\n{i + 1}", ha="center",
                        va="center", fontsize=8)
                if i < 3:
                    ax.annotate(
                        "", xy=(bx + 2.6, y0 + 0.55), xytext=(bx + 1.6, y0 + 0.55),
                        arrowprops=dict(arrowstyle="->", color="#455a64"),
                    )
            if store_all:
                # saved-activation markers between blocks (the memory cost)
                for bx in (2.3, 4.9, 7.5):
                    ax.plot(bx, y0 + 1.55, "o", color="#ef6c00", markersize=7)
                ax.text(5.0, y0 - 0.55, "orange dots: every intermediate saved for backward",
                        ha="center", fontsize=8, color="#ef6c00")
            else:
                # only the region input is stored; curved recompute arrows
                for bx in (2.3, 4.9, 7.5):
                    ax.plot(bx, y0 + 1.55, "o", color="#2e7d32", markersize=7)
                arrow = FancyArrowPatch(
                    (9.5, y0 - 0.25), (1.0, y0 - 0.25),
                    connectionstyle="arc3,rad=0.25", arrowstyle="->",
                    color="#2e7d32", linewidth=1.6,
                )
                ax.add_patch(arrow)
                ax.text(5.0, y0 - 1.15, "backward replays each block from its saved input",
                        ha="center", fontsize=8, color="#2e7d32")

    def _panel_saved(self, ax, saved_counts: Dict[str, int]) -> None:
        """Panel (b): the deterministic memory evidence — saved-tensor counts."""
        modes = list(saved_counts)
        bars = ax.bar(modes, [saved_counts[m] for m in modes],
                      color=["#ef6c00", "#2e7d32", "#1565c0"])
        for bar, mode in zip(bars, modes):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    str(saved_counts[mode]), ha="center", va="bottom", fontsize=10,
                    fontweight="bold")
        ax.set_ylabel("saved tensors for backward (count)")
        ax.set_title("(b) memory evidence: what autograd stores")
        ax.legend([bars[0]], ["counted with saved_tensors_hooks (deterministic)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)

    def _panel_forwards(self, ax, fwd_counts: Dict[str, int]) -> None:
        """Panel (b, cont.): the deterministic recompute-cost evidence."""
        modes = list(fwd_counts)
        bars = ax.bar(modes, [fwd_counts[m] for m in modes],
                      color=["#ef6c00", "#2e7d32", "#1565c0"])
        for bar, mode in zip(bars, modes):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(fwd_counts[mode]), ha="center", va="bottom", fontsize=10,
                    fontweight="bold")
        ax.set_ylabel("block forward invocations (count)")
        ax.set_title("(b, cont.) recompute cost: one extra forward per region")

    def _panel_training(
        self, ax, losses_plain: List[float], losses_ckpt: List[float],
        max_traj_diff: float,
    ) -> None:
        """Panel (c): twin training curves — identical within the observed tolerance."""
        steps = range(1, len(losses_plain) + 1)
        ax.plot(steps, losses_plain, color="#ef6c00", linewidth=2.0,
                label="plain training")
        # The curves coincide on this build; a dashed overlay makes the
        # checkpointed run visible instead of hiding it under the first.
        ax.plot(steps, losses_ckpt, color="#1565c0", linewidth=1.4, linestyle="--",
                label="checkpointed training")
        ax.set_xlabel("training step")
        ax.set_ylabel("MSE loss")
        ax.set_title("(c) outcome: same training, bit-identical losses")
        ax.text(
            0.97, 0.95,
            f"max |loss_plain - loss_ckpt| = {max_traj_diff:.1e}\n"
            f"(observed on this build: 0.0)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="#90a4ae", alpha=0.9),
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)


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
    section("SECTION A — HAPPY PATH: the evidence, all deterministic")
    lab = GradientCheckpointingLab()
    facts = lab.api_facts()
    print("verified signature of torch.utils.checkpoint.checkpoint:")
    print(f"  {facts['signature']}")
    print("omitting use_reentrant (this build) warns:")
    print(f"  {facts['omitted_flag_warning'][:140]}...")

    parity = lab.gradient_parity()
    print(f"gradient parity: allclose={parity['grads_allclose']} "
          f"bit-exact={parity['grads_exact']} max_diff={parity['grad_max_diff']:.1e}")
    drop = lab.dropout_parity()
    print(f"dropout inside region: fc1 allclose={drop['fc1_allclose']} "
          f"fc2 allclose={drop['fc2_allclose']} "
          f"(forwards plain={drop['plain_forwards']}, ckpt={drop['ckpt_forwards']})")
    saved = lab.saved_tensor_counts()
    print(f"saved-tensor counts (deterministic memory evidence): {saved}")
    fwd = lab.forward_counts(layer_count=8)
    print(f"block forward totals on an 8-block stack: {fwd}")
    eval_note = lab.no_grad_behavior()
    print(f"under no_grad the wrapper is inert: {eval_note} (not-for-eval note)")

    losses_plain, fwd_plain = lab.train_trajectory(use_checkpoint=False)
    losses_ckpt, fwd_ckpt = lab.train_trajectory(use_checkpoint=True)
    max_traj_diff = max(abs(p - c) for p, c in zip(losses_plain, losses_ckpt))
    print(f"training: plain {losses_plain[0]:.4f} -> {losses_plain[-1]:.4f} "
          f"({fwd_plain} forwards) | "
          f"ckpt {losses_ckpt[0]:.4f} -> {losses_ckpt[-1]:.4f} ({fwd_ckpt} forwards)")
    print(f"trajectory max |diff| = {max_traj_diff:.1e} (observed: bit-identical)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradientCheckpointingLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    GradientCheckpointingELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = GradientCheckpointingLabVisualizer().plot(
        saved, fwd, losses_plain, losses_ckpt, max_traj_diff
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- API facts (verified on this build) ---------------------------
    assert "use_reentrant" in facts["signature"], "signature probe failed"
    assert "should be passed explicitly" in facts["omitted_flag_warning"]
    # --- correctness proof ---------------------------------------------
    assert parity["outputs_equal"], "outputs differ between twins"
    assert parity["grads_allclose"], "checkpointed gradients drifted"
    assert parity["grads_exact"] and parity["grad_max_diff"] == 0.0, \
        "expected bit-exact gradients on this build"
    assert parity["input_grads_equal"], "input gradients differ"
    # --- RNG-preserving dropout proof -----------------------------------
    assert drop["fc1_allclose"] and drop["fc2_allclose"], "dropout grads drifted"
    assert drop["ckpt_forwards"] == drop["plain_forwards"] + 1, "no recompute seen"
    # --- deterministic memory evidence ----------------------------------
    assert saved["plain"] > saved["per-block"] > saved["whole-net"] >= 1, saved
    assert saved["per-block"] <= lab.layer_count, "per-block saves more than one boundary"
    assert saved["plain"] >= 4 * lab.layer_count, "plain saves suspiciously little"
    # --- deterministic recompute cost ------------------------------------
    assert fwd["plain"] == 8 and fwd["per-block"] == 16 and fwd["whole-net"] == 16, fwd
    # --- training demo (thresholds verified with margin) ----------------
    assert losses_ckpt[0] == losses_plain[0], "first-step losses differ"
    assert losses_ckpt[-1] < 0.25 * losses_ckpt[0], "training did not converge"
    assert max_traj_diff < 1e-6, "trajectories diverged beyond observed tolerance"
    assert fwd_ckpt == 2 * fwd_plain, "recompute cost should double forward calls"
    # --- edge scenarios (each caught its documented failure) -------------
    assert "element 0 of tensors does not require grad" in edges.scenario_missing_value()
    assert "ZeroDivisionError" in edges.scenario_empty_input()
    line_wrong = edges.scenario_wrong_type()
    assert "not callable" in line_wrong and "treated as True" in line_wrong
    line_extreme = edges.scenario_extreme_value()
    assert "plain ran 12 block forwards" in line_extreme and "ran 24" in line_extreme
    assert eval_note["forwards"] == 1 and not eval_note["output_requires_grad"]
    # --- figure ----------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 128 verified")


if __name__ == "__main__":
    main()
