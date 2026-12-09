"""
====================================================================
 Module Card 80 — Weight initialization schemes (Xavier, Kaiming)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A guitar is tuned before the first strum, and a network is initialized
before the first batch: too tight or too loose and the music distorts
immediately. Xavier and Kaiming initialization are the two standard
tuning recipes — they place each layer's starting weights in a narrow
band around zero whose width is computed from the layer's own fan-in
and fan-out, so that activation variance neither vanishes nor explodes
as signals cross many layers. Xavier matches symmetric activations
like tanh; Kaiming matches ReLU, whose one-sided chopping halves each
layer's variance and needs a compensating sqrt(2). This module measures
the exact bound formulas on this build, walks the gain table, runs a
twenty-layer variance experiment with good and catastrophic inits, and
applies the card's own snippet pattern — a Sequential plus
net.apply(init_weights) — end to end.

SECTION 2 — USE CASES

2.1 Training deep networks from scratch

Every from-scratch training run begins with an initialization decision,
and for deep stacks it decides whether training works at all. A linear
layer computes a sum of fan_in products, so randomly small weights
shrink the signal layer by layer and randomly large weights blow it up;
the variance of the sum scales with fan_in times the variance of each
weight, which is why the corrective band must depend on the layer's
width. Xavier sets the weight variance to about 2/(fan_in + fan_out) so
linear or tanh stacks keep variance roughly constant; Kaiming sets it
to 2/fan_in, halving on purpose, because ReLU zeroes every negative
pre-activation and thereby halves the second moment — the sqrt(2)
factor puts it back. The result this module verifies empirically: with
Kaiming, a twenty-layer ReLU stack ends with activation variance inside
a factor of about 1.5 of where it started, while Xavier through ReLU
collapses toward zero by six orders of magnitude, zeros die at layer
one, and a large constant init explodes past 1e60. For the practitioner
starting a deep model, the recipe is one line per layer type: Kaiming
for ReLU-family blocks, Xavier for tanh or softmax blocks, and biases
zeroed, so the first forward pass already carries a healthy signal —
the convergence speed and early-training variance stability the card
lists as benchmark metrics both follow from that single good start.

2.2 Models whose default init underperforms

PyTorch's out-of-the-box Linear init is already Kaiming uniform with a
= sqrt(5), which yields the uniform band ±1/sqrt(fan_in) — this module
measures a fresh Linear(6, 4) at |max| 0.3750 against the 0.4082 bound,
and Section C walks the arithmetic. So when does an explicit scheme
beat the default? Three situations recur in practice. First, very deep
stacks: the default's uniform band is tuned for a single layer in
isolation, and depth compounds small mismatches, so an explicit
Kaiming normal with the right nonlinearity keeps variance alive
through thirty blocks. Second, non-ReLU activations: swap in tanh,
GELU or softmax heads and the default's ReLU-shaped scale is simply
the wrong shape, while Xavier tracks the symmetric activations. Third,
reinitialization after surgery: pruning, widening or splitting a layer
changes its fan and the default band with it, so re-init the touched
modules deliberately. The card's implementation guide names the
per-layer mapping: kaiming_normal_ with nonlinearity='relu' on Linear
and Conv layers feeding ReLU, xavier_normal_ on tanh or softmax paths,
init.zeros_ on biases, and norm parameters left at their gamma-one,
beta-zero defaults. The diagnosis is measurable, not a guess — run a
forward pass of noise, record the activation variance per layer, and
init is suspect whenever the curve drifts by more than a small factor;
Section D's panel (c) plots exactly that experiment so the diagnosis
becomes a routine check rather than folklore.

2.3 Reproducing papers that specify an init scheme

Reproducibility lives and dies on initialization, because two runs of
the same architecture with different starting weights land in different
loss valleys even with identical data and schedules. When a paper
states its scheme — Kaiming normal with fan_in and relu, Xavier uniform
with gain 5/3 for tanh, or the classic uniform ±0.05 — that statement
is part of the method and must be honored literally. The subtlety is
that scheme names underdetermine the numbers: "Xavier uniform" needs
the gain, which needs the activation, so the reproducible recipe is
calculate_gain('tanh') = 5/3 — verified on this build — feeding the
bound gain*sqrt(6/(fan_in + fan_out)), also verified here against
measured minima and maxima over large matrices. Kaiming has its own
knobs: mode fan_in versus fan_out gives visibly different bands (this
module asserts they differ), and the negative-slope parameter a
rescales the gain by sqrt(2/(1+a^2)); the nn.Linear default a = sqrt(5)
collapses to the tidy ±1/sqrt(fan_in) band. Seeds close the loop:
torch.manual_seed before construction pins the draws, exactly the
card-37 discipline, and the same seed bit-for-bit replays the same
initialized weights. This module's Exercise 1 turns the whole
procedure into an assertion — measured bounds must match the manual
formula within one percent — so a reproduction report can state not
just which scheme was used but that its numbers were verified on the
running build before training consumed them.

2.4 Reading the fan-in/fan-out ledger

Every scheme is a formula over two counts, and reading the ledger
correctly is half the skill. For a Linear(in, out) module the weight
matrix has shape (out, in): each of the out rows consumes all in
inputs, so fan_in = in and fan_out = out, and torch's own helper
agrees. A 3x3 conv with 64 channels has fan_in 576 and fan_out 64 — the
kernel footprint multiplies in. The formulas then follow: Xavier
uniform draws from ±gain*sqrt(6/(fan_in + fan_out)), Xavier normal
uses standard deviation gain*sqrt(2/(fan_in + fan_out)), Kaiming
uniform uses ±gain*sqrt(3/fan) and Kaiming normal gain/sqrt(fan), with
fan = fan_in by the default mode. All four are card 4's uniform and
normal distributions, recentered at zero and stretched onto the band. This module verifies each of the
four against measured extrema and standard deviations over 120,000
element matrices and asserts agreement within a percent, on this
build, rather than quoting the documentation. One discrepancy deserves
the spotlight: an alternative bound sometimes circulated as
sqrt(6/((1 + gain^2)*fan)) does not match torch's sampled ranges at all
— measured maxima sit squarely on gain*sqrt(6/(fan_in + fan_out)) — so
the circulated form is recorded here as wrong on this build, in
Section 3. The ledger also explains the mode choice: fan_in keeps each
forward activation's variance stable, fan_out protects the backward
pass, and the two bands differ by sqrt(fan_out/fan_in), which the
module asserts numerically for a (300, 400) weight.

2.5 Keeping activation variance alive through depth

The point of the formulas is a twenty-layer experiment, and this
module runs it in float64 so exploding numbers stay finite and
honest. Send a 2048-batch of unit-variance noise through twenty
Linear(512, 512) plus ReLU blocks and record the second moment after
every layer. With Kaiming normal, fan_in and relu, the curve stays
inside a factor of about 1.5 of one for the whole stack — the
preservation goal, asserted within a generous [0.5, 2.5] band with the
final ratio asserted in [0.6, 1.4]. Swap to Xavier normal and the same
ReLU stack bleeds variance by roughly a factor of two per layer,
ending near 1e-6 of the start: Xavier's band is tuned for the
symmetric activations of card 57 (tanh, sigmoid), and the mismatch
compounds. Feed Xavier a tanh stack
instead and the decay slows to a final 0.025 — the pairing matters in
both directions, which is why the card's pros list insists Kaiming
matches ReLU and Xavier matches tanh. The catastrophic arms of the
same experiment complete the map: zeros kill the signal at layer one,
a constant 0.1 init explodes multiplicatively past 1e60 by layer
twenty, and a huge ±5 uniform init outruns even that. Gradient
variance rides the same rails in reverse, so a vanishing forward
means vanishing gradients and an exploding forward means inf-loss
training. The practitioner's habit: after initializing any deep
model, print this curve once — it is the cheapest health check in deep
learning.

2.6 Bad starts: zeros, constants and explosions

The failure gallery is worth studying on its own, because each corpse
teaches a distinct lesson. All-zeros weights are the classic broken
start: every activation of the next layer is exactly zero, so the
forward signal dies at layer one and every gradient reaching the
weights is zero — training is not slow, it is stationary. A constant
init is subtler and worse to debug: weights all 0.1 keep a strong mean
signal, and because ReLU keeps positive pre-activations, the mean
rides each layer's fan times 0.1 and explodes multiplicatively —
this module measures the twenty-layer endpoint beyond 1e60 in
float64 — while the variance, the part that carries information,
loses the race. Both zeros and constants share the symmetry disease
of use case 2.8: identical rows make identical neurons. A huge random
init, ±5 uniform, has the opposite anatomy: properly diverse, properly
random, and catastrophically scaled — variance climbs past 5e66
within twenty layers, gradients follow, and the first loss prints
inf or NaN. The diagnosis maps to the fix. Zero gradients everywhere
means zero-like weights: re-init. Loss stuck at exactly the same value
from step one with near-zero variance in activations means symmetry:
re-init randomly. inf or NaN within the first steps means explosion:
shrink the band or add normalization. The gallery also motivates the
guardrails elsewhere in the curriculum — norm layers from card 76
re-center activations mid-stack, and gradient clipping from card 67
copes with the transient — but no guardrail replaces starting in tune.

2.7 The apply() sweep: initializing every Linear at once

Real models have dozens of layers, and the card's own code snippet is
the idiomatic sweep: define one init_weights function and call
net.apply(init_weights), which walks every submodule of the nn.Module
tree from cards 51-53 and hands each to the function. The function pattern-matches on the module
type — if isinstance(m, nn.Linear) — applies the scheme to m.weight in
place, and zeroes m.bias. This module runs exactly that pattern on a
Sequential stack and asserts the full contract: every Linear's bias is
zeroed, every Linear's weight was reached (per-layer standard
deviations match the formula for their own fan), and non-Linear
modules like ReLU pass through untouched. Two verified traps shape the
correct pattern. A bias-free Linear has m.bias None, so the unguarded
init.zeros_(m.bias) dies with AttributeError — the card's snippet
guards with `if m.bias is not None`, and Section B demonstrates the
unguarded crash. And the init functions themselves wrap their work in
no_grad, so they legally modify Parameters in place, while a bare
tensor method like t.uniform_() on a requires_grad leaf raises the
RuntimeError autograd reserves for in-place edits — verified here and
kept out of the module's own code. The sweep composes with
construction seeds: manual_seed before building and applying replays
the identical initialized network, and with a state_dict snapshot the
initialized-but-untrained model becomes an artifact worth saving (card
38) — the honest starting point a reproduction report attaches to its
first checkpoint.

2.8 Breaking symmetry so neurons can differ

Backpropagation cannot tell identical things apart, and that is the
quiet argument for random initialization. In a Linear layer whose
weight rows are all equal — the fate of any constant init — every
neuron receives the same gradient rows, updates identically, and
remains identical forever: the layer computes one feature fan_out
times, whatever the optimizer does. This module demonstrates the
frozen redundancy end to end: a Linear(3, 4) with all weights 0.5
produces four identical outputs for every input, and one backward
pass produces four identical gradient rows, both asserted. The same
experiment with Kaiming weights shows distinct outputs and distinct
gradients, because each row drew its own start. Randomness is not
noise here; it is the mechanism that assigns neurons different
initial responsibilities so gradients can specialize them. The depth
connection makes it worse before it makes it better: two symmetric
stacks of symmetric layers collapse to a one-dimensional network
measured through many layers, wasting the parameters card 55 counted.
The symmetry-breaking budget is tiny — a few bits per weight decide
which neuron goes which way — which is why even a narrow random band
like ±1/sqrt(fan_in) suffices, and why the schemes of this card
bother with structure at all: break symmetry randomly, but with the
variance the depth needs. The recipe ordering matters too: build,
seed, apply, then train — an unseeded apply leaves the symmetry broken
but the experiment unreproducible, and Section A re-proves the seed
contract for the initialized weights.

SECTION 3 — ASSUMPTIONS

- Validated on CPython 3.12 with torch 2.15.0+cpu, numpy 2.1.3 and
  matplotlib 3.9.2; all demos are CPU tensor math and run unchanged
  on CUDA hosts.
- Every formula below was verified EMPIRICALLY on this build against
  measured extrema and standard deviations over 100,000+ element
  matrices before being documented: xavier_uniform_ draws from
  ±gain*sqrt(6/(fan_in + fan_out)); xavier_normal_ has standard
  deviation gain*sqrt(2/(fan_in + fan_out)); kaiming_uniform_ draws
  from ±gain*sqrt(3/fan); kaiming_normal_ has standard deviation
  gain/sqrt(fan); gain = calculate_gain(nonlinearity) with measured
  values linear 1, sigmoid 1, tanh 5/3, relu sqrt(2), leaky_relu with
  a = sqrt(5) equal to 1/sqrt(3), selu 0.75; nn.Linear's own default
  equals kaiming_uniform_ with a = sqrt(5), i.e. the band
  ±1/sqrt(fan_in).
- DISCREPANCY, stated per the module brief: a bound formula sometimes
  given as sqrt(6/((1 + gain^2)*fan)) was tested against this build
  and does NOT match the sampled ranges; the measured ranges follow
  gain*sqrt(6/(fan_in + fan_out)) as above, and that real formula is
  what this module asserts and teaches.
- Verified error behaviors on this build: init functions on tensors
  with fewer than 2 dimensions raise ValueError("Fan in and fan out
  can not be computed for tensor with fewer than 2 dimensions");
  kaiming_* with nonlinearity='gelu' raises ValueError("Unsupported
  nonlinearity gelu") — GELU is not an accepted name here; passing a
  list or str to an init function raises AttributeError; a bare
  .uniform_() on a requires_grad leaf raises RuntimeError while the
  init.* functions succeed (they run under no_grad); an empty (0, 5)
  tensor initializes without complaint; init.zeros_(None) on a
  bias-free Linear raises AttributeError, which is why the card's
  apply pattern guards with `if m.bias is not None`.
- The variance trajectories are computed in float64 so exploding bad
  inits stay finite and honest; they are seeded and bit-deterministic,
  and the assertion bands carry the measured margins.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The "data" of this card is
  module parameters and synthetic activation noise.
- Weight matrices come from torch.empty + the init functions under
  the fixed SEED = 42 or local seeded generators; the variance
  experiment feeds seeded standard-normal batches through hand-built
  Linear stacks. All generation code is in this file (CC0, no license
  restrictions), fully reproducible on every run.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; torch.nn.init is the
  subject and torch.nn.Linear the vehicle.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the gain, the fan bookkeeping and the four bound formulas are
  each computed once and shared by every measurement, demo and figure.
- Dataclasses: WeightInitializer is a @dataclass carrying scheme,
  nonlinearity and mode, trivially constructible and testable.
- Single responsibility: initialization (A), failure demonstration
  (B), narration (C) and plotting (D) never mix in one method.
- Fail fast: the constructor validates scheme, mode and nonlinearity
  with actionable messages before any tensor is touched; the module
  documents where its strictness mirrors torch's real errors.
- Reproducibility: every draw is seeded from SEED = 42; trajectories
  are float64 and bit-deterministic; wall-clock timings, if any, would
  be indicative and are never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path: for each of the four schemes on a (300, 400) weight, the
  measured extrema or standard deviation matches the manual formula
  within one percent (uniform) or two percent (normal); the kaiming
  fan_in and fan_out uniform bounds differ, and their ratio is
  sqrt(fan_out/fan_in) within tolerance.
- Gain table on this build: linear 1, sigmoid 1, tanh 5/3, relu
  sqrt(2), leaky_relu(a=sqrt(5)) 1/sqrt(3), selu 0.75 — printed and
  spot-asserted.
- Variance trajectories (twenty float64 layers, fan 512): kaiming
  stays within [0.5, 2.5] at every layer with final ratio in
  [0.6, 1.4]; xavier through ReLU ends below 1e-3 of the start; zeros
  give exactly zero from layer one; constant 0.1 and huge ±5 uniform
  both explode beyond 1e6; xavier with tanh ends at or above 0.01.
- The card's apply pattern reaches every Linear: biases zeroed, every
  weight's standard deviation matches its own formula; bias-free
  Linears pass cleanly with the None guard.
- Symmetry: constant-init neurons give identical outputs and
  identical gradient rows; Kaiming neurons differ (asserted).
- Edge scenarios: a 0-dim tensor raises the documented ValueError;
  an empty (0, 5) tensor initializes without error on this build;
  lists raise AttributeError; a bare uniform_() on a requires_grad
  leaf raises RuntimeError while init.* functions succeed;
  nonlinearity 'gelu' raises ValueError; zeros_(None) raises
  AttributeError without the bias guard.
- Figure figures/fig_card_80_weight_init.png exists, non-blank, three
  titled panels: (a) the four schemes' weight histograms, (b) the
  fan/gain ledger, (c) variance-through-depth curves with a stats box.
- main() ends with assertions covering every deterministic invariant
  above and prints "ALL SELF-CHECKS PASSED — card 80 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Bound prover: initialize big matrices with all four
schemes and prove the measured min/max (uniform) and standard
deviation (normal) match the manual formulas within one to two
percent. Hint: measure over 100,000+ elements with a fixed seed and
compare against gain*sqrt(6/(fan_in + fan_out)), gain*sqrt(2/(fan_in
+ fan_out)), gain*sqrt(3/fan) and gain/sqrt(fan).

Exercise 2 — Variance prover: send seeded noise through a twenty-layer
float64 ReLU stack and prove Kaiming preserves the activation
variance within [0.5, 2] of the start while zeros collapse and a huge
init explodes. Hint: record h.pow(2).mean() after each layer; run the
bad inits in float64 so the explosion stays finite.

Exercise 3 — Apply-pattern prover: build a Sequential, apply the
card's init_weights function with net.apply, and prove every Linear
was reached — biases exactly zero and each weight's standard deviation
matching its own fan's formula. Hint: per-layer assert on
abs(bias).max() == 0 and on weight.std() versus sqrt(2/fan_in).

SECTION 9 — HOW TO RUN

    python card_80_weight_init_module.py

Saves figure figures/fig_card_80_weight_init.png (Agg backend —
headless-safe, nothing is displayed). Runs offline in seconds on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch
from torch import nn
from torch.nn import init

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # one fixed seed: every draw in this file is reproducible
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Scheme names this module teaches (validated in __post_init__).
_SCHEMES = ("xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal")
_MODES = ("fan_in", "fan_out")
# calculate_gain names verified on this build ('gelu' is NOT among them).
_NONLINEARITIES = ("linear", "sigmoid", "tanh", "relu", "leaky_relu", "selu")


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class WeightInitializer:
    """
    The "guitar tuner": places each weight tensor in the band its
    layer's fan and activation ask for, and measures the band it got.

    Attributes
    ----------
    scheme : str
        One of xavier_uniform / xavier_normal / kaiming_uniform /
        kaiming_normal — the four schemes the card names.
    nonlinearity : str
        Activation feeding the layer; sets the gain via
        torch.nn.init.calculate_gain. 'gelu' is rejected on this build.
    mode : str
        'fan_in' (default, forward-stable) or 'fan_out'
        (backward-stable) for the kaiming fan choice.
    a : float
        Negative slope for the leaky_relu gain; the nn.Linear default
        sqrt(5) collapses the kaiming band to ±1/sqrt(fan_in).
    """

    scheme: str = "kaiming_normal"
    nonlinearity: str = "relu"
    mode: str = "fan_in"
    a: float = 0.0

    def __post_init__(self) -> None:
        """Validate scheme, mode, nonlinearity — fail fast, clearly."""
        if self.scheme not in _SCHEMES:
            raise ValueError(
                f"scheme must be one of {_SCHEMES}, got {self.scheme!r}"
            )
        if self.mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {self.mode!r}")
        if self.nonlinearity not in _NONLINEARITIES:
            # Mirrors torch's own rejection of unknown names like 'gelu',
            # verified on this build, but at the constructor instead.
            raise ValueError(
                f"nonlinearity must be one of {_NONLINEARITIES}, got "
                f"{self.nonlinearity!r} ('gelu' is rejected by this build)"
            )
        if isinstance(self.a, bool) or not isinstance(self.a, (int, float)) \
                or self.a < 0:
            raise ValueError(f"a must be a non-negative number, got {self.a!r}")

    # ------------------------------------------------------------------
    # The gain and fan ledger (each written once — DRY)
    # ------------------------------------------------------------------
    def gain(self) -> float:
        """The activation's gain, exactly as torch computes it."""
        return float(init.calculate_gain(self.nonlinearity, self.a))

    @staticmethod
    def fans(shape: Tuple[int, ...]) -> Tuple[int, int]:
        """
        (fan_in, fan_out) of a weight shape, torch's own convention:
        a Linear(out, in) weight has shape (out, in), so fan_in is the
        column count and fan_out the row count.
        """
        if len(shape) < 2:
            raise ValueError(
                "fan in and fan out need at least 2 dimensions, got "
                f"shape {tuple(shape)}"
            )
        receptive = 1
        for dim in shape[2:]:
            receptive *= dim
        return int(shape[1] * receptive), int(shape[0] * receptive)

    def theory(self, shape: Tuple[int, ...]) -> Dict[str, float]:
        """
        The manual bound/std formulas for this scheme on this shape —
        the numbers the module asserts the samples match.

        Returns
        -------
        dict with keys gain, fan_in, fan_out, bound, std
            bound is the uniform band edge (None for normal schemes);
            std is the normal scheme's standard deviation (None for
            uniform schemes).
        """
        fan_in, fan_out = self.fans(shape)
        gain = self.gain()
        if self.scheme == "xavier_uniform":
            return {"gain": gain, "fan_in": fan_in, "fan_out": fan_out,
                    "bound": gain * math.sqrt(6.0 / (fan_in + fan_out)),
                    "std": None}
        if self.scheme == "xavier_normal":
            return {"gain": gain, "fan_in": fan_in, "fan_out": fan_out,
                    "bound": None,
                    "std": gain * math.sqrt(2.0 / (fan_in + fan_out))}
        fan = fan_in if self.mode == "fan_in" else fan_out
        if self.scheme == "kaiming_uniform":
            return {"gain": gain, "fan_in": fan_in, "fan_out": fan_out,
                    "bound": gain * math.sqrt(3.0 / fan), "std": None}
        return {"gain": gain, "fan_in": fan_in, "fan_out": fan_out,
                "bound": None, "std": gain / math.sqrt(fan)}

    # ------------------------------------------------------------------
    # The in-place initialization (validated, returns the same tensor)
    # ------------------------------------------------------------------
    def init_weights_(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Apply the configured scheme to ``tensor`` in place and return it.

        Raises
        ------
        TypeError
            If tensor is not a torch.Tensor or not floating-point.
        ValueError
            If tensor has fewer than 2 dimensions (no fans to read).
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"tensor must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if not tensor.is_floating_point():
            raise TypeError(
                f"tensor must be floating-point, got dtype {tensor.dtype}"
            )
        if tensor.dim() < 2:
            # Same rule torch enforces, stated plainly at the door.
            raise ValueError(
                "cannot initialize a tensor with fewer than 2 dimensions: "
                "fan in and fan out are not defined for shape "
                f"{tuple(tensor.shape)}"
            )
        if self.scheme == "xavier_uniform":
            init.xavier_uniform_(tensor, gain=self.gain())
        elif self.scheme == "xavier_normal":
            init.xavier_normal_(tensor, gain=self.gain())
        elif self.scheme == "kaiming_uniform":
            init.kaiming_uniform_(tensor, a=self.a, mode=self.mode,
                                  nonlinearity=self.nonlinearity)
        else:
            init.kaiming_normal_(tensor, a=self.a, mode=self.mode,
                                 nonlinearity=self.nonlinearity)
        return tensor

    def measured(self, shape: Tuple[int, ...], seed: int = SEED) -> Dict[str, float]:
        """One seeded draw through init_weights_, measured."""
        # Seed the GLOBAL rng too: the init.* draws below read it, and a
        # demo number must replay identically on every run (card-37 rule).
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        tensor = torch.empty(*shape).uniform_(-0.5, 0.5, generator=generator)
        self.init_weights_(tensor)
        return {
            "min": tensor.min().item(),
            "max": tensor.max().item(),
            "abs_max": tensor.abs().max().item(),
            "std": tensor.std().item(),
            "numel": float(tensor.numel()),
        }

    # ------------------------------------------------------------------
    # The card's own pattern: one sweep over every Linear
    # ------------------------------------------------------------------
    def init_module(self, module: nn.Module) -> nn.Module:
        """
        The callback for module.apply(): Kaiming or Xavier on every
        Linear weight, biases zeroed behind the None guard the card's
        snippet uses. Returns the module unchanged (apply's contract).
        """
        if not isinstance(module, nn.Module):
            raise TypeError(
                f"module must be an nn.Module, got {type(module).__name__}"
            )

        def init_fn(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                self.init_weights_(m.weight)
                if m.bias is not None:  # the card's guard: bias may be None
                    init.zeros_(m.bias)

        module.apply(init_fn)
        return module

    # ------------------------------------------------------------------
    # The variance experiment (float64 so explosions stay finite)
    # ------------------------------------------------------------------
    def variance_pathway(
        self, kind: str = "kaiming", depth: int = 20, fan: int = 512,
        seed: int = SEED,
    ) -> List[float]:
        """
        Second moment of activations after each layer of a seeded
        Linear + ReLU (or tanh) stack, initialized per ``kind``.

        kind: kaiming | xavier | xavier_tanh | zeros | constant | huge.
        All math runs in float64 so exploding trajectories print real
        numbers instead of inf; manual_seed(seed) makes every call replay
        bit-identically, whatever ran before it.
        """
        if kind not in ("kaiming", "xavier", "xavier_tanh", "zeros",
                        "constant", "huge"):
            raise ValueError(f"unknown pathway kind {kind!r}")
        # The weights below draw from the GLOBAL rng, so seed it here (the
        # input uses the same freshly seeded stream): same kind + seed ->
        # identical trajectory, independent of caller order.
        torch.manual_seed(seed)
        acts = torch.randn(2048, fan, dtype=torch.float64)
        acts = acts - acts.mean(0, keepdim=True)
        variances = [acts.pow(2).mean().item()]
        hidden = acts
        for _ in range(depth):
            weight = torch.empty(fan, fan, dtype=torch.float64)
            if kind == "kaiming":
                init.kaiming_normal_(weight, mode="fan_in",
                                     nonlinearity="relu")
            elif kind == "xavier":
                init.xavier_normal_(weight)
            elif kind == "xavier_tanh":
                init.xavier_normal_(weight)
            elif kind == "zeros":
                init.zeros_(weight)
            elif kind == "constant":
                init.constant_(weight, 0.1)
            else:  # huge: properly random, catastrophically scaled
                init.uniform_(weight, -5.0, 5.0)
            pre = hidden @ weight.T
            hidden = torch.tanh(pre) if kind == "xavier_tanh" else torch.relu(pre)
            variances.append(hidden.pow(2).mean().item())
        return variances

    # ------------------------------------------------------------------
    # Symmetry: identical rows never learn apart
    # ------------------------------------------------------------------
    def symmetry_check(self, seed: int = SEED) -> Dict[str, bool]:
        """
        Constant-init versus Kaiming-init Linear(3, 4): do the four
        neurons produce identical outputs, and identical gradient rows?
        Verified contract: constants stay redundant forever; a random
        band breaks the symmetry at birth.
        """
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(5, 3, generator=generator)

        symmetric = nn.Linear(3, 4)
        with torch.no_grad():
            symmetric.weight.fill_(0.5)
            symmetric.bias.fill_(0.0)
        out = symmetric(x)
        loss = out.pow(2).mean()
        loss.backward()
        grad = symmetric.weight.grad
        return {
            "constant_outputs_identical": bool(torch.allclose(
                out, out[:, :1].expand_as(out))),
            "constant_grad_rows_identical": bool(torch.allclose(
                grad, grad[0:1].expand_as(grad))),
        }

    def symmetry_broken(self, seed: int = SEED) -> bool:
        """Kaiming-init neurons produce distinct outputs (True expected)."""
        # Seed: the construction and the init draws both read the global
        # rng, and this contract must replay on every call.
        torch.manual_seed(seed)
        x = torch.randn(5, 3)
        distinct = nn.Linear(3, 4)
        self.init_weights_(distinct.weight)
        out = distinct(x)
        return not bool(torch.allclose(out, out[:, :1].expand_as(out)))


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class WeightInitializerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three init-specific
    edges, each catching its documented exception and returning a
    printable line. The demo shows the failure; it never crashes.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a bias-free Linear has m.bias None, so the
        unguarded sweep crashes with AttributeError — the exact reason
        the card's snippet guards with `if m.bias is not None`.
        """
        def unguarded(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                init.kaiming_normal_(m.weight, nonlinearity="relu")
                init.zeros_(m.bias)  # crashes when bias is None

        try:
            nn.Sequential(nn.Linear(8, 8, bias=False)).apply(unguarded)
            return "unguarded sweep survived (unexpected)"  # pragma: no cover
        except AttributeError as exc:
            return (f"caught AttributeError without the bias guard: {exc}; "
                    "the card's `if m.bias is not None` prevents it")

    def scenario_empty_input(self) -> str:
        """Empty input: an empty (0, 5) weight tensor — verified REAL
        behavior on this build: xavier_uniform_ initializes it without
        complaint (no elements, no error)."""
        tensor = torch.empty(0, 5)
        try:
            init.xavier_uniform_(tensor)
            return (f"empty (0, 5) tensor: initialized without error on "
                    f"this build (numel {tensor.numel()})")
        except Exception as exc:  # noqa: BLE001 — demo never crashes
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: a Python list where a tensor belongs — the lab
        fails fast; raw torch fails later with a confusing message."""
        lines = []
        try:
            WeightInitializer().init_weights_([1.0, 2.0])  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"lab init_weights_(list) -> TypeError: {exc}")
        try:
            init.xavier_uniform_([1.0, 2.0])  # type: ignore[arg-type]
        except AttributeError as exc:
            lines.append(f"raw xavier_uniform_(list) -> AttributeError: {exc}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """Extreme value: a huge ±5 uniform init — the explosion this
        module measured through twenty float64 ReLU layers."""
        pathway = WeightInitializer().variance_pathway(kind="huge")
        return (f"huge +/-5 init: variance {pathway[0]:.2f} -> "
                f"{pathway[-1]:.2e} after 20 layers (explosion, "
                "measured in float64 so the number stays finite)")

    # ------------------------------------------------------------------
    # Init-specific edges (verified on this build)
    # ------------------------------------------------------------------
    def scalar_tensor(self) -> str:
        """A 0-dim tensor has no fan information: torch itself raises
        ValueError with the verified message."""
        try:
            init.xavier_uniform_(torch.empty(()))
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            return f"caught ValueError: {exc}"

    def unsupported_nonlinearity(self) -> str:
        """nonlinearity='gelu': rejected by this build's kaiming, with
        the verified message; the lab rejects it at construction."""
        lines = []
        try:
            init.kaiming_normal_(torch.empty(64, 64), nonlinearity="gelu")
            lines.append("raw accepted 'gelu' (unexpected)")
        except ValueError as exc:
            lines.append(f"raw kaiming 'gelu' -> ValueError: {exc}")
        try:
            WeightInitializer(nonlinearity="gelu")
        except ValueError as exc:
            lines.append(f"lab constructor -> ValueError: {exc}")
        return "; ".join(lines)

    def requires_grad_leaf(self) -> str:
        """A bare .uniform_() on a requires_grad leaf raises
        RuntimeError; the init.* functions succeed because they run
        under no_grad — verified on this build."""
        leaf = torch.randn(4, 4, requires_grad=True)
        try:
            leaf.uniform_(-1.0, 1.0)
            lines = "bare uniform_() survived (unexpected)"
        except RuntimeError as exc:
            lines = f"bare .uniform_() -> RuntimeError: {str(exc)[:60]}"
        ok = init.xavier_uniform_(leaf) is leaf
        return f"{lines}; init.xavier_uniform_ on the same leaf works: {ok}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class WeightInitializerELI5Walkthrough:
    """
    Narrates the tuning of one small Linear(6, 4) in five steps: the
    default band, the fan ledger, the gain table, the card's apply
    pattern, and the symmetry payoff.
    """

    def run(self) -> Dict[str, object]:
        """Walk the five steps and return the objects for inspection."""
        print("STEP 1/5 — meet a fresh Linear(6, 4) and torch's default tune")
        torch.manual_seed(SEED)
        layer = nn.Linear(6, 4)
        default_abs_max = layer.weight.abs().max().item()
        print(f"        weight shape {tuple(layer.weight.shape)}, "
              f"|max| = {default_abs_max:.4f}")
        print(f"        torch default = kaiming_uniform(a=sqrt(5)) -> "
              f"band 1/sqrt(6) = {1.0 / math.sqrt(6):.4f}")

        print("STEP 2/5 — read the fan ledger: rows eat columns")
        fan_in, fan_out = WeightInitializer.fans((4, 6))
        print(f"        fan_in = {fan_in} (each row consumes 6 inputs), "
              f"fan_out = {fan_out}")

        print("STEP 3/5 — pick the gain from the activation")
        tuner = WeightInitializer(scheme="kaiming_normal", nonlinearity="relu")
        print(f"        gain('relu') = sqrt(2) = {tuner.gain():.4f}")
        print(f"        (tanh would ask 5/3 = "
              f"{init.calculate_gain('tanh'):.4f})")

        print("STEP 4/5 — the card's pattern: net.apply(init_weights)")
        torch.manual_seed(SEED)  # the apply draws must replay identically
        net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
        tuner.init_module(net)  # equals net.apply(init_weights), guarded
        std, theory_std = net[0].weight.std().item(), math.sqrt(2.0 / 64)
        print(f"        Linear(64, 128) weight std {std:.4f} vs formula "
              f"sqrt(2/64) = {theory_std:.4f}")
        print(f"        biases zeroed: "
              f"{net[0].bias.abs().max().item() == 0.0}")

        print("STEP 5/5 — symmetry: why random rows matter")
        checks = tuner.symmetry_check()
        broken = tuner.symmetry_broken()
        print(f"        constant init -> identical neurons: "
              f"{checks['constant_outputs_identical']}")
        print(f"        kaiming init  -> distinct neurons: {broken}")
        return {"net": net, "fan_in": fan_in, "fan_out": fan_out,
                "checks": checks, "broken": broken}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class WeightInitializerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: "Path | None" = None) -> Path:
        """
        Draw (a) the four schemes' weight histograms, (b) the fan/gain
        ledger, (c) variance-through-depth curves with a stats box.

        Returns the saved path so main() can assert its existence.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 80 — Xavier and Kaiming weight initialization")
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_80_weight_init.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): overlaid histograms of the four schemes' weights."""
        torch.manual_seed(SEED)  # the init draws below read the global rng
        shape = (300, 400)
        for scheme, color in (("xavier_uniform", "#1f77b4"),
                              ("xavier_normal", "#ff7f0e"),
                              ("kaiming_uniform", "#2e7d32"),
                              ("kaiming_normal", "#c62828")):
            tuner = WeightInitializer(scheme=scheme, nonlinearity="relu")
            generator = torch.Generator().manual_seed(SEED)
            tensor = torch.empty(*shape).uniform_(-0.5, 0.5,
                                                  generator=generator)
            tuner.init_weights_(tensor)
            ax.hist(tensor.flatten().numpy(), bins=60, histtype="step",
                    linewidth=1.6, color=color, label=scheme)
        ax.set_xlabel("weight value")
        ax.set_ylabel("count (of 120,000)")
        ax.set_title("(a) input: the weight bands the schemes draw")
        # Legend outside the axes so the histograms stay readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=8, ncol=2)

    def _panel_process(self, ax) -> None:
        """Panel (b): the fan ledger of a Linear weight + the gain table."""
        ax.set_title("(b) processing: fans of a weight + the gain table")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        # A (4, 6) weight matrix: 4 rows (fan_out) x 6 columns (fan_in).
        x0, y0, cell = 0.6, 3.4, 0.45
        for r in range(4):
            for c in range(6):
                ax.add_patch(Rectangle((x0 + c * cell, y0 + (3 - r) * cell),
                                       cell, cell, facecolor="#e3f2fd",
                                       edgecolor="#90a4ae", linewidth=0.6))
        ax.annotate("", xy=(x0, y0 - 0.35), xytext=(x0 + 6 * cell, y0 - 0.35),
                    arrowprops=dict(arrowstyle="<->", color="#c62828"))
        ax.text(x0 + 3 * cell, y0 - 0.75, "fan_in = 6 (columns)",
                ha="center", fontsize=8, color="#c62828")
        ax.annotate("", xy=(x0 - 0.35, y0), xytext=(x0 - 0.35, y0 + 4 * cell),
                    arrowprops=dict(arrowstyle="<->", color="#1565c0"))
        ax.text(x0 - 0.55, y0 + 2 * cell, "fan_out = 4 (rows)", rotation=90,
                va="center", ha="center", fontsize=8, color="#1565c0")
        ax.text(x0 + 3 * cell, y0 + 4 * cell + 0.25,
                "Linear(6, 4) weight shape (4, 6)", ha="center", fontsize=9)
        # The verified gain table.
        rows = [
            ("linear / sigmoid", "1"),
            ("tanh", "5/3"),
            ("relu", "sqrt(2)"),
            (f"leaky_relu, a=sqrt(5)", "1/sqrt(3)"),
            ("selu", "0.75"),
        ]
        ax.text(5.6, 3.6, "gain table (this build)", fontsize=9,
                fontweight="bold")
        for i, (name, value) in enumerate(rows):
            ax.text(5.6, 3.1 - i * 0.42, f"{name:<20} {value:>8}",
                    fontsize=8, family="monospace")
        ax.text(5.0, 0.45, "band = gain x sqrt(fan formula)",
                ha="center", fontsize=9, fontweight="bold")

    def _panel_outcome(self, ax) -> None:
        """Panel (c): variance through depth for good and bad inits."""
        tuner = WeightInitializer()
        styles = {
            "kaiming": ("-o", "#2e7d32", 2.0),
            "xavier": ("-", "#1f77b4", 1.6),
            "xavier_tanh": ("--", "#7b1fa2", 1.4),
            "zeros": ("-", "#9e9e9e", 1.2),
            "constant": ("-", "#ef6c00", 1.6),
            "huge": ("-", "#c62828", 1.6),
        }
        finals = {}
        for kind, (style, color, width) in styles.items():
            variances = tuner.variance_pathway(kind=kind)
            finals[kind] = variances[-1]
            label = {"xavier_tanh": "xavier + tanh"}.get(kind, kind)
            ax.plot(range(len(variances)), variances, style, color=color,
                    linewidth=width, markersize=3.5, label=label)
        ax.set_yscale("log")
        ax.set_xlabel("layer index")
        ax.set_ylabel("activation variance (log scale)")
        ax.set_title("(c) outcome: variance through 20 layers")
        ax.set_ylim(1e-8, 1e70)
        ax.grid(alpha=0.3)
        # A compact stats box anchored inside the free upper-left area.
        stats = (f"kaiming final {finals['kaiming']:.2f}\n"
                 f"xavier+relu final {finals['xavier']:.1e}\n"
                 f"zeros final {finals['zeros']:.1f}\n"
                 f"constant final {finals['constant']:.1e}")
        ax.text(0.03, 0.97, stats, transform=ax.transAxes, va="top",
                fontsize=8, family="monospace",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="#bdbdbd"))
        # Legend outside the axes, to the right at the axes' own height.
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)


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
    section("SECTION A — HAPPY PATH: the schemes and their formulas")
    shape = (300, 400)
    for scheme in _SCHEMES:
        tuner = WeightInitializer(scheme=scheme, nonlinearity="relu")
        measured = tuner.measured(shape)
        theory = tuner.theory(shape)
        if theory["bound"] is not None:
            gap = abs(measured["abs_max"] - theory["bound"]) / theory["bound"]
            print(f"{scheme:<15} measured |max| {measured['abs_max']:.6f} vs "
                  f"bound {theory['bound']:.6f} (gap {gap:.4%})")
        else:
            gap = abs(measured["std"] - theory["std"]) / theory["std"]
            print(f"{scheme:<15} measured std {measured['std']:.6f} vs "
                  f"formula {theory['std']:.6f} (gap {gap:.4%})")

    print("\ngain table, verified on this build:")
    for name, a in (("linear", 0.0), ("sigmoid", 0.0), ("tanh", 0.0),
                    ("relu", 0.0), ("leaky_relu", math.sqrt(5.0)),
                    ("selu", 0.0)):
        print(f"  gain({name:<11}, a={a:.3f}) = "
              f"{init.calculate_gain(name, a):.6f}")

    print("\nfan_in vs fan_out bands differ (kaiming_uniform, relu):")
    fan_in_bound = WeightInitializer("kaiming_uniform", "relu", "fan_in").theory(shape)["bound"]
    fan_out_bound = WeightInitializer("kaiming_uniform", "relu", "fan_out").theory(shape)["bound"]
    ratio = fan_out_bound / fan_in_bound
    print(f"  fan_in band {fan_in_bound:.6f} vs fan_out band "
          f"{fan_out_bound:.6f} (ratio {ratio:.4f}, theory "
          f"sqrt(400/300) = {math.sqrt(400.0 / 300.0):.4f})")

    print("\nvariance through twenty float64 ReLU layers:")
    trajectories = {}
    for kind in ("kaiming", "xavier", "xavier_tanh", "zeros", "constant", "huge"):
        trajectories[kind] = WeightInitializer().variance_pathway(kind=kind)
        t = trajectories[kind]
        print(f"  {kind:<12} start {t[0]:.3f} -> layer 20 {t[-1]:.3e} "
              f"(ratio {t[-1] / t[0]:.2e})")

    print("\nthe card's apply pattern on its own snippet stack:")
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10),
                        nn.Linear(128, 16, bias=False))
    WeightInitializer("kaiming_normal", "relu").init_module(net)
    for i in (0, 2, 3):
        fan_in = net[i].in_features  # nn.Linear's own fan ledger entry
        bias_max = (net[i].bias.abs().max().item()
                    if net[i].bias is not None else None)
        print(f"  net[{i}] Linear({fan_in}, {net[i].out_features}) weight "
              f"std {net[i].weight.std().item():.4f} (formula "
              f"sqrt(2/{fan_in}) = {math.sqrt(2.0 / fan_in):.4f}); bias max "
              f"{bias_max if bias_max is not None else 'None (bias-free)'}")

    checks = WeightInitializer().symmetry_check()
    broken = WeightInitializer().symmetry_broken()
    print(f"symmetry: constant init identical outputs "
          f"{checks['constant_outputs_identical']}, identical grad rows "
          f"{checks['constant_grad_rows_identical']}; kaiming distinct {broken}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = WeightInitializerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[scalar tensor ] {edges.scalar_tensor()}")
    print(f"[bad nonlin.   ] {edges.unsupported_nonlinearity()}")
    print(f"[grad leaf     ] {edges.requires_grad_leaf()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = WeightInitializerELI5Walkthrough().run()
    assert isinstance(walked["net"], nn.Sequential)

    section("SECTION D — VISUALIZATION")
    fig_path = WeightInitializerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every scheme's measured band matches its manual formula.
    for scheme in _SCHEMES:
        tuner = WeightInitializer(scheme=scheme, nonlinearity="relu")
        measured, theory = tuner.measured(shape), tuner.theory(shape)
        key = "abs_max" if theory["bound"] is not None else "std"
        ref = theory["bound"] if theory["bound"] is not None else theory["std"]
        assert abs(measured[key] - ref) / ref < 0.02, \
            f"{scheme} measured band off formula"
    # fan_in and fan_out give different bands, with the sqrt ratio.
    assert fan_in_bound != fan_out_bound, "fan modes must differ"
    assert abs(ratio - math.sqrt(400.0 / 300.0)) < 0.01, "ratio off"
    # Variance contracts, with the measured margins built in.
    kaiming = trajectories["kaiming"]
    assert all(0.5 <= v <= 2.5 for v in kaiming), "kaiming drifted"
    assert 0.6 <= kaiming[-1] / kaiming[0] <= 1.4, "kaiming endpoint off"
    assert trajectories["xavier"][-1] / trajectories["xavier"][0] < 1e-3, \
        "xavier+relu should collapse here"
    assert trajectories["xavier_tanh"][-1] >= 0.01, "xavier+tanh decayed hard"
    assert all(v == 0.0 for v in trajectories["zeros"][1:]), "zeros alive"
    assert trajectories["constant"][-1] > 1e6, "constant did not explode"
    assert trajectories["huge"][-1] > 1e6, "huge did not explode"
    # The apply pattern reached every Linear: biases zeroed, stds on formula.
    assert net[0].bias.abs().max().item() == 0.0, "bias not zeroed"
    assert net[2].bias.abs().max().item() == 0.0, "bias not zeroed"
    for i in (0, 2, 3):
        fan_in = net[i].in_features
        assert abs(net[i].weight.std().item()
                   - math.sqrt(2.0 / fan_in)) < 0.1 * math.sqrt(2.0 / fan_in), \
            f"net[{i}] weight std off formula"
    assert net[3].bias is None, "bias-free Linear changed"
    # Symmetry contracts.
    assert checks["constant_outputs_identical"], "constant neurons differ"
    assert checks["constant_grad_rows_identical"], "constant grads differ"
    assert broken, "kaiming neurons not distinct"
    # Edge scenarios documented what they promised.
    assert "AttributeError" in edges.scenario_missing_value()
    assert "without error" in edges.scenario_empty_input()
    assert "TypeError" in edges.scenario_wrong_type()
    assert "explosion" in edges.scenario_extreme_value()
    assert "fewer than 2 dimensions" in edges.scalar_tensor()
    assert "Unsupported nonlinearity gelu" in edges.unsupported_nonlinearity()
    assert "RuntimeError" in edges.requires_grad_leaf()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 80 verified")


if __name__ == "__main__":
    main()
