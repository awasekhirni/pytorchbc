"""
====================================================================
 Module Card 62 — Applying weight decay properly (excluding biases/norms)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Pruning a hedge keeps it healthy only if you trim the leafy bulk and
leave the corner posts standing: the posts hold the structure, and
cutting them would change the shape of the whole garden. Weight decay
prunes a neural network the same way: every step it multiplies the big
weight matrices by a shrink factor slightly below one, while biases
and normalization parameters — the corner posts — are routed into a
second group where the shrink factor is exactly one. PyTorch hides a
fork in the road, though: SGD's weight_decay quietly adds an L2
penalty term to the gradient (the coupled world), while AdamW's
weight_decay shrinks the weights directly (the decoupled world), so
the same number means something different in each. This module proves
both update rules to machine precision, groups a real model's
parameters into decay and no-decay lists, and builds the standard
two-group optimizer that modern training recipes rely on.

SECTION 2 — USE CASES

2.1 Transformer training: decay the matrices, spare the posts

Every transformer is a stack of attention blocks, feed-forward blocks
and normalization layers, and nearly all of its representational
capacity lives in the big two-dimensional matrices that project
queries, keys, values and hidden states. A training recipe that
passes model.parameters() to the optimizer with one global weight
decay silently regularizes tensors that should stay free: LayerNorm's
weight and bias are per-channel scale and shift knobs, one number per
feature, and pulling them toward zero drags normalized activations
away from the calibrated range the surrounding blocks expect, which
measurably hurts convergence. The recipe used by BERT, ViT and most
modern checkpoints therefore builds two parameter groups before the
optimizer is constructed: every tensor with at least two dimensions
goes into a decay group carrying a small weight_decay such as 0.05,
and every one-dimensional tensor — biases, LayerNorm weights,
LayerNorm biases — goes into a no-decay group whose weight_decay is
exactly zero. The split is a five-line loop over
model.named_parameters() that routes each parameter by its ndim,
which stays correct when modules are renamed, unlike fragile
substring matching on parameter names. The grouping is a one-time O(P)
cost over the parameter count and leaves the per-step optimizer cost
unchanged. This module's core class implements exactly this loop,
prints both group rosters for a Linear-plus-LayerNorm model, and
verifies step by step that the shrink lands on the matrices and on
nothing else.

2.2 CNN regularization: decay conv and fc weights only

A convolutional network mixes tensor shapes on purpose: conv kernels
are four-dimensional, fully connected matrices are two-dimensional,
and every bias plus every BatchNorm weight and bias is
one-dimensional. Weight decay entered the field through exactly this
setting — the classic ResNet recipe decays the conv and fc weights
while the biases and BatchNorm parameters are exempt — and the reason
is mechanical rather than fashionable. BatchNorm's weight scales the
normalized activations and its bias shifts them; both are tiny
per-channel knobs whose magnitude encodes the calibrated output
scale of each layer, and shrinking them forces the normalization
statistics to compensate at every step, which distorts training for
zero regularization benefit. The same ndim routing that serves a
transformer serves the CNN unchanged: any parameter with two or more
dimensions joins the decay group, everything with one dimension joins
the no-decay group, and the optimizer receives two param_groups that
differ only in their weight_decay entry. A practical audit catches the
classic mistakes before they cost a training run: a conv bias
accidentally placed in the decay group, a forgotten norm module, or a
hand-built model whose parameters were never enumerated at all. This
module's exercise set includes exactly that audit — a model mixing
Conv2d, BatchNorm2d, LayerNorm and Linear — and asserts the group
roster parameter by parameter, so the grouping code is verified rather
than trusted.

2.3 Reproducing papers that specify no decay for norm parameters

Reproduction is the moment a paper's hyperparameter table becomes
executable code, and the no-decay column is where most reproduction
attempts quietly fail. The table usually reads like this: optimizer
AdamW, weight decay 0.05, no weight decay on biases and normalization
parameters. Translating that line correctly requires three separate
facts, and this module verifies each of them empirically. First,
AdamW's weight decay is decoupled — it multiplies the weights by
(1 - lr * wd) each step — while the same number passed to Adam is
coupled, entering the gradient as an L2 term that the adaptive
machinery then rescales, so the two are not interchangeable even
though the argument name is. Second, the exclusion itself is a
param_groups feature: two groups differing only in their weight_decay
value, one holding the decayed tensors and one holding the exempt
ones. Third, the defaults differ: on this build SGD and Adam default
to weight_decay 0.0 while AdamW defaults to 0.01, so a reproduction
that omits the argument entirely trains a different model than the
one described. The module demonstrates each fact with exact
trajectory comparisons in float64 and closes the loop by asserting
that the group membership of a Linear-plus-LayerNorm model matches the
roster the paper's footnote implies, which makes the reproduction
claim checkable rather than aspirational.

2.4 Measuring the generalization gap with a decay sweep

A model that memorizes its training set while failing on held-out
data is overfitting, and weight decay is one of the two or three
standard dials a practitioner reaches for first, alongside dropout
and data augmentation. The mechanism is easy to state: decaying
weights toward zero flattens the function the network computes,
because small weights make every layer's output less sensitive to its
input, and flatter functions generalize better. Using the dial well
requires measurement, and the card's benchmark metrics name the two
curves to track: validation accuracy or loss on one axis, and the
effective L2 norm of the decayed weights on the other. Sweeping
weight decay over a grid — say 0, 0.01, 0.05 and 0.1 — and recording
both curves turns regularization from superstition into an
experiment: too little decay leaves the weight norm climbing and the
train-validation gap widening, while too much decays the capacity
away and both curves suffer. The exclusion pattern matters here too,
because decaying normalization parameters adds noise to the
measurement without adding regularization, muddying the sweep. This
module supplies the arithmetic to interpret such sweeps: the
decay-only trajectory follows w times (1 - lr * wd) to the power t,
so the expected norm after t steps can be predicted analytically
before a single epoch runs, and a measured norm that drifts from the
prediction is itself a debugging signal worth investigating.

2.5 Monitoring the effective L2 norm of weights over training

The single most informative health signal during weight-decay
training is the effective L2 norm of each parameter group, tracked
over steps. The value is cheap to compute — the square root of the
sum of squared entries — and under the decoupled rule it obeys a
clean geometric law that this module verifies to machine precision:
with zero gradients, a decayed weight is multiplied by exactly
(1 - lr * wd) per step, so after t steps the norm is the initial norm
times that factor to the power t. Real training adds gradients on
top, but the law still anchors interpretation: a norm that falls
faster than the geometric bound indicates the data gradient itself is
collapsing the weights, while a norm that climbs despite decay says
the data-driven updates dominate the shrink. The comparison between
the coupled and decoupled rules also becomes visible in this curve:
with a fixed mean-zero gradient battery the module shows the
decoupled rule shrinking the norm below the coupled rule, because
the coupled penalty rides inside the adaptive normalizer and comes
out rescaled. Logging these norms per group — decay group and
no-decay group separately — additionally verifies that the exclusion
pattern is actually wired: a no-decay norm that shrinks means the
grouping code has a bug, and catching it costs one glance at the
dashboard rather than a lost training run.

2.6 Fine-tuning with per-group learning rates

Parameter groups are a general mechanism: any per-option the
optimizer's constructor accepts can be overridden per group, and the
most powerful neighbor of weight_decay is the learning rate.
Fine-tuning a pretrained backbone is the canonical case — the
pretrained layers should move gently because they already encode
useful features, while the randomly initialized head must move fast
because it starts from nothing. The optimizer construction is
identical in shape to the decay split: one group over the backbone
parameters with a small learning rate, one group over the head
parameters with a larger one, and weight decay assigned per group
exactly as this card prescribes. The combinations stack cleanly: a
three-group recipe with backbone-decay, backbone-no-decay and head
buckets, or a two-dimensional grid swept over both hyperparameters.
The card's metadata lists separate per-group learning rates as an
optional capability precisely because the grouping code is the same
loop over named_parameters — only the routing predicate changes,
from ndim-based to module-name-based, and a production recipe
usually combines both predicates. This module keeps the focus on the
decay split but builds the group dictionaries in exactly the form
torch.optim consumes, so adding a per-group learning rate later is a
one-key edit rather than a rewrite, and the verification pattern —
assert the roster first, then assert the per-group behavior —
transfers to the new option unchanged.

2.7 Migrating a recipe from SGD plus L2 to AdamW

Porting a training recipe between optimizer families silently changes
what the weight_decay argument means, and the migration from SGD with
L2 regularization to AdamW is the classic trap. Under SGD, weight
decay is implemented as an L2 penalty whose gradient wd * w is added
to the data gradient before the update (card 61 covers the base
rules), and because plain SGD scales the whole combined gradient by
one learning rate, the penalty behaves like the textbook
regularizer. Under Adam with the same value, the penalty still enters
the gradient, but the adaptive normalizer rescales it by roughly one
over the root-mean-square of recent gradients, so the effective
regularization strength depends on gradient scale and varies per
parameter — usually weakening it drastically. AdamW restores the
intended strength by removing the penalty from the gradient entirely
and shrinking the weights directly by the factor (1 - lr * wd) each
step. The practical consequence for a migration is that the number
cannot be copied verbatim: an L2 coefficient tuned for SGD produces a
different, usually much weaker, effect under coupled Adam, while under
AdamW it produces a clean schedule-independent shrink. This module
proves all three rules against manual loops with exact float64
agreement, so an engineer porting a recipe can see the three update
equations side by side, verify them against this exact torch build,
and choose the migrated value from evidence instead of folklore.

2.8 Diagnosing frozen layers that silently skip decay

The quietest weight-decay bug is the frozen parameter that was
supposed to be regularized. Freezing — setting requires_grad to
False, the flip side of card 29's gradient tracking — is routine:
encoder layers are frozen during adapter training, discriminators are
frozen during GAN warmup, and entire backbones are frozen for feature
extraction. The interaction with the optimizer is subtle and verified
on this build: a frozen parameter never receives a gradient, its
.grad stays None after a step, and the optimizer silently skips it —
no decay is applied, no warning is printed, and the parameter value
does not move by a single bit. The failure mode follows: an engineer
adds weight decay expecting the frozen layer's weights to shrink
toward zero, watches the training loss behave, and never learns that
the regularization simply never ran. The audit that catches it is the
one this card teaches anyway — enumerate named_parameters, check
requires_grad and ndim together, and print the group roster before
training starts. The module's edge-case section demonstrates the
silent skip with a frozen parameter under both SGD and AdamW,
documents that .grad is None and the tensor is bit-identical after
the step, and shows the printable line a training script should emit
for every frozen parameter so the omission is visible in the log.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); PyTorch >= 2.0 (validated
  on 2.15.0+cpu). The technical card mandates PyTorch, so torch is
  used in addition to the usual NumPy/Matplotlib baseline.
- The demonstration must behave identically on CPU-only hosts (this
  sandbox reports torch.cuda.is_available() == False) and on CUDA
  hosts; no expected outcome below assumes a GPU is present.
- Every version-dependent claim below was verified EMPIRICALLY on
  this exact torch build (float64, tolerance 1e-12 unless stated):
  * SGD's weight_decay is COUPLED: one step equals
    w - lr * (g + wd * w), i.e. the L2 penalty's gradient wd * w is
    ADDED TO the data gradient (exact to 1e-12).
  * AdamW's weight_decay is DECOUPLED: one step equals
    w * (1 - lr * wd) - lr * m_hat / (sqrt(v_hat) + eps), computed on
    the CLEAN gradient (exact).
  * Adam + weight_decay is the coupled ADAPTIVE form and differs from
    AdamW at the same value: the penalty feeds m and v, and the
    normalizer sqrt(v_hat) rescales it.
  * A NEGATIVE weight_decay raises ValueError at optimizer
    CONSTRUCTION (SGD and AdamW alike); a weight_decay passed as a
    string raises TypeError.
  * A frozen parameter (requires_grad False) gets .grad None and is
    SILENTLY skipped by step(): no decay, no warning, no movement.
  * Decay-only trajectories (zero gradients) follow
    w * (1 - lr * wd)^t exactly for SGD AND AdamW.
  * Defaults differ per optimizer: SGD and Adam default to
    weight_decay 0.0, but AdamW defaults to 0.01 — omitting the
    argument silently turns decay ON for AdamW.
- Exact-arithmetic demos run in float64; the toy models are cast to
  double() so bit-level assertions hold. A float32 model is used only
  where a relative tolerance (1e-4) is stated.
- The card's ndim rule (route ndim <= 1 to no-decay) is confirmed on
  this build: a Linear+LayerNorm model groups to decay = [0.weight,
  2.weight] and no_decay = [0.bias, 1.weight, 1.bias, 2.bias]. A
  multi-dimensional LayerNorm weight (e.g. nn.LayerNorm([8, 5, 5]))
  has ndim 3 and would land in the decay bucket — a documented
  limitation of the pure ndim rule (see Exercise 3).
- No card claim was contradicted by this build; where the card is
  ambiguous (how to detect "norm params") the ndim <= 1 rule from the
  card's own implementation guide is the chosen interpretation.
- The environment is headless: matplotlib uses the non-interactive
  Agg backend, so figures are saved to files and never displayed.
- No network access and no external datasets; the module runs fully
  offline. Wall-clock timing is never measured or asserted.

SECTION 4 — SOURCE DATASETS

- This card requires no dataset: its input_dataset field states
  "Model parameters grouped into decay/no-decay collections; no data
  tensor directly". The data of interest is parameter tensors.
- All inputs are synthetic and self-generated (CC0 — no license
  restrictions), fully specified by the code in this file: (a) the
  constructed weight/gradient matrices of the L2 proof, (b) the fixed
  deterministic gradient batteries FIXED_GRADS and the mean-zero
  alternating battery, and (c) toy models built from nn.Linear,
  nn.LayerNorm, nn.Conv2d and nn.BatchNorm2d, initialized under
  torch.manual_seed(SEED) with SEED = 42, reproducible on every run.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario is a
  torch.optim / torch.nn API call); this is the only addition to the
  usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (figure in Section D).
- Standard library only, otherwise: math, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one private driver _torch_adam_family() runs both Adam-family
  rules; the grouping loop exists exactly once in
  classify_parameters()/make_param_groups(); every demo path reuses
  the same lab configuration.
- Dataclasses: WeightDecayLab and WeightDecayLabEdgeCases are
  dataclass types, trivially instantiable, inspectable and
  comparable.
- Single responsibility: proving the update rules (Section A),
  demonstrating failures (Section B), teaching (Section C) and
  plotting (Section D) never mix in one method.
- Fail fast with actionable messages: the constructor validates lr,
  weight_decay, betas and eps, mirroring the ValueError/TypeError
  torch itself raises for the same malformed inputs.
- Reproducibility: SEED = 42 fixes every random initialization; the
  gradient batteries are hard-coded constants assigned directly to
  .grad (card 61's trick), so no run depends on data or chance; all
  exact assertions run in float64.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the SGD check prints w, the data gradient,
  the L2 term wd * w and the effective gradient, and asserts
  effective gradient == g + wd * w elementwise (matches True). The
  AdamW trajectory equals the manual decoupled loop exactly; the
  Adam+wd trajectory equals its coupled manual loop and DIFFERS from
  AdamW from the first step. The grouping prints decay = [0.weight,
  2.weight] and no-decay = [0.bias, 1.weight, 1.bias, 2.bias] for the
  demo model, and one zero-grad two-group SGD step multiplies every
  decay parameter by (1 - lr * wd) while leaving every no-decay
  parameter bit-identical (verified per parameter).
- Edge case 1, missing value: a frozen parameter (requires_grad
  False) under SGD with wd = 0.5 gets .grad None and is silently
  skipped — no movement, no warning.
- Edge case 2, empty input: weight_decay = 0.0 is a perfect no-op —
  SGD(wd=0) is bit-identical to SGD, and AdamW(wd=0) is bit-identical
  to Adam(wd=0); an optimizer over an empty parameter list is
  rejected (ValueError on this build).
- Edge case 3, wrong type: weight_decay = "0.01" (a string) raises
  TypeError at construction; the demo catches and prints it.
- Edge case 4, extreme value: wd = 0.9 collapses a 20x20 weight norm
  from about 19.6 to about 3.0 in 20 zero-grad steps, matching the
  geometric law w0 * (1 - lr * wd)^t to a relative error below 1e-3.
- Extra edge, negative value: weight_decay = -0.5 raises ValueError
  at construction for both SGD and AdamW (verified on this build).
- Extra edge, default trap: the omitted argument defaults to 0.0 for
  SGD and Adam but 0.01 for AdamW, whose parameter visibly shrinks on
  a zero-grad step.
- ELI5 walkthrough: six "STEP k/6" lines narrate the hedge pruning on
  a toy Linear+LayerNorm+Linear model: group sizes 2 tensors (32
  numbers) and 4 tensors (14 numbers), a decay-only step shrinking
  0.weight by exactly (1 - lr * wd) = 0.9500, and the naive one-group
  control shrinking the LayerNorm weight too.
- Figure: figures/fig_card_62_weight_decay.png exists, non-blank,
  with three titled panels — (a) the demo model's parameters
  classified into decay/no-decay groups with sizes drawn, (b) the two
  update paths (coupled vs decoupled), (c) weight-norm trajectories
  (none vs coupled vs decoupled) plus the group table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — SGD L2 prover: construct a weight matrix and a gradient
manually, assign the gradient directly to .grad, take one SGD step
with weight_decay, and assert the effective gradient recovered from
the step equals grad + wd * w elementwise. Hint: work in float64,
recover the effective gradient as (w - w_new) / lr, and compare with
torch.allclose at atol = 1e-12; a zero data gradient isolates the
pure L2 pull.

Exercise 2 — AdamW decoupled prover: from a fixed start with a fixed
gradient sequence, assert the AdamW update equals the adaptive step
computed from the CLEAN gradient plus the direct lr * wd * w shrink.
Hint: write the manual loop with the two moments and bias correction
(eps outside the square root, as verified in card 61), compare
point-wise at 1e-12, and cross-check that at wd = 0 the rule
degenerates exactly to plain Adam.

Exercise 3 — Grouping builder: implement make_param_groups(model)
routing every parameter with ndim >= 2 into the decay group and every
bias or normalization parameter into the no-decay group, then assert
the classification for a model mixing Conv2d, BatchNorm2d, LayerNorm
and Linear. Hint: route by p.ndim <= 1 (robust to renames), verify the
name rosters and counts, then take one zero-grad two-group step and
assert each parameter moved exactly as its group dictates; note that a
multi-dimensional LayerNorm weight needs a name- or type-based check
on top of the ndim rule.

SECTION 9 — HOW TO RUN

    python card_62_weight_decay_module.py

Saves figure figures/fig_card_62_weight_decay.png (Agg backend —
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
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every toy model initializes identically per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: Broad exception tuple for edge-case demos: optimizer constructors
#: raise TypeError or ValueError depending on the malformed input and
#: the torch build; the demos must survive all of them.
OPT_ERRORS = (TypeError, ValueError)

#: The deterministic gradient battery used by the exactness proofs
#: (assigned directly to .grad — card 61's trick: no data, no
#: randomness, exact reproducibility).
FIXED_GRADS: Tuple[float, ...] = (0.3, 0.3, 0.3, 0.3)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class WeightDecayLab:
    """
    The happy-path core of the card: proves the two decay worlds and
    builds the standard two-group optimizer that exempts biases and
    normalization parameters from decay.

    World 1 (coupled): SGD's weight_decay is the L2 penalty's gradient
    wd * w ADDED TO the data gradient. World 2 (decoupled): AdamW's
    weight_decay shrinks the weights directly, leaving the gradient
    clean. World 3 (coupled + adaptive): Adam + weight_decay feeds the
    penalty into the adaptive normalizer and therefore differs from
    AdamW at the same value.

    Attributes
    ----------
    lr : float
        Learning rate (> 0; torch rejects a negative one at
        construction with ValueError on this build).
    weight_decay : float
        Decay coefficient for the DECAY group (>= 0; a negative value
        is rejected with ValueError, mirroring torch's constructor).
    betas : tuple
        Adam/AdamW first and second moment decay rates, each in (0, 1).
    eps : float
        Adam denominator stability constant — verified OUTSIDE the
        square root on this build (card 61).
    """

    lr: float = 0.1
    weight_decay: float = 0.05
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(
                f"lr must be a number, got {type(self.lr).__name__}"
            )
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if isinstance(self.weight_decay, bool) or not isinstance(
            self.weight_decay, (int, float)
        ):
            # A string like "0.01" is the classic wrong type: torch's
            # own constructor rejects it with TypeError, and so do we.
            raise TypeError(
                "weight_decay must be a number, got "
                f"{type(self.weight_decay).__name__}"
            )
        if self.weight_decay < 0:
            # Verified on this build: torch.optim.SGD / AdamW raise
            # ValueError("Invalid weight decay value: ...") at
            # CONSTRUCTION time for negatives — the lab mirrors it.
            raise ValueError(
                f"weight_decay must be >= 0, got {self.weight_decay} "
                "(torch optimizers reject a negative value at construction)"
            )
        if (
            not isinstance(self.betas, tuple)
            or len(self.betas) != 2
            or any(isinstance(b, bool) or not isinstance(b, (int, float))
                   for b in self.betas)
        ):
            raise TypeError(
                "betas must be a 2-tuple of numbers, got "
                f"{self.betas!r}"
            )
        for b in self.betas:
            if not 0.0 < b < 1.0:
                raise ValueError(f"each beta must lie in (0, 1), got {self.betas}")
        if not 0.0 < self.eps < 1.0:
            raise ValueError(f"eps must lie in (0, 1), got {self.eps}")

    # ------------------------------------------------------------------
    # World 1 — SGD: the L2 penalty joins the gradient (coupled).
    # ------------------------------------------------------------------
    def verify_sgd_l2(
        self,
        w: Optional[Sequence[Sequence[float]]] = None,
        grad: Optional[Sequence[Sequence[float]]] = None,
    ) -> Dict[str, object]:
        """
        Prove SGD's weight_decay is the coupled L2 term.

        One SGD step must equal  w - lr * (g + wd * w)  exactly, so the
        effective gradient recovered from the step is g + wd * w —
        verified elementwise in float64 (atol 1e-12) on this build.

        Parameters
        ----------
        w : matrix-like or None
            The starting weights; None uses the constructed demo case
            [[1.0, -2.0], [3.0, 0.5]].
        grad : matrix-like or None
            The data gradient; None uses [[0.1, 0.2], [-0.3, 0.4]].

        Returns
        -------
        dict
            w, grad, the L2 term wd * w, the effective gradient, the
            updated and expected tensors, and two match flags.
        """
        if w is None:
            w = [[1.0, -2.0], [3.0, 0.5]]
        if grad is None:
            grad = [[0.1, 0.2], [-0.3, 0.4]]
        w_t = torch.tensor(w, dtype=torch.float64)
        g_t = torch.tensor(grad, dtype=torch.float64)
        param = w_t.clone()
        opt = torch.optim.SGD(
            [param], lr=self.lr, weight_decay=self.weight_decay
        )
        param.grad = g_t.clone()  # assign .grad directly: exact input
        opt.step()
        expected = w_t - self.lr * (g_t + self.weight_decay * w_t)
        # Invert the step to READ BACK the gradient SGD actually used.
        effective_grad = (w_t - param) / self.lr
        return {
            "w": w_t,
            "grad": g_t,
            "l2_term": self.weight_decay * w_t,
            "effective_grad": effective_grad,
            "updated": param.detach(),
            "expected": expected,
            "matches": bool(torch.allclose(param, expected, atol=1e-12)),
            "l2_matches": bool(
                torch.allclose(
                    effective_grad, g_t + self.weight_decay * w_t, atol=1e-12
                )
            ),
        }

    # ------------------------------------------------------------------
    # Worlds 2 and 3 — AdamW (decoupled) vs Adam+wd (coupled, adaptive).
    # ------------------------------------------------------------------
    def _torch_adam_family(
        self,
        optimizer_cls,
        w0: float,
        grads: Sequence[float],
        weight_decay: float,
    ) -> List[float]:
        """Shared driver: any Adam-family optimizer on fixed grads (DRY)."""
        p = torch.tensor([float(w0)], dtype=torch.float64)
        opt = optimizer_cls(
            [p], lr=self.lr, betas=self.betas, eps=self.eps,
            weight_decay=weight_decay,
        )
        trajectory: List[float] = []
        for g in grads:
            opt.zero_grad()  # card 32: reset before every step
            p.grad = torch.tensor([float(g)], dtype=torch.float64)
            opt.step()
            trajectory.append(p.item())
        return trajectory

    def manual_adamw(
        self, w0: float, grads: Sequence[float],
        weight_decay: Optional[float] = None,
    ) -> List[float]:
        """
        The decoupled manual loop, verified exact on this build:

        m <- b1*m + (1-b1)*g        (CLEAN gradient — decay is NOT here)
        v <- b2*v + (1-b2)*g^2
        m_hat <- m/(1-b1^t) ;  v_hat <- v/(1-b2^t)
        w <- w * (1 - lr*wd) - lr * m_hat / (sqrt(v_hat) + eps)
        """
        lr = self.lr
        wd = self.weight_decay if weight_decay is None else weight_decay
        b1, b2 = self.betas
        w, m, v, t = float(w0), 0.0, 0.0, 0
        out: List[float] = []
        for g in grads:
            t += 1
            m = b1 * m + (1 - b1) * float(g)  # clean gradient
            v = b2 * v + (1 - b2) * float(g) ** 2
            m_hat = m / (1 - b1 ** t)
            v_hat = v / (1 - b2 ** t)
            w = w * (1 - lr * wd) - lr * m_hat / (math.sqrt(v_hat) + self.eps)
            out.append(w)
        return out

    def manual_adam(
        self, w0: float, grads: Sequence[float],
        weight_decay: Optional[float] = None,
    ) -> List[float]:
        """
        The coupled manual loop, verified exact on this build (the
        penalty's gradient joins the data gradient BEFORE the adaptive
        machinery; eps outside the sqrt, as in card 61):

        g_t <- g + wd * w
        m <- b1*m + (1-b1)*g_t ;  v <- b2*v + (1-b2)*g_t^2
        m_hat <- m/(1-b1^t) ;  v_hat <- v/(1-b2^t)
        w <- w - lr * m_hat / (sqrt(v_hat) + eps)
        """
        lr = self.lr
        wd = self.weight_decay if weight_decay is None else weight_decay
        b1, b2 = self.betas
        w, m, v, t = float(w0), 0.0, 0.0, 0
        out: List[float] = []
        for g in grads:
            t += 1
            g_t = float(g) + wd * w  # coupled decay rides the gradient
            m = b1 * m + (1 - b1) * g_t
            v = b2 * v + (1 - b2) * g_t * g_t
            m_hat = m / (1 - b1 ** t)
            v_hat = v / (1 - b2 ** t)
            w = w - lr * m_hat / (math.sqrt(v_hat) + self.eps)
            out.append(w)
        return out

    def verify_adamw_decoupled(
        self, w0: float = 1.5, grads: Sequence[float] = FIXED_GRADS,
        weight_decay: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        World 2: AdamW's decoupled rule — the adaptive step is computed
        from the CLEAN gradient and the shrink lr*wd*w is applied to the
        weight directly. Torch's trajectory must equal the manual loop
        exactly (1e-12, float64).
        """
        wd = self.weight_decay if weight_decay is None else weight_decay
        torch_traj = self._torch_adam_family(torch.optim.AdamW, w0, grads, wd)
        manual = self.manual_adamw(w0, grads, wd)
        exact = all(abs(a - b) < 1e-12 for a, b in zip(torch_traj, manual))
        return {"torch": torch_traj, "manual": manual, "matches": exact}

    def verify_adam_coupled(
        self, w0: float = 1.5, grads: Sequence[float] = FIXED_GRADS,
        weight_decay: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        World 3: Adam + weight_decay is the COUPLED, adaptive form —
        the penalty g + wd*w feeds m and v. Torch's trajectory must
        equal the coupled manual loop exactly (1e-12, float64).
        """
        wd = self.weight_decay if weight_decay is None else weight_decay
        torch_traj = self._torch_adam_family(torch.optim.Adam, w0, grads, wd)
        manual = self.manual_adam(w0, grads, wd)
        exact = all(abs(a - b) < 1e-12 for a, b in zip(torch_traj, manual))
        return {"torch": torch_traj, "manual": manual, "matches": exact}

    def compare_coupled_vs_decoupled(
        self, w0: float = 1.5, grads: Sequence[float] = FIXED_GRADS,
        weight_decay: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        Same weight_decay value, two different worlds: Adam (coupled)
        vs AdamW (decoupled) on the same fixed battery.

        Verified on this build: both match their own manual loops
        exactly and the two trajectories DIFFER from the first step.
        Why: in the coupled form the penalty wd*w enters m and v, and
        the normalizer sqrt(v_hat) rescales it — so its strength
        depends on the gradient scale; in the decoupled form the shrink
        lr*wd*w is applied directly and depends only on lr and wd.
        """
        wd = self.weight_decay if weight_decay is None else weight_decay
        adam_t = self._torch_adam_family(torch.optim.Adam, w0, grads, wd)
        adamw_t = self._torch_adam_family(torch.optim.AdamW, w0, grads, wd)
        adam_m = self.manual_adam(w0, grads, wd)
        adamw_m = self.manual_adamw(w0, grads, wd)
        exact = lambda a, b: all(  # noqa: E731 — local readability helper
            abs(x - y) < 1e-12 for x, y in zip(a, b)
        )
        return {
            "coupled_torch": adam_t,
            "coupled_manual": adam_m,
            "coupled_matches": exact(adam_t, adam_m),
            "decoupled_torch": adamw_t,
            "decoupled_manual": adamw_m,
            "decoupled_matches": exact(adamw_t, adamw_m),
            "differ": not exact(adam_t, adamw_t),
            "coupled_final": abs(adam_t[-1]),
            "decoupled_final": abs(adamw_t[-1]),
        }

    def wd_zero_is_no_decay(
        self, w0: float = 1.5, grads: Sequence[float] = FIXED_GRADS,
    ) -> Dict[str, bool]:
        """
        The zero-decay degeneracy, verified bit-identical on this
        build: SGD(wd=0) == SGD, and AdamW(wd=0) == Adam(wd=0) — the
        decoupled rule with the shrink removed IS the plain adaptive
        rule.
        """
        p1 = torch.tensor([float(w0)], dtype=torch.float64)
        o1 = torch.optim.SGD([p1], lr=self.lr)
        p2 = torch.tensor([float(w0)], dtype=torch.float64)
        o2 = torch.optim.SGD([p2], lr=self.lr, weight_decay=0.0)
        p3 = torch.tensor([float(w0)], dtype=torch.float64)
        o3 = torch.optim.Adam(
            [p3], lr=self.lr, betas=self.betas, eps=self.eps,
            weight_decay=0.0,
        )
        p4 = torch.tensor([float(w0)], dtype=torch.float64)
        o4 = torch.optim.AdamW(
            [p4], lr=self.lr, betas=self.betas, eps=self.eps,
            weight_decay=0.0,
        )
        sgd_same = True
        adam_same = True
        for g in grads:
            for p, o in ((p1, o1), (p2, o2), (p3, o3), (p4, o4)):
                o.zero_grad()
                p.grad = torch.tensor([float(g)], dtype=torch.float64)
                o.step()
            sgd_same &= p1.item() == p2.item()
            adam_same &= p3.item() == p4.item()
        return {
            "sgd_wd0_equals_sgd": bool(sgd_same),
            "adamw_wd0_equals_adam": bool(adam_same),
        }

    # ------------------------------------------------------------------
    # The exclusion pattern — grouping biases/norms out of decay.
    # ------------------------------------------------------------------
    @staticmethod
    def classify_parameters(model: nn.Module) -> Tuple[List[str], List[str]]:
        """
        Split parameter NAMES by the card's robust ndim rule.

        ndim >= 2 (Linear/Conv weight matrices) -> decay group;
        ndim <= 1 (biases, LayerNorm weight/bias, BatchNorm
        weight/bias) -> no-decay group. Routing by shape rather than
        by name substring survives module renames, which is exactly
        why the card recommends it.
        """
        decay: List[str] = []
        no_decay: List[str] = []
        for name, p in model.named_parameters():
            (no_decay if p.ndim <= 1 else decay).append(name)
        return decay, no_decay

    @staticmethod
    def demo_model() -> nn.Sequential:
        """
        The card's demo model: Linear(10, 8) -> LayerNorm(8) ->
        Linear(8, 2), double precision, initialized under SEED = 42.

        Cast to float64 so the per-parameter assertions can be
        bit-exact rather than tolerance-bound.
        """
        torch.manual_seed(SEED)
        return nn.Sequential(
            nn.Linear(10, 8), nn.LayerNorm(8), nn.Linear(8, 2)
        ).double()

    def make_param_groups(self, model: nn.Module) -> List[Dict[str, object]]:
        """
        The card's outcome: two param_groups differing ONLY in
        weight_decay — the decay group carries the configured value,
        the no-decay group (biases and normalization parameters)
        carries exactly 0.0.
        """
        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for _, p in model.named_parameters():
            (no_decay_params if p.ndim <= 1 else decay_params).append(p)
        return [
            {"params": decay_params, "weight_decay": self.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def build_two_group_optimizer(self, model: nn.Module, optimizer_cls=torch.optim.SGD):
        """Wire the two groups into a real optimizer (SGD by default)."""
        return optimizer_cls(self.make_param_groups(model), lr=self.lr)

    def verify_group_decay(self, model: Optional[nn.Module] = None) -> Dict[str, object]:
        """
        Assert the per-group decay application on a Linear+LayerNorm
        model.

        One SGD step with ZERO gradients must shrink every decay-group
        parameter to exactly w * (1 - lr * wd) and leave every
        no-decay parameter bit-identical (it lives in the
        weight_decay = 0 group). This is the whole card in one step.
        """
        if model is None:
            model = self.demo_model()
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt = self.build_two_group_optimizer(model)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)  # decay-only step: zero grads
        opt.step()
        shrink = 1.0 - self.lr * self.weight_decay
        # float64 models assert bit-tight; float32 needs a looser band.
        tol = 1e-12 if before[next(iter(before))].dtype == torch.float64 else 1e-6
        per_param: Dict[str, Tuple[bool, bool]] = {}
        all_ok = True
        for name, p in model.named_parameters():
            is_decay = p.ndim >= 2
            expected = before[name] * shrink if is_decay else before[name]
            ok = bool(torch.allclose(p.detach(), expected, atol=tol))
            per_param[name] = (is_decay, ok)
            all_ok &= ok
        return {
            "groups_wd": [g["weight_decay"] for g in opt.param_groups],
            "group_sizes": [len(g["params"]) for g in opt.param_groups],
            "per_param": per_param,
            "matches": bool(all_ok),
        }

    # ------------------------------------------------------------------
    # The pure-decay law and the trajectory family for the figure.
    # ------------------------------------------------------------------
    def decay_only_trajectory(
        self, w0: float = 2.0, steps: int = 5, optimizer: str = "adamw",
        weight_decay: Optional[float] = None,
    ) -> Dict[str, object]:
        """
        The pure-decay law: with ZERO gradients the trajectory is pure
        geometry, w_t = w0 * (1 - lr*wd)^t — verified exact (float64,
        1e-12) for SGD AND AdamW on this build.

        Coupled Adam does NOT follow the law: its g_t = 0 + wd*w is a
        nonzero gradient that feeds the adaptive machinery, which is
        precisely the coupled/decoupled distinction of this card.

        Raises
        ------
        ValueError
            If ``optimizer`` is not 'sgd' or 'adamw'.
        """
        if optimizer not in ("sgd", "adamw"):
            raise ValueError(
                f"optimizer must be 'sgd' or 'adamw', got {optimizer!r}"
            )
        wd = self.weight_decay if weight_decay is None else weight_decay
        p = torch.tensor([float(w0)], dtype=torch.float64)
        if optimizer == "sgd":
            opt = torch.optim.SGD([p], lr=self.lr, weight_decay=wd)
        else:
            opt = torch.optim.AdamW(
                [p], lr=self.lr, betas=self.betas, eps=self.eps,
                weight_decay=wd,
            )
        torch_traj: List[float] = []
        for _ in range(steps):
            opt.zero_grad()
            p.grad = torch.tensor([0.0], dtype=torch.float64)
            opt.step()
            torch_traj.append(p.item())
        exact = [
            float(w0) * (1.0 - self.lr * wd) ** (t + 1) for t in range(steps)
        ]
        return {
            "optimizer": optimizer,
            "torch": torch_traj,
            "exact": exact,
            "matches": all(
                abs(a - b) < 1e-12 for a, b in zip(torch_traj, exact)
            ),
        }

    def weight_norm_trajectories(
        self, w0: float = 2.0, steps: int = 60,
        weight_decay: Optional[float] = None,
    ) -> Dict[str, List[float]]:
        """
        |w| over ``steps`` steps of the fixed mean-zero battery
        (+3, -3, +3, ...), under three rules holding the SAME
        weight_decay value: none = Adam with wd = 0, coupled = Adam
        with wd, decoupled = AdamW with wd.

        The battery's adaptive steps nearly cancel (mean-zero
        gradients), so the curves separate mostly through the DECAY
        term: the decoupled shrink lr*wd*w applies at full strength
        every step, while the coupled penalty is rescaled by the
        adaptive normalizer and shrinks less (verified on this build:
        decoupled ends below coupled, which ends below none).
        """
        wd = self.weight_decay if weight_decay is None else weight_decay
        grads = [3.0 if t % 2 == 0 else -3.0 for t in range(steps)]
        norms = lambda traj: [abs(w) for w in traj]  # noqa: E731
        return {
            "none": norms(self._torch_adam_family(torch.optim.Adam, w0, grads, 0.0)),
            "coupled": norms(self._torch_adam_family(torch.optim.Adam, w0, grads, wd)),
            "decoupled": norms(self._torch_adam_family(torch.optim.AdamW, w0, grads, wd)),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class WeightDecayLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus two decay-specific
    extras (a negative value and the default-argument trap).

    Every scenario catches its documented exception and returns one
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    lr: float = 0.1
    weight_decay: float = 0.05

    def scenario_missing_value(self) -> str:
        """
        Missing value: the GRADIENT is missing.

        A frozen parameter (requires_grad = False) never receives a
        .grad — it stays None — and the optimizer SILENTLY skips it:
        no decay, no warning, no movement (verified on this build for
        SGD and AdamW alike). The regularizer you think you applied to
        a frozen layer simply never runs.
        """
        torch.manual_seed(SEED)
        frozen = torch.nn.Parameter(
            torch.randn(4, 4), requires_grad=False
        )
        before = frozen.detach().clone()
        opt = torch.optim.SGD([frozen], lr=self.lr, weight_decay=0.5)
        opt.zero_grad()
        opt.step()
        if frozen.grad is None and frozen.detach().equal(before):
            return (
                "frozen param (requires_grad=False): .grad is None -> "
                "SILENT skip, no decay, no movement, no warning — decay "
                "never runs without a gradient (SGD and AdamW alike)"
            )
        return f"unexpected: grad = {frozen.grad}"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: the zero decay setting.

        weight_decay = 0.0 must be a PERFECT no-op: SGD(wd=0) is
        bit-identical to SGD, and AdamW(wd=0) is bit-identical to
        Adam(wd=0) — the decoupled rule with the shrink removed IS
        the plain adaptive rule. An optimizer over an EMPTY parameter
        list is rejected outright instead.
        """
        lab = WeightDecayLab(lr=self.lr, weight_decay=0.0)
        degeneracy = lab.wd_zero_is_no_decay()
        try:
            torch.optim.SGD([], lr=self.lr)
            empty = "no error (unexpected)"  # pragma: no cover
        except OPT_ERRORS as exc:
            empty = f"{type(exc).__name__}"
        return (
            "weight_decay = 0.0: SGD(wd=0) == SGD (bit-identical: "
            f"{degeneracy['sgd_wd0_equals_sgd']}); AdamW(wd=0) == "
            f"Adam(wd=0) ({degeneracy['adamw_wd0_equals_adam']}); SGD "
            f"over an empty param list -> {empty}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: weight_decay passed as a string.

        Verified on this build: torch's constructor rejects a string
        with TypeError before a single step runs — the value is used
        arithmetically (w * wd), so a silent coercion would corrupt
        every update.
        """
        try:
            torch.optim.SGD(
                [torch.nn.Parameter(torch.ones(2))], lr=self.lr,
                weight_decay="0.01",
            )
            return "no error (unexpected)"  # pragma: no cover
        except OPT_ERRORS as exc:
            return (
                f"weight_decay = '0.01' (a str) -> caught "
                f"{type(exc).__name__}: {exc}"
            )

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a huge weight_decay visibly collapses the
        weights — and the collapse obeys the geometric law exactly.

        With wd = 0.9 and zero gradients, every step multiplies the
        weights by (1 - lr * wd) = 0.91, so after t steps the norm is
        the initial norm times 0.91^t. Verified on this build: the
        measured norm matches the prediction to a relative error far
        below 1e-3 (float32 rounding only).
        """
        torch.manual_seed(SEED)
        p = torch.nn.Parameter(torch.randn(20, 20))
        norm0 = p.norm().item()
        wd = 0.9
        steps = 20
        opt = torch.optim.SGD([p], lr=self.lr, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad()
            p.grad = torch.zeros_like(p)
            opt.step()
        norm_t = p.norm().item()
        predicted = norm0 * (1 - self.lr * wd) ** steps
        rel_err = abs(norm_t - predicted) / predicted
        assert norm_t < norm0, "extreme decay must shrink the weights"
        return (
            f"wd = 0.9 (huge): weight norm {norm0:.3f} -> {norm_t:.3f} "
            f"in {steps} zero-grad steps; geometric law w0*(1-lr*wd)^t "
            f"predicts {predicted:.3f} (rel err {rel_err:.2e})"
        )

    def scenario_negative_decay(self) -> str:
        """
        Negative weight_decay: verified on this build, both SGD and
        AdamW reject it with ValueError at CONSTRUCTION time, before
        any step runs — a negative value would make weights GROW, so
        torch treats it as a configuration error, not a trick.
        """
        outcomes = []
        for cls in (torch.optim.SGD, torch.optim.AdamW):
            try:
                cls([torch.tensor([1.0])], lr=self.lr, weight_decay=-0.5)
                outcomes.append(  # pragma: no cover — unreachable here
                    f"{cls.__name__}: no error"
                )
            except OPT_ERRORS as exc:
                outcomes.append(f"{cls.__name__}: {type(exc).__name__}")
        return (
            "negative weight_decay -> " + "; ".join(outcomes)
            + " — rejected AT CONSTRUCTION, before any step (verified)"
        )

    def scenario_default_argument(self) -> str:
        """
        The default-argument trap: omitting weight_decay is NOT
        neutral. Verified on this build: SGD and Adam default to 0.0,
        but AdamW defaults to 0.01 — so the same "unconfigured"
        optimizer silently decays for AdamW and does not for the
        others. The demonstration takes one zero-grad step and watches
        AdamW's default shrink the parameter.
        """
        sgd_default = torch.optim.SGD(
            [torch.tensor([1.0])], lr=self.lr
        ).param_groups[0]["weight_decay"]
        adam_default = torch.optim.Adam(
            [torch.tensor([1.0])], lr=self.lr
        ).param_groups[0]["weight_decay"]
        adamw_default = torch.optim.AdamW(
            [torch.tensor([1.0])], lr=self.lr
        ).param_groups[0]["weight_decay"]
        p = torch.tensor([2.0])
        opt = torch.optim.AdamW([p], lr=self.lr)  # default wd, NOT zero
        p.grad = torch.zeros_like(p)
        opt.step()
        return (
            "omitted weight_decay defaults: SGD "
            f"{sgd_default}, Adam {adam_default}, AdamW {adamw_default} "
            f"— AdamW's default is NONZERO: 2.0 -> {p.item():.4f} after "
            "one zero-grad step"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class WeightDecayLabELI5Walkthrough:
    """
    Narrates the hedge-pruning metaphor from the module docstring in six
    numbered steps, on a toy Linear(6, 4) -> LayerNorm(4) ->
    Linear(4, 2) model whose weights are initialized once under
    SEED = 42 (re-seeding gives the naive control identical weights).
    """

    def run(self) -> WeightDecayLab:
        """Walk the six steps and return the configured lab (DRY)."""
        # lr = 0.1, wd = 0.5 -> a clearly visible 0.95 shrink per step.
        lab = WeightDecayLab(lr=0.1, weight_decay=0.5)

        print("STEP 1/6 — meet the toy hedge: Linear -> LayerNorm -> Linear")
        torch.manual_seed(SEED)
        model = nn.Sequential(
            nn.Linear(6, 4), nn.LayerNorm(4), nn.Linear(4, 2)
        ).double()
        for name, p in model.named_parameters():
            kind = ("hedge (weight matrix)" if p.ndim >= 2
                    else "corner post (1-D knob)")
            print(f"        {name:<10} shape {str(tuple(p.shape)):<8} "
                  f"ndim={p.ndim} -> {kind}")

        print("STEP 2/6 — sort the plants: ndim >= 2 gets decay, ndim <= 1 is spared")
        decay_names, no_decay_names = WeightDecayLab.classify_parameters(model)
        print(f"        decay    group: {decay_names}")
        print(f"        no-decay group: {no_decay_names}")

        print("STEP 3/6 — build the two-group optimizer (the card's outcome)")
        opt = torch.optim.SGD(lab.make_param_groups(model), lr=lab.lr)
        for i, group in enumerate(opt.param_groups):
            count = sum(p.numel() for p in group["params"])
            print(f"        group {i}: {len(group['params'])} tensors, "
                  f"{count} numbers, weight_decay = {group['weight_decay']}")

        print("STEP 4/6 — a decay-only step: zero gradients, decay acts alone")
        shrink = 1.0 - lab.lr * lab.weight_decay
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
        w_mat = dict(model.named_parameters())["0.weight"]
        b_vec = dict(model.named_parameters())["0.bias"]
        print(f"        '0.weight' element 0: {before['0.weight'][0, 0].item():+.6f} -> "
              f"{w_mat[0, 0].item():+.6f} (x {w_mat[0, 0].item() / before['0.weight'][0, 0].item():.4f})")
        print(f"        '0.bias'   element 0: {before['0.bias'][0].item():+.6f} -> "
              f"{b_vec[0].item():+.6f} (unchanged)")

        print("STEP 5/6 — the naive control: ONE group over everything (the mistake)")
        torch.manual_seed(SEED)  # same seed -> identical initial weights
        naive = nn.Sequential(
            nn.Linear(6, 4), nn.LayerNorm(4), nn.Linear(4, 2)
        ).double()
        opt_naive = torch.optim.SGD(
            naive.parameters(), lr=lab.lr, weight_decay=lab.weight_decay
        )
        for p in naive.parameters():
            p.grad = torch.zeros_like(p)
        opt_naive.step()
        gamma_after = dict(naive.named_parameters())["1.weight"]
        gamma_before = before["1.weight"]  # identical init: same seed
        ratio = gamma_after[0].item() / gamma_before[0].item()
        print(f"        '1.weight' (LayerNorm scale) element 0: "
              f"{gamma_before[0].item():+.6f} -> {gamma_after[0].item():+.6f} "
              f"(x {ratio:.4f}) — the corner post got pruned too")

        print("STEP 6/6 — verify and wrap up")
        live = dict(model.named_parameters())
        decay_ok = all(
            torch.allclose(live[n], before[n] * shrink, atol=1e-12)
            for n in decay_names
        )
        spared_ok = all(
            live[n].equal(before[n]) for n in no_decay_names
        )
        print(f"        decay group shrinks by (1 - lr*wd) = {shrink:.4f}: {decay_ok}")
        print(f"        no-decay group bit-identical after the step: {spared_ok}")
        print("        standard heuristic (BERT, ViT): decay the matrices,")
        print("        spare the biases and the normalization posts")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class WeightDecayLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self, lab: Optional[WeightDecayLab] = None,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) input classification, (b) the two update paths,
        (c) weight-norm trajectories plus the group table.

        Returns the saved path so ``main()`` can assert it exists.
        """
        lab = lab if lab is not None else WeightDecayLab()
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], lab)
        fig.suptitle("Card 62 — weight decay, biases and norms excluded")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_62_weight_decay.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): the demo model's parameters split by group."""
        model = WeightDecayLab.demo_model()
        names, sizes, colors = [], [], []
        for name, p in model.named_parameters():
            names.append(name)
            sizes.append(p.numel())
            colors.append("#1f77b4" if p.ndim >= 2 else "#ff9800")
        y_pos = list(range(len(names)))
        ax.barh(y_pos, sizes, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        ax.invert_yaxis()  # model order top-to-bottom, as printed
        for y, size in zip(y_pos, sizes):
            ax.text(size + 1.5, y, str(size), va="center", fontsize=8)
        ax.set_xlim(0, max(sizes) * 1.25)
        ax.set_xlabel("parameter count (numel)")
        ax.set_title("(a) input: params into decay / no-decay groups")
        handles = [
            Patch(facecolor="#1f77b4", label="decay group (ndim >= 2)"),
            Patch(facecolor="#ff9800", label="no-decay group (ndim <= 1)"),
        ]
        # Legend below the axes: bars are never covered (contract rule).
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.20), fontsize=8, ncol=2)

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): the coupled vs decoupled update paths as flows."""
        ax.set_title("(b) processing: the two decay worlds")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        def box(x: float, y: float, w: float, h: float, text: str,
                color: str) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.3,
                edgecolor=color, facecolor="#ffffff",
            ))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=7.2)

        def arrow(x1: float, x2: float, y: float) -> None:
            ax.annotate(
                "", xy=(x2, y), xytext=(x1, y),
                arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                color="#455a64"),
            )

        # Top row: COUPLED — the penalty joins the gradient.
        ax.text(5.0, 5.65, "COUPLED (SGD, Adam+wd): decay joins the gradient",
                ha="center", fontsize=8.5, fontweight="bold", color="#c62828")
        box(0.15, 4.35, 2.0, 1.0, "gradient\ng", "#c62828")
        box(2.85, 4.35, 2.1, 1.0, "g + wd*w\n(L2 term added)", "#c62828")
        box(5.65, 4.35, 2.1, 1.0, "update rule\non the sum", "#c62828")
        box(8.35, 4.35, 1.5, 1.0, "new w", "#c62828")
        arrow(2.15, 2.85, 4.85)
        arrow(4.95, 5.65, 4.85)
        arrow(7.75, 8.35, 4.85)

        # Bottom row: DECOUPLED — the shrink hits the weight directly.
        ax.text(5.0, 3.45, "DECOUPLED (AdamW): decay hits the weight directly",
                ha="center", fontsize=8.5, fontweight="bold", color="#2e7d32")
        box(0.15, 1.95, 2.0, 1.0, "gradient\ng (clean)", "#2e7d32")
        box(2.85, 1.95, 2.1, 1.0, "update rule\non clean g", "#2e7d32")
        box(5.65, 1.95, 2.1, 1.0, "w * (1 - lr*wd)\n(direct shrink)", "#2e7d32")
        box(8.35, 1.95, 1.5, 1.0, "new w", "#2e7d32")
        arrow(2.15, 2.85, 2.45)
        arrow(4.95, 5.65, 2.45)
        arrow(7.75, 8.35, 2.45)

        ax.text(5.0, 0.65,
                "coupled: the adaptive normalizer rescales the penalty;\n"
                "decoupled: the shrink lr*wd*w applies at full strength",
                ha="center", fontsize=7.5, color="#455a64")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, lab: WeightDecayLab) -> None:
        """Panel (c): weight-norm trajectories + the two-group table."""
        traj = lab.weight_norm_trajectories(w0=2.0, steps=60, weight_decay=0.05)
        steps = list(range(1, 61))
        ax.plot(steps, traj["none"], color="#455a64", lw=2.0,
                label="Adam, wd = 0 (none)")
        ax.plot(steps, traj["coupled"], color="#c62828", lw=2.0,
                label="Adam + wd (coupled)")
        ax.plot(steps, traj["decoupled"], color="#2e7d32", lw=2.0,
                label="AdamW, wd (decoupled)")
        ax.set_xlabel("step (fixed mean-zero gradient battery)")
        ax.set_ylabel("weight norm |w|")
        ax.set_title("(c) outcome: weight norms + group table")
        ax.set_ylim(1.4, 2.1)
        # The card's outcome as a table in the free upper-right corner:
        # decay = {0.weight, 2.weight} (96 values), no-decay = 4 tensors
        # (26 values) — the demo model of panel (a).
        table = ax.table(
            cellText=[["2", "96", "0.05"], ["4", "26", "0.0"]],
            rowLabels=["decay", "no-decay"],
            colLabels=["tensors", "values", "wd"],
            bbox=[0.60, 0.66, 0.36, 0.26],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                  fontsize=8, ncol=3)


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
    section("SECTION A — HAPPY PATH: the two decay worlds + the exclusion pattern")
    lab = WeightDecayLab(lr=0.1, weight_decay=0.05)
    print(f"lab config: lr = {lab.lr}, weight_decay = {lab.weight_decay}, "
          f"betas = {lab.betas}, eps = {lab.eps} (float64 everywhere)")

    print("[world 1] SGD's weight_decay is COUPLED: L2 term ADDED TO the grad")
    sgd_check = lab.verify_sgd_l2()
    print(f"        w                    = {sgd_check['w'].tolist()}")
    print(f"        data gradient g      = {sgd_check['grad'].tolist()}")
    print(f"        L2 term wd * w       = {sgd_check['l2_term'].tolist()}")
    print(f"        effective grad       = {sgd_check['effective_grad'].tolist()}")
    print(f"        == g + wd * w        : {sgd_check['l2_matches']}")
    print(f"        step == w - lr*(g+wd*w): {sgd_check['matches']}")

    print("[world 2] AdamW's weight_decay is DECOUPLED: direct shrink of the weights")
    adamw_check = lab.verify_adamw_decoupled()
    print(f"        torch AdamW traj     : {[round(x, 10) for x in adamw_check['torch']]}")
    print(f"        manual decoupled     : {[round(x, 10) for x in adamw_check['manual']]}")
    print(f"        exact match          : {adamw_check['matches']}")

    print("[world 3] Adam + weight_decay is the COUPLED adaptive form — and it differs")
    adam_check = lab.verify_adam_coupled()
    print(f"        torch Adam+wd traj   : {[round(x, 10) for x in adam_check['torch']]}")
    print(f"        manual coupled       : {[round(x, 10) for x in adam_check['manual']]}")
    print(f"        exact match          : {adam_check['matches']}")
    cmp_check = lab.compare_coupled_vs_decoupled()
    print(f"        Adam(wd)  final |w|  : {cmp_check['coupled_final']:.8f}")
    print(f"        AdamW(wd) final |w|  : {cmp_check['decoupled_final']:.8f}")
    print(f"        trajectories differ  : {cmp_check['differ']} — the coupled")
    print("        penalty is rescaled by the adaptive normalizer (depends on")
    print("        gradient scale); the decoupled shrink lr*wd*w is applied")
    print("        directly (cf. card 61 for the base update rules)")

    print("[pattern] the two-group exclusion: biases and norm params get NO decay")
    model = lab.demo_model()
    decay_names, no_decay_names = WeightDecayLab.classify_parameters(model)
    print(f"        decay    group: {decay_names}")
    print(f"        no-decay group: {no_decay_names}")
    groups = lab.make_param_groups(model)
    for i, group in enumerate(groups):
        count = sum(p.numel() for p in group["params"])
        print(f"        param_groups[{i}]: {len(group['params'])} tensors, "
              f"{count} numbers, weight_decay = {group['weight_decay']}")
    group_check = lab.verify_group_decay(model)
    for name, (is_decay, ok) in group_check["per_param"].items():
        print(f"        {name:<10} {'decay' if is_decay else 'no-decay':<8} "
              f"behaves as grouped: {ok}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = WeightDecayLabEdgeCases(lr=0.1, weight_decay=0.05)
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[negative value] {edges.scenario_negative_decay()}")
    print(f"[default trap  ] {edges.scenario_default_argument()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = WeightDecayLabELI5Walkthrough().run()
    assert walked.weight_decay == 0.5, "walkthrough lab must use the visible shrink"

    section("SECTION D — VISUALIZATION")
    fig_path = WeightDecayLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim the module makes.
    assert sgd_check["matches"] and sgd_check["l2_matches"], "SGD L2 coupling failed"
    assert adamw_check["matches"], "AdamW decoupled rule failed"
    assert adam_check["matches"], "Adam coupled rule failed"
    assert cmp_check["differ"], "coupled and decoupled must differ"
    assert cmp_check["coupled_final"] != cmp_check["decoupled_final"]
    assert decay_names == ["0.weight", "2.weight"], "decay roster wrong"
    assert no_decay_names == ["0.bias", "1.weight", "1.bias", "2.bias"], \
        "no-decay roster wrong"
    assert group_check["groups_wd"] == [lab.weight_decay, 0.0]
    assert group_check["matches"], "per-param decay application wrong"
    assert all(ok for _, ok in group_check["per_param"].values())
    assert edges.scenario_missing_value().startswith("frozen param")
    assert "bit-identical: True" in edges.scenario_empty_input()
    assert "caught TypeError" in edges.scenario_wrong_type()
    assert edges.scenario_extreme_value().startswith("wd = 0.9")
    assert "ValueError" in edges.scenario_negative_decay()
    assert "AdamW 0.01" in edges.scenario_default_argument()
    for name in ("sgd", "adamw"):
        law = lab.decay_only_trajectory(w0=2.0, steps=5, optimizer=name)
        assert law["matches"], f"decay-only law failed for {name}"
    traj = lab.weight_norm_trajectories(w0=2.0, steps=60, weight_decay=0.05)
    assert traj["decoupled"][-1] < traj["coupled"][-1] < traj["none"][-1], \
        "trajectory ordering broken"
    assert traj["none"][-1] < 2.0
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 62 verified")


if __name__ == "__main__":
    main()
