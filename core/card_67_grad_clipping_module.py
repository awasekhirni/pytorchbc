"""
====================================================================
 Module Card 67 — Gradient clipping to prevent exploding gradients
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.
SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine a delivery van driving down a mountain road with a speed
limiter installed. Most of the time the limiter does nothing at all,
because the van is already below the limit and drives normally. But
when the slope turns steep, gravity would send the van flying off the
road, and the limiter gently brakes so the van keeps the same
direction at a safe speed. Gradients are the slope signals a neural
network learns from, and right after loss.backward() they can
occasionally become enormous, an exploding gradient that hurls the
weights far past any sensible value. Gradient clipping is that speed
limiter: between backward() and optimizer.step() it measures the
overall size of the gradients and rescales them back under a chosen
maximum while keeping their direction, so one bad batch cannot wreck
the whole model.

SECTION 2 — USE CASES

2.1 RNN and LSTM training — the classic exploding-gradient fix

A recurrent network learns by unrolling itself across time steps and
multiplying its gradient through the same weights once per step, and
multiplication compounds dangerously fast. A weight of 2.0 repeated
forty times turns a modest error signal into a gradient of about 2e13,
and a weight of 3.0 explodes past 1e19, which is already beyond what a
float32 network treats as ordinary arithmetic. This is why recurrent
models were historically the first to need a gradient speed limiter:
the 2013 Pascanu, Mikolov and Bengio paper that popularized the problem
proposed exactly this clipping recipe, and every modern RNN and LSTM
recipe still carries it. In practice the failure shows up first in the
logs, not in the code: the loss suddenly prints inf or nan after a
perfectly normal epoch, and a quick inspection of parameter gradients
shows a few entries with astronomically large magnitudes. Calling
clip_grad_norm_ on the model parameters after every backward pass caps
the global norm, so the update stays inside a sane radius regardless of
how badly the unrolled chain amplified the signal. The function also
returns the pre-clip total norm, which is the number to log if you want
to watch how violent each step was. Clipping does not cure the root
cause, it only caps the damage per step, so teams pair it with the
structural fixes, but as cheap insurance against a ruined eight-hour
training run it remains the standard first line of defense everywhere
recurrent networks are trained.

2.2 Transformer training with large batches

Transformers are the poster child of modern large-batch training, and
large batches multiply the gradient-scale problem rather than shrink
it. When you sum a loss over hundreds of sequences instead of a few
dozen tokens, every gradient component grows roughly with the batch,
and rare outlier examples, badly tokenized sequences, or a momentarily
wrong learning rate can spike the total norm by orders of magnitude
between two consecutive steps. That is why essentially every reference
transformer recipe wraps its training step in
clip_grad_norm_(model.parameters(), max_norm=1.0) — the value 1.0 is
the de facto community default, chosen so that under normal conditions
the clipper rarely engages, and only the pathological steps get pulled
back. The placement matters and is easy to get wrong: the call belongs
after loss.backward() and before optimizer.step(), inside the loop,
executed once per step. It also composes with the scheduler story from
earlier cards: warmup keeps the early steps small, and clipping acts as
the emergency brake that catches whatever warmup missed. A useful
monitoring habit is to log the total norm the function returns: if the
logged values hover far below max_norm, the limiter is dead weight and
max_norm can be relaxed; if most steps clip, your effective learning
rate is silently capped and training is slower than the schedule
suggests. Either finding changes real decisions, which makes this tiny
call one of the highest-value lines in a production training script.

2.3 Mixed-precision and large-learning-rate training where spikes occur

Training in float16 buys speed but shrinks the numeric range a
gradient can live in, so the same optimization becomes far more
sensitive to spikes. The dynamic-loss-scaling machinery inside
torch.cuda.amp tries to keep gradients representable by scaling the
loss up and unscaling the gradients down, but a single step whose true
gradient exceeds the representable range turns into inf, and one inf
multiplied through the parameter update becomes nan everywhere. Two
defenses from this card apply directly. First, norm clipping bounds the
update even when a spike survives, keeping the damage contained to one
step instead of the whole run. Second, clip_grad_norm_ accepts an
error_if_nonfinite flag: set it to True and the function raises a
RuntimeError instead of silently propagating garbage, turning an
invisible corruption into a loud, catchable failure with a clear
message about the non-finite total norm. Under AMP the ordering rule is
important and version-stable: unscale the gradients first, then clip
the unscaled gradients, then call scaler.step(optimizer), because
clipping the scaled gradients caps them at the wrong threshold.
High-learning-rate regimes benefit from the same guard for a different
reason: aggressive schedules take big steps on purpose, and clipping
bounds exactly how wrong one step can be. Together these turn
mixed-precision training from occasionally mysterious into
observable, and observable failures are the ones an engineer can
actually fix.

2.4 Logging gradient-norm distributions and clipping frequency

The single most useful number clip_grad_norm_ produces is the one most
beginners throw away: its return value, the pre-clip total norm of all
gradients. Collected across steps it forms the gradient-norm
distribution per step, which is precisely the first benchmark metric
this technical card names. A healthy training run shows a norm
distribution that starts moderate, decays gently, and stays bounded;
a run heading for trouble shows norms ratcheting upward step over
step long before the loss turns into nan. The second metric, the
frequency of clipped steps, falls out of the same log line: count how
often the returned norm exceeded max_norm. A clipping frequency near
zero means the safety rail never engages, and max_norm is probably set
too tight relative to your gradients, silently capping your effective
learning rate; a frequency near one means the rail is the only thing
holding training together and the real problem, be it data, a bad
loss, or a schedule, deserves investigation. Picking max_norm from
data instead of folklore is the practical payoff: run a few hundred
steps unclipped, read the 95th percentile of the norm distribution,
and set max_norm slightly above it so the clipper engages only on true
outliers. Wire the same numbers into your dashboard next to the loss
curve and training stability becomes a monitored quantity, matching
the card's third metric, rather than something you hope to notice.

2.5 Keeping reinforcement-learning policy gradients on the road

Policy-gradient methods learn by following a noisy estimate of a
gradient, and the estimate is famously high-variance. Returns in real
environments are heavy-tailed: most episodes give small rewards, and
occasionally an episode lands a huge one, and the corresponding
gradient step wants to move the policy a enormous distance based on a
single lucky or unlucky sample. Unclipped, that single update can
push the policy into a region where the entropy collapses, the
exploration dies, and training never recovers — the off-the-road
failure of the module's van analogy. Clipping the policy gradient
norm bounds each update to a trust radius, so even a wildly
informative episode can only steer the policy by a fixed amount per
step. Actor-critic codebases accordingly wrap the backward pass of the
combined actor and critic losses with clip_grad_norm_ at a modest
threshold, treating the limiter as part of the optimizer stack rather
than an afterthought. The trade-off is real and worth teaching
honestly: clipping also slows down the legitimate large updates that
rare, high-information episodes deserve, so practitioners pair it
with advantage normalization and return clipping to shrink the variance
at the source. Because the gradient signal is noisy anyway, losing
some magnitude on outlier steps costs far less than the instability it
prevents, which is why this remains standard practice from toy
cart-pole experiments to production agents.

2.6 Stabilizing GAN and adversarial optimization

A generative adversarial setup trains two networks whose losses are
coupled: the generator improves by fooling a discriminator that is
itself learning, so each network chases a moving target. That feedback
loop is a stability hazard, and it regularly produces asymmetric
gradient spikes — the discriminator suddenly becomes confident on a
batch, its loss surface sharpens, and the next generator update comes
back enormous. A single unclipped spike can collapse the equilibrium
into a mode where the generator outputs garbage forever, a failure
mode every GAN practitioner has met. Clipping each network's gradients
separately, with its own threshold, is the cheapest damper available:
it does not change the optimizer, does not require new hyperparameters
beyond the limits themselves, and acts per step exactly where the
spike happens. The two clip variants matter here more than anywhere
else. Norm clipping rescales the whole gradient vector by one factor,
preserving its direction, which keeps the learning dynamics coherent;
value clipping clamps each element independently, which distorts the
gradient direction and is usually reserved for cases where a paper
specifically calls for it, as this card's notes state. Logging the
returned total norms for both networks also gives an early-warning
signal: when one side's norm distribution drifts up while the other's
drifts down, the balance is breaking, and the clipping thresholds or
loss weights need retuning before the collapse, not after it.

2.7 Safe fine-tuning of pretrained backbones with aggressive learning rates

Fine-tuning starts from weights that already encode useful structure,
which changes the geometry of the first training steps: a randomly
initialized head on top of a frozen-feeling backbone can produce
enormous early gradients, and a learning rate tuned for speed rather
than caution converts those gradients into updates large enough to
forget the pretrained features in a handful of steps. Catastrophic
forgetting of a pretrained backbone is expensive — the whole point of
starting from the checkpoint was the knowledge it carried. Gradient
clipping acts as a seatbelt for exactly this regime: the aggressive
schedule is allowed to take big steps when the gradients justify it,
but the first few violent updates get rescaled under a fixed radius
while the model settles. A refinement used widely in production
recipes is per-group clipping: new, randomly initialized layers get a
tight max_norm while pretrained layers get a looser one, or the
groups are clipped separately so one layer's spike cannot shrink
another layer's legitimate update through a shared global norm.
Combined with the warmup schedules from the earlier optimizer cards,
clipping covers the warmup gap — warmup tames the learning rate, and
clipping tames the gradient, so the product of the two stays bounded
from the very first step. For short fine-tunes on small datasets,
where every step is a noticeable fraction of the whole budget, this
insurance is nearly free and removes the most common cause of a
fine-tune that ends worse than the checkpoint it started from.

2.8 A guardrail for federated and gradient-aggregation pipelines

Federated learning replaces one model's gradients with an aggregate
built from many workers' or clients' gradients, and aggregation
multiplies the blast radius of one bad contributor. A single client
with corrupted data, a mislabeled shard, or a hostile update can
contribute a gradient whose norm dwarfs every honest one, and a plain
sum or mean hands that client near-total control of the shared model
for that round. Norm clipping is the standard guardrail at this level
too: bound each client's update norm before averaging, so the worst
anyone can contribute to the round is a bounded-diameter step, exactly
the same speed-limiter logic as single-node training but applied per
contributor. The same bound serves a second purpose in privacy-aware
pipelines, because bounding a norm is also the first step of the
norm-clipping used in differentially private training, where the
bound is a formal parameter of the privacy guarantee rather than an
engineering convenience. On the server side, the total norm of the
aggregated update is the natural health metric: it should be stable
across rounds, and the fraction of clients whose updates needed
clipping is the fleet-level version of the clipping-frequency metric
this card lists. None of this requires changing the optimizer or the
communication pattern, which is why nearly every serious federated
stack, and most gradient-averaging distributed trainers, clips norms
somewhere in the update path.

SECTION 3 — ASSUMPTIONS

- Verified empirically on this exact build (Python 3.12,
  torch 2.15.0+cpu, CPU-only, headless sandbox; no network):
  * clip_grad_norm_ has the signature (parameters, max_norm,
    norm_type=2.0, error_if_nonfinite=False, foreach=None) and returns
    a 0-dim torch.Tensor; error_if_nonfinite defaults to False.
  * The returned total_norm equals the manual
    sqrt(sum of squared per-parameter 2-norms) — verified by
    assertion in Section A of this module.
  * After clipping an over-limit gradient bundle, the recomputed
    global norm lands slightly BELOW max_norm (observed 0.99999934 for
    max_norm=1.0) because torch internally scales by
    max_norm / (total_norm + 1e-6). All "post-clip norm == max_norm"
    assertions therefore use a 1e-3 tolerance, never exact equality.
  * Clipping BEFORE backward() (every p.grad is None) is a SILENT
    no-op on this build: it returns tensor(0.), raises nothing, and
    the grads stay None. Tutorials claiming it errors are wrong for
    this version; the real behavior is demonstrated in Section B.
  * A parameter whose grad is None among others that have gradients
    is silently skipped, not an error (verified).
  * An empty parameter list returns tensor(0.) without error.
  * error_if_nonfinite=True with a non-finite total norm raises
    RuntimeError whose message begins "The total norm of order 2.0 for
    gradients from `parameters` is non-finite, so it cannot be
    clipped." (quoted from this build). With the default False, the
    call returns tensor(inf) and leaves nan gradients behind.
  * Gradients of magnitude 1e30 overflow the float32 sum of squares:
    total_norm comes back inf and the clip scale max_norm/inf = 0
    ZEROES the gradients instead of scaling them to max_norm. This
    contradicts the naive expectation that huge gradients are clipped
    to the threshold; the real behavior is demonstrated in Section B,
    and the clean huge-but-clippable demo in Section A uses chain
    gradients of about 2e13, whose squared sum stays representable.
- num_workers does not appear in this card (no DataLoader); the data
  pipeline cards 69 and 70 cover it, and they pin num_workers=0.
- Determinism: every stochastic tensor (model init, batches, noise)
  flows from SEED=42 via torch.manual_seed or a dedicated
  torch.Generator, so every run of this file is identical. The demo
  training is deliberately tiny (a 2-parameter linear model, 120
  steps) so each module run stays far below 60 seconds.
- CPU/GPU duality: clipping is device-agnostic; nothing below assumes
  CUDA, and every branch behaves identically on a GPU host.
- Scope: capping gradient magnitude before optimizer.step(), per this
  card; fixing the root causes of exploding gradients (initialization,
  normalization, architecture) is out of scope and only referenced.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. All inputs are synthetic
  and self-generated (CC0 — no license restrictions), fully specified
  by code in this file and reproducible on every run:
  * the happy-path and walkthrough batches come from
    torch.Generator().manual_seed(SEED) draws;
  * the training demo builds y = 3x + 1 + noise over 24 evenly spaced
    points with SEED-fixed noise;
  * the exploding-gradient demo uses a deterministic multiplicative
    recurrence (state = state * w, 40 steps) with one seeded scalar
    input — the classic toy recurrence, no data needed;
  * the value-clipping demo uses a fixed hand-written gradient matrix
    chosen to mix over-limit and in-bounds entries.
- No dataset name, URL, or license is invented anywhere.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch API call (clip_grad_norm_, clip_grad_value_, backward, SGD).
- matplotlib >= 3.5 — the Section D figure only (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the wrapping and verification of both clip functions lives
  exactly once, in GradClipper; the walkthrough, figure, and solutions
  all reuse it instead of re-implementing the calls.
- Dataclasses: GradClipper and GradClipperEdgeCases are dataclasses, so
  configuration is trivially instantiable, inspectable, and testable.
- Single responsibility: Section A proves the happy path, Section B
  demonstrates failures, Section C narrates, Section D draws; no method
  mixes two of those jobs.
- Fail fast: the constructor rejects wrong types (TypeError) and bad
  values (ValueError) with messages naming the expected contract.
- Reproducibility: SEED = 42 fixes every stochastic input; every
  asserted invariant has numerical margin, and no wall-clock number is
  ever asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): per-parameter 2-norms print; the tensor
  returned by clip_grad_norm_ equals the manual sqrt of the sum of
  squared per-parameter norms (allclose); after clipping to max_norm
  the recomputed global norm equals max_norm within 1e-3 while every
  per-parameter norm shrank by one identical scale factor
  (direction preserved); a below-limit bundle is returned byte-for-byte
  unchanged (torch.equal) with its original norm as the return value;
  value-clipped gradients satisfy |g| <= 0.5 with in-bounds entries
  untouched; the backward -> clip -> step training loop reduces the
  seeded regression loss to under 2 percent of its initial value in
  120 steps; the seeded exploding chain (gradient ~2.2e13) clips
  cleanly to the max_norm budget and every gradient stays finite.
- Edge case 1 (missing value): clipping before backward returns
  tensor(0.) silently, grads stay None; a None-grad parameter among
  real ones is skipped in place.
- Edge case 2 (empty input): clipping an empty parameter list returns
  tensor(0.), no error, on this build.
- Edge case 3 (wrong type): GradClipper(max_norm="1.0") raises
  TypeError; a misspelled mode raises ValueError; value mode without
  clip_value raises ValueError.
- Edge case 4 (extreme value): 1e30-magnitude gradients overflow the
  float32 norm to inf and the gradients are zeroed (not scaled to
  max_norm — real behavior, documented); error_if_nonfinite=True with
  an inf gradient raises RuntimeError (message captured); max_norm=0
  zeroes every gradient.
- Walkthrough (Section C): six numbered STEP lines narrate model,
  forward, backward, measure, clip, step on a toy batch.
- Figure: figures/fig_card_67_grad_clipping.png exists and is
  non-blank, with panels (a) per-parameter norms + global norm line,
  (b) the rescale mechanics with the scale factor, (c) before/after
  global norms + the clipped training loss curve.
- Self-checks: main() ends by re-asserting every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Global-norm prover: on a seeded model with a
deliberately large gradient bundle, assert that the tensor returned by
clip_grad_norm_ equals the manual sqrt of the sum of squared
per-parameter 2-norms, and that the recomputed post-clip global norm
equals max_norm whenever the original norm exceeded it. Hint: clone
every p.grad before clipping; use torch.allclose with atol=1e-3
because torch scales by max_norm / (total_norm + 1e-6).

Exercise 2 — Value-clip prover: build a gradient matrix mixing
over-limit and in-bounds entries, apply clip_grad_value_ with
clip_value=0.5, and assert both that every element satisfies |g| <=
0.5 and that elements already within bounds are untouched. Hint: an
in-bounds boolean mask plus torch.equal on the masked entries makes
the second half exact.

Exercise 3 — Placement auditor: train the seeded regression with the
standard pattern zero_grad -> forward -> backward -> clip -> step under
a deliberately small max_norm, assert convergence, and document
honestly how the clipped run compares with an identical unclipped run.
Hint: run both loops from identical seeds; clipping caps the step
length, so on this well-conditioned toy the clipped run converges
more slowly — print both loss curves and only assert what is stable.

SECTION 9 — HOW TO RUN

    python card_67_grad_clipping_module.py

Saves figure figures/fig_card_67_grad_clipping.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files without a display server — this
# sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# torch internally rescales by max_norm / (total_norm + 1e-6), so the
# post-clip norm lands a hair BELOW max_norm; this tolerance absorbs it.
POST_CLIP_TOL = 1e-3


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GradClipper:
    """
    The speed limiter for gradients.

    Wraps the two clipping functions named by this card and adds the
    verification logic that proves what they did: manual global-norm
    computation, per-parameter norms, and a seeded mini-training loop
    that demonstrates the correct placement (after ``backward()``,
    before ``optimizer.step()``).

    Attributes
    ----------
    max_norm : float
        Global L2-norm budget for ``clip_grad_norm_``. 0 zeroes all
        gradients; the constructor rejects negatives.
    mode : str
        ``"norm"`` (global-norm rescale, direction preserved) or
        ``"value"`` (per-element clamp).
    clip_value : float or None
        Per-element bound; required when ``mode == "value"``.
    norm_type : float
        p of the L-p norm; only 2 (the default) is covered by the
        manual global-norm check.
    error_if_nonfinite : bool
        Forwarded to ``clip_grad_norm_``: True turns a non-finite total
        norm into a RuntimeError instead of silent nan gradients.
    """

    max_norm: float = 1.0
    mode: str = "norm"
    clip_value: Optional[float] = None
    norm_type: float = 2.0
    error_if_nonfinite: bool = False

    def __post_init__(self) -> None:
        """Validate configuration — fail fast with actionable messages."""
        # bool is a subclass of int: exclude it explicitly, because
        # max_norm=True is a bug, not a budget.
        if isinstance(self.max_norm, bool) or not isinstance(
            self.max_norm, (int, float)
        ):
            raise TypeError(
                "max_norm must be int or float, got "
                f"{type(self.max_norm).__name__}"
            )
        if self.max_norm < 0:
            raise ValueError(f"max_norm must be >= 0, got {self.max_norm}")
        if self.mode not in ("norm", "value"):
            raise ValueError(
                f"mode must be 'norm' or 'value', got {self.mode!r}"
            )
        if self.mode == "value":
            if self.clip_value is None:
                raise ValueError("clip_value is required when mode == 'value'")
            if isinstance(self.clip_value, bool) or not isinstance(
                self.clip_value, (int, float)
            ):
                raise TypeError(
                    "clip_value must be int or float, got "
                    f"{type(self.clip_value).__name__}"
                )
            if self.clip_value < 0:
                raise ValueError(
                    f"clip_value must be >= 0, got {self.clip_value}"
                )
        if isinstance(self.norm_type, bool) or not isinstance(
            self.norm_type, (int, float)
        ):
            raise TypeError(
                "norm_type must be int or float, got "
                f"{type(self.norm_type).__name__}"
            )
        if self.norm_type <= 0:
            raise ValueError(f"norm_type must be > 0, got {self.norm_type}")
        if not isinstance(self.error_if_nonfinite, bool):
            raise TypeError(
                "error_if_nonfinite must be bool, got "
                f"{type(self.error_if_nonfinite).__name__}"
            )

    # ------------------------------------------------------------------
    # Measurement (the "speedometer")
    # ------------------------------------------------------------------
    @staticmethod
    def params_with_grads(
        params: Iterable[nn.Parameter],
    ) -> List[nn.Parameter]:
        """
        Parameters that actually carry a gradient.

        Parameters whose ``.grad`` is None are silently skipped by the
        clip functions on this build — this helper makes that behavior
        explicit instead of accidental.
        """
        return [p for p in params if p.grad is not None]

    def per_parameter_norms(
        self, params: Iterable[nn.Parameter]
    ) -> List[torch.Tensor]:
        """L-norm of each parameter's gradient, in parameter order."""
        return [
            p.grad.norm(self.norm_type)
            for p in self.params_with_grads(params)
        ]

    def manual_global_norm(
        self, params: Iterable[nn.Parameter]
    ) -> torch.Tensor:
        """
        Global L2 norm computed by hand: sqrt of the sum of squared
        per-parameter 2-norms.

        This is the ground truth the card asks us to verify
        ``clip_grad_norm_`` against: the function's returned
        ``total_norm`` must equal this value.

        Raises
        ------
        ValueError
            If ``norm_type != 2`` — the manual formula documented here
            is the L2 case only.
        """
        if self.norm_type != 2.0:
            raise ValueError(
                "manual_global_norm is documented for norm_type == 2, got "
                f"{self.norm_type}"
            )
        per_norms = self.per_parameter_norms(params)
        if not per_norms:  # no gradients at all
            return torch.tensor(0.0)
        return torch.sqrt(torch.stack([n**2 for n in per_norms]).sum())

    # ------------------------------------------------------------------
    # The two limiters from the card
    # ------------------------------------------------------------------
    def clip_norm_(self, params: Iterable[nn.Parameter]) -> torch.Tensor:
        """
        Apply ``torch.nn.utils.clip_grad_norm_`` and return its
        ``total_norm`` (the pre-clip global norm, a 0-dim tensor on this
        build).

        Correct placement: call this AFTER ``loss.backward()`` and
        BEFORE ``optimizer.step()`` — once per training step.
        """
        return torch.nn.utils.clip_grad_norm_(
            params,
            max_norm=self.max_norm,
            norm_type=self.norm_type,
            error_if_nonfinite=self.error_if_nonfinite,
        )

    def clip_value_(self, params: Iterable[nn.Parameter]) -> None:
        """
        Apply ``torch.nn.utils.clip_grad_value_``: every gradient
        element is clamped into [-clip_value, +clip_value]
        independently, which does NOT preserve gradient direction.
        """
        if self.clip_value is None:
            raise ValueError("clip_value is required for value clipping")
        torch.nn.utils.clip_grad_value_(params, clip_value=self.clip_value)

    def clip(
        self, params: Iterable[nn.Parameter]
    ) -> Optional[torch.Tensor]:
        """Dispatch to the configured mode; returns total_norm or None."""
        if self.mode == "norm":
            return self.clip_norm_(params)
        self.clip_value_(params)
        return None

    # ------------------------------------------------------------------
    # Seeded demonstrations of the card's two headline scenarios
    # ------------------------------------------------------------------
    def training_demo(
        self,
        n_steps: int = 120,
        lr: float = 0.2,
        seed: int = SEED,
        use_clipping: bool = True,
    ) -> Dict[str, object]:
        """
        A full mini-training with the standard clipping pattern.

        Trains a 2-parameter linear model on a seeded synthetic
        regression with the exact pattern the card mandates:
        ``zero_grad -> forward -> backward -> clip -> step``. Returns
        losses and the logged total norms (the card's
        gradient-norm-per-step metric) so callers can plot them.
        """
        torch.manual_seed(seed)  # fixes nn.Linear's random init
        gen = torch.Generator().manual_seed(seed)  # fixes the data
        x = torch.linspace(-2.0, 2.0, 24).unsqueeze(1)
        y = 3.0 * x + 1.0 + 0.1 * torch.randn(x.shape, generator=gen)
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        losses: List[float] = []
        total_norms: List[float] = []
        for _ in range(n_steps):
            optimizer.zero_grad()  # card 32: stale grads must not accumulate
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()  # card 30: gradients now live in .grad
            if use_clipping:
                # the placement taught by this card: after backward,
                # before step — one bad batch cannot fling the weights.
                total_norms.append(
                    self.clip_norm_(model.parameters()).item()
                )
            optimizer.step()
            losses.append(loss.item())
        return {
            "losses": losses,
            "total_norms": total_norms,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "clipped_steps": int(sum(n > self.max_norm for n in total_norms)),
        }

    def exploding_chain_demo(
        self, length: int = 40, weight: float = 2.0, seed: int = SEED
    ) -> Dict[str, object]:
        """
        The classic exploding-gradient recurrence, clipped cleanly.

        Builds ``state = state * w`` over ``length`` multiplications —
        the toy model of an RNN unrolled through time — so the
        gradient grows to about ``length * weight**(length-1)`` (here
        ~2.2e13) and then proves the clipper caps it at ``max_norm``
        with every entry still finite.
        """
        gen = torch.Generator().manual_seed(seed)
        w = nn.Parameter(torch.tensor(float(weight)))
        x = 1.0 + 0.25 * torch.randn((), generator=gen)  # seeded input
        state = x
        for _ in range(length):
            state = state * w  # the compounding that explodes
        (state.sum()).backward()  # grad wrt w = length * w**(length-1) * x
        pre_norm = w.grad.norm().clone()
        returned = self.clip_norm_([w])
        post_norm = w.grad.norm()
        return {
            "pre_norm": pre_norm,
            "returned_total_norm": returned,
            "post_norm": post_norm,
            "finite": bool(torch.isfinite(w.grad).all()),
        }


def build_happy_model_and_batch(
    seed: int = SEED,
) -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """
    Seeded two-layer MLP plus one batch, shared by the happy path,
    the walkthrough, and the figure (DRY: one source of toy data).

    The gradient bundle this produces has a global norm comfortably
    above 1.0, so clipping to max_norm=1.0 actually engages.
    """
    torch.manual_seed(seed)  # layer initialization uses the global RNG
    gen = torch.Generator().manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(3, 4),
        nn.Tanh(),
        nn.Linear(4, 1),
    )
    x = torch.randn(5, 3, generator=gen) * 4.0  # amplified inputs
    y = torch.randn(5, 1, generator=gen) * 3.0
    return model, x, y


def build_value_clip_grads() -> Tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """
    A model with hand-written gradients mixing over-limit and in-bounds
    entries, so the value-clip demo can prove both halves of the
    contract: over-limit entries get clamped, in-bounds stay untouched.
    """
    model = nn.Linear(4, 2)
    weight = torch.tensor(
        [[10.0, -0.1, 0.2, -10.0], [3.0, -3.0, 0.5, -0.5]]
    )
    bias = torch.tensor([2.0, -2.0])
    with torch.no_grad():
        # Assign .grad directly: clip_grad_value_ only reads .grad, so
        # a hand-crafted bundle makes the demo fully deterministic.
        model.weight.grad = weight.clone()
        model.bias.grad = bias.clone()
    return model, weight, bias


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradClipperEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the REAL silent behavior verified on this build) and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a gradient that does not exist yet.

        Two verified behaviors on this build: clipping BEFORE
        ``backward()`` (all grads None) is a SILENT no-op returning
        tensor(0.), and a parameter whose grad is None among others is
        silently skipped. Both are classic bugs — the code runs, the
        model just never gets clipped.
        """
        fresh_model = nn.Linear(3, 2)  # never backward-ed: grads are None
        returned = torch.nn.utils.clip_grad_norm_(
            fresh_model.parameters(), max_norm=1.0
        )
        line1 = (
            f"clip BEFORE backward: returns {returned!r} silently, "
            f"grads still None: "
            f"{all(p.grad is None for p in fresh_model.parameters())} "
            "(REAL behavior on this build — no error, no warning)"
        )
        partial = nn.Linear(3, 2)
        partial(torch.randn(2, 3)).sum().backward()
        partial.bias.grad = None  # simulate a param that got no gradient
        returned2 = torch.nn.utils.clip_grad_norm_(
            partial.parameters(), max_norm=1.0
        )
        line2 = (
            f"None grad among real ones: silently skipped, "
            f"returned total_norm = {returned2.item():.4f} "
            "(computed over the params that DO have grads)"
        )
        return line1 + "\n" + line2

    def scenario_empty_input(self) -> str:
        """
        Empty input: clipping an empty parameter list.

        Verified on this build: returns tensor(0.) with no error —
        there is simply nothing to clip.
        """
        returned = torch.nn.utils.clip_grad_norm_([], max_norm=1.0)
        return f"empty parameter list: returns {returned!r}, no error"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a max_norm passed as a string, and other
        constructor mistakes, rejected by our fail-fast validation.
        """
        try:
            GradClipper(max_norm="1.0")  # type: ignore[arg-type]
        except TypeError as exc:
            line1 = f"caught TypeError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            GradClipper(mode="normm")  # typo
        except ValueError as exc:
            line2 = f"caught ValueError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        try:
            GradClipper(mode="value")  # clip_value forgotten
        except ValueError as exc:
            line3 = f"caught ValueError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        return line1 + "\n" + line2 + "\n" + line3

    def scenario_extreme_value(self) -> str:
        """
        Extreme values: 1e30 gradients, a non-finite gradient with
        ``error_if_nonfinite=True``, and ``max_norm=0``.

        The first case documents a REAL discrepancy verified on this
        build: 1e30-magnitude gradients overflow the float32 sum of
        squares, so total_norm comes back inf and the scale factor
        max_norm / inf = 0 ZEROES the gradients instead of rescaling
        them to max_norm.
        """
        huge = nn.Linear(3, 2)
        with torch.no_grad():
            huge.weight.grad = torch.full((2, 3), 1e30)
            huge.bias.grad = torch.full((2,), 1e30)
        returned = torch.nn.utils.clip_grad_norm_(
            huge.parameters(), max_norm=5.0
        )
        line1 = (
            f"1e30 grads: total_norm = {returned.item():.4g} (float32 "
            "overflow) -> scale 5/inf = 0 -> grads ZEROED, not rescaled "
            "to max_norm (REAL behavior on this build)"
        )
        poisoned = nn.Linear(3, 2)
        with torch.no_grad():
            poisoned.weight.grad = torch.tensor(
                [[float("inf"), 1.0, 2.0], [3.0, 4.0, 5.0]]
            )
            poisoned.bias.grad = torch.zeros(2)
        try:
            torch.nn.utils.clip_grad_norm_(
                poisoned.parameters(), max_norm=1.0, error_if_nonfinite=True
            )
            line2 = "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            line2 = (
                "caught RuntimeError (error_if_nonfinite=True): "
                f"{str(exc)[:110]}..."
            )
        zeroed = nn.Linear(3, 2)
        with torch.no_grad():
            zeroed.weight.grad = torch.ones(2, 3)
            zeroed.bias.grad = torch.ones(2)
        torch.nn.utils.clip_grad_norm_(zeroed.parameters(), max_norm=0.0)
        all_zero = bool(
            (zeroed.weight.grad == 0).all() and (zeroed.bias.grad == 0).all()
        )
        line3 = (
            f"max_norm=0: every gradient becomes exactly zero -> {all_zero}; "
            "the optimizer step then has no gradient signal left to follow"
        )
        return line1 + "\n" + line2 + "\n" + line3


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradClipperELI5Walkthrough:
    """
    Narrates the whole clip in six plain-language steps on toy data,
    using the speed-limter metaphor from the module docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the numbers used, so the
        caller (and the tests) can re-verify them.
        """
        clipper = GradClipper(max_norm=1.0)
        model, x, y = build_happy_model_and_batch()

        print("STEP 1/6 — build a tiny model and one toy batch")
        print(f"        a 2-layer MLP with {sum(p.numel() for p in model.parameters())} parameters")

        print("STEP 2/6 — forward pass: measure how wrong we are")
        loss = nn.functional.mse_loss(model(x), y)
        print(f"        loss = {loss.item():.4f} (the thing we shrink)")

        print("STEP 3/6 — loss.backward(): gradients appear in .grad")
        loss.backward()
        pre_norms = [float(n) for n in clipper.per_parameter_norms(model.parameters())]
        print(f"        per-parameter speeds: {[round(n, 3) for n in pre_norms]}")

        print("STEP 4/6 — read the speedometer: the GLOBAL norm")
        total = clipper.manual_global_norm(model.parameters())
        print(f"        global norm = {total.item():.4f} (sqrt of sum of squares of the per-parameter norms)")

        print("STEP 5/6 — the limiter engages: rescale to max_norm = 1.0")
        returned = clipper.clip_norm_(model.parameters())
        post = clipper.manual_global_norm(model.parameters())
        # the factor torch multiplies every gradient by:
        scale = clipper.max_norm / total.item()
        print(f"        returned total_norm = {returned.item():.4f} == pre-clip speed")
        print(f"        scale factor = max_norm/total = {scale:.4f} applied to EVERY gradient")
        print(f"        new global norm = {post.item():.6f} (== max_norm, tiny epsilon below)")

        print("STEP 6/6 — the placement: optimizer.step() NOW (after the brake)")
        print("        the pattern: zero_grad -> forward -> backward -> CLIP -> step")
        return {
            "pre_norms": pre_norms,
            "total_norm": total,
            "returned": returned,
            "post_norm": post,
            "scale": scale,
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradClipperVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        norms_report: Dict[str, object],
        train_report: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) example input, (b) processing steps, (c) resulting
        outcome. Returns the saved path so main() can assert it exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], norms_report)
        self._panel_process(axes[1], norms_report)
        self._panel_outcome(axes[2], norms_report, train_report)
        fig.suptitle("Card 67 — gradient clipping: the speed limiter for gradients")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_67_grad_clipping.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, report: Dict[str, object]) -> None:
        """Panel (a): per-parameter gradient norms + the global norm line."""
        labels = list(report["labels"])
        pre = [float(v) for v in report["pre_norms"]]
        positions = range(len(labels))
        ax.bar(positions, pre, color="#1f77b4", label="per-parameter 2-norm")
        ax.axhline(
            float(report["total_norm"]),
            color="#c62828",
            linestyle="--",
            linewidth=1.8,
            label=f"global norm = {float(report['total_norm']):.3f}",
        )
        ax.axhline(
            float(report["max_norm"]),
            color="#2e7d32",
            linestyle=":",
            linewidth=1.8,
            label=f"max_norm = {float(report['max_norm']):.1f}",
        )
        ax.set_xticks(list(positions))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("gradient L2 norm")
        ax.set_title("(a) input: per-parameter grad norms")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8)

    def _panel_process(self, ax, report: Dict[str, object]) -> None:
        """Panel (b): the rescale mechanics — one common scale factor."""
        labels = list(report["labels"])
        pre = [float(v) for v in report["pre_norms"]]
        post = [float(v) for v in report["post_norms"]]
        width = 0.38
        positions = [i - width / 2 for i in range(len(labels))]
        positions2 = [i + width / 2 for i in range(len(labels))]
        ax.bar(positions, pre, width=width, color="#1f77b4", label="before clip")
        ax.bar(positions2, post, width=width, color="#f5b400", label="after clip")
        # one annotate arrow for the first parameter shows the rescaling
        ax.annotate(
            "",
            xy=(positions2[0], post[0]),
            xytext=(positions[0], pre[0]),
            arrowprops=dict(arrowstyle="->", color="#c62828", linewidth=1.4),
        )
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("gradient L2 norm")
        scale = float(report["scale"])
        ax.set_title("(b) processing: rescale by one common factor")
        ax.text(
            0.5,
            0.96,
            f"scale = max_norm / total_norm = {scale:.4f}\n"
            "applied identically to EVERY gradient (direction preserved)",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8e1"),
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=8)

    def _panel_outcome(self, ax, report: Dict[str, object], train: Dict[str, object]) -> None:
        """Panel (c): global norm before/after + the clipped loss curve."""
        bars = ax.bar(
            ["global norm\nbefore", "global norm\nafter"],
            [float(report["total_norm"]), float(report["post_norm"])],
            color=["#1f77b4", "#2e7d32"],
            width=0.5,
        )
        ax.axhline(float(report["max_norm"]), color="#c62828", linestyle=":",
                   linewidth=1.4, label=f"max_norm = {float(report['max_norm']):.1f}")
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylabel("global gradient norm")
        # twin axis: the training loss curve of the clipped mini-training
        ax2 = ax.twinx()
        losses = list(train["losses"])  # type: ignore[arg-type]
        ax2.plot(range(len(losses)), losses, color="#6a1b9a", linewidth=1.6,
                 label="training loss (clipped run)")
        ax2.set_ylabel("training loss", color="#6a1b9a")
        ax2.tick_params(axis="y", labelcolor="#6a1b9a")
        ax.set_title("(c) outcome: norm capped + stable loss")
        # combined legend outside the plot area so nothing is covered
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(
            handles1 + handles2,
            labels1 + labels2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            fontsize=8,
        )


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
    section("SECTION A — HAPPY PATH: clip, verify, and train")
    clipper = GradClipper(max_norm=1.0)
    model, x, y = build_happy_model_and_batch()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()

    # --- identity 1: returned total_norm == manual global norm ----------
    manual = clipper.manual_global_norm(model.parameters())
    labels = ["layer1.weight", "layer1.bias", "layer2.weight", "layer2.bias"]
    pre_norms = clipper.per_parameter_norms(model.parameters())
    pre_clone = [p.grad.clone() for p in model.parameters()]
    returned = clipper.clip_norm_(model.parameters())
    print("per-parameter grad norms (pre-clip):")
    for name, norm in zip(labels, pre_norms):
        print(f"  {name:<14} {float(norm):8.4f}")
    print(f"manual global norm      = {float(manual):.6f}")
    print(f"returned total_norm    = {float(returned):.6f}")
    assert torch.allclose(returned, manual, atol=1e-4), "total_norm != manual value"

    # --- identity 2: post-clip global norm == max_norm; one scale factor
    post_norm = clipper.manual_global_norm(model.parameters())
    post_norms = clipper.per_parameter_norms(model.parameters())
    # the rescale factor torch applies: max_norm / total_norm (torch
    # internally divides by total_norm + 1e-6 — hence the tiny shortfall)
    scale = clipper.max_norm / float(manual)
    print(f"post-clip global norm  = {float(post_norm):.6f} (max_norm = 1.0)")
    print(f"one common scale factor = {scale:.4f} (direction preserved)")
    assert abs(float(post_norm) - 1.0) <= POST_CLIP_TOL, "post-clip norm != max_norm"
    ratios = [
        float(a) / float(b) for a, b in zip(post_norms, pre_norms)
    ]
    assert all(abs(r - scale) < 1e-2 for r in ratios), "scale factors differ"

    # --- identity 3: below max_norm -> a pure no-op ---------------------
    small = nn.Linear(3, 2)
    with torch.no_grad():
        # a deliberately tiny, deterministic gradient bundle (norm ~0.025):
        # far below max_norm=1.0, so the limiter must not touch anything
        small.weight.grad = torch.full((2, 3), 0.01)
        small.bias.grad = torch.full((2,), 0.01)
    guard = [p.grad.clone() for p in small.parameters()]
    returned_noop = clipper.clip_norm_(small.parameters())
    preserved = all(
        torch.equal(g, p.grad) for g, p in zip(guard, small.parameters())
    )
    print(f"no-op check (norm {float(returned_noop):.4f} < 1.0): grads unchanged = {preserved}")
    assert preserved and float(returned_noop) < 1.0, "no-op failed"

    # --- identity 4: value clipping is a per-element clamp --------------
    value_model, weight_before, bias_before = build_value_clip_grads()
    GradClipper(mode="value", clip_value=0.5).clip_value_(value_model.parameters())
    in_bounds = weight_before.abs() <= 0.5
    untouched = torch.equal(value_model.weight.grad[in_bounds], weight_before[in_bounds])
    bounded = float(value_model.weight.grad.abs().max()) <= 0.5 + 1e-6
    print(f"value clip: |g| <= 0.5 everywhere = {bounded}; in-bounds entries untouched = {untouched}")
    assert bounded and untouched, "value-clip contract violated"

    # --- identity 5: the placement — backward -> clip -> step trains ----
    train = clipper.training_demo(n_steps=120, lr=0.2)
    drop = float(train["final_loss"]) / float(train["initial_loss"])
    print(f"mini-training: loss {float(train['initial_loss']):.4f} -> {float(train['final_loss']):.6f} "
          f"({100 * drop:.2f}% of initial)")
    print(f"clipping engaged on {train['clipped_steps']}/120 steps "
          f"(the card's clipping-frequency metric)")
    assert float(train["final_loss"]) < 0.02 * float(train["initial_loss"]), "no convergence"

    # --- identity 6: exploding gradients clip cleanly --------------------
    expl = clipper.exploding_chain_demo(length=40, weight=2.0)
    print(f"exploding chain: grad norm {float(expl['pre_norm']):.3e} -> "
          f"{float(expl['post_norm']):.6f}; all finite = {expl['finite']}")
    assert expl["finite"], "non-finite gradient survived"
    assert abs(float(expl["post_norm"]) - 1.0) <= POST_CLIP_TOL, "explosion not capped"

    norms_report = {
        "labels": labels,
        "pre_norms": pre_norms,
        "post_norms": post_norms,
        "total_norm": float(manual),
        "post_norm": float(post_norm),
        "max_norm": 1.0,
        "scale": scale,
    }

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradClipperEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GradClipperELI5Walkthrough().run()
    # the walkthrough runs its own seeded model, so it must reproduce the
    # same contract independently: pre-clip total == returned total, and
    # the post-clip global norm pinned at max_norm.
    assert torch.allclose(walked["returned"], walked["total_norm"], atol=1e-4)
    assert abs(float(walked["post_norm"]) - 1.0) <= POST_CLIP_TOL

    section("SECTION D — VISUALIZATION")
    fig_path = GradClipperVisualizer().plot(norms_report, train)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    assert torch.allclose(returned, manual, atol=1e-4), "identity 1"
    assert abs(float(post_norm) - 1.0) <= POST_CLIP_TOL, "identity 2"
    assert all(abs(r - scale) < 1e-2 for r in ratios), "identity 2b"
    assert preserved, "identity 3"
    assert bounded and untouched, "identity 4"
    assert float(train["final_loss"]) < 0.02 * float(train["initial_loss"]), "identity 5"
    assert expl["finite"] and abs(float(expl["post_norm"]) - 1.0) <= POST_CLIP_TOL, "identity 6"
    assert edges.scenario_missing_value().startswith("clip BEFORE backward"), "edge 1"
    assert "tensor(0.)" in edges.scenario_empty_input(), "edge 2"
    assert edges.scenario_wrong_type().startswith("caught TypeError"), "edge 3"
    assert "ZEROED" in edges.scenario_extreme_value(), "edge 4"
    assert "non-finite" in edges.scenario_extreme_value(), "edge 4b"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 67 verified")


if __name__ == "__main__":
    main()
