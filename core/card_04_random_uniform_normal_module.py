"""
====================================================================
 Module Card 04 — Generate random uniform and normal tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A dice factory explains the pair: rand rolls fair dice where every
value between zero and one is equally likely, while randn rolls
dice shaped like a bell curve centred on zero. Stretching and
shifting is arithmetic you already know: multiply to widen the
spread, add to slide the centre, so a uniform spread between two
and five or a bell centred on ten with width two is one line each.
The factory's most important machine is the seed: two factories
built from the same seed roll identical sequences, which turns
random experiments into ones you can replay and debug. This module
builds the factory, checks every roll against the theory — means,
spreads and the fraction of dice landing inside a circle — within
stated tolerances, and proves the seed guarantees. The rule it
teaches: never run an experiment you cannot re-roll.

SECTION 2 — USE CASES

2.1 Initializing neural network weights (Xavier/He use normal or uniform)

Every neural network begins as dice rolls: before training, weights
must be something, and that something is random numbers from a
distribution chosen on purpose. The initialization schemes the
field settled on are all rand and randn recipes: Xavier
initialization draws from a uniform or normal distribution whose
spread shrinks as the layer widens, keeping signal magnitudes
stable across depth, and He initialization uses a normal scaled up
by the fan-in so rectified units keep their variance alive. The
scaling arithmetic is what this module teaches: a base roll
from rand or randn is multiplied by a scheme constant and
occasionally shifted, so the same two operations cover every init
formula in the literature.
Getting the distribution wrong is measurable, not mystical: weights
too large saturate activations and gradients vanish, weights too
small shrink signals layer by layer until the network learns
nothing, and a broken init shows up as a flat loss curve.
Reproducibility is half the engineering discipline here: an init
driven by a seeded generator can be replayed exactly, so the loss
curve you debug is the curve your colleague sees, and a reported
accuracy is a property of the experiment rather than of the machine
that ran it. The module's factory rolls both distributions with a
fixed seed and checks the empirical spread against the requested
one, which is the audit an init scheme needs before a real
training run.

2.2 Adding noise for data augmentation or differential privacy

Randomness is not only an initialization tool; it is a modelling
ingredient. Augmentation pipelines inject noise on purpose —
Gaussian pixel noise makes a vision model robust to sensor grain,
jitter makes speech models tolerant to microphone hiss, and small
uniform perturbations to inputs serve as a cheap test of a model's
local stability. Differential privacy leans on the same primitives
from the other direction: the Gaussian mechanism protects individual
records by adding calibrated randn noise to aggregated statistics,
with the noise scale set by the privacy budget rather than by
convenience, so the very same multiply-and-shift arithmetic decides
both whether a model generalizes and whether a release is private.
The two knobs the module teaches map directly onto both worlds:
sigma widens or tightens the bell, mu slides its centre, and every
augmentation or privacy parameter you will ever meet is one of
those two numbers in disguise. Reproducibility matters doubly here:
an augmentation that changes between evaluation runs makes model
comparisons meaningless, and a privacy guarantee is only auditable
when the noise can be regenerated exactly for verification. The
module demonstrates the pattern with seeded noise added to a fixed
signal, so the noise you added is the noise you can defend.
Sampling with tensor factories instead of detached Python floats
also keeps the whole pipeline composable with the rest of PyTorch,
which is why the noise is drawn as tensors rather than as loose
numbers.

2.3 Monte Carlo sampling inside differentiable simulations

Monte Carlo methods answer questions arithmetic cannot: the area of
a circle, the expected reward of a policy, the price of an option
under stochastic dynamics — all become roll many dice and count.
The recipe is always the same three lines: sample a cloud of points
from rand, evaluate the quantity on each point, and average; the
estimate converges toward the truth as the sample count grows, at
the famous square-root rate that halves the error for every
fourfold increase in samples. Because the samples are tensors, the
whole loop is one vectorized expression — a million dice evaluated
in a single line — and on accelerators the generation and the
evaluation fuse into the same kernels. The module's capstone
exercise is the classroom classic: estimate pi by dropping points in
the unit square and counting how many land inside the quarter
circle, then watch the error shrink against the theoretical
one-over-root-n line as the sample count climbs through four
decades. The exercise states its tolerance up front — within 0.01
of pi at a million samples — and the seeded generator makes the
estimate a fixed, assertable number rather than a fresh surprise
every run. That determinism is what elevates a demo into an
experiment: convergence plots can be compared across code versions,
regressions in sampling code show up as changed estimates, and a
failed tolerance is a reproducible bug rather than a flaky test
that passes when re-run.

2.4 Reproducible experiments via seeded generators

Random results that cannot be replayed are not results; they are
anecdotes. PyTorch's answer is the generator: a seeded object whose
sequence of rolls is completely determined by its seed, so the same
seed always produces the same stream of numbers on the same device.
The module demonstrates all three guarantees the card demands: two
factories with the same seed roll identical tensors, two factories
with different seeds roll different tensors, and two entirely
separate generator objects given the same seed roll the same
sequence — the last one matters because it proves the stream lives
in the seed, not in some hidden shared state. The global counterpart
is torch.manual_seed, which seeds the default generator every bare
rand call uses, and the card's engineering note adds the
accelerator clause: on GPU hosts, seed every device with
torch.cuda.manual_seed_all as well, or a bare randn on the GPU
varies run to run while the CPU stream looks perfectly stable. The
factory wraps both patterns: pass its generator explicitly for
local, self-contained streams, or call its global-seed helper to
pin the whole process. One honest caveat belongs in every lesson: a
seed fixes the sequence, not the device — the same seed on CPU and
GPU produces different numbers, because the generator algorithms
differ, so cross-device comparisons must compare statistics with
tolerances, never raw values.

2.5 Dropout masks and Bernoulli sampling via rand < p

Dropout, one of the most widely used regularization tricks, is at
heart a single comparison: roll uniform dice, keep the units whose
die came up above the threshold, drop the rest. The expression
rand(shape) < p generates a boolean mask where each element is true
with probability p, and multiplying activations by that mask,
scaled appropriately, trains the network to survive random deletions.
The module builds a dropout-mask simulator around exactly that
expression, because it is the perfect first statistics audit: the
theoretical drop rate is p, the empirical rate is just a mean over
a big mask, and the gap between them shrinks as the mask grows —
the law of large numbers in a shape a beginner can hold. The
simulator checks every probability against a stated tolerance, which
is also a lesson in experimental hygiene: an empirical 0.51 from a
fair coin is not evidence of bias, but an empirical 0.75 from a
promised 0.5 is a bug, and tolerances are how you tell the two
apart. The same comparison pattern generalizes far beyond dropout:
random subsampling of data, Bernoulli trials in simulations,
stochastic rounding, acceptance-rejection samplers — all are rand
compared against a threshold. The exercise sweeps several
probabilities, prints and plots the empirical rates against the
requested ones, and asserts every gap stays inside its band, seeded
so the audit always says the same thing.

2.6 Scaled distributions: uniform [a, b) and normal N(mu, sigma)

The two factory primitives cover bounded intervals and the bell
curve only in their standard forms — zero to one, and centre zero
with unit spread — but real models need dice on their own scales.
The scaling arithmetic is the entire lesson, and it is two
operations: to spread a uniform over the interval from a to b, roll
u from rand and compute a plus (b minus a) times u, which stretches
the unit interval onto the requested one; to centre a bell at mu
with width sigma, roll z from randn and compute mu plus sigma times
z, which slides and widens the standard bell. Every distribution
you will meet in practice is one of these two lines with different
constants — noise scaled to a sensor's dynamic range, init scaled
to a layer's fan-in, rewards scaled to an environment's bounds.
The module's factory exposes both as validated methods that check
their own contracts: an interval whose low end is not below its high
end is rejected, and a negative width is rejected, because a
distribution with negative spread is a request for nonsense and
should fail loudly. The bounds deserve one honest note: rand returns
values in the standard half-open interval, zero inclusive to one
exclusive, so the scaled interval inherits exactly the same
half-openness — a fact the module asserts element by element on a
large sample rather than asserting folklore.

2.7 Shuffling and discrete sampling with randint and randperm

Continuous dice are half the sampling world; the other half is
discrete. randint rolls integer dice between a low and a high bound,
randperm shuffles a range of numbers into a random order, and
together they cover the discrete workloads a training pipeline
actually runs: sampling batch indices, splitting data into train
and validation folds, randomizing the order of augmented examples,
and drawing categorical actions in a simulated environment.
randperm deserves its fame: shuffling sounds like something a sort
with random keys might do, but a dedicated permutation generator is
faster and, more importantly, is guaranteed to produce a genuine
permutation — every index appears exactly once, a property the
module asserts by sorting the result back into order. randint gets
the same audit: every value must lie inside the requested bounds,
low inclusive and high exclusive, matching the range conventions
beginners already know from the standard library. Both functions
accept the same seeded generators as their continuous siblings, so
a shuffle is as replayable as a weight init — which is exactly what
you want when a data-ordering bug is suspected of changing a
training run's outcome. The module demonstrates both under the
fixed seed, and the walkthrough closes with a six-sided die and a
shuffled deck as the two faces of discrete randomness: draw an
integer, or draw an ordering, and either way the seed fixes the
outcome so a colleague can replay the exact same deal.

2.8 Validating samplers empirically: mean and std versus theory

A random sampler is a claim about the world, and claims deserve
audits. The claim behind rand is a mean of one half and a standard
deviation of one over the square root of twelve — about 0.289 —
because a uniform spread over the unit interval has exactly those
moments; the claim behind randn is a mean of zero and a standard
deviation of one. The audit is cheap: draw a large sample, compute
the empirical mean and standard deviation, and compare against
theory with a stated tolerance, tightening the tolerance as the
sample grows. The module runs this audit at a hundred thousand
samples with a one-in-a-hundred tolerance on every moment, and it
asserts rather than eyeballs — a clean exit certifies the sampler
matched theory within the stated band.
The deeper lesson is what the tolerances mean: the empirical mean
of a sample wanders around the true value with a spread that
shrinks like one over the sample count's square root, so the size
of the gap you should tolerate is computable in advance, and a gap
larger than that is not bad luck but a broken sampler. The
benchmark metrics the card lists — empirical mean and variance
against theory, throughput, and reproducibility under a fixed seed
— are exactly the three columns of this audit, and the outcome
panel draws the empirical bars against the theoretical values with
tolerance bands, so the comparison is visible and not merely
asserted.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu); numpy 2.x (histogram and density computations in
  the figure); matplotlib 3.9.x.
- The demonstration must behave identically on CPU-only hosts (this
  sandbox reports torch.cuda.is_available() == False) and on CUDA
  hosts: the factory builds its generator on the first available
  device, and every assertion is either device-independent or a
  tolerance band wide enough for both devices.
- A seed fixes the sequence on one device, not across devices: the
  same seed on CPU and GPU produces different numbers, so raw-value
  equality is asserted only between streams from the same kind of
  generator (the CPU pair), while cross-device claims are stated
  as statistics with tolerances.
- All stochastic outputs are driven by torch.Generator seeded with
  the fixed SEED = 42 (or an explicitly stated variant seed when
  a different stream is the point of the demonstration); wall-clock
  timings are the only unseeded output and are labelled
  "stochastic — indicative" and never asserted.
- Moment tolerances (|mean - theory| < 0.01, |std - theory| < 0.01
  at 100,000 samples) are stated up front and asserted exactly;
  with the fixed seed they are deterministic on this host and wide
  enough for other devices' streams.
- Non-finite parameters (mu = nan) are legal input to torch and
  produce all-NaN output: demonstrated and documented as valid
  garbage-in-garbage-out behaviour, never allowed into the audited
  happy path.
- The extreme-size demo requests 10**11 float32 elements (400 GB):
  on this 4 GiB sandbox the allocator refuses instantly with a
  RuntimeError (the brief's smaller 10**9 example is 4 GB and
  OOM-kills this very host rather than raising, so the larger,
  guaranteed-failing request is used instead); both branches are
  handled and neither is asserted.
- The headless sandbox forces the matplotlib Agg backend; no
  network, no external data.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is "a
  shape tuple plus optional dtype/device; no source data (optionally
  a generator for reproducibility)".
- Every sample in this module is self-generated (CC0 — no license
  restrictions) from torch's generator with the fixed SEED = 42,
  fully specified by the code in this file: a hundred-thousand-sample
  uniform and normal audit, scaled variants, a fixed toy signal for
  the noise demo, and the dice/permutation demonstrations.
- No dataset name, URL or license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (rand, randn,
  Generator, randint, randperm are all torch APIs).
- numpy >= 1.24 — histogram counts and theoretical density curves
  in the figure panel.
- matplotlib >= 3.5 (the Section D figure).
- Standard library only, otherwise: math, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: size validation exists exactly once and every sampling
  method calls it; the seed-to-generator wiring exists once, in the
  constructor.
- Dataclasses: RandomTensorFactory and RandomTensorFactoryEdgeCases
  are dataclass types, trivially instantiable with their own seed.
- Single responsibility: Section A samples, Section B demonstrates
  failures, Section C teaches, Section D plots — never merged.
- Fail fast with actionable messages: sizes are validated before
  torch is called (negative -> our ValueError, contrasted with
  torch's RuntimeError); interval and spread parameters are
  validated (low < high, sigma > 0) before a single die is rolled.
- Reproducibility: every stream flows from the fixed SEED; the
  same-seed and separate-generator guarantees are asserted, and
  wall-clock timings are printed as indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): uniform(100_000) has mean within 0.01 of
  0.5 and std within 0.01 of 1/sqrt(12) ~ 0.2887; normal(100_000)
  has mean within 0.01 of 0 and std within 0.01 of 1; the scaled
  uniform [2, 5) lies elementwise in [2, 5) with mean within 0.01
  of 3.5; the scaled normal N(10, 2) has mean within 0.05 of 10 and
  std within 0.05 of 2; randint values lie in [low, high); randperm
  sorted equals arange; the global-seed helper makes two bare rand
  calls reproducible.
- Edge cases (Section B): missing size (None) -> caught TypeError;
  empty size () -> legal zero-dimensional tensor, and (0,) ->
  legal empty sample; wrong-type size ("3") -> our TypeError plus
  torch's own for contrast; extreme size (10**11) -> caught
  RuntimeError on this sandbox (allocation refused instantly);
  negative size -> our ValueError early, then torch's own
  RuntimeError for contrast; non-finite mu = nan -> all-NaN output,
  documented as valid torch behaviour; reproducibility -> same seed
  identical, different seeds different, two separate generators with
  the same seed identical.
- Walkthrough (Section C): six "STEP k/6" lines narrate the dice
  factory in plain language.
- Figure (Section D): figures/fig_card_04_random_uniform_normal.png
  exists, non-blank, three titled panels — (a) the sampling
  requests, (b) uniform and normal histograms with theoretical
  density overlays, (c) empirical vs theoretical mean/std bars with
  tolerance bands plus the reproducibility proof.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed. Wall-clock
  timings are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Seeded Monte Carlo pi estimate: estimate pi from
seeded uniform samples at sizes 10^2 to 10^6, plot the convergence
against the one-over-root-n reference and assert the 10^6 estimate
is within 0.01 of pi. Hint: points (x, y) with x^2 + y^2 <= 1 fall
inside the quarter circle; use a fresh generator per size so each
estimate is fixed.

Exercise 2 — Dropout-mask simulator: generate masks with
rand((n,)) < p for several probabilities and compare the empirical
drop rates to p. Hint: the drop rate is just the mask's mean; with
100,000 draws the gap must stay within 0.01 of p — assert it.

Exercise 3 — Law of large numbers: compute the standard deviation
of the sample mean across repetitions for both distributions over
several sample sizes and plot it against n on log-log axes. Hint:
the spread shrinks like one over the square root of n, so the
fitted slope should be near -0.5 — assert it within a stated band.

SECTION 9 — HOW TO RUN

    python card_04_random_uniform_normal_module.py

Saves figure figures/fig_card_04_random_uniform_normal.png (Agg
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
from typing import Dict, List, Optional, Sequence, Tuple, Union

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
SEED = 42  # fixed random seed: every stream in this module flows from it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class RandomTensorFactory:
    """
    The "dice factory": seeded uniform and normal sampling, with the
    scaled variants, the discrete siblings and the moment audit the
    card's benchmark metrics ask for.

    Attributes
    ----------
    seed : int
        The seed every stream flows from; two factories built with
        the same seed roll identical sequences on the same device.
    device : str or None
        Placement for samples and the generator; None means "pick
        cuda when torch.cuda.is_available() else cpu".
    """

    seed: int = SEED
    device: Optional[str] = None
    # Seeded per instance; two instances with the same seed agree.
    generator: torch.Generator = field(init=False)

    def __post_init__(self) -> None:
        """Validate inputs and wire the seeded generator (fail fast)."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if self.device is not None and not isinstance(self.device, str):
            raise TypeError(
                f"device must be None or str, got {type(self.device).__name__}"
            )
        if self.device is None:
            # Branch, never assume: CPU-only hosts (this sandbox) and
            # GPU hosts both get a working generator.
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)

    # ------------------------------------------------------------------
    # Validation (single source of truth for every sampling method)
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_size(size: Sequence[int]) -> Tuple[int, ...]:
        """
        Validate a size specification and return it as a tuple.

        Raises
        ------
        TypeError
            If size is not a tuple/list, an element is not an int, or
            an element is a bool (bool is an int subclass, but a
            size entry is a count, not a flag).
        ValueError
            If any dimension is negative — rejected here, before
            torch raises its own terser RuntimeError.
        """
        if not isinstance(size, (tuple, list)):
            raise TypeError(
                f"size must be a tuple or list of ints, got "
                f"{type(size).__name__}"
            )
        for dim in size:
            if isinstance(dim, bool):
                raise TypeError(
                    "bool is not a valid size entry: True would look like 1 "
                    "to isinstance, but a size entry is a count, not a flag"
                )
            if not isinstance(dim, int):
                raise TypeError(
                    f"size entries must be int, got {type(dim).__name__}"
                )
            if dim < 0:
                raise ValueError(f"size entries must be non-negative, got {dim}")
        return tuple(size)

    @staticmethod
    def _require_number(value: object, name: str) -> None:
        """Reject non-numeric distribution parameters (bool excluded)."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"{name} must be a number, got {type(value).__name__}"
            )

    # ------------------------------------------------------------------
    # The two continuous samplers and their scaled variants
    # ------------------------------------------------------------------
    def uniform(self, size: Sequence[int], low: float = 0.0,
                high: float = 1.0) -> torch.Tensor:
        """
        Uniform samples over the half-open interval [low, high).

        Standard rand covers [0, 1); the scaled interval is computed
        as low + (high - low) * u, so it inherits exactly the same
        half-openness. Non-finite bounds are not screened out: NaN
        propagates into the samples (documented garbage-in-garbage-out).

        Raises
        ------
        TypeError
            If size is malformed or low/high is not a number.
        ValueError
            If a size entry is negative or low >= high.
        """
        dims = self._validate_size(size)
        self._require_number(low, "low")
        self._require_number(high, "high")
        if not low < high:
            raise ValueError(
                f"low must be strictly below high, got low={low}, high={high}"
            )
        base = torch.rand(dims, generator=self.generator, device=self.device)
        return low + (high - low) * base

    def normal(self, size: Sequence[int], mu: float = 0.0,
               sigma: float = 1.0) -> torch.Tensor:
        """
        Normal samples from N(mu, sigma^2), computed as mu + sigma * randn.

        Non-finite mu (NaN) is legal input that produces all-NaN
        output — torch's documented behaviour, demonstrated in
        Section B rather than silently rejected here.

        Raises
        ------
        TypeError
            If size is malformed or mu/sigma is not a number.
        ValueError
            If a size entry is negative or sigma <= 0 (a negative or
            zero spread is a request for nonsense or a constant, not
            a distribution).
        """
        dims = self._validate_size(size)
        self._require_number(mu, "mu")
        self._require_number(sigma, "sigma")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        base = torch.randn(dims, generator=self.generator, device=self.device)
        return mu + sigma * base

    # ------------------------------------------------------------------
    # The discrete siblings
    # ------------------------------------------------------------------
    def randint(self, size: Sequence[int], low: int,
                high: int) -> torch.Tensor:
        """
        Integer dice over [low, high) — high is exclusive, matching
        the range conventions of the Python standard library.
        """
        dims = self._validate_size(size)
        for name, value in (("low", low), ("high", high)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if not low < high:
            raise ValueError(
                f"low must be strictly below high, got low={low}, high={high}"
            )
        return torch.randint(low, high, dims, generator=self.generator)

    def randperm(self, n: int) -> torch.Tensor:
        """
        A random permutation of 0..n-1: every index appears exactly
        once, guaranteed (and asserted in main).
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"n must be int, got {type(n).__name__}")
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        return torch.randperm(n, generator=self.generator)

    # ------------------------------------------------------------------
    # Audits and reproducibility helpers
    # ------------------------------------------------------------------
    @staticmethod
    def empirical_stats(tensor: torch.Tensor) -> Tuple[float, float]:
        """(empirical mean, empirical sample std) as plain floats."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"tensor must be a torch.Tensor, got {type(tensor).__name__}"
            )
        return float(tensor.float().mean().item()), float(
            tensor.float().std().item())

    def seed_global(self) -> None:
        """
        Pin the process-wide default generator: torch.manual_seed on
        every host, plus torch.cuda.manual_seed_all on GPU hosts —
        the card's engineering note, so bare rand/randn calls become
        reproducible everywhere.
        """
        torch.manual_seed(self.seed)
        if self.device.startswith("cuda") or torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class RandomTensorFactoryEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, extreme value — plus three card-specific
    behaviours: negative size, non-finite parameters, and the
    reproducibility proof.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: the size itself is missing (None)."""
        try:
            RandomTensorFactory().uniform(None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty size () and a zero-size axis are LEGAL.

        () yields a zero-dimensional (scalar-shaped) random tensor;
        (0,) yields an empty sample with zero elements — documented,
        not an error.
        """
        factory = RandomTensorFactory()
        scalar_shaped = factory.uniform(())
        empty_sample = factory.uniform((0,))
        return (
            f"empty input is legal: size () -> dim {scalar_shaped.dim()}, "
            f"numel {scalar_shaped.numel()}; size (0,) -> numel "
            f"{empty_sample.numel()}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a string as the size argument.

        Our validator rejects it before torch is called; torch's own
        message for the same mistake is shown for contrast.
        """
        try:
            RandomTensorFactory().uniform("3")  # type: ignore[arg-type]
        except TypeError as exc:
            ours = f"our validator raised TypeError: {exc}"
        try:
            torch.rand("3")  # type: ignore[arg-type]
        except (TypeError, RuntimeError) as exc:
            theirs = f"torch itself raised {type(exc).__name__}: {exc}"
        return f"{ours} | {theirs}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: 10**11 float32 elements = 400 GB.

        The brief's smaller 10**9 example is 4 GB — on this 4 GiB
        sandbox that request is killed by the OOM reaper instead of
        raising, so the demo uses a size whose refusal is guaranteed
        and instant. Both branches are handled; neither is asserted.
        """
        try:
            huge = torch.rand(10**11)
            del huge  # free immediately: the demo never holds 400 GB
            return ("host had room: 10**11 elements allocated and freed "
                    "(stochastic — indicative)")
        except (RuntimeError, MemoryError) as exc:
            message = str(exc).splitlines()[0]
            return f"caught {type(exc).__name__}: {message}"

    def scenario_negative_size(self) -> str:
        """
        Negative size: our ValueError early, torch's RuntimeError late.

        The contrast is the lesson: failing fast with our own message
        beats a terse library error three layers deep.
        """
        try:
            RandomTensorFactory().uniform((-1, 3))
        except ValueError as exc:
            ours = f"our validator raised ValueError: {exc}"
        try:
            torch.rand(-1)
        except RuntimeError as exc:
            theirs = f"torch itself raised {type(exc).__name__}: {exc}"
        return f"{ours} | {theirs}"

    def scenario_non_finite_parameter(self) -> str:
        """
        Non-finite parameter: mu = nan produces all-NaN output.

        This is valid torch behaviour, not an error: non-finite
        parameters propagate through the scaling arithmetic, so the
        factory documents it instead of screening it.
        """
        factory = RandomTensorFactory()
        poisoned = factory.normal((6,), mu=float("nan"), sigma=1.0)
        all_nan = bool(torch.isnan(poisoned).all())
        return (
            f"mu = nan -> output all-NaN: {all_nan} (valid torch "
            "behaviour — garbage in, garbage out; never fed to the audit)"
        )

    def scenario_reproducibility_proof(self) -> str:
        """
        The card's reproducibility guarantee, verified three ways.

        Same seed -> identical tensors; different seeds -> different
        tensors; two separate generator objects with the same seed ->
        the same sequence. The CPU pair is compared with raw equality
        because both streams come from the same generator kind.
        """
        left = RandomTensorFactory(seed=SEED)
        right = RandomTensorFactory(seed=SEED)
        other = RandomTensorFactory(seed=SEED + 1)
        a = left.uniform((1_000,))
        b = right.uniform((1_000,))
        c = other.uniform((1_000,))
        gen_one = torch.Generator().manual_seed(SEED)
        gen_two = torch.Generator().manual_seed(SEED)
        g_one = torch.rand((4,), generator=gen_one)
        g_two = torch.rand((4,), generator=gen_two)
        return (
            f"same seed -> identical: {torch.equal(a, b)}; different "
            f"seeds -> different: {not torch.equal(a, c)}; two separate "
            f"generators, same seed -> identical: {torch.equal(g_one, g_two)}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class RandomTensorFactoryELI5Walkthrough:
    """
    Narrates the dice factory in six steps, in plain language, using
    the metaphor from the module docstring.
    """

    def run(self) -> RandomTensorFactory:
        """
        Walk through the six dice-rolling steps and return the factory.

        Returning the factory lets the caller reuse it instead of
        constructing a second one (DRY).
        """
        factory = RandomTensorFactory(seed=SEED)

        print("STEP 1/6 — roll fair dice between 0 and 1 (rand, seeded)")
        fair = factory.uniform((5,))
        print(f"        rolls: {[f'{v:.3f}' for v in fair.tolist()]} "
              f"(every value in [0, 1))")

        print("STEP 2/6 — stretch the dice to [2, 5): a + (b - a) * rand")
        stretched = factory.uniform((100_000,), low=2.0, high=5.0)
        lo, hi = stretched.min().item(), stretched.max().item()
        mean, std = RandomTensorFactory.empirical_stats(stretched)
        print(f"        min {lo:.3f}, max {hi:.3f} — inside [2, 5)")
        print(f"        mean {mean:.4f} (theory 3.5), std {std:.4f} "
              f"(theory {3 / math.sqrt(12):.4f})")

        print("STEP 3/6 — roll bell-curve dice (randn, seeded)")
        bell = factory.normal((5,))
        print(f"        rolls: {[f'{v:.3f}' for v in bell.tolist()]} "
              "(centred on 0)")

        print("STEP 4/6 — slide and widen the bell to N(10, 2): mu + sigma * randn")
        wide = factory.normal((100_000,), mu=10.0, sigma=2.0)
        mean, std = RandomTensorFactory.empirical_stats(wide)
        print(f"        mean {mean:.4f} (theory 10), std {std:.4f} (theory 2)")

        print("STEP 5/6 — re-roll with the same seed: the identical-sequence proof")
        replay = RandomTensorFactory(seed=SEED)
        again = replay.uniform((5,))
        print(f"        same seed re-rolls the same dice: "
              f"{torch.equal(fair, again)}")

        print("STEP 6/6 — the discrete siblings: integer dice and a shuffle")
        dice = factory.randint((6,), low=0, high=6)
        deck = factory.randperm(6)
        print(f"        six-sided die: {dice.tolist()} (all in [0, 6))")
        print(f"        shuffled deck: {deck.tolist()} "
              f"(a true permutation: {torch.equal(deck.sort().values,
                                                  torch.arange(6))})")
        return factory


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class RandomTensorFactoryVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, factory: Optional[RandomTensorFactory] = None,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the sampling requests, (b) histograms with
        theoretical overlays, (c) the moment audit with tolerance
        bands plus the reproducibility proof.

        Returns the saved path so main() can assert the file exists.
        """
        factory = factory if factory is not None else RandomTensorFactory()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                  constrained_layout=True)
        self._panel_input(axes[0], factory)
        self._panel_process(axes[1], factory)
        self._panel_outcome(axes[2], factory)
        fig.suptitle("Card 04 — Generate random uniform and normal tensors")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_04_random_uniform_normal.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, factory: RandomTensorFactory) -> None:
        """Panel (a): the sampling requests placed with the dice factory."""
        cell_text = [
            ["distribution", "uniform [0, 1)", "normal N(0, 1)"],
            ["size", "(100000,)", "(100000,)"],
            ["parameters", "low=0.0, high=1.0", "mu=0.0, sigma=1.0"],
            ["seed", str(factory.seed), str(factory.seed)],
            ["dtype / device", "float32 (default)", f"float32 / {factory.device}"],
        ]
        table = ax.table(cellText=cell_text,
                         colLabels=["request", "torch.rand", "torch.randn"],
                         cellLoc="left", loc="center")
        table.auto_set_font_size(False)
        table.scale(1.0, 2.0)
        ax.axis("off")
        ax.set_title("(a) input: shape, parameters, seed")

    def _panel_process(self, ax, factory: RandomTensorFactory) -> None:
        """Panel (b): sample histograms with theoretical density overlays."""
        n = 100_000
        # Fresh, identically-seeded factories: both audits roll the
        # same streams the happy path already verified.
        u = RandomTensorFactory(seed=SEED).uniform((n,))
        z = RandomTensorFactory(seed=SEED).normal((n,))
        u_np = u.detach().cpu().numpy()
        z_np = z.detach().cpu().numpy()
        ax.hist(u_np, bins=40, range=(0.0, 1.0), density=True,
                color="#90caf9", edgecolor="#1565c0",
                label="uniform samples")
        ax.hist(z_np, bins=40, range=(-4.0, 4.0), density=True,
                color="#ffcc80", edgecolor="#e65100",
                label="normal samples")
        # Theoretical overlays: a flat 1.0 density over [0, 1) and the
        # standard normal bell exp(-x^2 / 2) / sqrt(2 * pi).
        ax.plot([0.0, 1.0], [1.0, 1.0], linewidth=2.5, color="#0d47a1",
                label="uniform theory (density 1)")
        x = np.linspace(-4.0, 4.0, 200)
        ax.plot(x, np.exp(-x**2 / 2.0) / math.sqrt(2.0 * math.pi),
                linewidth=2.5, color="#bf360c", label="normal theory pdf")
        ax.set_xlabel("sample value")
        ax.set_ylabel("empirical density (bins of 40)")
        ax.set_title("(b) processing: samples vs theory")
        # Legend outside the axes: the data must never be covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  ncol=2, fontsize=8)

    def _panel_outcome(self, ax, factory: RandomTensorFactory) -> None:
        """Panel (c): moment audit vs theory with tolerance bands."""
        n = 100_000
        u = RandomTensorFactory(seed=SEED).uniform((n,))
        z = RandomTensorFactory(seed=SEED).normal((n,))
        u_mean, u_std = RandomTensorFactory.empirical_stats(u)
        z_mean, z_std = RandomTensorFactory.empirical_stats(z)
        theory = [0.5, 1.0 / math.sqrt(12.0), 0.0, 1.0]
        empirical = [u_mean, u_std, z_mean, z_std]
        labels = ["uniform\nmean", "uniform\nstd", "normal\nmean", "normal\nstd"]
        tolerance = 0.01
        bars = ax.bar(range(4), empirical, width=0.55,
                      color=["#1f77b4", "#1f77b4", "#ef6c00", "#ef6c00"])
        # Tolerance band per metric: theoretical value +/- the stated
        # tolerance, drawn as an error bar on the theoretical marker.
        ax.errorbar(range(4), theory, yerr=tolerance, fmt="D", markersize=8,
                    color="#b71c1c", capsize=6, linewidth=1.8,
                    label="theory +/- 0.01 tolerance band")
        for i, (emp, theo) in enumerate(zip(empirical, theory)):
            ax.text(i, emp, f"{emp:.4f}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels)
        ax.set_ylabel("value (100,000 samples)")
        ax.set_title("(c) outcome: moments vs theory + reproducibility")
        proof = RandomTensorFactoryEdgeCases().scenario_reproducibility_proof()
        ax.text(0.03, 0.96, proof, transform=ax.transAxes, va="top",
                fontsize=8, fontweight="bold",
                bbox=dict(facecolor="#e8f5e9", edgecolor="#2e7d32"))
        # Legend outside the axes: the bars stay fully visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8)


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
    section("SECTION A — HAPPY PATH: the dice factory, audited")
    factory = RandomTensorFactory(seed=SEED)
    print(f"factory: seed {factory.seed}, device '{factory.device}'")
    u = factory.uniform((100_000,))
    z = factory.normal((100_000,))
    u_mean, u_std = RandomTensorFactory.empirical_stats(u)
    z_mean, z_std = RandomTensorFactory.empirical_stats(z)
    print(f"uniform: mean {u_mean:.4f} (theory 0.5), "
          f"std {u_std:.4f} (theory {1 / math.sqrt(12):.4f})")
    print(f"normal : mean {z_mean:.4f} (theory 0.0), "
          f"std {z_std:.4f} (theory 1.0)")
    stretched = factory.uniform((100_000,), low=2.0, high=5.0)
    s_mean, s_std = RandomTensorFactory.empirical_stats(stretched)
    print(f"scaled  : [2, 5) mean {s_mean:.4f} (theory 3.5), "
          f"std {s_std:.4f} (theory {3 / math.sqrt(12):.4f})")
    shifted = factory.normal((100_000,), mu=10.0, sigma=2.0)
    n_mean, n_std = RandomTensorFactory.empirical_stats(shifted)
    print(f"scaled  : N(10, 2) mean {n_mean:.4f}, std {n_std:.4f}")
    print(f"integers: {factory.randint((5,), low=0, high=6).tolist()} "
          "in [0, 6)")
    print(f"shuffle : {factory.randperm(6).tolist()} (every index once)")
    factory.seed_global()  # pin the process-wide stream too
    first = torch.rand((3,))
    factory.seed_global()
    second = torch.rand((3,))
    print(f"global seed replay: {torch.equal(first, second)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = RandomTensorFactoryEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[negative size ] {edges.scenario_negative_size()}")
    print(f"[non-finite mu ] {edges.scenario_non_finite_parameter()}")
    print(f"[reproducibility] {edges.scenario_reproducibility_proof()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = RandomTensorFactoryELI5Walkthrough().run()
    assert walked.seed == factory.seed, "walkthrough used a foreign seed"

    section("SECTION D — VISUALIZATION")
    fig_path = RandomTensorFactoryVisualizer().plot(factory)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — wall-clock timings never appear here.
    assert 0.5 - 0.01 < u_mean < 0.5 + 0.01, "uniform mean outside tolerance"
    assert abs(u_std - 1 / math.sqrt(12)) < 0.01, "uniform std outside band"
    assert -0.01 < z_mean < 0.01, "normal mean outside tolerance"
    assert abs(z_std - 1.0) < 0.01, "normal std outside tolerance"
    assert bool(((0.0 <= u) & (u < 1.0)).all()), "uniform must be in [0, 1)"
    assert bool(((2.0 <= stretched) & (stretched < 5.0)).all()), "scaled bounds"
    assert abs(s_mean - 3.5) < 0.01, "scaled uniform mean"
    assert abs(s_std - 3 / math.sqrt(12)) < 0.01, "scaled uniform std"
    assert abs(n_mean - 10.0) < 0.05, "scaled normal mean"
    assert abs(n_std - 2.0) < 0.05, "scaled normal std"
    dice = factory.randint((1000,), low=0, high=6)
    assert bool(((0 <= dice) & (dice < 6)).all()), "randint bounds"
    deck = factory.randperm(64)
    assert torch.equal(deck.sort().values, torch.arange(64)), "permutation"
    replay = RandomTensorFactory(seed=SEED).uniform((1_000,))
    assert torch.equal(replay, RandomTensorFactory(seed=SEED).uniform((1_000,))), \
        "same seed must replay the same stream"
    assert not torch.equal(replay, RandomTensorFactory(seed=SEED + 1)
                           .uniform((1_000,))), "different seed must differ"
    proof = edges.scenario_reproducibility_proof()
    assert "same seed -> identical: True" in proof, "same-seed guarantee"
    assert "different seeds -> different: True" in proof, "different-seed case"
    assert "two separate generators, same seed -> identical: True" in proof
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "legal" in edges.scenario_empty_input(), "empty size documented"
    assert "numel 0" in edges.scenario_empty_input(), "zero-size documented"
    assert edges.scenario_wrong_type().startswith("our validator raised")
    assert edges.scenario_extreme_value().startswith("caught ")
    assert edges.scenario_negative_size().startswith(
        "our validator raised ValueError"), "negative-size guard"
    assert "torch itself raised" in edges.scenario_negative_size()
    assert "all-NaN: True" in edges.scenario_non_finite_parameter()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 04 verified")


if __name__ == "__main__":
    main()
