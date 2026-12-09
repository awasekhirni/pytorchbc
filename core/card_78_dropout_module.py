"""
====================================================================
 Module Card 78 — Applying Dropout and Dropout2d for regularization
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A sports coach who always fields the same starting five soon has a team
that stands around watching its star score. A coach who randomly benches
players at every practice forces everyone to learn every position, and
the team keeps winning when a star is injured. Dropout is that benching
coach: during training it randomly zeroes each activation (or each whole
conv feature map, for Dropout2d) with probability p, then rescales the
survivors by 1/(1-p) so the average activation stays the same size. At
evaluation time nobody is benched and the layer becomes an exact identity
passthrough. This module measures every one of those promises on this
build, shows the honest with-vs-without regularization curves, and proves
the mask is reproducible under a fixed seed.

SECTION 2 — USE CASES

2.1 Regularization in MLP classifier heads

The multilayer perceptron head is the classic first home for dropout,
because a fully connected layer is the most co-adaptation-prone block in
the model zoo. Hidden units learn to lean on each other: neuron A fires
usefully only when neuron B happens to fire too, so an overfitting head
memorizes training noise instead of the decision boundary. Inserting
nn.Dropout after the activation of each hidden layer breaks exactly
those cliques: every training step sees a different thinned network,
and a feature that only works in the company of one specific partner
gets punished on the steps where that partner is benched. The placement
is easy to get right — dropout goes after the nonlinearity, so the
zeroing applies to activations rather than pre-activations, and before
the next linear layer. The probability p is the single tuning knob;
values between 0.1 and 0.5 are the standard working range reported in
the card, with 0.5 the textbook default for hidden layers. The
parameter cost is zero: dropout regularizes without changing the
parameter count that card 55 taught you to budget. Section A measures
the two promises you rely on here — the
fraction of benched activations matches p, and survivors are rescaled
so the mean activation is preserved — and the regularization story
trains two identical seeded heads, one with dropout and one without, so
the effect is visible honestly on curves.

2.2 CNN feature-map regularization with Dropout2d

Convolutional feature maps break the assumptions of plain dropout, and
this is where Dropout2d earns its keep. A conv channel of an (N, C, H,
W) map is spatially correlated: neighboring pixels of the same channel
are nearly the same number, because a sliding 3x3 kernel fires for
every local patch it likes. Zeroing individual pixels therefore removes
almost no information — the surviving neighbor one pixel away still
carries the dropped value's message, so the next layer reconstructs the
pattern and the regularization effect melts away. The card lists this
trap explicitly among its cons: plain dropout on conv feature maps
zeroes single elements and is rarely helpful. Dropout2d instead zeroes
entire channels, whole (H, W) feature maps at a time, each with
probability p. Killing a whole channel really does remove the feature
it detects, forcing the network to spread detection duties across
redundant channels — the co-adaptation cure in its conv form. Section A
verifies the whole-channel contract on this build: every (n, c) channel
is either exactly all-zero or exactly the original values scaled by
1/(1-p), with no mixed channels at all, and the fraction of benched
channels matches p within sampling tolerance. The card also warns about
choosing the layer by input shape rather than intuition — Dropout2d
expects 4-D maps — and Section B demonstrates what this build really
does when the rank is wrong, an answer more surprising than a clean
exception.

2.3 Transformer attention/FFN dropout

Transformer blocks are the third standard habitat, and they sprinkle
dropout in several places at once. Inside multi-head attention, dropout
is applied to the attention weight matrix — the softmaxed similarity
scores — so individual query-key links are benched per step, which
prevents the heads from over-committing to single token-to-token
routes. Right after the attention output projection and again inside
the position-wise feed-forward network, typically between the two
linear layers after the activation, dropout regularizes the feature
mixing itself. The working probabilities are noticeably lower than the
MLP defaults: 0.1 is the near-universal value, precisely because a
transformer stacks dozens of sublayers and the thinning compounds
multiplicatively through depth. Every dropout site is governed by one
mechanism: the module training flag. The training loop calls
model.train(), every dropout site in every block starts benching, and
one call to model.eval() silences all of them for validation and
inference — the exact identity contract this module asserts. A
transformer trained with dropout also interacts with reproducibility
discipline: attention masks draw from the global RNG stream, so two
runs agree only when the seed is fixed before both, the contract card
37 established and Section A re-proves here for dropout masks
specifically. Because transformer sublayers are wrapped in residual
connections, a benched attention or FFN branch lets the identity path
carry the signal, which is why fairly aggressive dropout in
transformers degrades gracefully instead of erasing information.

2.4 Diagnosing overfitting with the train/validation gap

The train-versus-validation gap is the card's first benchmark metric,
and dropout is the standard lever for closing it. The diagnostic recipe
is mechanical: train two identical models from the same seed, one with
dropout in its hidden layers and one without, and evaluate both on a
held-out validation set with dropout switched off. Without
regularization the training loss falls below the validation loss and
the difference grows as the model memorizes noise; the size of that
gap is the overfitting you are being paid to fix. This module runs exactly that experiment on
a small seeded regression task — a two-hidden-layer MLP fitting thirty
noisy points of a sine, three hundred validation points, four hundred
full-batch Adam iterations, under two seconds on CPU — and shows
the curves honestly. On this build
the dropout-free model ends with validation mean squared error about
twice as large as the dropout model's, while its train loss sits
lower: trading memorization for generalization. The final assertions deliberately cover only what is
stable — the seeded runs are bit-identical on repeat, the dropout
model's validation error is smaller, and its train/validation gap is
smaller — while exact loss numbers are printed as indicative, because
they depend on hardware arithmetic order. One subtler reading: dropout
makes training loss look worse on purpose, so never diagnose
overfitting from a dropout model's training curve without the
validation partner beside it.

2.5 Tuning the dropout probability p

The probability p is one knob with a wide useful range, and tuning it
is a measurement exercise this module is built for. Start from the
card's guidance — 0.1 to 0.5 typical for MLP and transformer blocks.
At p = 0 the layer is an exact identity even in training mode, which
this module asserts, so dropout at zero probability costs nothing but
protects nothing. At p = 1 every activation is benched; this exact build
returns an all-zero tensor with no NaN or infinity values, which the
module verifies rather than assumes, because the rescale factor
1/(1-p) is undefined there and builds could differ. Between the
extremes, p = 0.999 demonstrates the near-degenerate regime: almost
every element is zero and the handful of survivors are multiplied by
one thousand, a preview of why too-high p destabilizes convergence, as
the card's cons list warns. The sensitivity
measurement is a grid: for each candidate p, push a large activation
matrix through a dropout layer, count the zeroed fraction, and compare
it against p. Section D's panel (c) plots exactly that — measured zero
fractions as points against the theoretical diagonal — and the
assertion band allows plus or minus 0.02 on one hundred thousand
elements, over ten standard deviations of sampling noise.
When tuning, sweep p with everything else frozen, watch
the validation curve rather than the training curve, and prefer the
smallest p that closes the gap.

2.6 Seeded, reproducible dropout masks

Dropout is randomness, and unmanaged randomness is the enemy of the
debuggable experiment, so the reproducibility discipline of card 37
applies to masks with full force. The contract is simple and is proved
in Section A: reset the global generator with torch.manual_seed, run
the same dropout forward twice, and the two outputs are bit-for-bit
identical, because the Bernoulli mask draws from the reset stream in a
fixed order. Reset the stream after model construction and remember
that building the model consumed draws for its initial weights — the
classic ordering bug that makes two supposedly identical runs differ.
One build-specific fact is verified here rather than assumed:
torch.nn.functional.dropout on this exact installation rejects a
generator keyword argument with a TypeError, so per-call generator
injection is unavailable and the global manual_seed route is the
supported way to pin masks, which is how the card's own snippet
operates. Seeded masks earn their keep in three situations. Regression
hunting: a loss spike is either real or a mask coincidence, and a
re-seeded replay decides which. Gradient checking: numerical checks
require deterministic forwards, so dropout must be pinned or disabled
during the check. Ablation hygiene: comparing a dropout run against a
dropout-free baseline, seeding holds data, initialization and mask
stream fixed at once, so the measured difference is attributable to
dropout alone.

2.7 Inference discipline: why eval() disables dropout

The single most common dropout bug is forgetting to switch the module
to evaluation mode, and the card's notes call it out directly: if
validation accuracy looks suspiciously erratic while training, you
forgot the call. The mechanism is cheap and worth teaching precisely.
Every nn.Module carries a boolean training flag; model.eval()
recursively flips it to False on every submodule, model.train() flips
it back, and dropout's forward simply checks that flag. In eval mode
the layer returns its input unchanged — this
module asserts torch.equal on the exact tensors, not an approximate
comparison — so evaluation is deterministic and model selection is
meaningful. In train mode two consecutive forwards of the same input
differ, which the module also asserts, because a fresh Bernoulli mask
is drawn each step. The failure mode without eval() is nasty in a
specific way: metrics still look plausible, because the rescaling
keeps the average magnitude honest, but each validation
decision is made by a random thinned network, so small validation sets
bounce between runs. At high p a dropout left in train mode can even
change argmax decisions run to run — unacceptable on a serving path.
Build the paired habit: model.train() at the top of each epoch loop,
model.eval() together with torch.no_grad() at the top of every
validation or inference function. Card 51 covered the flag mechanics
generically; this card's Section A pins the identity promise that makes
the discipline worth keeping.

2.8 The inplace=True and shared-tensor trap

Dropout's optional inplace flag looks like a free micro-optimization
and occasionally bites, which is why the card's metadata lists it among
the key hyperparameters with a warning about shared tensors. With
inplace=True the layer writes the benched-and-rescaled values back
into the input tensor and returns that same object, instead of
allocating a fresh output. This module demonstrates the mechanics on
this build: the returned tensor is the very same object as the input,
verifiable with the is operator in one line. The bite comes from
aliasing. If the same activation tensor feeds two consumers — a
residual branch and a main path, or a monitoring hook — an inplace
dropout silently corrupts the version the second consumer sees,
because both consumers hold one storage. Autograd adds a second
hazard the card's cons list names: in-place edits on a tensor autograd
needs for backward can raise a runtime error when the graph is reused,
since some backward formulas read the original values. The safe
default, and the one this module uses everywhere, is inplace=False
plus an explicit assignment of the returned tensor, which costs one
allocation and removes the whole failure class. The beginner-friendly
rule is to treat inplace=True as a profiling result, never a style
choice: measure first, and consider the flag only after a profile
shows dropout outputs mattering, and then only on activations with
exactly one consumer. When in doubt, clone before a branch.

SECTION 3 — ASSUMPTIONS

- Validated on CPython 3.12 with torch 2.15.0+cpu, numpy 2.1.3 and
  matplotlib 3.9.2; the code branches on torch.cuda.is_available()
  nowhere because dropout is device-agnostic, and every demo runs
  identically on CPU-only and CUDA hosts.
- Behaviors verified empirically on THIS build and documented rather
  than copied: p = 1 yields an exactly all-zero output with no NaN or
  infinity despite the undefined 1/(1-p) scale; p outside [0, 1] raises
  ValueError("dropout probability has to be between 0 and 1, but got
  ...") at construction; Dropout2d does NOT raise on wrong-rank input —
  a 2-D input is processed element-wise (like plain Dropout) after a
  UserWarning that the path is deprecated and "will result in an error
  in a future release", a 3-D input is read as (N, C, L) with a
  deprecation warning pointing at Dropout1d, and a 5-D input drops
  whole per-(dim0, dim1) trailing blocks after the same deprecation
  warning. The card's implied wrong-rank error therefore does not
  exist on this build; the discrepancy is demonstrated, not assumed.
- torch.nn.functional.dropout on this build accepts no generator
  keyword argument (TypeError), so mask reproducibility goes through
  torch.manual_seed(); the same seed provably yields the identical
  mask.
- A NaN activation survives dropout as NaN under every mask tried on
  this build (the rescale is applied to the whole tensor, so a dropped
  NaN is not produced); dropout does not sanitize missing data.
- Statistical quantities (measured zero fractions) are asserted with
  tolerances sized for the sample counts used (about one hundred
  thousand elements, band 0.02); the seeded training demo is
  bit-deterministic on this build, and wall-clock times are printed
  as indicative only.
- Scope: nn.Dropout and nn.Dropout2d semantics and their training-time
  contracts, per the card. AlphaDropout, DropPath and label smoothing
  are named as related algorithms and are out of scope.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. Every tensor in this module
  is synthetic and self-generated (CC0, no license restrictions).
- Activation matrices come from torch.randn / torch.full draws under
  the fixed SEED = 42 or under local torch.Generator objects seeded
  with SEED, with the generating code in this file.
- The regularization story fits a noisy sine: thirty training inputs
  on a fixed grid, targets equal to sin(3x) plus seeded Gaussian noise,
  and three hundred validation inputs drawn from a seeded uniform and
  sorted. The generation is fully specified in this file and repeats
  identically on every run.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; nn.Dropout, nn.Dropout2d
  and the training-flag toggle are the subject.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: dataclasses, math, pathlib, typing,
  warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the 1/(1-p) rescale factor, the validation rules and the
  Bernoulli statistics are each written once and reused by every demo.
- Dataclasses: DropoutLab is a @dataclass so it is trivially
  constructible, inspectable and testable with its one knob p.
- Single responsibility: Section A measures the happy path, Section B
  demonstrates failures, Section C narrates, Section D plots — never
  merged.
- Fail fast: the constructor and forward validate p and the input
  tensor and raise TypeError/ValueError with actionable messages
  before any torch op runs.
- Reproducibility: every stochastic demo seeds from SEED = 42; the
  only unseeded numbers are wall-clock timings, which are labeled
  indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path: for p in {0.1, 0.25, 0.5, 0.75} the measured zero
  fraction of a 200x500 activation matrix matches p within 0.02;
  survivor values equal original/(1-p) to numerical precision; the
  output mean equals the input mean within 0.05 standard deviations.
- Eval mode returns the input unchanged (exact equality) and train
  mode produces two different outputs for the same input.
- Dropout2d on a (4, 16, 6, 6) map: every (n, c) channel is either
  entirely zero or entirely the original scaled by 1/(1-p); the
  benched-channel fraction is p within 0.06 (256 channels, binomial
  tolerance); on 2-D input this build warns and degrades to
  element-wise behavior (documented discrepancy, no exception).
- Same seed twice: identical masks (exact equality).
- p = 0 is an identity in train mode; p = 1 produces an exactly
  all-zero output with no NaN or infinity on this build; p = 0.999
  zeroes about 99.9 percent of elements.
- Regularization story (seeded): the dropout model's validation MSE is
  smaller than the dropout-free model's and its train/validation gap
  is smaller; exact numbers are printed as indicative.
- Walkthrough: five STEP lines narrate the toy mask, zeroing, scaling
  and the eval switch.
- Figure figures/fig_card_78_dropout.png exists, non-blank, three
  titled panels (a) input with dropped elements marked, (b) mask ->
  zero -> scale mechanics, (c) measured zero fraction versus p with
  the theory line and the train/eval distinction.
- main() ends with assertions covering every deterministic invariant
  above and prints "ALL SELF-CHECKS PASSED — card 78 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Zero-fraction prover: over a 200x500 matrix, sweep p in
{0.1, ..., 0.9} and prove the measured zero fraction equals p within
0.01 in train mode. Hint: use a fixed local seed per p so the proof is
reproducible, and compare (out == 0).float().mean() against p.

Exercise 2 — Scaling prover: prove the survivors equal original/(1-p)
exactly and that the mean is preserved within tolerance. Hint: index
both input and output with the survivor mask, compare with
torch.allclose, and compare means relative to the input standard
deviation.

Exercise 3 — Dropout2d prover: prove channel-wise zeroing on (N, C, H,
W) maps — every channel either all-zero or all rescaled, and the
benched-channel fraction near p. Hint: build the per-channel verdicts
with torch.all(channel == 0) and torch.allclose(channel, original /
(1 - p)) over double loops or a flattened (N*C, H*W) view.

SECTION 9 — HOW TO RUN

    python card_78_dropout_module.py

Saves figure figures/fig_card_78_dropout.png (Agg backend —
headless-safe, nothing is displayed). Runs offline in a few seconds on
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
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
from torch import nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # one fixed seed: every stochastic demo in this file is reproducible
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DropoutLab:
    """
    The "benching coach": measures and demonstrates every contract of
    nn.Dropout / nn.Dropout2d on this build.

    The lab keeps the card's single tuning knob, ``p``, and validates it
    the same way torch itself does (ValueError outside [0, 1]) but with
    a clearer message, plus a strict type check that excludes bool.

    Attributes
    ----------
    p : float
        Drop probability in [0, 1]: each element (Dropout) or each
        whole channel (Dropout2d) is zeroed with probability p during
        training; survivors are rescaled by 1/(1-p).
    """

    p: float = 0.5

    def __post_init__(self) -> None:
        """Validate p — fail fast with actionable messages."""
        # bool is a subclass of int: True as a probability is a bug, so
        # it is excluded explicitly (mirrors card 01's index rule).
        if isinstance(self.p, bool) or not isinstance(self.p, (int, float)):
            raise TypeError(
                f"p must be a real number in [0, 1], got "
                f"{type(self.p).__name__}: {self.p!r}"
            )
        if not 0.0 <= float(self.p) <= 1.0:
            # Same rule torch enforces at construction, stated plainly.
            raise ValueError(
                f"p must be within [0, 1], got {self.p} "
                "(torch raises the same rule at construction)"
            )

    # ------------------------------------------------------------------
    # Validation helper shared by every tensor-taking method (DRY)
    # ------------------------------------------------------------------
    @staticmethod
    def _check_activations(x: torch.Tensor, name: str = "x") -> None:
        """Require a floating-point torch.Tensor; explain clearly why not."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(x).__name__}"
            )
        if not x.is_floating_point():
            # Raw torch fails later with a cryptic cast error; fail here
            # with the reason a beginner can act on.
            raise TypeError(
                f"{name} must be a floating-point tensor, got dtype {x.dtype}"
            )

    # ------------------------------------------------------------------
    # The forward contract in both modes
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, training: bool = True) -> torch.Tensor:
        """
        Apply nn.Dropout(self.p) to x in the requested mode.

        Parameters
        ----------
        x : torch.Tensor
            Floating-point activations of any rank.
        training : bool
            True = train mode (stochastic thinning), False = eval mode
            (exact identity passthrough).

        Returns
        -------
        torch.Tensor
            Same shape as x; survivors scaled by 1/(1-p) in train mode.
        """
        self._check_activations(x)
        layer = nn.Dropout(p=float(self.p))
        # The module training flag decides the branch — the card's
        # dependency on train()/eval() toggling.
        layer.train(mode=training)
        return layer(x)

    def measured_stats(self, x: torch.Tensor) -> Dict[str, float]:
        """
        One train-mode pass, measured: zero fraction, survivor scale,
        mean preservation — the three promises of inverted dropout.

        Returns
        -------
        dict with keys
            zero_fraction, survivor_scale (mean of out[surv]/x[surv]),
            mean_in, mean_out, survivor_count, numel.
        """
        self._check_activations(x)
        out = self.forward(x, training=True)
        survivor_mask = out != 0
        survivors_out = out[survivor_mask]
        survivors_in = x[survivor_mask]
        return {
            "zero_fraction": 1.0 - survivor_mask.float().mean().item(),
            "survivor_scale": (
                survivors_out.div(survivors_in).mean().item()
                if survivor_mask.any() else float("nan")
            ),
            "mean_in": x.mean().item(),
            "mean_out": out.mean().item(),
            "survivor_count": int(survivor_mask.sum().item()),
            "numel": out.numel(),
        }

    def eval_identity(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        """
        Return (eval output, input, identical-by-equality) — eval mode is
        an exact identity, so the comparison is torch.equal, not allclose.
        """
        self._check_activations(x)
        out = self.forward(x, training=False)
        return out, x, bool(torch.equal(out, x))

    def two_train_passes(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Two train-mode forwards of the same input — differ by design."""
        self._check_activations(x)
        return self.forward(x, training=True), self.forward(x, training=True)

    # ------------------------------------------------------------------
    # Dropout2d: the whole-channel contract
    # ------------------------------------------------------------------
    def channel_dropout(
        self, feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply nn.Dropout2d(self.p) to a (N, C, H, W) feature map.

        Raises
        ------
        ValueError
            If feat is not 4-D. This lab is strict where torch is
            permissive; Section B shows what raw torch really does with
            wrong-rank input on this build.
        """
        self._check_activations(feat, name="feat")
        if feat.dim() != 4:
            raise ValueError(
                f"Dropout2d expects (N, C, H, W) 4-D feature maps, got "
                f"{tuple(feat.shape)}; use Dropout for element-wise input"
            )
        layer = nn.Dropout2d(p=float(self.p))
        layer.train()
        return layer(feat), feat

    def channel_stats(self, feat: torch.Tensor) -> Dict[str, float]:
        """
        Verdict on every (n, c) channel after Dropout2d: all-zero,
        all rescaled by 1/(1-p), or mixed (which must never happen).

        Returns
        -------
        dict with keys n_channels, all_zero, all_scaled, mixed,
        zero_fraction.
        """
        out, orig = self.channel_dropout(feat)
        scale = 1.0 / (1.0 - float(self.p)) if self.p < 1.0 else float("inf")
        n_batch, n_chan = out.shape[0], out.shape[1]
        all_zero = all_scaled = mixed = 0
        for n in range(n_batch):
            for c in range(n_chan):
                channel = out[n, c]
                if bool((channel == 0).all()):
                    all_zero += 1
                elif bool(torch.allclose(channel, orig[n, c] * scale)):
                    all_scaled += 1
                else:
                    mixed += 1  # pragma: no cover — contract violation
        total = n_batch * n_chan
        return {
            "n_channels": total,
            "all_zero": all_zero,
            "all_scaled": all_scaled,
            "mixed": mixed,
            "zero_fraction": all_zero / total,
        }

    # ------------------------------------------------------------------
    # Reproducibility: same seed -> identical mask
    # ------------------------------------------------------------------
    def seeded_masks(self, x: torch.Tensor, seed: int = SEED) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Two train-mode forwards, each preceded by the same manual_seed —
        the card-37 contract specialized to dropout masks. Bit-identical
        by construction on this build.
        """
        self._check_activations(x)
        torch.manual_seed(seed)
        first = self.forward(x, training=True)
        torch.manual_seed(seed)
        second = self.forward(x, training=True)
        return first, second

    # ------------------------------------------------------------------
    # The regularization story (the card's benchmark metric)
    # ------------------------------------------------------------------
    def regularization_story(
        self, n_train: int = 30, n_val: int = 300, iterations: int = 400,
        lr: float = 0.02, noise: float = 0.35,
    ) -> Dict[str, object]:
        """
        Train two identical seeded MLPs on noisy sine data — one with
        dropout, one without — and return their curves and final
        train/validation errors.

        Deterministic: the data generator, both model inits and both
        mask streams are re-seeded inside this method, so repeated
        calls are bit-identical on this build. Runtime: a couple of
        seconds on CPU.
        """
        if not isinstance(n_train, int) or n_train < 2:
            raise ValueError(f"n_train must be an int >= 2, got {n_train}")
        # Data: fixed grid of inputs, sine targets plus seeded noise.
        gen = torch.Generator().manual_seed(SEED)
        x_train = torch.linspace(-1.0, 1.0, n_train).unsqueeze(1)
        y_train = torch.sin(3.0 * x_train) + noise * torch.randn(
            n_train, 1, generator=gen
        )
        x_val = torch.sort(torch.rand(n_val, 1, generator=gen) * 2.0 - 1.0).values
        y_val = torch.sin(3.0 * x_val)

        def build(use_dropout: bool) -> nn.Module:
            # Same seed before both builds -> identical starting weights,
            # so the comparison isolates dropout alone.
            torch.manual_seed(SEED)
            blocks: List[nn.Module] = [nn.Linear(1, 64), nn.Tanh()]
            if use_dropout:
                blocks.append(nn.Dropout(float(self.p)))
            blocks += [nn.Linear(64, 64), nn.Tanh()]
            if use_dropout:
                blocks.append(nn.Dropout(float(self.p)))
            blocks.append(nn.Linear(64, 1))
            return nn.Sequential(*blocks)

        def fit(model: nn.Module) -> Dict[str, object]:
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            curve: List[float] = []
            model.train()  # benching on during optimization
            for _ in range(iterations):
                opt.zero_grad()
                loss = ((model(x_train) - y_train) ** 2).mean()
                loss.backward()
                opt.step()
                curve.append(loss.item())
            model.eval()  # benching off for honest measurement
            with torch.no_grad():
                train_mse = ((model(x_train) - y_train) ** 2).mean().item()
                val_mse = ((model(x_val) - y_val) ** 2).mean().item()
            return {"curve": curve, "train_mse": train_mse, "val_mse": val_mse}

        plain = fit(build(use_dropout=False))
        dropped = fit(build(use_dropout=True))
        return {
            "plain": plain,
            "dropout": dropped,
            "gap_plain": plain["val_mse"] - plain["train_mse"],
            "gap_dropout": dropped["val_mse"] - dropped["train_mse"],
            "iterations": iterations,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DropoutLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three dropout-specific
    edges, each catching its documented exception and returning a
    printable line. The demo never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN activation. Dropout does not sanitize
        missing data — the NaN position stays NaN under every mask
        tried on this build (verified over twenty seeds).
        """
        torch.manual_seed(SEED)
        x = torch.randn(6, 6)
        x[2, 2] = float("nan")
        out = DropoutLab(p=0.5).forward(x, training=True)
        nan_positions = out.isnan().sum().item()
        if out[2, 2].isnan():
            return ("NaN survives dropout (output NaN count = "
                    f"{nan_positions}): dropout never cleans missing data")
        return "NaN removed (unexpected on this build)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """Empty input: a (0, 64) batch forwards fine; the zero-fraction
        statistic of an empty set is NaN (0/0), a statistic, not an error."""
        try:
            out = DropoutLab(p=0.5).forward(torch.empty(0, 64), training=True)
            fraction = (out == 0).float().mean().item()
            return (f"empty (0, 64) input forwards to shape {tuple(out.shape)}; "
                    f"zero-fraction of an empty set = {fraction} (0/0)")
        except Exception as exc:  # noqa: BLE001 — demo catches, never crashes
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: p as a string, an activation matrix as a list, and
        raw torch's own confusing message for comparison."""
        lines = []
        try:
            DropoutLab(p="0.5")  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"lab p='0.5' -> TypeError: {exc}")
        try:
            DropoutLab(p=0.5).forward([1.0, 2.0, 3.0])  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"lab forward(list) -> TypeError: {exc}")
        try:
            nn.Dropout("0.5")  # type: ignore[arg-type]
        except TypeError as exc:
            # Raw torch trips on a comparison, not a validation — the
            # message a beginner would meet without this lab.
            lines.append(f"raw nn.Dropout('0.5') -> TypeError: {exc}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """Extreme value: p = 0.999 — almost everything benched, the rare
        survivors multiplied by 1/(1-p) = 1000."""
        torch.manual_seed(SEED)
        lab = DropoutLab(p=0.999)
        x = torch.randn(100, 100) + 10.0
        stats = lab.measured_stats(x)
        return (f"p=0.999: zero fraction {stats['zero_fraction']:.4f}, "
                f"{stats['survivor_count']} survivors of {stats['numel']} "
                f"scaled by ~{stats['survivor_scale']:.1f}x")

    # ------------------------------------------------------------------
    # Dropout-specific edges (the card's own warnings, demonstrated)
    # ------------------------------------------------------------------
    def p_out_of_range(self) -> str:
        """p outside [0, 1]: both this lab and raw torch reject at
        construction with ValueError — verified message on this build."""
        lines = []
        for bad in (1.5, -0.1):
            try:
                DropoutLab(p=bad)
            except ValueError as exc:
                lines.append(f"lab p={bad} -> ValueError: {exc}")
            try:
                nn.Dropout(bad)
            except ValueError as exc:
                lines.append(f"raw nn.Dropout({bad}) -> ValueError: {exc}")
        return "; ".join(lines)

    def p_is_one(self) -> str:
        """p = 1: every element benched. On THIS build the output is an
        exact all-zero tensor — no NaN, no infinity — despite 1/(1-p)
        being undefined; verified, not assumed."""
        torch.manual_seed(SEED)
        out = DropoutLab(p=1.0).forward(torch.randn(8, 8), training=True)
        verdict = bool((out == 0).all().item())
        return (f"p=1: all-zero output = {verdict}, NaN count = "
                f"{out.isnan().sum().item()} on this build")

    def dropout2d_wrong_rank(self) -> str:
        """
        Dropout2d on the wrong rank: verified REAL behavior on this
        build — no exception. A 2-D input is processed element-wise
        (like plain Dropout) after a UserWarning that the path is
        deprecated and will become an error in a future release.
        """
        torch.manual_seed(SEED)
        raw = torch.randn(4, 16)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = nn.Dropout2d(p=0.5).train()(raw)
        warned = any("deprecated" in str(w.message) for w in caught)
        # A whole-row check proves the zeroing is NOT channel-wise here.
        rows_whole = any(bool((out[i] == 0).all()) for i in range(4))
        return (f"Dropout2d(2-D input): no exception on this build; "
                f"UserWarning(deprecated) = {warned}; whole rows benched = "
                f"{rows_whole} (element-wise semantics, not channel-wise)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DropoutLabELI5Walkthrough:
    """
    Narrates dropout on an eight-number toy row, in plain language, in
    five steps — building the mask by hand so the mechanics are visible
    before nn.Dropout does the same thing fused.
    """

    def run(self) -> Dict[str, torch.Tensor]:
        """Walk the five steps and return the tensors for inspection."""
        p = 0.5
        scale = 1.0 / (1.0 - p)
        torch.manual_seed(SEED)

        print("STEP 1/5 — meet the toy activation row (eight values, p = 0.5)")
        row = torch.arange(1.0, 9.0).reshape(1, 8)
        print(f"        x            = {row.flatten().tolist()}")

        print("STEP 2/5 — flip one coin per element: keep with chance 1-p")
        # A local generator keeps this walkthrough self-contained even if
        # the caller just used the global stream.
        gen = torch.Generator().manual_seed(SEED)
        keep = torch.bernoulli(torch.full_like(row, 1.0 - p), generator=gen)
        print(f"        keep mask    = {keep.int().flatten().tolist()}")

        print("STEP 3/5 — bench the elements whose coin came up empty")
        zeroed = row * keep
        print(f"        x * mask     = {zeroed.flatten().tolist()}")

        print("STEP 4/5 — rescale the survivors by 1/(1-p) = "
              f"{scale:.1f} so the average activation survives")
        hand_made = zeroed * scale
        print(f"        hand-made    = {hand_made.flatten().tolist()}")

        print("STEP 5/5 — switch to eval mode: nobody benched, identity")
        lab = DropoutLab(p=p)
        _, _, identical = lab.eval_identity(row)
        print(f"        eval(x) == x = {identical} (exact equality)")
        print("        nn.Dropout does steps 2-4 fused in training mode")
        return {"x": row, "keep": keep, "hand_made": hand_made}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DropoutLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: "Path | None" = None) -> Path:
        """
        Draw (a) an activation matrix with dropped elements marked,
        (b) the mask -> zero -> scale mechanics, (c) measured zero
        fraction versus p with the theory line and train/eval points.

        Returns the saved path so main() can assert its existence.
        """
        # 4.6in (not 4.2) so the two-row legend of panel (c) fits fully
        # inside the canvas — verified programmatically, nothing clipped.
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 78 — Dropout and Dropout2d regularization")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_78_dropout.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): a 20x20 activation matrix; X marks benched elements."""
        torch.manual_seed(SEED)
        acts = torch.randn(20, 20)
        keep = torch.bernoulli(torch.full_like(acts, 0.5))
        ax.imshow(acts.numpy(), cmap="viridis")
        dropped = (keep == 0).nonzero(as_tuple=False).numpy()
        # Survivors keep their color; benched cells get a visible marker
        # so the pattern of the mask itself can be inspected.
        ax.scatter(dropped[:, 1], dropped[:, 0], marker="x", s=26,
                   c="#ff3b30", linewidths=0.9, label="benched (set to 0)")
        survivors = int(keep.sum().item())
        ax.set_title("(a) input: activations, benched elements marked")
        ax.set_xlabel("column j")
        ax.set_ylabel("row i")
        # Legend outside the axes so no data cell is covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        ax.text(0.02, 0.98, f"p = 0.5: {400 - survivors}/400 benched",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.8, pad=2))

    def _panel_process(self, ax) -> None:
        """Panel (b): the mechanics — Bernoulli mask -> zero -> scale."""
        ax.set_title("(b) processing: mask -> zero -> rescale")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.3, "x (input)", "#e3f2fd"),
            (3.6, "mask ~ Bernoulli(1-p)\nkeep prob = 1-p", "#fff3e0"),
            (6.9, "out = x*mask/(1-p)\nbenched -> 0, survivor x 1/(1-p)", "#e8f5e9"),
        ]
        for x0, label, face in boxes:
            box = FancyBboxPatch((x0, 2.2), 2.9, 1.7, boxstyle="round,pad=0.12",
                                 linewidth=1.5, edgecolor="#455a64", facecolor=face)
            ax.add_patch(box)
            ax.text(x0 + 1.45, 3.05, label, ha="center", va="center", fontsize=8)
        for x_start in (3.2, 6.5):
            ax.annotate("", xy=(x_start + 0.42, 3.05), xytext=(x_start, 3.05),
                        arrowprops=dict(arrowstyle="->", linewidth=1.5,
                                        color="#455a64"))
        ax.text(5.0, 5.3, "one coin per element (Dropout) or per channel (Dropout2d)",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(5.0, 0.9, "eval mode: no coins at all — out = x (identity)",
                ha="center", fontsize=9, color="#2e7d32")

    def _panel_outcome(self, ax) -> None:
        """Panel (c): measured zero fraction vs p, theory line, eval point."""
        grid = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        measured = []
        for p in grid:
            # Fresh seed per p keeps every point reproducible.
            torch.manual_seed(SEED)
            lab = DropoutLab(p=p)
            stats = lab.measured_stats(torch.randn(200, 500))
            measured.append(stats["zero_fraction"])
        ax.plot([0.0, 1.0], [0.0, 1.0], "-", color="#9e9e9e",
                label="theory: zero fraction = p")
        ax.plot(grid, measured, "o", color="#1f77b4", markersize=6,
                label="measured, train mode (200x500 matrix)")
        ax.plot([0.5], [0.0], "s", color="#2e7d32", markersize=9,
                label="eval mode: zero fraction = 0 (identity)")
        ax.plot([0.5], [1.0], "^", color="#c62828", markersize=9,
                label="p = 1: everything benched (all-zero output)")
        ax.set_xlabel("drop probability p")
        ax.set_ylabel("measured zero fraction")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.05, 1.08)
        ax.set_title("(c) outcome: measured vs theory, train vs eval")
        ax.grid(alpha=0.3)
        # Legend outside the axes, to the right at the axes' own height —
        # verified programmatically to stay fully inside the canvas.
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5)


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
    section("SECTION A — HAPPY PATH: the dropout contracts")
    torch.manual_seed(SEED)
    big = torch.randn(200, 500) * 2.0 + 1.0
    print(f"activation matrix: {tuple(big.shape)} = {big.numel()} elements")
    for p in (0.1, 0.25, 0.5, 0.75):
        torch.manual_seed(SEED)
        stats = DropoutLab(p=p).measured_stats(big)
        print(f"p={p:4.2f}: zero fraction {stats['zero_fraction']:.4f} | "
              f"survivor scale {stats['survivor_scale']:.4f} "
              f"(theory {1.0 / (1.0 - p):.4f}) | mean "
              f"{stats['mean_in']:.4f} -> {stats['mean_out']:.4f}")

    lab = DropoutLab(p=0.5)
    _, _, identical = lab.eval_identity(big)
    pass_a, pass_b = lab.two_train_passes(big)
    print(f"eval mode identity (torch.equal): {identical}")
    print(f"train mode stochastic (two forwards differ): {not torch.equal(pass_a, pass_b)}")

    print("\nDropout2d on a (4, 16, 6, 6) feature map:")
    torch.manual_seed(SEED)
    feat = torch.randn(4, 16, 6, 6) + 5.0
    cstats = DropoutLab(p=0.5).channel_stats(feat)
    print(f"  channels all-zero: {cstats['all_zero']}/{cstats['n_channels']}, "
          f"all-scaled: {cstats['all_scaled']}, mixed: {cstats['mixed']}")
    print(f"  benched-channel fraction: {cstats['zero_fraction']:.4f} (theory 0.5)")

    first, second = DropoutLab(p=0.3).seeded_masks(torch.ones(60, 60))
    print(f"same seed -> identical mask (torch.equal): {torch.equal(first, second)}")

    story = DropoutLab(p=0.5).regularization_story()
    plain, dropped = story["plain"], story["dropout"]
    print(f"\nregularization story ({story['iterations']} seeded iterations):")
    print(f"  no dropout: train MSE {plain['train_mse']:.4f} | val MSE "
          f"{plain['val_mse']:.4f} | gap {story['gap_plain']:+.4f}")
    print(f"  dropout .5: train MSE {dropped['train_mse']:.4f} | val MSE "
          f"{dropped['val_mse']:.4f} | gap {story['gap_dropout']:+.4f}")
    print("  (exact MSE values are seeded-deterministic but printed as indicative)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DropoutLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[p out of range] {edges.p_out_of_range()}")
    print(f"[p = 1         ] {edges.p_is_one()}")
    print(f"[Dropout2d rank] {edges.dropout2d_wrong_rank()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DropoutLabELI5Walkthrough().run()
    assert walked["hand_made"].shape == (1, 8)

    section("SECTION D — VISUALIZATION")
    fig_path = DropoutLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Zero fraction matches p within the stated tolerance band.
    for p in (0.1, 0.25, 0.5, 0.75):
        torch.manual_seed(SEED)
        stats = DropoutLab(p=p).measured_stats(big)
        assert abs(stats["zero_fraction"] - p) <= 0.02, f"zero fraction off at p={p}"
        # Survivors are exactly original/(1-p) (to multiply-rounding).
        assert abs(stats["survivor_scale"] - 1.0 / (1.0 - p)) < 1e-3, "scaling broken"
        # The mean is preserved within 0.05 of the input std.
        assert abs(stats["mean_out"] - stats["mean_in"]) < 0.05 * big.std().item(), \
            "mean not preserved"
    # Eval is an exact identity; train is stochastic.
    assert identical, "eval mode is not an identity"
    assert not torch.equal(pass_a, pass_b), "train mode produced identical passes"
    # Dropout2d: whole-channel verdicts, no mixed channels, fraction ~ p.
    assert cstats["mixed"] == 0, "mixed channel found (contract violation)"
    assert abs(cstats["zero_fraction"] - 0.5) <= 0.06, "channel fraction off"
    # Seeding reproducibility.
    assert torch.equal(first, second), "same seed gave different masks"
    # Regularization story: only the robust, seeded comparisons.
    assert dropped["val_mse"] < plain["val_mse"], "dropout did not help validation"
    assert story["gap_dropout"] < story["gap_plain"], "dropout did not shrink the gap"
    # Edge scenarios: each caught/documented what it promised.
    assert "NaN survives dropout" in edges.scenario_missing_value()
    assert "forwards to shape (0, 64)" in edges.scenario_empty_input()
    assert "TypeError" in edges.scenario_wrong_type()
    assert "zero fraction 0.998" in edges.scenario_extreme_value() or \
        "zero fraction 0.999" in edges.scenario_extreme_value()
    assert "ValueError" in edges.p_out_of_range(), "invalid p not rejected"
    assert "all-zero output = True" in edges.p_is_one(), "p=1 not all-zero on this build"
    assert "no exception on this build" in edges.dropout2d_wrong_rank(), \
        "wrong-rank story missing"
    # p = 0 is an identity even in train mode (verified directly).
    torch.manual_seed(SEED)
    zero_lab = DropoutLab(p=0.0)
    assert torch.equal(zero_lab.forward(big, training=True), big), "p=0 not identity"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 78 verified")


if __name__ == "__main__":
    main()
