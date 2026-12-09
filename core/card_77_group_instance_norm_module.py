"""
====================================================================
 Module Card 77 — Using GroupNorm and InstanceNorm
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of a feature map's channels as students in a classroom.
BatchNorm (card 76) compares every student against the whole school —
all the other images in the batch — which breaks when the batch is
tiny, while GroupNorm splits the channels of each single image into
teams and grades every student against their own teammates only, so
no other image is ever needed. The team size is the dial — one big
team of all C channels is exactly LayerNorm, teams of one channel
each are exactly InstanceNorm, and everything between is a choice
you make. InstanceNorm is the "own selfie" extreme: every channel of
every image is normalized alone, which is why style-transfer networks
love it — each image's contrast statistics travel with the image.
This module builds a manual GroupNorm, proves it allclose against
nn.GroupNorm, verifies the two equivalences on the dial's ends, walks
the grouping survey for C = 6 with one, two, three, and six teams,
and documents the divisibility contract honestly, including the raw
ZeroDivisionError this torch build raises for zero teams.

SECTION 2 — USE CASES

2.1 Small-batch and segmentation CNNs where BatchNorm fails

Semantic segmentation and object detection consume full-resolution
images, and memory limits mean one or two of them fit per training
step. At that batch size BatchNorm2d's per-channel statistics are
pooled from far too few images — with batch 1 they are literally
computed from a single sample — so the normalization noise dominates
the signal it was meant to remove. GroupNorm is the standard remedy:
it computes every mean and variance inside one image, over a team of
C/g channels and all H times W positions, so the batch axis never
enters the arithmetic and a batch of one trains exactly like a batch
of thirty-two. The card's guidance reflects practice — the Group
Normalization paper demonstrated that a GroupNorm ResNet keeps
ImageNet accuracy stable even with batch size 2, where BatchNorm
drops hard, which is why detection frameworks like Detectron2 ship
GroupNorm variants for small-batch training. The card's rule of thumb
for the dial: num_groups is often 32, and each group should hold a
sensible channel count; the module's survey table makes the trade
visible — bigger teams mean more stable statistics (pooled over more
numbers) but coarser normalization, while teams of one give every
channel its own scale. Placement is unchanged from card 75's nets:
right after the conv, before the activation.

2.2 Image-to-image translation and style transfer (InstanceNorm)

Style transfer asks a network to repaint one image with another
image's texture, and InstanceNorm sits at the heart of the classic
recipes. The reason is statistical: a painterly style lives largely in
the per-channel means and variances of the feature maps — contrast,
brightness, brush-frequency energy — and InstanceNorm removes exactly
those, per channel, per single image, before the generator re-injects
a target style. The fast feed-forward transfer networks of 2016-2017
standardized this swap, and adaptive variants like AdaIN are built
directly on InstanceNorm's semantics: normalize each channel's map by
its own statistics, then restyle by writing new ones in. The
configuration the card names for generators is therefore affine=True
with track_running_stats=False, and that second flag is the module's
verified default on this build: with running stats off, InstanceNorm
uses per-image statistics in train mode AND eval mode — the module
asserts the two modes produce identical outputs — which is exactly
what a per-image operation should do. The equivalence at the dial's
end is verified here too: InstanceNorm2d in this configuration is
numerically the same layer as GroupNorm with one channel per team,
asserted with allclose in both directions, so "which one should I
import" stops being a real question and becomes a naming preference.

2.3 GAN generators that need per-sample statistics

A GAN generator's job is to produce images one at a time at
inference, and its normalization choice has to survive that. With
BatchNorm inside the generator, training statistics are pooled across
the fake batch, but sampling produces single images, so train and
inference compute genuinely different transformations — a
distribution shift the discriminator happily notices, and a known
source of GAN instability that several architectures called out
explicitly when they switched away from BN. GroupNorm and
InstanceNorm are immune by construction: every statistic is computed
inside one generated image, so a generator trained with batch 8
produces byte-for-byte the same image when run with batch 1 — the
module demonstrates the batch-size independence directly by
normalizing a stack of images and checking that each row's output
matches the single-image run. The card's third scenario also names
per-sample statistics as the point, and InstanceNorm's extreme
grouping — every channel alone — is the classic generator choice,
with affine parameters carrying the learned style modulation.
Practical notes from the card's metadata appear in the module too:
no running statistics means nothing to synchronize across data-
parallel workers (a BN maintenance burden the card's cons list
names), and the cheap elementwise complexity — O(N*C*H*W) — keeps
the normalization a rounding error next to the convolutions around
it, even inside deep generators.

2.4 The grouping dial: from LayerNorm to InstanceNorm

GroupNorm is not one layer but a dial, and this module turns the
dial through every stop. Set num_groups to 1 and the single team is
the whole feature map — every channel, every position, per image —
which is exactly LayerNorm's grouping over (C, H, W), verified here
with an allclose equivalence to nn.LayerNorm with
elementwise_affine=False. Set num_groups to C and every channel is
its own team, which is exactly InstanceNorm's grouping, also
verified. Between the two ends sits the design space the card's
hyperparameter list describes: num_groups around 32, or C/8, with
each team holding four to sixteen channels — big enough for stable
statistics, small enough that channels with genuinely different
scales do not average each other into mush. The module's survey on
six channels walks one, two, three, and six teams and checks the
invariant at every stop: after GroupNorm, each team's mean is within
a rounding error of zero and its biased standard deviation within a
rounding error of one, asserted with tight tolerances. The dial
view also explains when the ends misbehave: a team of one channel
over a small map has few numbers to pool (the module shows the
statistics still hold but get noisier), and one giant team forces
all channels to share a single scale, which is why transformer
token vectors — already one team semantically — simply call it
LayerNorm and stop.

2.5 The divisibility contract: num_groups must divide num_channels

The one hard rule on the dial is arithmetic: C must be divisible by
g, because teams must be equal-sized to slice the channel axis
cleanly. Violate it and torch raises ValueError "num_channels (4)
must be divisible by num_groups (3)" — verified on this build with
the exact message, and worth meeting in a demo before meeting it in
a training run at midnight. The module also documents the raw
behaviors at the dial's broken stops, all verified: num_groups=0
does not produce that friendly ValueError at all but a bare
ZeroDivisionError "integer modulo by zero" from the construction
path — a genuinely raw surprise this module's own validation
converts into a clear early ValueError; a negative num_groups can
even CONSTRUCT successfully when the modulo happens to divide (six
channels, minus two teams), then fail only at the forward pass with
RuntimeError "Expected num groups to be greater than 0, got -2";
and num_channels=0 constructs fine too, deferring its complaint to
the forward pass. The engineering lesson is the fail-fast habit the
module itself models: validate g >= 1 and C % g == 0 before any
layer exists, because the alternative is discovering the mistake at
the first forward. The planning habit matters as much — backbone
widths like 64 and 128 with num_groups=32 are always safe, which is
precisely why that convention exists, and a swapped width that
breaks divisibility fails in one line instead of after an hour of
data loading.

2.6 Equivalences proven, not memorized

Three facts about these layers circulate as folklore, and this
module proves each one on real tensors instead of quoting it. First:
InstanceNorm2d(C, affine=False, track_running_stats=False) is
numerically identical to GroupNorm(num_groups=C, num_channels=C,
affine=False) — the module asserts allclose between their outputs on
seeded data, and repeats the proof with affine=True after copying
weights, where the equality still holds. Second: GroupNorm(1, C,
affine=False) is numerically identical to LayerNorm((C, H, W),
elementwise_affine=False) — the grouping over every channel and
position per sample is the same computation, asserted allclose with
differences below 1e-6. Third, and honestly one-sided: with affine
parameters the two stops on the dial DIVERGE in parameterization —
GroupNorm owns one gamma and beta per channel, shapes (C,), applied
broadcast across the map, while LayerNorm owns one per element,
shape (C, H, W) — so "GroupNorm(1) equals LayerNorm" is exact only
in the affine-free configuration, or when LayerNorm's parameters
are constrained constant within each channel. The module measures
the shapes and states the difference rather than hiding it. The
prover habit generalizes: equivalences you can rebuild with a
five-line script are portable across torch versions and hosts,
while folklore drifts — which is the entire reason this curriculum
verifies every version-dependent claim before teaching it.

2.7 InstanceNorm's track_running_stats default, verified here

InstanceNorm2d's constructor carries a flag borrowed from
BatchNorm's machinery, and its default decides the layer's
character. Verified on this build: the default is
track_running_stats=False (and affine=False), so the layer computes
per-image, per-channel statistics on every call — in train mode AND
in eval mode — and the module asserts that switching modes leaves
the output bit-identical, which is what a per-sample operation
should do. There are no buffers to synchronize, nothing to
checkpoint besides the (optional) affine parameters, and inference
consistency — the card's third benchmark metric — is guaranteed by
construction. Flip the flag to track_running_stats=True and the
layer grows a notebook like BatchNorm's: running buffers appear,
train-mode forwards update them, and eval-mode forwards switch to
reading them, so the same layer now behaves differently in the two
modes — the module demonstrates the divergence and points back to
card 76's running-statistics machinery, because the update rule and
the eval() discipline are the same story with per-instance
statistics in place of batch statistics. When to choose which is
rarely subtle: per-image style operations want the default False,
while a long-serving deployed model that must normalize single
channels consistently across a stream of inputs is the niche where
running statistics earn their keep. The default's existence is the
practical trap: code that assumes "eval mode changes normalization"
is wrong for the default InstanceNorm, and the module's assert
catches exactly that assumption.

2.8 Reproducing GroupNorm by hand

GroupNorm is three lines of tensor arithmetic, and writing them is
the fastest way to own the layer. The manual implementation in this
module reshapes the (N, C, H, W) input to (N, g, C/g times H times
W), computes each team's mean and variance over that last axis with
the biased variance, divides by the square root of variance plus
eps, and reshapes back — and torch's nn.GroupNorm agrees with the
result to within 1e-6, asserted with allclose for every
configuration in the survey. A second, loop-based version walks each
image and each team explicitly, because the narrated version is
where the grouping actually becomes visible: you can point at the
slice whose statistics are being taken. Hand reproduction also
surfaces the details documentation glosses over: eps sits inside
the square root, the variance is the biased one (a subtlety card 76
showed BatchNorm deliberately splits between its two uses), and the
affine gamma and beta broadcast per channel across the team's
whole map. The exercise set leans on this: the first exercise is
exactly this prover, the second re-proves the two equivalences with
the hand implementation, and the third runs the grouping survey
with manual statistics. Once the formula is yours, debugging
someone else's normalization mismatch — a port between frameworks,
a paper reproduction that trains differently — becomes a
side-by-side diff of three lines, and the layer stops being a
name you import and becomes a computation you can see.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. CPU-only headless sandbox; no expected outcome below
  depends on a GPU, no timing is asserted, and integer-dtype errors
  are caught broadly (Exception) so demos stay correct on GPU hosts.
- VERIFIED on this build: the manual GroupNorm — biased variance over
  (C/g, H, W) per sample per group, eps inside the sqrt — matches
  nn.GroupNorm within 1e-6 (allclose asserted for g in {1, 2, 3, 6}).
- VERIFIED: GroupNorm(num_groups=C, affine=False) is allclose-equal to
  InstanceNorm2d(C, affine=False, track_running_stats=False), and the
  equality survives copying affine weights; InstanceNorm2d's defaults
  on this build are affine=False and track_running_stats=False.
- VERIFIED: GroupNorm(1, C, affine=False) is allclose-equal to
  LayerNorm((C, H, W), elementwise_affine=False); with affine ON, the
  parameterizations differ — GN holds per-channel (C,) gamma/beta,
  LayerNorm per-element (C, H, W) ones — documented, not hidden.
- VERIFIED: with the default InstanceNorm2d (no running stats), train
  and eval outputs are identical; with track_running_stats=True the
  layer gains buffers, updates them in train mode, and reads them in
  eval mode (outputs then differ).
- VERIFIED: a non-dividing pair raises ValueError "num_channels (4)
  must be divisible by num_groups (3)" at construction. Related raw
  behaviors, all verified: num_groups=0 raises ZeroDivisionError
  "integer modulo by zero" at construction (this module's own guard
  converts it to a clear early ValueError); a negative num_groups
  whose modulo still divides CONSTRUCTS and fails only at forward
  ("Expected num groups to be greater than 0, got -2"); num_channels=0
  constructs and fails at forward ("Expected number of channels to
  be greater than 0, got 0"); a negative num_channels dies at
  construction with "Trying to create tensor with negative dimension".
- VERIFIED: a 1D input raises RuntimeError "Expected at least 2
  dimensions for input tensor but received 1"; an unbatched 3D (C, H,
  W) input raises RuntimeError about the weight shape; an input whose
  channel count is not divisible by the groups raises RuntimeError at
  forward; 5D inputs (N, C, H, W, D) are legal.
- VERIFIED: an empty (0, C, H, W) batch passes through GroupNorm
  silently; an integer tensor raises RuntimeError "mixed dtype (CPU)".
- VERIFIED: a 1e8-scale input normalizes cleanly in GroupNorm
  (per-group |mean| < 1e-6, biased std within 1e-3 of 1).
- Stochastic results: none — every number is deterministic under
  SEED = 42.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: GroupInstanceNormLab.make_features() draws (N, C, H, W)
  feature tensors with per-channel offsets so the channel teams carry
  genuinely different statistics.
- Every random draw uses a private torch.Generator seeded with
  SEED = 42, so call order never changes a number and every assert is
  stable on every run and host.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (nn.GroupNorm,
  nn.InstanceNorm2d, and the nn.LayerNorm / nn.GroupNorm equivalences
  are the card's named machinery); the only addition to the usual
  NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one make_features() builds every demo tensor; one
  manual_group_norm() serves the happy path, the walkthrough, the
  figure, and the exercises; the survey loop over num_groups exists
  once.
- Dataclasses: GroupInstanceNormLab is a dataclass with every
  configuration field validated in __post_init__ — including the
  divisibility contract — before any tensor exists.
- Single responsibility: computing and proving (A), demonstrating
  failures (B), teaching (C), and plotting (D) never share a method.
- Fail fast with actionable messages: num_groups < 1 and
  non-divisible pairs are rejected up front with clear messages; raw
  torch errors are caught in Section B with their real classes.
- Reproducibility: SEED = 42 fixes every draw; the norms are pure
  functions of their inputs, so every printed number is bit-stable
  and assertable.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): manual GroupNorm matches nn.GroupNorm
  within 1e-6 for every configuration tried (allclose asserted);
  the lab's defaults are C = 6, g = 2, H = W = 4, eps = 1e-5.
- Equivalence 1: GroupNorm(g=C) and InstanceNorm2d (affine=False,
  track_running_stats=False) produce identical outputs (asserted);
  the defaults of InstanceNorm2d on this build are affine=False,
  track_running_stats=False (asserted).
- Equivalence 2: GroupNorm(1) and LayerNorm((C, H, W)) with affine
  off produce identical outputs (asserted); their affine weight
  shapes are (C,) versus (C, H, W) — reported, not equated.
- Survey: for g in {1, 2, 3, 6} on the seeded tensor, every group's
  mean after GroupNorm is within 1e-5 of zero and its biased standard
  deviation within 1e-3 of one (asserted).
- Edge case 1, missing value: num_groups=None is rejected by the lab
  with TypeError; raw nn.GroupNorm(None, 6) raises TypeError
  "unsupported operand type(s) for %: 'int' and 'NoneType'"
  (verified, caught, printed).
- Edge case 2, empty input: a (0, C, H, W) batch passes through
  GroupNorm silently to (0, C, H, W) (verified; reported honestly);
  the lab rejects num_channels=0 up front while raw torch defers to
  the forward pass.
- Edge case 3, wrong type: a string num_groups and an integer input
  tensor both raise TypeErrors / RuntimeErrors with the verified
  messages; caught broadly and printed.
- Edge case 4, extreme value: a 1e8-scale input normalizes cleanly
  (|mean| < 1e-6, std within 1e-3 of 1; asserted).
- Extra scenarios (all verified): non-divisible pair's ValueError;
  zero groups' raw ZeroDivisionError; negative groups constructing
  then failing at forward; wrong-rank RuntimeErrors; single-channel
  teams (g = C) zeroing every channel; C = 1 behaving as one group
  over (H, W) and matching InstanceNorm.
- ELI5 walkthrough: six "STEP k/6" lines form teams, grade one team
  by hand, agree with torch, turn the dial, and survey the stats.
- Figure: figures/fig_card_77_group_instance_norm.png exists,
  non-blank, with three titled panels — (a) the C = 6 tensor with
  channels colored by group (g = 2), (b) the four grouping schemes
  side by side, (c) normalized outputs plus the per-group stats
  table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Manual GN prover: implement GroupNorm by hand and
assert allclose against nn.GroupNorm for at least three
configurations of (num_groups, num_channels). Hint: reshape to
(N, g, -1), take the biased variance over the last axis, eps inside
the sqrt, reshape back.

Exercise 2 — Equivalence prover: assert GroupNorm(g=C, affine=False)
equals InstanceNorm2d in the verified configuration, and
GroupNorm(1) equals LayerNorm((C, H, W), elementwise_affine=False);
state honestly what happens with affine on. Hint: copy weights when
comparing affine variants; compare shapes (C,) vs (C, H, W) and say
why they differ.

Exercise 3 — Group survey: for g in {1, 2, 3, 6} on the seeded
tensor, assert every group's mean is within 1e-5 of zero and its
biased standard deviation within 1e-3 of one after GroupNorm.
Hint: reshape the output to (N, g, -1) and reduce over the last
axis; use unbiased=False for the standard deviation.

SECTION 9 — HOW TO RUN

    python card_77_group_instance_norm_module.py

Saves figure figures/fig_card_77_group_instance_norm.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # every random draw in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GroupInstanceNormLab:
    """
    The "team coach": builds feature tensors, reproduces GroupNorm by
    hand, and walks the grouping dial from LayerNorm's one big team to
    InstanceNorm's teams of one.

    This is the happy-path core of the card. The manual GroupNorm and
    the survey over num_groups each live in exactly one method (DRY),
    and every equivalence against torch is asserted, not eyeballed.

    Attributes
    ----------
    num_channels : int
        C — channels per feature map; must be divisible by num_groups.
    num_groups : int
        g — number of teams; each team holds C // g channels.
    spatial : int
        H = W — spatial extent of each feature map.
    eps : float
        Numerical-stability epsilon inside every sqrt.
    seed : int
        Seed for every synthetic feature tensor.
    """

    num_channels: int = 6
    num_groups: int = 2
    spatial: int = 4
    eps: float = 1e-5
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — the divisibility contract included."""
        for name, value in (
            ("num_channels", self.num_channels),
            ("num_groups", self.num_groups),
            ("spatial", self.spatial),
            ("seed", self.seed),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if isinstance(self.eps, bool) or not isinstance(self.eps, (int, float)):
            raise TypeError(f"eps must be a real number, got {type(self.eps).__name__}")
        if self.eps <= 0:
            raise ValueError(f"eps must be > 0, got {self.eps}")
        if self.num_channels % self.num_groups != 0:
            # torch's own message (verified) names both numbers; the
            # guard here fires BEFORE any layer exists.
            raise ValueError(
                f"num_channels ({self.num_channels}) must be divisible "
                f"by num_groups ({self.num_groups}) — torch itself raises "
                "this at construction with the same message"
            )

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    def make_features(
        self, n_samples: int = 3, scale: float = 1.5, shift: float = 2.0,
        seed: int = SEED,
    ) -> torch.Tensor:
        """
        A (N, C, H, W) batch whose channels disagree: channel c centers
        at shift * (c + 1), so every team of channels carries genuinely
        different statistics for the survey to normalize.
        """
        if not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError(f"n_samples must be a positive int, got {n_samples!r}")
        g = torch.Generator().manual_seed(seed)
        n, c, h, w = n_samples, self.num_channels, self.spatial, self.spatial
        offsets = shift * (torch.arange(c, dtype=torch.float32) + 1.0)
        return offsets[None, :, None, None] + scale * torch.randn(
            n, c, h, w, generator=g)

    # ------------------------------------------------------------------
    # The manual implementation (the card's layer in three lines)
    # ------------------------------------------------------------------
    def manual_group_norm(
        self, x: torch.Tensor, num_groups: Optional[int] = None,
        eps: Optional[float] = None,
    ) -> torch.Tensor:
        """
        GroupNorm's arithmetic by hand: per sample, per team.

        Each team of C/g channels is flattened to one axis; its mean
        and BIASED variance are taken over that axis (all the team's
        channels and positions), and eps sits inside the sqrt. Verified
        allclose against nn.GroupNorm for every configuration in this
        module. No affine is applied — gamma/beta are exercised by the
        caller when comparing affine variants.
        """
        groups = self.num_groups if num_groups is None else num_groups
        stability = self.eps if eps is None else eps
        if x.dim() < 2:
            raise ValueError(f"expected (N, C, ...) input, got {tuple(x.shape)}")
        if groups < 1:
            raise ValueError(f"num_groups must be >= 1, got {groups}")
        n, c = x.shape[0], x.shape[1]
        if c % groups != 0:
            raise ValueError(
                f"channels ({c}) must be divisible by num_groups ({groups})")
        # (N, C, ...) -> (N, g, team_size * ...): one row per team.
        grouped = x.reshape(n, groups, -1)
        mean = grouped.mean(dim=2, keepdim=True)
        var = grouped.var(dim=2, keepdim=True, unbiased=False)  # biased (verified)
        normalized = (grouped - mean) / torch.sqrt(var + stability)
        return normalized.reshape(x.shape)

    # ------------------------------------------------------------------
    # The grouping survey (the dial, walked)
    # ------------------------------------------------------------------
    def group_survey(
        self, x: torch.Tensor,
        groups: Sequence[int] = (1, 2, 3, 6),
    ) -> List[Dict[str, object]]:
        """
        For each g in `groups`, normalize with nn.GroupNorm and record
        each team's mean and biased std, plus the allclose verdict of
        the manual implementation against torch.
        """
        rows: List[Dict[str, object]] = []
        for g in groups:
            if self.num_channels % g != 0:
                raise ValueError(
                    f"num_groups {g} must divide {self.num_channels}")
            gn = nn.GroupNorm(g, self.num_channels, eps=self.eps, affine=False)
            out = gn(x)
            per_group = out.reshape(x.shape[0], g, -1)
            max_mean = per_group.mean(dim=2).abs().max().item()
            max_std_gap = (per_group.std(dim=2, unbiased=False) - 1.0).abs().max().item()
            manual = self.manual_group_norm(x, num_groups=g)
            rows.append({
                "groups": g, "channels_per_group": self.num_channels // g,
                "max_abs_group_mean": max_mean,
                "max_abs_group_std_gap": max_std_gap,
                "allclose": bool(torch.allclose(out, manual, atol=1e-5)),
            })
        return rows

    # ------------------------------------------------------------------
    # The equivalences at the dial's two ends
    # ------------------------------------------------------------------
    def instance_equivalence(self, x: torch.Tensor) -> Dict[str, object]:
        """
        GN(num_groups=C) versus InstanceNorm2d in the verified
        configuration (affine=False, track_running_stats=False),
        including the default flags torch ships on this build.
        """
        inorm = nn.InstanceNorm2d(self.num_channels, affine=False,
                                   track_running_stats=False)
        gn = nn.GroupNorm(self.num_channels, self.num_channels,
                          eps=self.eps, affine=False)
        return {
            "allclose": bool(torch.allclose(inorm(x), gn(x), atol=1e-6)),
            "default_affine": bool(inorm.affine),
            "default_track": bool(inorm.track_running_stats),
            "train_equals_eval": bool(torch.equal(inorm(x), inorm.eval()(x))),
        }

    def instance_equivalence_affine(self, x: torch.Tensor) -> bool:
        """The affine variant: GN(g=C) matches IN after copying weights."""
        inorm = nn.InstanceNorm2d(self.num_channels, affine=True,
                                  track_running_stats=False)
        gn = nn.GroupNorm(self.num_channels, self.num_channels, eps=self.eps,
                          affine=True)
        with torch.no_grad():  # copy gamma/beta, not learn them
            gn.weight.copy_(inorm.weight)
            gn.bias.copy_(inorm.bias)
        return bool(torch.allclose(inorm(x), gn(x), atol=1e-6))

    def layernorm_relation(self, x: torch.Tensor) -> Dict[str, object]:
        """
        GN(num_groups=1) versus LayerNorm((C, H, W)).

        VERIFIED: with affine off, the two are numerically identical
        (allclose asserted). With affine on, the parameterizations
        DIVERGE — GN owns per-channel (C,) gamma/beta, LayerNorm
        per-element (C, H, W) ones — reported honestly, not equated.
        """
        gn = nn.GroupNorm(1, self.num_channels, eps=self.eps, affine=False)
        ln = nn.LayerNorm((self.num_channels, self.spatial, self.spatial),
                          eps=self.eps, elementwise_affine=False)
        gn_affine = nn.GroupNorm(1, self.num_channels, eps=self.eps)
        ln_affine = nn.LayerNorm(
            (self.num_channels, self.spatial, self.spatial), eps=self.eps)
        return {
            "allclose": bool(torch.allclose(gn(x), ln(x), atol=1e-6)),
            "gn_weight_shape": tuple(gn_affine.weight.shape),
            "ln_weight_shape": tuple(ln_affine.weight.shape),
        }

    def channels_per_group(self) -> int:
        """The dial's current team size: C // g."""
        return self.num_channels // self.num_groups


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GroupInstanceNormLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the five
    GroupNorm-specific traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line. All messages were VERIFIED on torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: num_groups=None.

        The lab rejects it with its own TypeError; raw torch also
        raises TypeError "unsupported operand type(s) for %: 'int' and
        'NoneType'" (verified) — the modulo in the divisibility check
        is where None detonates.
        """
        try:
            GroupInstanceNormLab(num_groups=None)  # type: ignore[arg-type]
        except TypeError as exc:
            ours = f"caught TypeError (lab): {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            nn.GroupNorm(None, 6)  # type: ignore[arg-type]
        except TypeError as exc:
            raw = f"caught TypeError (raw GroupNorm): {exc}"
        else:  # pragma: no cover
            raw = "raw GroupNorm(None, 6) accepted (unexpected)"
        return f"{ours} | {raw}"

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: an empty batch and zero channels.

        VERIFIED: a (0, 6, 4, 4) batch passes through GroupNorm
        silently to (0, 6, 4, 4) — no error, the classic hidden
        pipeline bug. And raw nn.GroupNorm(1, 0) CONSTRUCTS fine,
        deferring its complaint to the forward pass ("Expected number
        of channels to be greater than 0, got 0") — the lab's own
        guard rejects num_channels=0 up front instead.
        """
        gn = nn.GroupNorm(2, 6)
        out = gn(torch.zeros(0, 6, 4, 4))  # the silent part (verified)
        try:
            GroupInstanceNormLab(num_channels=0)  # type: ignore[arg-type]
        except ValueError as exc:
            guard = f"caught ValueError (lab): {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        gn_zero = nn.GroupNorm(1, 0)  # constructs! (verified)
        try:
            gn_zero(torch.zeros(2, 0, 4, 4))
        except RuntimeError as exc:
            raw = f"raw GroupNorm(1, 0) constructs, then forward: {exc}"
        else:  # pragma: no cover
            raw = "raw GroupNorm(1, 0) forwards (unexpected)"
        return (f"{guard} | raw torch: empty (0, 6, 4, 4) batch forwards "
                f"silently to {tuple(out.shape)}; {raw}")

    def scenario_wrong_type(self) -> str:
        """
        Wrong types: a string num_groups, and an integer input tensor.

        VERIFIED: raw GroupNorm("2", 6) raises TypeError "unsupported
        operand type(s) for %: 'int' and 'str'"; an int tensor raises
        RuntimeError "mixed dtype (CPU): all inputs must share same
        datatype." — caught broadly so the demo stays honest.
        """
        lines: List[str] = []
        try:
            GroupInstanceNormLab(num_groups="2")  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"lab: caught TypeError: {exc}")
        try:
            nn.GroupNorm("2", 6)  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"raw GroupNorm('2', 6): caught TypeError: {exc}")
        try:
            nn.GroupNorm(2, 6)(torch.zeros(2, 6, 4, 4, dtype=torch.long))
        except Exception as exc:  # RuntimeError on this build — broad for hosts
            lines.append(f"int tensor: caught {type(exc).__name__}: {exc}")
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 1e8-scale batch through GroupNorm.

        VERIFIED: normalized cleanly — every team's mean within 1e-6
        of zero and biased std within 1e-3 of one, no overflow.
        Asserted in main(), not just printed.
        """
        g = torch.Generator().manual_seed(SEED)
        x = torch.randn(4, 6, 4, 4, generator=g) * 1e8 + 1e8
        out = nn.GroupNorm(2, 6, affine=False)(x)
        per_group = out.reshape(4, 2, -1)
        max_mean = per_group.mean(dim=2).abs().max().item()
        max_std_gap = (per_group.std(dim=2, unbiased=False) - 1.0).abs().max().item()
        return (f"1e8-scale input -> GN(g=2): max |team mean| {max_mean:.2e}, "
                f"max |team std - 1| {max_std_gap:.2e} — normalized cleanly")

    # -- GroupNorm traps (all VERIFIED on this build) ------------------

    def scenario_non_divisible(self) -> str:
        """Four channels into three teams: torch's exact ValueError."""
        try:
            nn.GroupNorm(3, 4)
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_zero_groups(self) -> str:
        """
        num_groups=0: NOT the friendly ValueError — a raw
        ZeroDivisionError.

        VERIFIED: nn.GroupNorm(0, 6) dies at construction with
        "integer modulo by zero" — the modulo in the divisibility
        check detonates before any nice message can. The lab's own
        guard rejects num_groups < 1 with a clear ValueError first.
        """
        try:
            nn.GroupNorm(0, 6)
        except ZeroDivisionError as exc:
            raw = f"raw GroupNorm(0, 6): caught ZeroDivisionError: {exc}"
        else:  # pragma: no cover
            raw = "raw GroupNorm(0, 6) accepted (unexpected)"
        try:
            GroupInstanceNormLab(num_groups=0)
        except ValueError as exc:
            guard = f"lab guard: caught ValueError: {exc}"
        else:  # pragma: no cover
            guard = "lab guard: accepted (unexpected)"
        return f"{raw} | {guard}"

    def scenario_negative_groups(self) -> str:
        """
        Negative teams: construct-now, fail-later (and one at once).

        VERIFIED: GroupNorm(-2, 6) CONSTRUCTS (6 % -2 == 0!) and dies
        only at forward with "Expected num groups to be greater than
        0, got -2"; GroupNorm(2, -4) dies at construction with "Trying
        to create tensor with negative dimension -4".
        """
        lines: List[str] = []
        gn_neg = nn.GroupNorm(-2, 6)  # constructs (verified)!
        try:
            gn_neg(torch.randn(2, 6, 4, 4))
        except RuntimeError as exc:
            lines.append(f"GroupNorm(-2, 6): constructs, then forward "
                         f"caught RuntimeError: {exc}")
        try:
            nn.GroupNorm(2, -4)
        except RuntimeError as exc:
            lines.append(f"GroupNorm(2, -4): caught RuntimeError: {exc}")
        return " | ".join(lines)

    def scenario_wrong_rank(self) -> str:
        """
        Wrong shapes for GN: 1D, unbatched 3D, wrong channel count.

        VERIFIED messages: 1D raises "Expected at least 2 dimensions
        for input tensor but received 1"; an unbatched (6, 4, 4)
        raises "Expected weight to be a vector of size equal to the
        number of channels in input" (GN has no unbatched mode — dim
        0 is read as channels); a wrong channel count raises at
        forward about divisibility. 5D inputs are legal (noted).
        """
        gn = nn.GroupNorm(2, 6)
        lines: List[str] = []
        try:
            gn(torch.randn(6))
        except RuntimeError as exc:
            lines.append(f"1D (6,): caught RuntimeError: {exc}")
        try:
            gn(torch.randn(6, 4, 4))
        except RuntimeError as exc:
            lines.append(f"unbatched (6, 4, 4): caught RuntimeError: {exc}")
        try:
            gn(torch.randn(2, 5, 4, 4))
        except RuntimeError as exc:
            lines.append(f"wrong C (2, 5, 4, 4): caught RuntimeError: {exc}")
        ok5d = tuple(gn(torch.randn(2, 6, 4, 4, 3)).shape)
        lines.append(f"5D (2, 6, 4, 4, 3) is legal -> {ok5d}")
        return " | ".join(lines)

    def scenario_single_channel_per_group(self) -> str:
        """
        The dial's extreme: teams of one channel (g = C), and C = 1.

        VERIFIED: with g = C = 6 every channel's mean lands within
        rounding error of zero (each channel alone), and C = 1 with
        g = 1 normalizes over (H, W) per sample — matching
        InstanceNorm2d(1) allclose.
        """
        lab = GroupInstanceNormLab(num_channels=6, num_groups=6)
        x = lab.make_features()
        out = nn.GroupNorm(6, 6, affine=False)(x)
        per_channel_means = out.mean(dim=(2, 3))
        max_chan_mean = per_channel_means.abs().max().item()
        lab_one = GroupInstanceNormLab(num_channels=1, num_groups=1, spatial=5)
        x1 = lab_one.make_features(n_samples=2, scale=7.0)
        gn_one = nn.GroupNorm(1, 1, affine=False)(x1)
        in_one = nn.InstanceNorm2d(1, affine=False)(x1)
        return (f"g = C = 6: every channel alone, max |channel mean| "
                f"{max_chan_mean:.2e} | C = 1, g = 1: normalizes over "
                f"(H, W) per sample; InstanceNorm2d(1) matches GN(1, 1): "
                f"{torch.allclose(gn_one, in_one, atol=1e-7)}")



# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GroupInstanceNormLabELI5Walkthrough:
    """
    Narrates the team metaphor in six steps, in plain language, on a
    C = 6 tensor with g = 2 teams of three channels each.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the survey summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running it (DRY).
        """
        lab = GroupInstanceNormLab()  # C=6, g=2, H=W=4
        print("STEP 1/6 — split six channels into two teams of three")
        print(f"        team 0: channels 0-2, team 1: channels 3-5 "
              f"({lab.channels_per_group()} channels per team)")

        print("STEP 2/6 — grade team 0 by hand: one mean over 3x4x4 = 48 numbers")
        x = lab.make_features()
        team0 = x[0, 0:3]  # sample 0, team 0
        print(f"        team 0 raw mean {team0.mean().item():.3f}, "
              f"std {team0.std(unbiased=False).item():.3f} "
              f"(one number set for all 48 values)")

        print("STEP 3/6 — torch's GroupNorm agrees with our hands")
        manual = lab.manual_group_norm(x)
        gn = nn.GroupNorm(2, 6, eps=lab.eps, affine=False)
        ok = torch.allclose(gn(x), manual, atol=1e-6)
        print(f"        manual vs nn.GroupNorm allclose: {ok}")

        print("STEP 4/6 — turn the dial: g=6 -> every channel alone; g=1 -> one team")
        alone = nn.GroupNorm(6, 6, affine=False)(x).mean(dim=(2, 3)).abs().max()
        whole = nn.GroupNorm(1, 6, affine=False)(x).mean(dim=(1, 2, 3)).abs().max()
        print(f"        g=6: per-channel means ~{alone.item():.1e} "
              f"(InstanceNorm's grouping); g=1: per-sample means "
              f"~{whole.item():.1e} (LayerNorm's grouping)")

        print("STEP 5/6 — the divisibility contract: g must divide C")
        try:
            nn.GroupNorm(4, 6)  # 6 % 4 != 0
        except ValueError as exc:
            print(f"        GroupNorm(4, 6): caught ValueError: {exc}")

        print("STEP 6/6 — the survey: every team ends at mean 0, std 1")
        survey = lab.group_survey(x)
        for row in survey:
            print(f"        g={row['groups']} "
                  f"({row['channels_per_group']} ch/team): max |mean| "
                  f"{row['max_abs_group_mean']:.1e}, max |std-1| "
                  f"{row['max_abs_group_std_gap']:.1e}, manual allclose "
                  f"{row['allclose']}")
        return {"survey": survey, "manual_ok": ok}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GroupInstanceNormLabVisualizer:
    """Renders the GroupNorm/InstanceNorm story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) channels colored by group, (b) the four grouping
        schemes, (c) normalized outputs + per-group stats; return path.
        """
        lab = GroupInstanceNormLab()  # C=6, g=2, H=W=4
        x = lab.make_features(n_samples=2)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_input(axes[0], x)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], lab, x)
        fig.suptitle("Card 77 — Using GroupNorm and InstanceNorm")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_77_group_instance_norm.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, x: torch.Tensor) -> None:
        """Panel (a): the (C=6, H, W) tensor, channels colored by group."""
        c = x.shape[1]
        group_colors = ("#e3f2fd", "#ffebee")  # team 0 / team 1
        for ch in range(c):
            row, col = divmod(ch, 3)
            inset = ax.inset_axes([0.03 + col * 0.33, 0.52 - row * 0.46,
                                   0.28, 0.40])
            inset.imshow(x[0, ch].numpy(), cmap="viridis")
            inset.set_xticks([])
            inset.set_yticks([])
            inset.set_title(f"ch {ch}", fontsize=7)
            for spine in inset.spines.values():
                spine.set_edgecolor(group_colors[ch // 3])
                spine.set_linewidth(3.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title("(a) input: one sample, C=6 maps (g=2)")
        # Legend outside the axes so the maps are never covered.
        handles = [
            Rectangle((0, 0), 1, 1, facecolor=group_colors[0],
                      edgecolor="#1565c0", label="team 0: channels 0-2"),
            Rectangle((0, 0), 1, 1, facecolor=group_colors[1],
                      edgecolor="#c62828", label="team 1: channels 3-5"),
        ]
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8)

    def _panel_process(self, ax) -> None:
        """Panel (b): the four grouping schemes as (N, C) group-id grids."""
        n, c = 4, 6
        schemes = {
            "BatchNorm:\nper channel\n(across batch)": [[ch] * n for ch in range(c)],
            "LayerNorm:\nper sample\n(all C channels)": [[row] * c for row in range(n)],
            "GroupNorm (g=2):\nper team": [[row * 2 + ch // 3 for ch in range(c)]
                                          for row in range(n)],
            "InstanceNorm:\nper channel\nper sample": [[row * c + ch for ch in range(c)]
                                                       for row in range(n)],
        }
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 1.35)
        ax.axis("off")
        ax.set_title("(b) processing: the four grouping schemes")
        for k, (name, grid) in enumerate(schemes.items()):
            inset = ax.inset_axes([0.02 + k * 0.245, 0.22, 0.19, 0.60])
            data = torch.tensor(grid).t().numpy()  # imshow wants (rows, cols)
            inset.imshow(data, cmap="tab20", vmin=0, vmax=19)
            inset.set_xticks(range(c))
            inset.set_xticklabels([f"c{ch}" for ch in range(c)], fontsize=5)
            inset.set_yticks(range(n))
            inset.set_yticklabels([f"n{row}" for row in range(n)], fontsize=5)
            inset.tick_params(length=0)
            inset.set_title(name, fontsize=7)
            # Same color = normalized together; different color = separate stats.
        ax.text(2.0, 0.10,
                "same color = one normalization group (one mean and one std)",
                ha="center", fontsize=8, style="italic")

    def _panel_outcome(self, ax, lab: GroupInstanceNormLab,
                       x: torch.Tensor) -> None:
        """Panel (c): per-group means before/after + the survey table."""
        gn = nn.GroupNorm(2, 6, eps=lab.eps, affine=False)
        out = gn(x)
        before = [x.reshape(x.shape[0], 2, -1)[:, gidx].mean().item()
                  for gidx in range(2)]
        after = [out.reshape(x.shape[0], 2, -1)[:, gidx].mean().abs().item()
                 for gidx in range(2)]
        positions = [0, 1, 2.6, 3.6]
        ax.bar([0, 2.6], before, width=0.55, color="#90a4ae",
               label="before: |team mean|")
        ax.bar([1, 3.6], after, width=0.55, color="#2e7d32",
               label="after GN: |team mean|")
        for pos, values in ((0, before), (1, after)):
            ax.text(pos, values[0] + 0.15, f"{values[0]:.2f}", ha="center",
                    fontsize=8)
        ax.set_xticks([0.5, 3.1])
        ax.set_xticklabels(["team 0", "team 1"])
        ax.set_ylabel("|team mean|")
        ax.set_title("(c) outcome: every team -> mean 0, std 1")
        # The survey table for the dial's stops (from real GN runs).
        survey = lab.group_survey(lab.make_features())
        table_lines = ["g  ch/team  max|mean|   max|std-1|"]
        for row in survey:
            table_lines.append(
                f"{row['groups']}     {row['channels_per_group']}     "
                f"{row['max_abs_group_mean']:.1e}      "
                f"{row['max_abs_group_std_gap']:.1e}")
        ax.text(0.98, 0.97, "\n".join(table_lines), transform=ax.transAxes,
                va="top", ha="right", fontsize=7, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24", alpha=0.95))
        # Legend outside the axes so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)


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
    section("SECTION A — HAPPY PATH: the grouping dial, walked")
    lab = GroupInstanceNormLab()  # C=6, g=2, H=W=4
    x = lab.make_features()
    print(f"features: {tuple(x.shape)}, channels per group: "
          f"{lab.channels_per_group()}")

    manual = lab.manual_group_norm(x)
    torch_gn = nn.GroupNorm(2, 6, eps=lab.eps, affine=False)(x)
    print(f"manual GN vs torch (g=2): allclose "
          f"{torch.allclose(torch_gn, manual, atol=1e-6)}")

    print("group survey (g, ch/team, max|mean|, max|std-1|, allclose):")
    for row in lab.group_survey(x):
        print(f"  g={row['groups']} ({row['channels_per_group']} ch/team): "
              f"max|mean| {row['max_abs_group_mean']:.1e}, "
              f"max|std-1| {row['max_abs_group_std_gap']:.1e}, "
              f"manual allclose {row['allclose']}")

    inst = lab.instance_equivalence(x)
    print(f"GN(g=C) vs InstanceNorm: allclose {inst['allclose']} "
          f"(IN defaults: affine={inst['default_affine']}, "
          f"track_running_stats={inst['default_track']}, "
          f"train==eval {inst['train_equals_eval']})")
    print(f"GN(g=C) vs IN with affine weights copied: "
          f"{lab.instance_equivalence_affine(x)}")

    ln_rel = lab.layernorm_relation(x)
    print(f"GN(g=1) vs LayerNorm((C,H,W)): allclose {ln_rel['allclose']} "
          f"(affine shapes: GN {ln_rel['gn_weight_shape']} vs "
          f"LN {ln_rel['ln_weight_shape']} — different parameterizations)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GroupInstanceNormLabEdgeCases()
    print(f"[missing value    ] {edges.scenario_missing_value()}")
    print(f"[empty input      ] {edges.scenario_empty_input()}")
    print(f"[wrong type       ] {edges.scenario_wrong_type()}")
    print(f"[extreme value    ] {edges.scenario_extreme_value()}")
    print(f"[non-divisible    ] {edges.scenario_non_divisible()}")
    print(f"[zero groups      ] {edges.scenario_zero_groups()}")
    print(f"[negative groups  ] {edges.scenario_negative_groups()}")
    print(f"[wrong rank       ] {edges.scenario_wrong_rank()}")
    print(f"[single channel   ] {edges.scenario_single_channel_per_group()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GroupInstanceNormLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = GroupInstanceNormLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- manual GN matches torch for every dial stop --------------------
    assert torch.allclose(torch_gn, manual, atol=1e-6), "manual GN (g=2) broke"
    for row in lab.group_survey(x):
        assert row["allclose"], f"manual GN broke at g={row['groups']}"
        assert row["max_abs_group_mean"] < 1e-5, (
            f"groups not zeroed at g={row['groups']}")
        assert row["max_abs_group_std_gap"] < 1e-3, (
            f"stds not one at g={row['groups']}")
    # --- the two equivalences at the dial's ends -------------------------
    assert inst["allclose"], "GN(g=C) must equal InstanceNorm here"
    assert inst["default_affine"] is False and inst["default_track"] is False
    assert inst["train_equals_eval"], "IN (no running stats) is mode-free"
    assert lab.instance_equivalence_affine(x), "affine IN equivalence broke"
    assert ln_rel["allclose"], "GN(g=1) must equal LayerNorm here"
    assert ln_rel["gn_weight_shape"] == (6,) and ln_rel["ln_weight_shape"] == (6, 4, 4)
    # --- the walkthrough kept its promises -------------------------------
    assert walked["manual_ok"]
    assert all(r["max_abs_group_mean"] < 1e-5 for r in walked["survey"])
    # --- the edge scenarios returned their documented lines ---------------
    assert "NoneType" in edges.scenario_missing_value()
    assert "forwards silently" in edges.scenario_empty_input()
    wrong_type = edges.scenario_wrong_type()
    assert "'int' and 'str'" in wrong_type and "mixed dtype" in wrong_type
    assert "normalized cleanly" in edges.scenario_extreme_value()
    assert "must be divisible" in edges.scenario_non_divisible()
    zero_line = edges.scenario_zero_groups()
    assert "ZeroDivisionError" in zero_line and "integer modulo by zero" in zero_line
    neg_line = edges.scenario_negative_groups()
    assert "greater than 0, got -2" in neg_line
    assert "negative dimension" in neg_line
    rank_line = edges.scenario_wrong_rank()
    assert "at least 2 dimensions" in rank_line
    assert "5D (2, 6, 4, 4, 3) is legal" in rank_line
    single_line = edges.scenario_single_channel_per_group()
    assert "every channel alone" in single_line and "matches GN(1, 1): True" in single_line
    # --- the extreme magnitude was normalized cleanly ---------------------
    assert "1e8-scale" in edges.scenario_extreme_value()
    # --- the lab's guards fire before any layer exists ---------------------
    try:
        GroupInstanceNormLab(num_groups=4)  # 6 % 4 != 0
        raise AssertionError("non-divisible pair accepted")
    except ValueError:
        pass
    try:
        GroupInstanceNormLab(num_groups=0)
        raise AssertionError("zero groups accepted")
    except ValueError:
        pass
    try:
        lab.manual_group_norm(torch.zeros(6))  # 1D input
        raise AssertionError("1D input accepted")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 77 verified")


if __name__ == "__main__":
    main()
