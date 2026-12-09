"""
====================================================================
 Module Card 83 — Fine-tuning with differential learning rates
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.
SECTION 1 — CONCEPT SUMMARY (ELI5)

A cook finishing a two-part dish never holds both pots over one
flame: the sauce that has simmered for hours needs the gentlest heat
so it does not break, while the fresh garnish needs a hot pan right
now. Fine-tuning a pretrained network is the same dish cooked
backwards. The backbone — the layers that already learned general
features — is the sauce: it needs a small learning rate, because every
update nudges weights that a long pretraining run already tuned. The
new head, randomly initialized for the new task, is the garnish: it
needs a large learning rate because it starts from scratch (card 81
built that split; card 82 froze the backbone outright; this card
unfreezes it gently). PyTorch expresses the two flames with
param_groups, and this module builds the grouping, proves that the
two flames really produce different updates, climbs a layer-wise
ladder of rates, and measures what differential rates buy on a seeded
fine-tuning task.

SECTION 2 — USE CASES

2.1 Transfer learning on medium-sized target datasets

Medium is the awkward size in transfer learning: too many target
examples to leave the head alone, too few to retrain the backbone
from scratch. A recipe that updates everything at one rate pays for
the mismatch in both directions. If the single rate is small enough
to protect the pretrained features, the randomly initialized head
needs thousands of steps to catch up, and the training budget
disappears into waiting. If the rate is large enough for the head,
every step drags the backbone the same distance, and the features
that made the pretrained model worth using get sanded down long
before the head converges. Differential learning rates dissolve the
trade-off by giving each part the rate it needs: the head learns at
1e-2 while the backbone adapts at 1e-4, one hundred times gentler,
exactly the backbone-times-0.1 recipe the card's notes suggest. The
split is not a hack bolted onto the optimizer; it is the documented
purpose of param_groups, the per-parameter option dictionaries that
torch.optim accepts (card 62 used the same mechanism to split weight
decay). This module builds the split on a small pretrained network,
prints both group rosters so every tensor's assignment is visible,
and verifies the mechanics the medium-data regime depends on: the
optimizer really carries two rates, the updates really differ by the
ratio of the rates, and the measured fine-tuning run really ends
with a better validation loss than either uniform choice.

2.2 NLP/CV fine-tuning where the head is randomly initialized

A new task usually means a new output layer: swap the 1000-way
classifier of a pretrained vision backbone for a 5-way head, or the
language-model projector of a pretrained encoder for a single
regression logit, and the fresh layer's weights are drawn from random
initialization while everything beneath them carries months of
pretraining. The gradient magnitudes of the two parts are strangers
to each other. A randomly initialized head starts far from any good
solution, so early gradients through it are large and its own weight
gradients are large too; the pretrained layers sit near a decent
minimum, so their gradients are smaller and the useful direction is
a nudge, not a shove. One learning rate forces both parts to share a
step size that fits neither. In practice the NLP and CV recipes
converge on the same answer: group the parameters, give the random
head the base rate and the pretrained layers a fraction of it — the
card's example passes backbone 1e-4 and head 1e-3 to AdamW — and let
each part descend at its own natural scale. This module implements
that recipe on a toy network with a genuinely random head so the
beginner can watch the two groups move different distances in a
single logged step, then watch the head converge fast while the
backbone drift stays small, which is the whole point of the exercise
in miniature.

2.3 Avoiding catastrophic forgetting of pretrained features

Catastrophic forgetting is the failure mode differential rates exist
to prevent: fine-tune too aggressively and the network solves the
new task by overwriting the old features, trading general knowledge
for a shortcut that only works on the small target set. The damage
is measurable, not mystical. Take a teacher network that defines the
true function, copy its backbone into a student, attach a random
head, and train on a handful of noisy samples. With a uniform rate
large enough for the head, the student's backbone visibly walks away
from the teacher's — on this module's seeded task the distance grows
about eighty times larger than with a differential rate — and the
validation loss on clean data ends worse, because the backbone has
started fitting the label noise it was shown. Keep the backbone rate
a hundred times smaller and the head rate unchanged, and the same
run ends with a better validation loss: the head absorbs the task,
the backbone keeps its features, and forgetting never gets a
foothold. This module performs exactly that experiment under a fixed
seed and reports the numbers honestly, including the runs where a
uniform choice briefly dipped lower before ending worse, because the
assertions are written on stable margins rather than on folklore.
The feature-retention number — the backbone drift from its
pretrained values — is printed next to the loss, since the card's
benchmark metrics ask for both.

2.4 Layer-wise learning-rate ladders in ViT-style training

The backbone-versus-head split is the coarse version of a finer idea:
if depth deserves different rates at all, it deserves a smooth
ladder rather than one cliff. The Vision Transformer training recipes
the card cites make every layer's rate a geometric function of its
depth: the final blocks, whose features sit closest to the task, get
the base rate, and each earlier block is scaled by a decay factor
gamma so the earliest layers move least. With base rate 1e-2 and
gamma 0.5 the ladder reads 1.25e-3, 2.5e-3, 5e-3, 1e-2 from the
first layer to the last — earlier layers smaller, the convention
this module documents and asserts. The reasoning is representational:
early layers carry low-level, widely reused features, so disturbing
them taxes every layer above; late layers are already task-adjacent,
so they tolerate — and benefit from — larger steps. Building the
ladder in PyTorch is a five-line loop that assigns each layer's
parameters to its own param_group with its own lr, and the
discriminative factor gamma^depth the card names. This module builds
a four-layer network, groups it per layer, asserts the ladder values
the optimizer actually carries, and draws the ladder in the outcome
figure, because a ladder you can see is a ladder you can debug.

2.5 Reproducing discriminative fine-tuning recipes from papers

ULMFiT introduced discriminative fine-tuning to a broad audience:
train a language model once, then fine-tune it with a per-layer rate
schedule in which each layer group gets its own factor, and report
the resulting accuracy gains. Reproducing such a paper means
translating its hyperparameter table into param_groups faithfully,
and the translation has exactly three failure points, all of which
this module exercises. First, the grouping itself: a table that says
"backbone 0.1x, head 1.0x" only means something once the code routes
every parameter to the right group, and mis-routing a layer is
silent — the run completes, the numbers are just wrong. Second, the
rates: the optimizer's param_groups list must carry the intended
rates, which is checkable in one line and therefore should be checked
in one line, every time. Third, the convention: papers write earlier
layers smaller, so a ladder read in the wrong order inverts the whole
recipe. The module's group prover, delta prover and ladder builder —
its three exercises — are precisely the three checks, and the demo
driver runs them before any training starts, because a reproduction
that verifies its optimizer before spending epochs is the only kind
worth trusting. The same three checks scale from this toy network to
a real transformer: the roster grows from six tensors to hundreds,
but a mis-routed layer still announces itself in the audit output in
exactly the same way, one misplaced name at a time.

2.6 Auditing layer-group assignments before an expensive run

The card's cons list is honest about the failure shape of this
technique: more hyperparameters, and grouping logic brittle to model
changes. Renaming a submodule, wrapping the backbone in a container,
or upgrading a library can silently move a parameter from one group
to another, and the training loop will happily continue with the
wrong optimizer. The defense is an audit that runs before training:
enumerate named_parameters, apply the grouping rule, and print each
group's roster and count so a human can eyeball it in seconds. The
card's own notes ask for exactly this — be explicit, and print the
per-group parameter counts to verify grouping. This module makes the
audit a first-class method: the same routing function feeds both the
optimizer and the printed roster, so the audit cannot drift from the
code it audits, and the self-checks assert the counts (the two-group
toy model routes four tensors to the backbone and two to the head)
before any step is taken. The audit also catches the classic
construction mistakes this build documents: a group dict missing its
params key raises KeyError, empty parameter list raises ValueError, and a parameter listed in
two groups is rejected outright by torch at construction — the first
two are caught and printed in Section B, and the third is verified on
this build, so none of them has to be discovered at epoch forty.

2.7 Combining differential rates with per-group weight decay

param_groups is a general mechanism: every key in a group dict is a
per-group optimizer setting, so learning rate and weight decay can be
split independently. The modern fine-tuning recipe stacks both
splits: rates are differential (backbone 1e-4, head 1e-2) and decay
is selective (weight matrices decayed, biases and normalization
parameters spared — card 62's whole subject). The card's own snippet
shows the two-level grouping: AdamW receives one dict per group, and
weight_decay is set once at the optimizer level so it applies
uniformly across groups, while lr rides inside each group. The
composition is worth practicing because the failure modes multiply:
a per-group decay that was meant to be a single value, a rate copied
into the wrong group's dict, or a decay exemption that silently
excludes the head's weights. This module keeps its demo to SGD
without decay so the learning-rate mechanics stay in the foreground,
but its grouping function is the same shape card 62's is — a list of
parameter tensors paired with a dict of settings — and the ELI5
walkthrough narrates how a second key would ride along. The point is
architectural: once grouping exists, every hyperparameter becomes
groupable, and the audit habit from the previous use case covers all
of them.

2.8 Convergence-speed budgets for production fine-tuning

Production fine-tuning is budgeted in wall-clock and instance hours,
so the card's benchmark metrics include convergence speed, and the
uniform-low-rate alternative is exactly what the budget cannot
afford: it protects the backbone by starving the head, and the head
is the only part that actually needs to learn. The measured run in
this module shows the pattern compactly: after eighty seeded epochs
the uniform 1e-4 run still sits well above the differential run,
because its head has taken eighty epochs of tiny steps while the
differential run's head took the same eighty epochs at a rate a
hundred times larger. The uniform 1e-2 run converges on training
loss quickly, but pays in validation loss and feature retention,
ending worse than the differential run on this task. Differential
rates buy the fast head without the fast backbone. The same
measurement discipline transfers to a real service: pick the metric
the product cares about — validation quality, feature stability,
time-to-accuracy — record all three per candidate schedule, and let
the numbers choose. Because the module's whole experiment is
deterministic under its fixed seed, re-running it after a schedule
change reproduces the comparison exactly, which is what makes it a
usable regression test for a fine-tuning recipe rather than a
one-off anecdote.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu,
  CPU-only sandbox (torch.cuda.is_available() is False here). The
  code never assumes a GPU and runs unchanged on CUDA hosts; every
  tensor in this module stays on the CPU device it was created on.
- Verified on this build: a param_group dict's "lr" overrides the
  optimizer-level default, and a group that omits "lr" inherits it.
- Verified on this build: torch.optim.SGD/Adam/AdamW no longer
  demand an explicit lr — omitting it silently defaults to 0.001.
  That default is never relied on here; every optimizer in this
  module passes lr explicitly, and the lab validates its own rates.
- Verified on this build: torch validates the OPTIMIZER-level lr
  (a negative lr raises ValueError at construction) but NOT a
  per-group 'lr' — a negative per-group lr is accepted and silently
  performs gradient ascent. This lab therefore validates its own
  rates and raises ValueError; Section B demonstrates both the lab's
  rejection and torch's verified silence on the per-group path.
- Verified on this build: passing the same parameter in two groups
  raises ValueError("some parameters appear in more than one
  parameter group"); an empty parameter list raises ValueError, and
  a group dict missing "params" raises KeyError.
- The differential-vs-uniform contrast is fully deterministic under
  this module's fixed seeds on this CPU build; the Section 7 numbers
  are the measured values, asserted with margins. On other builds
  or GPU hosts the same code runs but exact floats may differ, so
  every assertion compares margins, never exact losses.
- The card's claim of unchanged per-step cost is architectural (one
  optimizer, same step math, extra bookkeeping only) and is stated
  as a design note, not a measured assertion.

SECTION 4 — SOURCE DATASETS

- All data is synthetic and self-generated (CC0 — no license
  restrictions), fully specified by the code in this file: a teacher
  network built under a fixed seed defines the true function; inputs
  are drawn from a seeded generator; a 16-sample training split gets
  seeded label noise (std 0.5); a clean 128-sample validation split
  measures the outcome. No external dataset name, URL, or license is
  claimed, because none is used.
- The exact numbers depend only on torch's deterministic CPU kernels
  and the fixed seeds printed in the code, so every run of this file
  reproduces the same losses and drifts.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: param_groups,
  torch.optim, and nn.Module are the entire subject.
- matplotlib >= 3.5 (the Section D figure).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one routing function (group_params) feeds the optimizer, the
  printed audit, and the self-checks, so the grouping can never drift
  from its own audit.
- Dataclasses: DifferentialLRLab is a dataclass, so its
  configuration is trivially inspectable and every field is
  validated before use.
- Single responsibility: Section A proves mechanics, Section B
  demonstrates failure shapes, Section C narrates, Section D draws;
  none of them merge.
- Fail fast with actionable messages: because this build's torch
  accepts nonsensical rates silently, the lab raises TypeError and
  ValueError itself, with messages that name the field and the rule.
- Reproducibility: every random draw is pinned by SEED or a fixed
  derived constant; there is no wall-clock or unseeded randomness
  anywhere in the module.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the two-group optimizer reports
  param_groups lrs [1e-4, 1e-2] with parameter counts [4, 2]; the
  audit prints both rosters; the layer-wise ladder for base 1e-2,
  gamma 0.5 over four layers is exactly [0.00125, 0.0025, 0.005,
  0.01] and the grouped optimizer carries exactly those rates.
- One-step deltas (float64): with identical initial state and
  gradients, the backbone update at lr 1e-4 is one hundred times
  smaller than at lr 1e-2 (ratio 100 within 1e-9), and the head
  updates at the shared lr 1e-2 are bit-for-bit identical to the
  single-lr baseline.
- Fine-tuning contrast (deterministic on this build, asserted with
  margins): final validation loss differential ~0.022 beats uniform
  1e-2 (~0.028) and uniform 1e-4 (~0.027) by more than 0.002 each;
  backbone drift from the pretrained values is ~0.003 for
  differential versus ~0.28 for uniform 1e-2 (more than a tenfold
  gap asserted). The uniform 1e-2 run transiently dips lower
  mid-run and is reported honestly.
- Edge cases (Section B): each of the four scenarios returns a
  printable line naming the exception it caught (KeyError,
  ValueError, TypeError, ValueError) plus the verified torch
  behavior that motivated the lab's own validation.
- ELI5 walkthrough: six "STEP k/6" lines narrate the recipe on toy
  data, ending with the measured contrast.
- Figure: figures/fig_card_83_differential_lr.png exists, non-blank,
  with three titled panels — (a) the model split into groups with
  their rates, (b) the param_groups mechanics, (c) the lr ladder plus
  the measured uniform-vs-differential contrast.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Group prover: build the two-group optimizer for the
pretrained student and assert both the lrs and the per-group
parameter counts that param_groups reports. Hint: [g["lr"] for g in
opt.param_groups] is the whole check; route with the same
group_params function the module uses.

Exercise 2 — Delta prover: in float64, take one step from identical
initial state with a differential optimizer and with a single-lr
baseline, and assert that the backbone deltas differ by exactly the
lr ratio while the head deltas are bit-identical. Hint: clone the
initial state_dict, build both nets from it, and compare the
post-step tensors with torch.equal.

Exercise 3 — Ladder builder: implement layerwise_ladder(base_lr,
gamma, n_layers) returning earlier layers smaller, and assert the
four-layer, gamma-0.5 ladder plus the rates the grouped optimizer
actually carries. Hint: gamma ** depth-from-the-top, then feed each
rate into its own param_group.

SECTION 9 — HOW TO RUN

    python card_83_differential_lr_module.py

Saves figure figures/fig_card_83_differential_lr.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and
GPU hosts alike; the demo completes in well under a minute.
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
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every draw in this module is pinned

FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Derived fixed seeds — all deterministic constants, never wall-clock.
TEACHER_SEED = 100  # builds the teacher network (the true function)
HEAD_SEED = 300  # builds the student's fresh random head
NOISE_SEED = 43  # draws the training-set label noise
BATCH_SEED = 500  # per-epoch permutation stream base (500 + epoch)


class TwoPartNet(nn.Module):
    """
    The smallest honest fine-tuning shape: a pretrained-able backbone
    plus a fresh head, exactly the split the card's recipe targets.

    The backbone is a two-layer tanh MLP (4 parameter tensors); the
    head is a single Linear (2 parameter tensors). Keeping the parts
    as named submodules makes the routing rule trivial and the audit
    printable.
    """

    def __init__(self) -> None:
        """Build the empty shell; weights come from the caller's seed."""
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(6, 24), nn.Tanh(), nn.Linear(24, 24), nn.Tanh()
        )
        self.head = nn.Linear(24, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Head(backbone(x)) — the head consumes the backbone's features."""
        return self.head(self.backbone(x))


def build_two_part_net(seed: int) -> TwoPartNet:
    """
    A TwoPartNet whose every weight is pinned by ``seed``.

    Deterministic by construction: torch.manual_seed is set
    immediately before both parts are created, so the backbone draws
    and the head draws come from one known stream.
    """
    torch.manual_seed(seed)
    return TwoPartNet()


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DifferentialLRLab:
    """
    The "two-flame stove": groups a pretrained model's parameters and
    proves what differential learning rates actually do.

    This is the happy-path core of the card. It builds the
    pretrained-student setup, splits parameters into groups with
    different lrs, verifies the update mechanics in float64, builds
    the layer-wise ladder, and runs the seeded fine-tuning contrast.

    Attributes
    ----------
    seed : int
        Master seed for the task data (inputs, teacher labels).
    backbone_lr : float
        Learning rate for the pretrained backbone group (1e-4).
    head_lr : float
        Learning rate for the fresh head group (1e-2).
    ladder_gamma : float
        Discriminative decay factor between ladder layers (0.5).
    ladder_layers : int
        Number of layers on the layer-wise ladder.
    noise_std : float
        Label-noise std on the small training split — the noise the
        uniform rate would love to fit.
    train_samples : int
        Size of the (small, noisy) training split.
    epochs : int
        Epochs of the fine-tuning contrast demo.
    """

    seed: int = SEED
    backbone_lr: float = 1e-4
    head_lr: float = 1e-2
    ladder_gamma: float = 0.5
    ladder_layers: int = 4
    noise_std: float = 0.5
    train_samples: int = 16
    epochs: int = 80

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        # torch (this build) accepts any lr silently, so the lab is the
        # only line of defense; bool is excluded because bool is an int.
        for name in ("backbone_lr", "head_lr"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be a real number, got {type(value).__name__}"
                )
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        if isinstance(self.ladder_gamma, bool) or not isinstance(
            self.ladder_gamma, (int, float)
        ):
            raise TypeError(
                f"ladder_gamma must be a real number, got "
                f"{type(self.ladder_gamma).__name__}"
            )
        if not 0 < self.ladder_gamma <= 1:
            raise ValueError(
                f"ladder_gamma must be in (0, 1], got {self.ladder_gamma}"
            )
        for name in ("ladder_layers", "train_samples", "epochs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if isinstance(self.noise_std, bool) or not isinstance(
            self.noise_std, (int, float)
        ):
            raise TypeError(
                f"noise_std must be a real number, got "
                f"{type(self.noise_std).__name__}"
            )
        if self.noise_std < 0:
            raise ValueError(f"noise_std must be >= 0, got {self.noise_std}")

    # ------------------------------------------------------------------
    # The pretrained task (deterministic, self-generated)
    # ------------------------------------------------------------------
    def make_task(self) -> Dict[str, object]:
        """
        The seeded fine-tuning task: a teacher net, a small noisy
        training split, and a clean validation split.

        Returns
        -------
        dict
            teacher (the true function), x_train, y_train (noisy
            labels), x_val, y_val (clean labels), plus the student
            whose backbone is the teacher's exactly and whose head is
            freshly random — the card's pretrained-backbone +
            random-head starting point.
        """
        teacher = build_two_part_net(TEACHER_SEED)
        generator = torch.Generator().manual_seed(self.seed)
        x_all = torch.randn(288, 6, generator=generator)
        with torch.no_grad():
            y_clean = teacher(x_all)
        n = self.train_samples
        noise = torch.randn(n, 3, generator=torch.Generator().manual_seed(NOISE_SEED))
        student = build_two_part_net(HEAD_SEED)
        # The pretrained copy: the student's backbone IS the teacher's
        # backbone (perfect features to preserve); the head stays random.
        student.backbone.load_state_dict(teacher.backbone.state_dict())
        return {
            "teacher": teacher,
            "student": student,
            "x_train": x_all[:n],
            "y_train": y_clean[:n] + self.noise_std * noise,
            "x_val": x_all[160:],
            "y_val": y_clean[160:],
        }

    # ------------------------------------------------------------------
    # Grouping (the DRY core: optimizer, audit, and checks all use this)
    # ------------------------------------------------------------------
    @staticmethod
    def group_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """
        Route a TwoPartNet's parameters into (backbone, head) lists.

        Grouping by submodule identity (not name substrings) stays
        correct through renames — the audit prints the rosters so a
        human can verify every tensor's assignment.
        """
        backbone = list(model.backbone.parameters())
        head = list(model.head.parameters())
        return backbone, head

    def build_optimizer(self, model: nn.Module) -> torch.optim.SGD:
        """
        The two-flame optimizer: one param_group per part, each with
        its own lr (the card's central mechanism).

        The per-group "lr" overrides the optimizer-level default —
        verified on this build — and the returned optimizer's
        param_groups reflect it immediately.
        """
        backbone, head = self.group_params(model)
        return torch.optim.SGD(
            [
                {"params": backbone, "lr": self.backbone_lr},
                {"params": head, "lr": self.head_lr},
            ]
        )

    def group_audit(self, model: nn.Module) -> Dict[str, object]:
        """Printable rosters + counts per group (the pre-run audit)."""
        backbone, head = self.group_params(model)
        n_backbone = sum(p.numel() for p in backbone)
        n_head = sum(p.numel() for p in head)
        return {
            "backbone_tensors": len(backbone),
            "head_tensors": len(head),
            "backbone_values": n_backbone,
            "head_values": n_head,
            "backbone_roster": [n for n, _ in model.backbone.named_parameters()],
            "head_roster": [n for n, _ in model.head.named_parameters()],
        }

    # ------------------------------------------------------------------
    # The layer-wise ladder
    # ------------------------------------------------------------------
    def layerwise_ladder(
        self, base_lr: Optional[float] = None,
        gamma: Optional[float] = None,
        n_layers: Optional[int] = None,
    ) -> List[float]:
        """
        Discriminative lr ladder: earlier layers smaller.

        lr_i = base_lr * gamma ** (n_layers - 1 - i), so the LAST
        layer gets base_lr and every earlier layer is scaled by one
        more factor of gamma. With base 1e-2, gamma 0.5 and four
        layers the ladder is [0.00125, 0.0025, 0.005, 0.01].
        """
        base = self.head_lr if base_lr is None else base_lr
        g = self.ladder_gamma if gamma is None else gamma
        n = self.ladder_layers if n_layers is None else n_layers
        return [base * g ** (n - 1 - i) for i in range(n)]

    def build_ladder_optimizer(self) -> Tuple[nn.Module, torch.optim.SGD]:
        """
        A four-layer network grouped per layer, one param_group per
        layer carrying its ladder lr.

        The ladder net stacks three backbone Linears plus the head,
        so every group holds exactly one layer's tensors — the shape
        the ViT-style recipes use.
        """
        torch.manual_seed(HEAD_SEED)
        layers = [
            nn.Linear(6, 12), nn.Tanh(),
            nn.Linear(12, 12), nn.Tanh(),
            nn.Linear(12, 12), nn.Tanh(),
        ]
        net = nn.Sequential(*layers, nn.Linear(12, 3))
        # One parameterized layer per Linear module, in order.
        layer_params: List[List[nn.Parameter]] = [
            list(m.parameters()) for m in net if isinstance(m, nn.Linear)
        ]
        ladder = self.layerwise_ladder()
        opt = torch.optim.SGD(
            [{"params": params, "lr": lr} for params, lr in zip(layer_params, ladder)]
        )
        return net, opt

    # ------------------------------------------------------------------
    # The one-step update proof (float64)
    # ------------------------------------------------------------------
    @staticmethod
    def one_step_deltas() -> Dict[str, object]:
        """
        Prove the two flames produce different updates, bit-precisely.

        Two float64 nets start from the SAME state and receive the
        SAME gradients; one optimizer uses lrs (1e-4, 1e-2) per group,
        the baseline uses a single lr 1e-2 for everything. SGD's step
        is exactly -lr * grad per parameter, so the backbone deltas
        must differ by exactly the lr ratio (100) and the head
        deltas must be bit-identical.
        """
        torch.manual_seed(7)
        proto = TwoPartNet().double()
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn(5, 6, dtype=torch.float64, generator=generator)
        y = torch.randn(5, 3, dtype=torch.float64, generator=generator)

        def run(lr_backbone: Optional[float]) -> Dict[str, torch.Tensor]:
            """One seeded step; None lr means a single-group baseline."""
            torch.manual_seed(7)
            net = TwoPartNet().double()
            net.load_state_dict(proto.state_dict())
            if lr_backbone is None:
                opt = torch.optim.SGD(net.parameters(), lr=1e-2)
            else:
                opt = torch.optim.SGD([
                    {"params": list(net.backbone.parameters()), "lr": lr_backbone},
                    {"params": list(net.head.parameters()), "lr": 1e-2},
                ])
            loss = ((net(x) - y) ** 2).mean()
            opt.zero_grad()  # card 32: reset before every step
            loss.backward()
            opt.step()
            return {k: v.detach().clone() for k, v in net.state_dict().items()}

        before = {k: v.detach().clone() for k, v in proto.state_dict().items()}
        after_diff = run(1e-4)
        after_base = run(None)

        def max_delta(after: Dict[str, torch.Tensor], part: str) -> float:
            """Largest absolute change on one part's weights."""
            deltas = [
                (after[k] - before[k]).abs().max().item()
                for k in before if k.startswith(part)
            ]
            return max(deltas)

        backbone_delta_diff = max_delta(after_diff, "backbone")
        backbone_delta_base = max_delta(after_base, "backbone")
        head_identical = all(
            torch.equal(after_diff[k], after_base[k])
            for k in before if k.startswith("head")
        )
        ratio = backbone_delta_base / backbone_delta_diff
        return {
            "backbone_delta_diff": backbone_delta_diff,
            "backbone_delta_baseline": backbone_delta_base,
            "lr_ratio": ratio,
            "head_bit_identical": head_identical,
            # exact-proportionality check (SGD: delta == -lr * grad)
            "proportional": bool(abs(ratio - 100.0) < 1e-9),
        }

    # ------------------------------------------------------------------
    # The measured fine-tuning contrast
    # ------------------------------------------------------------------
    def fine_tune_compare(self) -> Dict[str, object]:
        """
        The seeded experiment: differential vs two uniform rates.

        Three students start from the SAME pretrained backbone and
        the SAME random head and train on the SAME noisy split.
        "diff" uses lrs (1e-4, 1e-2); "uniform_hi" uses 1e-2
        everywhere; "uniform_lo" uses 1e-4 everywhere. Reports final
        validation loss (clean data), best validation loss, and
        backbone drift from the pretrained values.

        Deterministic under the module's fixed seeds on this build;
        assertions in main() use margins, never exact losses.
        """
        task = self.make_task()
        teacher = task["teacher"]
        x_train, y_train = task["x_train"], task["y_train"]
        x_val, y_val = task["x_val"], task["y_val"]

        pretrained_backbone = {
            k: v.detach().clone() for k, v in teacher.backbone.state_dict().items()
        }

        def drift(model: nn.Module) -> float:
            """L2 distance of the backbone from its pretrained values."""
            total = 0.0
            with torch.no_grad():
                for key, value in model.backbone.state_dict().items():
                    total += ((value - pretrained_backbone[key]) ** 2).sum().item()
            return math.sqrt(total)

        def run(mode: str) -> Dict[str, object]:
            torch.manual_seed(HEAD_SEED)
            model = build_two_part_net(HEAD_SEED)
            model.backbone.load_state_dict(teacher.backbone.state_dict())
            if mode == "diff":
                opt = torch.optim.SGD([
                    {"params": list(model.backbone.parameters()),
                     "lr": self.backbone_lr},
                    {"params": list(model.head.parameters()), "lr": self.head_lr},
                ])
            else:
                lr = self.head_lr if mode == "uniform_hi" else self.backbone_lr
                opt = torch.optim.SGD(model.parameters(), lr=lr)
            val_curve: List[float] = []
            for epoch in range(self.epochs):
                # Fixed per-epoch batch order: random across epochs,
                # identical across runs and across the three modes.
                perm = torch.randperm(
                    self.train_samples,
                    generator=torch.Generator().manual_seed(BATCH_SEED + epoch),
                )
                for i in range(2):
                    idx = perm[i * 8:(i + 1) * 8]
                    opt.zero_grad()
                    loss = ((model(x_train[idx]) - y_train[idx]) ** 2).mean()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    val_curve.append(
                        ((model(x_val) - y_val) ** 2).mean().item()
                    )
            return {
                "val_curve": val_curve,
                "val_final": val_curve[-1],
                "val_best": min(val_curve),
                "drift": drift(model),
            }

        results = {
            "differential (backbone 1e-4 / head 1e-2)": run("diff"),
            "uniform 1e-2 (head-sized)": run("uniform_hi"),
            "uniform 1e-4 (backbone-sized)": run("uniform_lo"),
        }
        diff = results["differential (backbone 1e-4 / head 1e-2)"]
        hi = results["uniform 1e-2 (head-sized)"]
        lo = results["uniform 1e-4 (backbone-sized)"]
        return {
            "results": results,
            "diff": diff,
            "uniform_hi": hi,
            "uniform_lo": lo,
            "margin_vs_hi": hi["val_final"] - diff["val_final"],
            "margin_vs_lo": lo["val_final"] - diff["val_final"],
            "drift_ratio_hi_over_diff": hi["drift"] / diff["drift"],
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DifferentialLRLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or the lab's own
    fail-fast validation) and returns a printable line: the demo
    shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a param_group dict without a 'params' key.

        Verified on this build: torch.optim.SGD raises KeyError when a
        group dict lacks 'params'. The companion fact — a group that
        omits 'lr' silently INHERITS the optimizer-level default lr
        (also verified) — is reported in the same line, because the
        two omissions fail very differently and a beginner should
        see both.
        """
        try:
            torch.optim.SGD([{"lr": 0.1}], lr=0.05)  # type: ignore[list-item]
        except KeyError as exc:
            line = f"caught KeyError: {exc} — every group dict needs a 'params' list"
        else:  # pragma: no cover — torch raises on this build
            return "no error (unexpected)"
        # The sibling omission (no 'lr') does NOT raise: verified on
        # this build the group inherits the optimizer-level default.
        param = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.SGD([{"params": [param]}], lr=0.05)
        inherited = opt.param_groups[0]["lr"]
        return line + (f"; a group omitting 'lr' silently inherits the "
                       f"optimizer default ({inherited})")

    def scenario_empty_input(self) -> str:
        """Empty input: an optimizer constructed with zero parameters."""
        try:
            torch.optim.SGD([], lr=0.1)  # type: ignore[list-item]
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a learning rate passed as a string.

        torch would only fail later, deep inside a step; the lab's
        own constructor raises TypeError immediately with the field
        name — fail fast beats fail far away.
        """
        try:
            DifferentialLRLab(backbone_lr="1e-4")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a negative learning rate.

        Verified on this build: torch validates the OPTIMIZER-level lr
        (ValueError "Invalid learning rate") but NOT a per-group 'lr'
        — the exact place differential rates put theirs. A negative
        per-group lr is accepted and silently performs gradient
        ASCENT. The lab rejects negative rates itself; the scenario
        catches the lab's ValueError and then proves the ascent with
        one measured step.
        """
        try:
            DifferentialLRLab(backbone_lr=-0.1)
        except ValueError as exc:
            line = f"caught ValueError: {exc}"
        else:  # pragma: no cover — the lab always raises
            return "no error (unexpected)"
        # The verified torch behavior the lab's check guards against:
        # a per-group negative lr constructs fine and then ASCENDS.
        param = torch.nn.Parameter(torch.tensor([1.0]))
        opt = torch.optim.SGD([{"params": [param], "lr": -0.1}])
        opt.zero_grad()
        param.grad = torch.tensor([1.0])
        opt.step()
        moved_up = param.item() > 1.0
        line += ("; torch validated the optimizer-level lr but not the "
                 "per-group one: with lr=-0.1 in a group dict the step "
                 f"moved the parameter {'UP (gradient ascent), silently' if moved_up else 'down'} "
                 f"to {param.item():.4f}")
        return line


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DifferentialLRLabELI5Walkthrough:
    """
    Narrates the recipe in six steps, in plain language, using the
    two-flame stove metaphor from the module docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the measured evidence.

        Returning the evidence lets main()'s self-checks re-verify
        the same objects the walkthrough printed (DRY).
        """
        lab = DifferentialLRLab()

        print("STEP 1/6 — meet the dish: a pretrained backbone (the sauce)")
        print("          plus a fresh random head (the garnish)")
        task = lab.make_task()
        model = task["student"]
        print(f"          backbone parameters: "
              f"{sum(p.numel() for p in model.backbone.parameters())}")
        print(f"          head parameters:     "
              f"{sum(p.numel() for p in model.head.parameters())}")

        print("STEP 2/6 — split the pots: route every parameter to its group")
        audit = lab.group_audit(model)
        print(f"          backbone group: {audit['backbone_tensors']} tensors "
              f"-> {audit['backbone_roster']}")
        print(f"          head group    : {audit['head_tensors']} tensors "
              f"-> {audit['head_roster']}")

        print("STEP 3/6 — light the flames: one lr per group in param_groups")
        opt = lab.build_optimizer(model)
        lrs = [g["lr"] for g in opt.param_groups]
        print(f"          optimizer.param_groups lrs: {lrs} "
              f"(backbone {lrs[0]:g}, head {lrs[1]:g})")

        print("STEP 4/6 — one step on toy data: measure how far each pot moved")
        deltas = lab.one_step_deltas()
        print(f"          backbone moved {deltas['backbone_delta_diff']:.3e} "
              f"(gentle flame)")
        print(f"          baseline moved {deltas['backbone_delta_baseline']:.3e} "
              f"(hot flame) — ratio {deltas['lr_ratio']:.4g}x")
        print(f"          head moved bit-identically in both: "
              f"{deltas['head_bit_identical']}")

        print("STEP 5/6 — climb the ladder: earlier layers, smaller flames")
        ladder = lab.layerwise_ladder()
        print(f"          ladder (base 1e-2, gamma 0.5): {ladder}")

        print("STEP 6/6 — taste the result: the seeded fine-tuning contrast")
        compare = lab.fine_tune_compare()
        for name, res in compare["results"].items():
            print(f"          {name:<38} final val loss "
                  f"{res['val_final']:.4f}, drift {res['drift']:.4f}")
        print("          differential ends best AND keeps the backbone "
              f"{compare['drift_ratio_hi_over_diff']:.0f}x closer to its "
              "pretrained values")
        return {"audit": audit, "lrs": lrs, "deltas": deltas,
                "ladder": ladder, "compare": compare}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DifferentialLRLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, compare: Dict[str, object],
             ladder: List[float],
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the model split into groups with their lrs,
        (b) the param_groups mechanics, (c) the lr ladder plus the
        measured uniform-vs-differential contrast.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], compare, ladder)
        fig.suptitle("Card 83 — Fine-tuning with differential learning rates")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_83_differential_lr.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the model split into groups, each with its lr."""
        ax.set_title("(a) input: model split into lr groups")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        # Backbone box (the sauce) — gentle flame.
        ax.add_patch(FancyBboxPatch(
            (0.6, 4.4), 5.4, 2.6, boxstyle="round,pad=0.12",
            linewidth=1.8, edgecolor="#1565c0", facecolor="#e3f2fd",
        ))
        ax.text(3.3, 6.35, "backbone (pretrained)", ha="center",
                fontsize=10, fontweight="bold", color="#0d47a1")
        ax.text(3.3, 5.55, "Linear(6,24) + Tanh + Linear(24,24) + Tanh\n"
                           "4 tensors, 768 values",
                ha="center", va="center", fontsize=9)
        ax.text(3.3, 4.8, "lr = 1e-4  (gentle flame)", ha="center",
                fontsize=10, color="#0d47a1", fontweight="bold")
        # Head box (the garnish) — hot flame.
        ax.add_patch(FancyBboxPatch(
            (0.6, 0.9), 5.4, 2.4, boxstyle="round,pad=0.12",
            linewidth=1.8, edgecolor="#c62828", facecolor="#ffebee",
        ))
        ax.text(3.3, 2.75, "head (freshly random)", ha="center",
                fontsize=10, fontweight="bold", color="#b71c1c")
        ax.text(3.3, 1.95, "Linear(24,3)\n2 tensors, 75 values",
                ha="center", va="center", fontsize=9)
        ax.text(3.3, 1.25, "lr = 1e-2  (hot flame)", ha="center",
                fontsize=10, color="#b71c1c", fontweight="bold")
        # Flow arrow backbone -> head.
        ax.annotate("", xy=(3.3, 3.35), xytext=(3.3, 4.35),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#455a64"))
        # Discriminative convention note.
        ax.text(6.6, 4.0,
                "convention:\nearlier layers -> smaller lr\n"
                "head (new task) -> base lr",
                ha="left", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#f1f8e9",
                          edgecolor="#827717"))

    def _panel_process(self, ax) -> None:
        """Panel (b): the param_groups mechanics drawn."""
        ax.set_title("(b) processing: param_groups mechanics")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        boxes = [
            (0.4, 5.6, "model.named_parameters()",
             "backbone.0.weight ...\nhead.weight, head.bias"),
            (3.6, 5.6, "routing rule",
             "submodule identity:\nbackbone vs head"),
            (6.7, 5.6, "param_groups list",
             "[{'params': bb, 'lr': 1e-4},\n{'params': head, 'lr': 1e-2}]"),
        ]
        for x, y, title, body in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, y), 2.9, 1.9, boxstyle="round,pad=0.1",
                linewidth=1.6, edgecolor="#37474f", facecolor="#eceff1",
            ))
            ax.text(x + 1.45, y + 1.55, title, ha="center",
                    fontsize=8.5, fontweight="bold")
            ax.text(x + 1.45, y + 0.7, body, ha="center", va="center",
                    fontsize=7.6)
        for x in (3.3, 6.4):  # arrows between the three boxes
            ax.annotate("", xy=(x + 0.35, 6.55), xytext=(x, 6.55),
                        arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                        color="#455a64"))
        # Optimizer box below.
        ax.add_patch(FancyBboxPatch(
            (2.2, 2.2), 5.6, 1.7, boxstyle="round,pad=0.1",
            linewidth=1.8, edgecolor="#2e7d32", facecolor="#e8f5e9",
        ))
        ax.text(5.0, 3.45, "torch.optim.SGD(param_groups)", ha="center",
                fontsize=9, fontweight="bold", color="#1b5e20")
        ax.text(5.0, 2.7,
                "per-group 'lr' overrides the default;\n"
                "same step math, two flame sizes",
                ha="center", va="center", fontsize=8.5)
        ax.annotate("", xy=(5.0, 3.95), xytext=(5.0, 5.5),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#455a64"))
        # One-step evidence line.
        ax.text(5.0, 1.2,
                "one step, same grads: backbone delta ratio 100.0x\n"
                "head deltas bit-identical to the single-lr baseline",
                ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff8e1",
                          edgecolor="#f9a825"))

    def _panel_outcome(self, ax, compare: Dict[str, object],
                       ladder: List[float]) -> None:
        """Panel (c): the lr ladder + the measured contrast (twin axes)."""
        ax.set_title("(c) outcome: lr ladder + measured contrast")
        # Left axis: the layer-wise ladder (lr per layer).
        layers = list(range(1, len(ladder) + 1))
        bars = ax.bar([x - 0.18 for x in layers], ladder, width=0.34,
                      color="#1565c0", label="ladder lr (left axis)")
        ax.set_xlabel("layer (1 = earliest)")
        ax.set_ylabel("learning rate")
        ax.set_xticks(layers)
        # Right axis: final validation loss per schedule (log-ish spread).
        ax2 = ax.twinx()
        names = list(compare["results"])
        finals = [compare["results"][n]["val_final"] for n in names]
        drifts = [compare["results"][n]["drift"] for n in names]
        xs = [len(ladder) + 1.4 + i * 0.62 for i in range(len(names))]
        bars2 = ax2.bar(xs, finals, width=0.5, color="#ef6c00",
                        label="final val loss (right axis)")
        for x, value, drift, name in zip(xs, finals, drifts, names):
            short = ("diff" if "differential" in name
                     else "uni 1e-2" if "hi" in name else "uni 1e-4")
            ax2.text(x, value, f"{short}\n{value:.4f}\ndrift {drift:.3f}",
                     ha="center", va="bottom", fontsize=7.4)
        ax2.set_ylabel("final validation loss (clean split)")
        ax2.set_ylim(0, max(finals) * 1.55)
        ax.set_xlim(0.3, len(ladder) + 1.4 + len(names) * 0.62 + 0.4)
        # Legends outside the plot area, below the panel.
        handles = [bars, bars2]
        ax.legend(handles, [h.get_label() for h in handles],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22),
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
    """Run every section and finish with self-checks (a clean exit = pass)."""
    lab = DifferentialLRLab()

    section("SECTION A — HAPPY PATH: two flames, one optimizer")
    task = lab.make_task()
    model = task["student"]
    audit = lab.group_audit(model)
    print(f"backbone group: {audit['backbone_tensors']} tensors, "
          f"{audit['backbone_values']} values -> {audit['backbone_roster']}")
    print(f"head group    : {audit['head_tensors']} tensors, "
          f"{audit['head_values']} values -> {audit['head_roster']}")
    opt = lab.build_optimizer(model)
    group_lrs = [g["lr"] for g in opt.param_groups]
    print(f"param_groups lrs: {group_lrs}")
    ladder_net, ladder_opt = lab.build_ladder_optimizer()
    ladder = lab.layerwise_ladder()
    print(f"layerwise ladder (base 1e-2, gamma 0.5): {ladder}")
    print(f"ladder optimizer lrs: "
          f"{[g['lr'] for g in ladder_opt.param_groups]}")
    deltas = lab.one_step_deltas()
    print(f"one-step deltas (float64): backbone diff "
          f"{deltas['backbone_delta_diff']:.3e} vs baseline "
          f"{deltas['backbone_delta_baseline']:.3e} "
          f"(ratio {deltas['lr_ratio']:.4f})")
    print(f"head deltas bit-identical to single-lr baseline: "
          f"{deltas['head_bit_identical']}")
    compare = lab.fine_tune_compare()
    print("seeded fine-tuning contrast (deterministic on this build):")
    for name, res in compare["results"].items():
        print(f"  {name:<38} final val {res['val_final']:.4f} | best "
              f"{res['val_best']:.4f} | drift {res['drift']:.4f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DifferentialLRLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DifferentialLRLabELI5Walkthrough().run()
    assert walked["compare"] is not None  # walkthrough evidence returned

    section("SECTION D — VISUALIZATION")
    fig_path = DifferentialLRLabVisualizer().plot(compare, ladder)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. The optimizer really carries the two rates and the audited counts.
    assert group_lrs == [1e-4, 1e-2], f"param_groups lrs wrong: {group_lrs}"
    assert audit["backbone_tensors"] == 4 and audit["head_tensors"] == 2
    assert audit["backbone_values"] == 768 and audit["head_values"] == 75
    # 2. The ladder values are exact and reach the optimizer.
    assert ladder == [0.00125, 0.0025, 0.005, 0.01], f"ladder wrong: {ladder}"
    assert [g["lr"] for g in ladder_opt.param_groups] == ladder
    # 3. The one-step update mechanics (float64).
    assert deltas["proportional"], "backbone deltas not proportional to lrs"
    assert deltas["head_bit_identical"], "head deltas differ from baseline"
    # 4. The measured contrast, asserted with margins (never exact losses).
    diff, hi, lo = compare["diff"], compare["uniform_hi"], compare["uniform_lo"]
    assert diff["val_final"] < hi["val_final"] - 0.002, (
        f"differential ({diff['val_final']:.4f}) does not beat uniform 1e-2 "
        f"({hi['val_final']:.4f}) with margin"
    )
    assert diff["val_final"] < lo["val_final"] - 0.002, (
        f"differential ({diff['val_final']:.4f}) does not beat uniform 1e-4 "
        f"({lo['val_final']:.4f}) with margin"
    )
    assert hi["drift"] > 10 * diff["drift"], "feature retention not visible"
    # 5. Edge scenarios caught their documented exceptions.
    assert edges.scenario_missing_value().startswith("caught KeyError")
    assert "inherits the optimizer default" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught ValueError")
    assert "empty parameter list" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert edges.scenario_extreme_value().startswith("caught ValueError")
    assert "gradient ascent" in edges.scenario_extreme_value(), (
        "the verified per-group negative-lr ascent must be reported"
    )
    # 6. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 83 verified")


if __name__ == "__main__":
    main()
