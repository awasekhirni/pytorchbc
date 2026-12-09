"""
====================================================================
 Module Card 82 — Freezing backbone layers for feature extraction
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Freezing the backbone is like locking a car's engine and tuning only the
steering wheel: the engine (eleven million pretrained convolution
weights) keeps running exactly as the factory set it, while you adjust
the one part that decides where to go — the new classifier head. In
PyTorch a lock is one flag per parameter, requires_grad=False, set with
the requires_grad_() method. Autograd then skips those parameters when
it builds the graph, so a freshly frozen parameter's .grad stays None
after backward, and an optimizer that receives only trainable
parameters never touches the engine at all. This module locks a ResNet18
backbone layer by layer, counts exactly what can still learn, drives one
honest training step, and demonstrates every trap: stale gradients,
empty optimizers, and BatchNorm statistics that quietly keep moving
under a frozen surface.

SECTION 2 — USE CASES

2.1 Small target datasets where fine-tuning would overfit

The card's first scenario is the most common transfer-learning
situation in practice: you have a good pretrained backbone and a few
hundred labeled images, and every gradient step that touches the
backbone is a step toward memorizing the training set. Eleven million
parameters can absorb two hundred images completely, so full
fine-tuning does not learn your task — it learns your noise. Freezing
flips the economics: the frozen backbone contributes its features and
nothing else, and the only trainable object is a five-thousand-parameter
head (Linear(512, 10) on ResNet18, built by card 81's head replacer).
Overfitting surface shrinks by a factor of two thousand, and the
valuable signal in your small set is spent only where it can generalize.
This module demonstrates the whole chain on the seeded synthetic set:
freeze, count (the trainable ledger drops to exactly the head's 5,130
parameters), build an optimizer that receives only those, and train.
The freezing API itself is three lines — one loop over parameters, one
requires_grad_(False) — but the module shows why each line earns its
place: the count proves the loop worked, the optimizer contract proves
only trainable tensors are registered, and one backward pass proves the
frozen gradients really are absent. The same recipe scales unchanged
from this demo to a two-hundred-image medical set or a five-hundred-image
quality-control camera.

2.2 Compute-budget feature extraction baselines

The card's benchmark metrics name trainable parameter count, validation
accuracy, and training time and memory per epoch, and freezing improves
the last two by construction. A backward pass through a frozen backbone
does not exist: autograd never allocates gradient buffers for
parameters with requires_grad=False, so the memory bill drops by the
backbone's share and the compute bill drops to head-only arithmetic.
The extreme version of the saving is precomputation: because a frozen
backbone is a fixed function, its features for the whole dataset can be
computed once (under torch.no_grad, card 31) and cached, after which
every epoch trains the head against a stored matrix — card 81 showed a
forty-epoch head training finishing in hundredths of a second on cached
features. This module verifies the two claims a practitioner should
never take on faith: that the optimizer, built from trainable parameters
only, registers exactly the head's two tensors; and that a forward and
backward through the frozen model complete without error while every
backbone gradient stays None. As a baseline, frozen-feature extraction
is the cheapest honest experiment on any new dataset: it bounds what
"just reuse the features" achieves before anyone spends GPU budget
fine-tuning, and card 83's differential learning rates are the natural
next rung when the frozen ceiling is too low.

2.3 Building frozen embeddings for retrieval

Image search, deduplication, and clustering systems rarely want a
classifier at all — they want a fixed-length vector per image, and a
frozen backbone is a machine for producing exactly that. The pattern is
the one this module teaches with the lock turned all the way: replace
the classifier head with an identity (card 81 does this to expose the
512-dimensional features), freeze every parameter, run the model in
eval mode under no_grad, and store the output matrix. Because the
backbone is frozen, the embedding function is stable: the same image
maps to the same vector today and next month, which is what an
embedding index needs — a fine-tuned backbone would silently invalidate
every stored vector the moment its weights moved. The module's counting
tools are the audit trail for that contract: layer-by-layer, it shows
which parameters are locked, and the trainable count reaching zero
certifies the index is reproducible. Retrieval pipelines then compose:
frozen ResNet features, a similarity search (dot products, card 14), a
re-ranker trained on top — each stage cheap because the expensive stage
is computed once. The same stability argument powers feature caching
for Kaggle-style workflows and for serving: an embedding service built
on a frozen model needs no re-embedding pipeline after deploys. When the
domain shifts enough that the frozen features miss (medical images
against ImageNet statistics), the next step is selective unfreezing —
keep layer1 frozen, retrain layer4 — which is exactly use case 2.6's
story.

2.4 Freezing mechanics: requires_grad flags and the optimizer contract

Mechanically, freezing is a per-parameter boolean. Card 29 introduced
requires_grad; card 54 showed parameters as the tensors modules own.
This module assembles both into the transfer-learning contract in two
clauses. Clause one: p.requires_grad_(False) tells autograd to exclude
the parameter from the backward graph, so its .grad is never created.
Clause two: the optimizer must receive only parameters with
requires_grad=True, because torch.optim happily accepts frozen tensors
and will update any of them that happens to hold a gradient — the flag
does not guard the optimizer. The module demonstrates both clauses with
assertions: after freezing a ResNet18, every one of the 60 backbone
tensors reads requires_grad=False while the head's two read True, and
the optimizer's parameter groups hold exactly those two tensors.
Freezing all parameters is the boundary case, verified honestly here —
with an empirical correction to the usual story: the forward still
runs, but backward raises RuntimeError("element 0 of tensors does not
require grad and does not have a grad_fn") because no leaf requires
grad, an optimizer built before the freeze changes nothing, and a
fresh optimizer raises ValueError("optimizer got an empty parameter
list") —
the exact messages this build produces. The complementary method,
unfreeze (requires_grad_(True)), restores the flags in one loop, because
freezing is never destructive: it is a switch, not a delete. The
contract composes with everything later in the curriculum — schedulers
(card 63), weight decay (card 62), clipping (card 67) — all of them act
through the optimizer, which only ever saw the head.

2.5 The fresh-frozen .grad is None trap and stale gradients

Card 30 taught that .grad appears only for parameters that participated
in a backward pass; freezing adds the mirror-image rule every
practitioner eventually needs. Rule one, the fresh-frozen trap: a
parameter frozen before any backward ends that pass with .grad=None —
not zeros, None — and this module asserts it over the whole backbone
after one real training step. Rule two, the stale-gradient trap, is the
one that bites: freezing a parameter after a backward pass leaves its
old .grad in place, and optimizer.step() updates any parameter in its
groups whose .grad is not None, regardless of the requires_grad flag.
This module demonstrates the trap honestly on a toy net: freeze the
backbone after the first backward, call step(), and the frozen weight
changes anyway — printed, with numbers, before the fix is stated. The
fix has two clauses: freeze before the first backward (the fresh-frozen
rule), and never hand the optimizer tensors you intend to freeze — or
rebuild it when the trainable set changes, and zero the stale gradients
(card 32) in between. Rule three follows from rule one and matters for
logging: "a frozen parameter has .grad=None" is also the cheap runtime
assertion that freezing actually happened — a model whose "frozen" layer
suddenly reports .grad tensors has been unfrozen somewhere, or was never
frozen. These three rules are why freezing belongs in the curriculum
next to autograd itself rather than as a footnote to transfer learning.

2.6 Selective freezing by layer name and staged unfreezing

All-or-nothing freezing is the coarsest tool; the fine one freezes by
name. Every parameter carries a qualified name (card 54's
named_parameters), so "freeze everything except layer4 and the head" is
a one-line filter over those names, and this module implements it and
asserts the split: with keep=("layer4", "fc") on ResNet18, exactly
layer4's 8,393,728 parameters plus the head's 5,130 remain trainable
while everything earlier stays frozen. The reasoning is feature
hierarchy: early layers hold generic edges and textures that transfer
everywhere, so they are worth locking; the last residual stage holds
dataset-specific abstractions, so it adapts. Staged unfreezing is the
disciplined version of the same idea — train the head alone until it
converges, then unfreeze layer4 and continue at a smaller learning rate,
then layer3 if the data justifies it. The module's unfreeze method
restores every flag, and the refreeze by pattern demonstrates the
working loop: freeze, train, unfreeze more, train again. Card 83 turns
the final knob — differential learning rates, one rate per layer group
— which is preferable when you want everything trainable but the early
layers barely moving. Two traps get honest treatment here: a keep
pattern that matches nothing silently freezes the entire model (the
trainable-count assertion catches it), and partial unfreezing invalidates
any cached features from the fully-frozen phase, so the precompute trick
from card 81 must be retired the moment anything unfreezes.

2.7 Frozen parameters do not freeze BatchNorm statistics

The card's notes name the subtlest trap in the whole card family:
requires_grad=False stops gradient updates but does not stop BatchNorm's
running statistics. A BatchNorm layer in train mode updates
running_mean and running_var from every forward batch — those are
buffers, not parameters (card 54 drew that line), and no requires_grad
flag governs them. This module verifies the drift empirically: with
every parameter of a ResNet18 frozen, one train-mode forward still
moves bn1.running_mean, printed with the actual delta; switch the module
to eval() and the same forward leaves the statistics untouched. The
consequences are real in both directions. For feature extraction you
want eval() — a "frozen" embedding whose statistics drift every batch is
not a stable embedding, and retrieval indexes built on it silently
rot. For training the head, train() on a frozen backbone lets ImageNet
statistics creep toward your dataset's, which can help or hurt; the
disciplined pattern from the card is to keep the frozen backbone in
eval mode (the head can stay in train mode) so only the intended
parameters move. The module's demos apply that pattern everywhere it
matters: feature extraction happens in eval under no_grad, and the
grad-flow demonstration runs in train mode only where batch statistics
are not a confound. The same logic extends to dropout (card 78): eval
mode disables it, so frozen-feature pipelines get deterministic outputs
exactly when they need them.

2.8 Trainable-parameter budgets for memory and speed

Card 55 taught parameter counting as bookkeeping; freezing turns the
same arithmetic into a budget you spend. The module's before-and-after
ledger on ResNet18 tells the whole story: 11,689,512 parameters with
the ImageNet head, 5,130 trainable after replacing the head and
freezing the backbone — a 2,277-fold drop in what the optimizer can
change. Memory follows the same curve, because autograd allocates
gradient buffers only for parameters that require gradients, and those
buffers are float32 tensors exactly the size of their parameters. The
optimizer's state adds more: Adam keeps two moment tensors per
registered parameter (card 61), so registering eleven million frozen
parameters wastes tens of megabytes of moments for tensors that can
never receive a gradient. Speed is the third line of the budget: a
backward pass skips whole subgraphs when their leaves do not require
grad, so head-only training does not pay backbone-backward prices. The
module prints the ledger two ways — a total plus trainable count, and a
per-layer table (conv1 9,408 parameters, bn1 128, layer1 147,968, up
through layer4 8,393,728) — because real projects budget per stage:
whether unfreezing layer4 fits in memory is a question the table answers
before the training run does. Every number in the ledger is counted
from the live model in this file, never quoted, so the budget audits
itself on every run.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (verified on 3.12), torch 2.15.0+cpu,
  torchvision 0.29.2+cpu, headless CPU-only sandbox; every claim below
  was verified empirically on this exact build. The code also behaves
  correctly on CUDA hosts (no device is assumed anywhere).
- The backbone is built with weights=None (random initialization) so
  the module runs fully offline: the brief's offline-sandbox premise is
  honored by never attempting a download. (Card 81 documented a
  build-time observation that download.pytorch.org answered requests
  from this sandbox; nothing in this module relies on the network in
  either direction.)
- Verified on this build: a parameter frozen before any backward ends
  with .grad=None (never zeros); a parameter frozen AFTER a backward
  keeps its stale .grad, and optimizer.step() then updates it despite
  requires_grad=False (demonstrated honestly in Section B);
  torch.optim over an empty parameter list raises ValueError("optimizer
  got an empty parameter list"); an empty nn.Module carries zero
  parameters; nn.Sequential(42) raises TypeError("int is not a Module
  subclass"); (42).parameters raises AttributeError; a train-mode
  forward moves BatchNorm running statistics even when every parameter
  is frozen, and eval mode stops the drift.
- Freezing here means requires_grad flags only. It does not put the
  module into eval mode; the demos set train/eval explicitly because
  BatchNorm behavior differs (use case 2.7).
- The ResNet18 layer-parameter counts quoted in use cases and printed
  by the demos are counted from the live model on every run.
- Stochastic outputs: the BN-drift delta and the toy training numbers
  are deterministic under SEED=42 on this build; wall-clock timings
  would be indicative only and are never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. Two self-generated synthetic
  sources (CC0, no license restrictions), both fully specified by code
  in this file: (a) a tiny two-layer MLP "car" — Linear(4, 8), ReLU,
  Linear(8, 2) — built under the fixed seed for the walkthrough and the
  stale-gradient demo; (b) the seeded synthetic image set of card 81
  (class prototypes plus small Gaussian noise, 10 classes), rebuilt
  here by its own generator for the grad-flow demonstration, plus
  seeded random tensors where only a forward pass is needed.
- The ResNet18 architecture is code shipped with the installed
  torchvision package, used with weights=None; no checkpoint file is
  fetched or required.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card is a PyTorch card; freezing, autograd, and
  optimizer semantics verified on 2.15.0+cpu.
- torchvision >= 0.13 — torchvision.models.resnet18 for the deep
  backbone; verified on 0.29.2+cpu.
- matplotlib >= 3.5 — the Section D figure (Agg backend, headless-safe).
- Standard library otherwise: dataclasses, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the "is this parameter in the head?" test exists once (identity
  set comparison inside freeze_backbone), and every count, table, and
  optimizer construction flows through the same trainable_parameters()
  filter.
- Dataclasses: BackboneFreezer is a @dataclass validating its inputs in
  __post_init__, so a wrong head name or seed fails at construction,
  not mid-training.
- Single responsibility: flag management (Section A), failure
  demonstrations (B), narration (C), and plotting (D) never mix, and
  importing the module is side-effect free.
- Fail fast and loudly: non-modules are rejected with a TypeError that
  names nn.Module; a missing head name raises ValueError with the
  model's actual children listed; the demo ends in assertions, so a
  clean exit certifies every stated outcome.
- Honesty over comfort: the traps (stale gradients, empty optimizers,
  BN drift) are demonstrated with their real behavior and real numbers,
  never narrated away.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): freezing a head-replaced ResNet18 leaves all
  60 backbone tensors requires_grad=False and the head's 2 tensors True
  (asserted); the trainable ledger drops to exactly the head's 5,130
  parameters (asserted); the optimizer built by make_optimizer()
  registers exactly 2 tensors and 5,130 parameters (asserted); one
  forward/backward leaves every backbone .grad=None while both head
  tensors carry gradients (asserted); selective freezing with
  keep=("layer4", "fc") leaves exactly layer4's plus the head's
  parameters trainable (asserted by counted equality); unfreeze_all()
  restores True on all 62 tensors (asserted); a train-mode forward
  moves bn1.running_mean despite the freeze while an eval-mode forward
  does not (asserted).
- Edge case 1, missing value (nothing trainable): with every parameter
  frozen, the forward completes but backward raises RuntimeError
  ("element 0 of tensors does not require grad and does not have a
  grad_fn") — an empirical correction to the usual guess that backward
  silently does nothing — an optimizer built before the freeze changes
  nothing on step(), and building a fresh optimizer raises
  ValueError("optimizer got an empty parameter list") — caught and
  printed.
- Edge case 2, empty input: an empty nn.Module has zero parameters;
  freezing it works (0 frozen), and torch.optim over its (empty)
  parameter list raises the same ValueError — caught and printed.
- Edge case 3, wrong type: the freezer rejects a non-module with
  TypeError naming nn.Module (caught); without any check, torch itself
  gives AttributeError("'int' object has no attribute 'parameters'")
  and nn.Sequential(42) raises TypeError("int is not a Module
  subclass") — shown, caught, printed.
- Edge case 4, extreme value: the deep ResNet18 backbone frozen
  layer-by-layer, child by child, with a per-layer count of frozen vs
  trainable tensors; the final stage leaves 0 trainable and the
  per-layer sums reconcile with the total (checked).
- Edge case 5, freezing during training (stale gradients): a backward
  runs, the backbone is frozen afterwards, optimizer.step() still
  changes the frozen weight through its stale .grad — printed honestly
  with the fix.
- Walkthrough: six STEP lines narrate the toy "car": meet it, lock the
  engine, count, register the steering wheel, drive one block, unlock.
- Figure: figures/fig_card_82_freeze_backbone.png — (a) the backbone
  diagram (snowflakes on frozen layers, the trainable head), (b) the
  freezing mechanics (flags -> optimizer param_groups), (c) the
  trainable-parameter ledger (bars before/after) plus the per-layer
  table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above and prints "ALL SELF-CHECKS PASSED — card 82
  verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Freeze prover: freeze a head-replaced ResNet18 and assert
the flags. Hint: iterate model.named_parameters() and check each
requires_grad against whether the name starts with "fc."; the head must
stay True.

Exercise 2 — Param-count prover: prove the trainable count equals the
head's parameter count exactly. Hint: compare sum(p.numel() for p in
freezer.trainable_parameters(model)) against the Linear arithmetic
512*10 + 10 from card 55, and cross-check frozen = total - trainable.

Exercise 3 — Grad-flow prover: run one backward on the frozen model and
assert every backbone .grad is None while the head's are not. Hint:
check "p.grad is None" per parameter after loss.backward(); freeze
BEFORE the backward, or you are testing the stale-gradient trap instead
(Section B demonstrates that one honestly).

SECTION 9 — HOW TO RUN

    python card_82_freeze_backbone_module.py

Saves figure figures/fig_card_82_freeze_backbone.png (Agg backend —
headless-safe, nothing is displayed). Runs fully offline in a few
seconds on CPU.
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
# Agg renders figures straight to files: this sandbox (and most CI
# runners) has no display server.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one fixed seed: toy nets, inputs, and drift checks replay
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class BackboneFreezer:
    """
    The "car mechanic": locks the engine (backbone parameters) so only
    the steering wheel (the head) can be tuned.

    Everything the card names — requires_grad flags, the
    trainable-parameter ledger, the optimizer contract, selective
    freezing by name, and unfreezing for fine-tuning — lives here
    exactly once (DRY). The class is architecture-agnostic: it works
    on any nn.Module and finds the head by child name.

    Attributes
    ----------
    head_name : str
        Name of the top-level child module that stays trainable
        (e.g. "fc" for ResNet, "2" for a toy Sequential's last layer).
    seed : int
        Fixed seed for the toy helpers that build seeded inputs.
    """

    head_name: str = "fc"
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with clear messages."""
        if not isinstance(self.head_name, str) or not self.head_name:
            raise TypeError(
                "head_name must be a non-empty str, got "
                f"{self.head_name!r}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(
                f"seed must be int, got {type(self.seed).__name__}"
            )
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _require_module(model: object) -> nn.Module:
        """
        Reject non-modules with an actionable TypeError.

        Without this check torch's own error is the less helpful
        AttributeError("'int' object has no attribute 'parameters')",
        which Section B demonstrates for honesty.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        return model

    @staticmethod
    def _require_str_patterns(keep: object) -> Tuple[str, ...]:
        """Validate the keep-pattern list of selective_freeze()."""
        if isinstance(keep, str) or not isinstance(keep, (list, tuple)):
            raise TypeError(
                "keep must be a list or tuple of str, got "
                f"{type(keep).__name__}"
            )
        if len(keep) == 0:
            raise ValueError("keep must contain at least one pattern")
        for pattern in keep:
            if not isinstance(pattern, str) or not pattern:
                raise TypeError(
                    f"keep patterns must be non-empty str, got {pattern!r}"
                )
        return tuple(keep)

    # ------------------------------------------------------------------
    # Flag management (the lock and its keys)
    # ------------------------------------------------------------------
    def freeze_backbone(
        self, model: nn.Module, head_name: Optional[str] = None
    ) -> Dict[str, int]:
        """
        Freeze every parameter except the head's — the card's core move.

        Identity-based, not name-based: "every parameter that does not
        belong to the head child" is precise for any architecture,
        including heads nested inside containers.

        Parameters
        ----------
        model : nn.Module
            The model to freeze (e.g. card 81's head-replaced ResNet18).
        head_name : str or None
            Top-level child that stays trainable; None uses
            ``self.head_name``.

        Returns
        -------
        dict
            frozen_tensors / trainable_tensors / frozen_params /
            trainable_params — the ledger the caller asserts.

        Raises
        ------
        TypeError
            If model is not an nn.Module or head_name is not a str.
        ValueError
            If the model has no child named ``head_name`` (with the
            actual children listed, so a wrong architecture is obvious).
        """
        self._require_module(model)
        name = self.head_name if head_name is None else head_name
        if not isinstance(name, str) or not name:
            raise TypeError(
                f"head_name must be a non-empty str, got {name!r}"
            )
        children = dict(model.named_children())
        if name not in children:
            raise ValueError(
                f"model has no child named {name!r}; its children are "
                f"{sorted(children)}"
            )
        head_ids = {id(p) for p in children[name].parameters()}
        frozen_tensors = trainable_tensors = 0
        frozen_params = trainable_params = 0
        for param in model.parameters():
            if id(param) in head_ids:
                param.requires_grad_(True)  # head stays trainable
                trainable_tensors += 1
                trainable_params += param.numel()
            else:
                param.requires_grad_(False)  # the engine lock
                frozen_tensors += 1
                frozen_params += param.numel()
        return {
            "frozen_tensors": frozen_tensors,
            "trainable_tensors": trainable_tensors,
            "frozen_params": frozen_params,
            "trainable_params": trainable_params,
        }

    def freeze_all(self, model: nn.Module) -> Dict[str, int]:
        """
        Freeze every parameter (nothing trainable remains).

        The boundary case the card's cons list hints at: the forward
        still runs, but backward raises RuntimeError (verified on this
        build: no leaf requires grad, so the output has no grad_fn),
        and a fresh
        optimizer over the trainable set raises (Section B shows it).
        """
        self._require_module(model)
        count = 0
        for param in model.parameters():
            param.requires_grad_(False)
            count += 1
        return {"frozen_tensors": count, "trainable_tensors": 0}

    def unfreeze_all(self, model: nn.Module) -> int:
        """
        Restore requires_grad=True on every parameter.

        Freezing is a switch, not a delete: the staged fine-tuning
        pattern (train head, then unfreeze layer4, then more) is a
        sequence of freeze/unfreeze calls.
        """
        self._require_module(model)
        count = 0
        for param in model.parameters():
            param.requires_grad_(True)
            count += 1
        return count

    def selective_freeze(
        self,
        model: nn.Module,
        keep: Sequence[str] = ("layer4", "fc"),
    ) -> Dict[str, int]:
        """
        Freeze every parameter whose qualified name matches no keep
        pattern.

        The feature-hierarchy recipe: early layers transfer as-is, so
        they stay frozen; late blocks (and the head) adapt to the new
        task. A pattern that matches nothing silently freezes the whole
        model — the returned ledger makes that visible instead of
        silent.

        Parameters
        ----------
        model : nn.Module
            The model to freeze.
        keep : sequence of str
            Qualified-name prefixes to keep trainable (matched at the
            start of each parameter name).

        Returns
        -------
        dict
            frozen_params / trainable_params / kept_names — counted
            from the live model, so the split can be asserted.

        Raises
        ------
        TypeError, ValueError
            On a non-sequence keep, an empty keep, or non-str patterns.
        """
        self._require_module(model)
        patterns = self._require_str_patterns(keep)
        frozen_params = trainable_params = 0
        for name, param in model.named_parameters():
            if any(name == p or name.startswith(p + ".") for p in patterns):
                param.requires_grad_(True)
                trainable_params += param.numel()
            else:
                param.requires_grad_(False)
                frozen_params += param.numel()
        return {
            "frozen_params": frozen_params,
            "trainable_params": trainable_params,
            "kept_names": patterns,
        }

    # ------------------------------------------------------------------
    # The ledger (card 55's arithmetic, spent as a budget)
    # ------------------------------------------------------------------
    def trainable_parameters(self, model: nn.Module) -> List[nn.Parameter]:
        """
        The parameters an optimizer may receive — requires_grad=True
        only. This single filter feeds every count and every optimizer
        in the file (DRY), which is why the optimizer contract can
        never drift from the flag state.
        """
        self._require_module(model)
        return [p for p in model.parameters() if p.requires_grad]

    def summary(self, model: nn.Module) -> Dict[str, int]:
        """The full ledger: total / trainable / frozen, params and tensors."""
        self._require_module(model)
        params = list(model.parameters())
        trainable = [p for p in params if p.requires_grad]
        return {
            "total_tensors": len(params),
            "trainable_tensors": len(trainable),
            "frozen_tensors": len(params) - len(trainable),
            "total_params": sum(p.numel() for p in params),
            "trainable_params": sum(p.numel() for p in trainable),
            "frozen_params": sum(
                p.numel() for p in params if not p.requires_grad
            ),
        }

    def layer_table(self, model: nn.Module) -> List[Dict[str, object]]:
        """
        Per top-level child: name, tensors, params, trainable params.

        The audit trail for per-stage budgets: whether unfreezing
        layer4 fits the memory budget is answered here, from the live
        model, before any training run pays for the answer.
        """
        self._require_module(model)
        rows: List[Dict[str, object]] = []
        for name, child in model.named_children():
            tensors = list(child.parameters())
            rows.append(
                {
                    "name": name,
                    "tensors": len(tensors),
                    "params": sum(p.numel() for p in tensors),
                    "trainable_params": sum(
                        p.numel() for p in tensors if p.requires_grad
                    ),
                }
            )
        return rows

    # ------------------------------------------------------------------
    # The optimizer contract
    # ------------------------------------------------------------------
    def make_optimizer(
        self, model: nn.Module, lr: float = 0.01
    ) -> torch.optim.Optimizer:
        """
        Build an optimizer over trainable parameters ONLY.

        The optimizer never re-checks requires_grad: it updates any
        registered parameter whose .grad is not None. Handing it
        trainable parameters only (card 61) is therefore a hard
        requirement, and this method is the single door through which
        the demos' optimizers pass.

        Raises
        ------
        ValueError
            If nothing is trainable — torch's own message on this
            build is "optimizer got an empty parameter list". The
            caller decides whether that is a bug or a boundary case.
        """
        self._require_module(model)
        return torch.optim.Adam(self.trainable_parameters(model), lr=lr)

    # ------------------------------------------------------------------
    # The grad-flow demonstrator (one honest training step)
    # ------------------------------------------------------------------
    def grad_report(
        self, model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor
    ) -> Dict[str, int]:
        """
        Run ONE forward/backward and count where gradients landed.

        The fresh-frozen rule from card 30, verified over a live model:
        frozen parameters must end with .grad=None (never zeros), the
        head's parameters must carry gradients. Runs a plain
        cross-entropy training step on raw logits (card 58).

        Returns
        -------
        dict
            frozen_with_grad (expected 0), trainable_with_grad
            (expected = trainable tensor count), plus the loss value.

        Raises
        ------
        TypeError
            If model is not an nn.Module.
        """
        self._require_module(model)
        loss = F.cross_entropy(model(inputs), targets)
        loss.backward()
        frozen_with_grad = sum(
            1
            for p in model.parameters()
            if not p.requires_grad and p.grad is not None
        )
        trainable_with_grad = sum(
            1
            for p in model.parameters()
            if p.requires_grad and p.grad is not None
        )
        return {
            "frozen_with_grad": frozen_with_grad,
            "trainable_with_grad": trainable_with_grad,
            "loss": loss.item(),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class BackboneFreezerEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value (nothing
    trainable), empty input (no parameters at all), wrong type (a
    non-module), extreme value (a deep backbone frozen layer by layer)
    — plus freezing-during-training, the stale-gradient trap.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    @staticmethod
    def _toy_net() -> nn.Sequential:
        """The little 'car': backbone Linear(4,8) + ReLU + head Linear(8,2)."""
        torch.manual_seed(SEED)  # card 37: identical toy on every run
        return nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)
        )

    def scenario_missing_value(self) -> str:
        """
        Missing value: NOTHING is trainable, so the optimizer's
        parameter list is empty.

        Verified on this build — with an EMPIRICAL CORRECTION to the
        usual story: forward still completes, but backward RAISES
        RuntimeError("element 0 of tensors does not require grad and
        does not have a grad_fn"), because the output tensor has no
        grad_fn at all when no leaf requires grad. An optimizer built
        before the freeze changes nothing on step(), and building a
        fresh optimizer raises ValueError("optimizer got an empty
        parameter list").
        """
        freezer = BackboneFreezer()
        net = self._toy_net()
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)  # built first
        freezer.freeze_all(net)  # then the lock
        before = net[0].weight.detach().clone()
        output = net(torch.randn(4, 4))  # forward: runs without error
        try:
            output.sum().backward()
            backward = "backward ran (unexpected on this build)"
        except RuntimeError as exc:
            backward = f"caught RuntimeError: {str(exc)[:70]}"
        optimizer.step()  # nothing has .grad -> a no-op
        unchanged = torch.equal(before, net[0].weight.detach())
        try:
            freezer.make_optimizer(net)
            fresh = "no error (unexpected)"
        except ValueError as exc:
            fresh = f"caught ValueError: {exc}"
        return (
            "freeze all -> forward fine: True, "
            f"{backward}, step() unchanged: {unchanged}; fresh "
            f"optimizer -> {fresh}"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a module with zero parameters at all.

        Verified on this build: named_parameters() is empty, freezing
        succeeds trivially (0 tensors), and torch.optim over the empty
        list raises the same ValueError as the nothing-trainable case.
        """
        freezer = BackboneFreezer()
        empty = nn.Module()  # no children, no parameters, no buffers
        frozen = freezer.freeze_all(empty)
        try:
            torch.optim.SGD(list(empty.parameters()), lr=0.1)
            outcome = "no error (unexpected)"
        except ValueError as exc:
            outcome = f"caught ValueError: {exc}"
        return (
            f"empty module -> {frozen['frozen_tensors']} params frozen; "
            f"optimizer over [] -> {outcome}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a non-module handed to the freezer.

        Two layers of honesty: the freezer's own validation raises a
        TypeError naming nn.Module, and torch's raw error without any
        check is AttributeError (verified on this build: "'int' object
        has no attribute 'parameters'"); nn.Sequential(42) likewise
        raises TypeError("int is not a Module subclass").
        """
        freezer = BackboneFreezer()
        try:
            freezer.freeze_backbone(42)  # type: ignore[arg-type]
            guarded = "no error (unexpected)"
        except TypeError as exc:
            guarded = f"caught TypeError: {exc}"
        try:
            (42).parameters  # type: ignore[attr-defined]
            raw = "no error (unexpected)"
        except AttributeError as exc:
            raw = f"AttributeError: {exc}"
        try:
            nn.Sequential(42)  # type: ignore[arg-type]
            sequential = "no error (unexpected)"
        except TypeError as exc:
            sequential = f"TypeError: {exc}"
        return (
            f"freeze_backbone(42) -> {guarded}; unguarded torch: {raw}; "
            f"nn.Sequential(42) -> {sequential}"
        )

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the deep ResNet18 backbone frozen layer by
        layer, child by child, with the counted ledger at each stage.

        The reconciliation is the point: the per-layer sums must add
        back to the whole model, and the final stage leaves exactly
        zero trainable parameters.
        """
        torch.manual_seed(SEED)
        model = models.resnet18(weights=None)  # offline build
        model.fc = nn.Linear(512, 10)  # card 81's head swap
        freezer = BackboneFreezer()
        total_params = sum(p.numel() for p in model.parameters())
        stage_lines: List[str] = []
        frozen_so_far = 0
        for row in freezer.layer_table(model):
            name = str(row["name"])
            child = dict(model.named_children())[name]
            for param in child.parameters():
                param.requires_grad_(False)  # one layer of the engine
            frozen_so_far += int(row["params"])
            trainable = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            stage_lines.append(
                f"{name}: frozen {int(row['params']):>9,} "
                f"(running {frozen_so_far:>10,}, trainable {trainable:>10,})"
            )
        print("    layer-by-layer freeze of ResNet18 (62 tensors):")
        for line in stage_lines:
            print(f"    {line}")
        ok = frozen_so_far == total_params and trainable == 0
        return (
            f"deep backbone frozen layer-by-layer: {len(stage_lines)} "
            f"stages, {frozen_so_far:,} frozen == {total_params:,} total, "
            f"trainable 0 — ledger reconciles: {ok}"
        )

    def scenario_freezing_during_training(self) -> str:
        """
        Freezing during training: the stale-gradient trap from card 54.

        Verified on this build: backward populates .grad, THEN the
        backbone is frozen, and optimizer.step() still updates the
        frozen weight through its stale .grad — because step() only
        checks .grad, never requires_grad. The fix: freeze before the
        first backward, and give the optimizer only what may train.
        """
        freezer = BackboneFreezer()
        net = self._toy_net()
        optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
        x = torch.randn(4, 4)
        y = torch.tensor([0, 1, 0, 1])
        F.cross_entropy(net(x), y).backward()  # grads now exist
        before = net[0].weight.detach().clone()
        for param in net[0].parameters():  # freeze AFTER the backward
            param.requires_grad_(False)
        stale = net[0].weight.grad is not None  # the old grad survived
        optimizer.step()
        moved = not torch.equal(before, net[0].weight.detach())
        return (
            f"freeze after backward -> stale .grad present: {stale}, "
            f"step() moved the frozen weight: {moved} (trap!); fix: "
            "freeze BEFORE the first backward and register only "
            "trainable params with the optimizer"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class BackboneFreezerELI5Walkthrough:
    """
    Narrates the lock-the-engine story in six steps, in plain language,
    on a toy "car" (a two-layer MLP), as if speaking to a
    five-year-old.
    """

    def run(self) -> Dict[str, object]:
        """Walk the six steps and return the toy artifacts for checks."""
        freezer = BackboneFreezer(head_name="2")  # the toy head's address

        print("STEP 1/6 — meet the car (a tiny two-layer net)")
        net = BackboneFreezerEdgeCases._toy_net()
        total = sum(p.numel() for p in net.parameters())
        print(f"        engine + wheel hold {total} parameters "
              f"({sum(1 for _ in net.parameters())} tensors), all trainable")

        print("STEP 2/6 — lock the engine (freeze the backbone)")
        ledger = freezer.freeze_backbone(net)
        print(f"        locked tensors: {ledger['frozen_tensors']}, "
              f"still trainable: {ledger['trainable_tensors']}")

        print("STEP 3/6 — count what can still learn")
        summary = freezer.summary(net)
        head_params = net[2].weight.numel() + net[2].bias.numel()
        print(f"        trainable parameters: {summary['trainable_params']:,} "
              f"(the head holds exactly {head_params})")

        print("STEP 4/6 — register only the steering wheel with the mechanic")
        optimizer = freezer.make_optimizer(net, lr=0.01)
        registered = sum(
            p.numel() for group in optimizer.param_groups for p in group["params"]
        )
        print(f"        optimizer registered {registered} parameters "
              f"across {sum(len(g['params']) for g in optimizer.param_groups)} "
              f"tensors — the engine is not on the mechanic's list")

        print("STEP 5/6 — drive one block (one forward/backward/step)")
        before = net[0].weight.detach().clone()
        report = freezer.grad_report(
            net, torch.randn(4, 4), torch.tensor([0, 1, 0, 1])
        )
        print(f"        frozen tensors with grad: {report['frozen_with_grad']} "
              f"(fresh-frozen .grad is None — card 30's rule), "
              f"head tensors with grad: {report['trainable_with_grad']}")
        optimizer.step()
        print(f"        engine weight unchanged: "
              f"{torch.equal(before, net[0].weight.detach())}")

        print("STEP 6/6 — unlock for fine-tuning (unfreeze all)")
        restored = freezer.unfreeze_all(net)
        all_true = all(p.requires_grad for p in net.parameters())
        print(f"        {restored} tensors restored, all requires_grad "
              f"True: {all_true}")
        return {"net": net, "summary": summary, "all_true": all_true}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class BackboneFreezerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        layer_rows: List[Dict[str, object]],
        ledger: Dict[str, int],
        save_to: Optional[object] = None,
    ) -> Path:
        """
        Draw (a) the frozen backbone, (b) the freezing mechanics,
        (c) the trainable-parameter ledger.

        Parameters
        ----------
        layer_rows : list of dict
            Rows from BackboneFreezer.layer_table() of the frozen model
            (name, tensors, params, trainable_params).
        ledger : dict
            BackboneFreezer.summary() of the frozen model (the bars).
        save_to : Path or None
            Override target; default is the contract figure name.

        Returns
        -------
        Path
            The saved figure path, so main() can assert it exists.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.2), constrained_layout=True
        )
        self._panel_backbone(axes[0], layer_rows)
        self._panel_mechanics(axes[1], ledger)
        self._panel_ledger(axes[2], layer_rows, ledger)
        fig.suptitle(
            "Card 82 — Freezing the backbone, training the head"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_82_freeze_backbone.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_backbone(self, ax, layer_rows: List[Dict[str, object]]) -> None:
        """Panel (a): the ResNet stack; snowflakes on frozen layers."""
        ax.set_title("(a) backbone frozen, head trainable")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        # Param-carrying children only (relu/maxpool/avgpool hold none).
        rows = [r for r in layer_rows if int(r["params"]) > 0]
        n = len(rows)
        slot = 9.4 / n
        for index, row in enumerate(rows):
            name = str(row["name"])
            params = int(row["params"])
            frozen = int(row["trainable_params"]) == 0
            y = 9.2 - (index + 1) * slot
            face = "#bbdefb" if frozen else "#ffe0b2"
            edge = "#455a64" if frozen else "#e65100"
            ax.add_patch(FancyBboxPatch(
                (2.6, y), 4.8, slot - 0.18, boxstyle="round,pad=0.06",
                linewidth=1.6, edgecolor=edge, facecolor=face,
            ))
            # The snowflake glyph is present in DejaVu Sans on this
            # build (verified); it marks each frozen layer.
            mark = "\u2744 frozen" if frozen else "TRAIN"
            ax.text(
                3.0, y + (slot - 0.18) / 2, f"{name}", ha="left",
                va="center", fontsize=9, fontweight="bold",
            )
            ax.text(
                5.4, y + (slot - 0.18) / 2, f"{params:,} params",
                ha="right", va="center", fontsize=8,
            )
            ax.text(
                5.4, y + (slot - 0.18) / 2 - slot * 0.26, mark,
                ha="right", va="center", fontsize=7.5,
                color="#455a64" if frozen else "#e65100",
            )
        ax.annotate(
            "features", xy=(9.3, 9.2 - n * slot / 2), xytext=(7.6, 9.2 - n * slot / 2),
            arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#37474f"),
            fontsize=9,
        )
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor="#bbdefb", edgecolor="#455a64"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#ffe0b2", edgecolor="#e65100"),
        ]
        ax.legend(
            handles, ["requires_grad=False", "requires_grad=True (head)"],
            loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8,
            ncol=2,
        )

    def _panel_mechanics(self, ax, ledger: Dict[str, int]) -> None:
        """Panel (b): flags -> trainable filter -> optimizer groups."""
        ax.set_title("(b) mechanics: flags to optimizer param_groups")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.3, 3.4, 3.4, f"all tensors\n{ledger['total_tensors']} (flags)", "#eceff1", "#455a64"),
            (4.4, 3.4, 3.2, "filter:\nrequires_grad is True", "#e3f2fd", "#1565c0"),
            (8.2, 3.4, 3.4, "optimizer.param_groups\n"
                            f"{ledger['trainable_tensors']} tensors, "
                            f"{ledger['trainable_params']:,} params", "#e8f5e9", "#2e7d32"),
        ]
        for x, y, w, label, face, edge in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, 1.7, boxstyle="round,pad=0.08",
                linewidth=1.6, edgecolor=edge, facecolor=face,
            ))
            ax.text(x + w / 2, y + 0.85, label, ha="center", va="center", fontsize=8.5)
        for x in (3.7, 7.6):
            ax.annotate(
                "", xy=(x + 0.5, 4.25), xytext=(x, 4.25),
                arrowprops=dict(arrowstyle="->", linewidth=1.5, color="#37474f"),
            )
        ax.text(
            6.0, 2.5,
            f"{ledger['frozen_tensors']} tensors excluded "
            f"({ledger['frozen_params']:,} parameters)",
            ha="center", fontsize=9, color="#455a64",
        )
        ax.text(
            6.0, 1.5,
            "freshly frozen .grad stays None after backward (card 30);\n"
            "the optimizer never updates what it was never given",
            ha="center", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                      edgecolor="#f9a825"),
        )

    def _panel_ledger(
        self, ax, layer_rows: List[Dict[str, object]], ledger: Dict[str, int]
    ) -> None:
        """Panel (c): the before/after ledger + per-layer table."""
        names = ["total", "frozen", "trainable"]
        values = [
            ledger["total_params"], ledger["frozen_params"],
            ledger["trainable_params"],
        ]
        colors = ["#90a4ae", "#455a64", "#e65100"]
        bars = ax.bar(names, values, color=colors)
        ax.set_yscale("log")  # 5,130 vs 11,689,512 needs a log axis
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value * 1.35,
                f"{value:,}", ha="center", va="bottom", fontsize=9,
                rotation=0,
            )
        ax.set_ylabel("parameter count (log scale)")
        ax.set_ylim(1e3, 3e8)
        ax.set_title("(c) ledger: trainable drops to the head")
        rows = [r for r in layer_rows if int(r["params"]) > 0]
        table = "layer     params   status\n"
        for row in rows:
            frozen = int(row["trainable_params"]) == 0
            table += (
                f"{str(row['name']):<8} {int(row['params']):>9,}   "
                f"{'frozen' if frozen else 'TRAIN'}\n"
            )
        ax.text(
            0.97, 0.95, table, transform=ax.transAxes, ha="right",
            va="top", fontsize=7.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffffff",
                      edgecolor="#b0bec5", alpha=0.9),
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
    freezer = BackboneFreezer()

    section("SECTION A — HAPPY PATH: freeze a ResNet18, count, step")
    # Seeded build (card 37): identical backbone and head every run.
    torch.manual_seed(SEED)
    model = models.resnet18(weights=None)  # offline, card 81's loader
    torch.manual_seed(SEED)
    model.fc = nn.Linear(512, 10)  # card 81's head swap
    total_before = sum(p.numel() for p in model.parameters())
    print(f"built ResNet18 with 10-class head: {total_before:,} parameters")

    ledger = freezer.freeze_backbone(model)
    backbone_ok = all(
        not p.requires_grad
        for name, p in model.named_parameters()
        if not name.startswith("fc.")
    )
    head_ok = all(
        p.requires_grad
        for name, p in model.named_parameters()
        if name.startswith("fc.")
    )
    print(f"freeze_backbone: {ledger['frozen_tensors']} tensors frozen, "
          f"{ledger['trainable_tensors']} trainable "
          f"({ledger['trainable_params']:,} parameters)")
    assert backbone_ok, "every backbone tensor must be requires_grad=False"
    assert head_ok, "the head must stay requires_grad=True"
    assert ledger["trainable_tensors"] == 2, "only weight+bias of the head"
    assert ledger["frozen_tensors"] == 60, "ResNet18 backbone tensors"
    assert ledger["trainable_params"] == 512 * 10 + 10, "Linear arithmetic"

    summary = freezer.summary(model)
    assert summary["trainable_params"] == ledger["trainable_params"]
    assert summary["frozen_params"] == (
        summary["total_params"] - summary["trainable_params"]
    )

    optimizer = freezer.make_optimizer(model, lr=0.01)
    group_tensors = sum(len(g["params"]) for g in optimizer.param_groups)
    group_params = sum(
        p.numel() for g in optimizer.param_groups for p in g["params"]
    )
    print(f"optimizer registered {group_tensors} tensors / "
          f"{group_params:,} parameters — the backbone is not on the list")
    assert group_tensors == 2, "optimizer sees only head tensors"
    assert group_params == 5_130, "optimizer sees only head parameters"

    # One honest training step: frozen .grad None, head .grad present.
    generator = torch.Generator().manual_seed(SEED)
    inputs = torch.rand(8, 3, 32, 32, generator=generator)
    targets = torch.randint(0, 10, (8,), generator=generator)
    report = freezer.grad_report(model, inputs, targets)
    print(f"one backward: frozen tensors with grad "
          f"{report['frozen_with_grad']}, head tensors with grad "
          f"{report['trainable_with_grad']}, loss {report['loss']:.3f}")
    assert report["frozen_with_grad"] == 0, "fresh-frozen .grad must be None"
    assert report["trainable_with_grad"] == 2, "head grads must flow"

    # Selective freeze: everything except layer4 + head stays frozen.
    selective = freezer.selective_freeze(model, keep=("layer4", "fc"))
    expected_keep = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith("layer4.") or name.startswith("fc.")
    )
    print(f"selective keep ('layer4','fc'): {selective['trainable_params']:,} "
          f"trainable vs expected {expected_keep:,}")
    assert selective["trainable_params"] == expected_keep, "keep split"
    assert selective["frozen_params"] == (
        total_before - expected_keep
    ), "frozen split"

    # Unfreezing restores every flag; refreeze for the ledger below.
    restored = freezer.unfreeze_all(model)
    assert restored == 62 and all(
        p.requires_grad for p in model.parameters()
    ), "unfreeze must restore every tensor"
    ledger = freezer.freeze_backbone(model)
    summary = freezer.summary(model)

    # BatchNorm honesty: frozen parameters do not freeze running stats.
    model.train()
    torch.manual_seed(SEED)
    stats_before = model.bn1.running_mean.detach().clone()
    _ = model(torch.randn(8, 3, 32, 32))  # train-mode forward
    drifted = not torch.equal(stats_before, model.bn1.running_mean)
    model.eval()
    stats_fixed = model.bn1.running_mean.detach().clone()
    with torch.no_grad():  # card 31: no tracking for pure inference
        _ = model(torch.randn(8, 3, 32, 32))
    fixed = torch.equal(stats_fixed, model.bn1.running_mean)
    print(f"BN running stats: train-mode forward drifted = {drifted}, "
          f"eval-mode forward fixed = {fixed} (frozen params don't stop BN)")
    assert drifted, "train-mode BN must drift even when params are frozen"
    assert fixed, "eval-mode BN must leave running stats untouched"

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = BackboneFreezerEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")
    print(f"[freeze mid-train] {edges.scenario_freezing_during_training()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = BackboneFreezerELI5Walkthrough().run()
    assert walked["all_true"], "unfreeze must restore all flags"

    section("SECTION D — VISUALIZATION")
    layer_rows = freezer.layer_table(model)
    fig_path = BackboneFreezerVisualizer().plot(layer_rows, summary)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    missing = edges.scenario_missing_value()
    assert "caught RuntimeError: element 0 of tensors does not require grad" in missing
    assert "step() unchanged: True" in missing, "step must be a no-op"
    assert "caught ValueError: optimizer got an empty parameter list" in missing
    empty = edges.scenario_empty_input()
    assert empty.startswith("empty module -> 0 params frozen")
    assert "caught ValueError: optimizer got an empty parameter list" in empty
    wrong = edges.scenario_wrong_type()
    assert wrong.startswith("freeze_backbone(42) -> caught TypeError")
    assert "no attribute 'parameters'" in wrong
    assert "not a Module subclass" in wrong
    extreme = edges.scenario_extreme_value()
    assert extreme.startswith("deep backbone frozen layer-by-layer")
    assert "ledger reconciles: True" in extreme
    stale = edges.scenario_freezing_during_training()
    assert "stale .grad present: True" in stale
    assert "moved the frozen weight: True" in stale
    assert "trap!" in stale
    assert walked["summary"]["trainable_params"] == 8 * 2 + 2, "toy head count"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 82 verified")


if __name__ == "__main__":
    main()
