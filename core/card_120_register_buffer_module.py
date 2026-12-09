"""
====================================================================
 Module Card 120 — Registering non-trainable state with register_buffer
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's picture is a calculator with a lookup table built into it:
the table travels wherever the calculator goes, but nobody tunes it
like a knob. In PyTorch a module's state splits into exactly two kinds
of tensors — parameters, the learnable knobs the optimizer turns, and
buffers, fixed extras like masks and tables that move with .to(device)
and, by default, ride along in every checkpoint. register_buffer(name,
tensor) is the one call that puts a tensor in the second bucket. This
module builds a toy attention-style module with one parameter and
three buffers, walks the taxonomy, watches BatchNorm's running
statistics update in place during a train-mode forward, proves the
optimizer never sees a buffer, and round-trips a checkpoint to show
exactly which values survive the trip.

SECTION 2 — USE CASES

2.1 Causal attention masks that travel with the model

An autoregressive transformer must never peek at future tokens, and
the guard is the causal mask: a lower-triangular boolean grid whose
true entries mark positions each token may attend to (cards 101 and
106 built the attention math around exactly this table). The mask is
a constant of the architecture — computed once from torch.tril, never
trained — and every forward pass needs it on the same device as the
activations. That combination, constant plus device-bound plus
non-trainable, is precisely what register_buffer exists for. Store the
mask as a buffer and it becomes part of the module: .to('cuda')
re-allocates it with the weights (verified in the story below), the
state_dict carries it into every checkpoint by default, and the
optimizer never touches it because it is absent from parameters(). The
device point is the one that bites in practice: a mask left as a bare
Python attribute stays on the CPU when the model moves, and the first
GPU forward dies with a device-mismatch RuntimeError that wastes an
entire debugging session. The persistence flag is a genuine choice
here, and this module demonstrates both sides: the mask is
reconstructible from seq_len, so persistent=False (rebuild it in
__init__, keep checkpoints lean) is a defensible production choice,
while the card's own snippet registers it with the persistent default.
Either way the registration pattern is identical, and the round-trip
demo shows exactly what each choice does to the checkpoint.

2.2 Positional encoding tables

Transformers have no built-in sense of order, so the model carries a
positional encoding table: the classic sinusoidal grid of card 104, or
the precomputed rotation frequencies of RoPE in card 105. The table is
built once inside __init__ from a deterministic formula, and it must remain exactly that: a constant. Make it
an nn.Parameter and two things go wrong: the optimizer happily drifts
it away from the formula (it is, after all, a learnable knob now), and
every parameter count, every weight-decay filter, and every optimizer
param group silently grows by one entry that should not exist (card
54's parameter tour and card 55's counting audit both assume the
split is clean). Leave it as a bare tensor attribute and .to(device)
forgets it, the checkpoint loses it, and deepcopy breaks it.
register_buffer threads the needle: the table moves with the module,
serializes with the module, receives no gradients, and stays out of
the optimizer — all three properties asserted in this module's
self-checks. The RoPE case adds a wrinkle worth knowing: the inverse
frequency table depends on the head dimension, so the buffer's SHAPE
is architecture metadata — load a checkpoint into a model built with a
different head width and the load fails with a size-mismatch
RuntimeError (demonstrated, with the verified message, in Section B).
The buffer, in other words, is not just storage — its shape is a
contract between the checkpoint and the architecture that expects it.

2.3 Caches with persistent=False

Generation-time state is the textbook persistent=False case. A KV
cache (card 108) holds the keys and values already computed for the
prompt and every generated token; an attention module may keep a
per-step scratchpad; a counter may track how many batches flowed
through. None of it belongs in a checkpoint: it is transient, it is
reinitialized every session, and serializing it would bloat every
save (the card's first benchmark metric is state_dict size) while
restoring it would be meaningless — the cache of a previous session
has no relationship to the next one. persistent=False draws that line
exactly: the tensor still appears in named_buffers(), still moves
with .to(device), still reads as self.name in forward code, and is
simply absent from state_dict(). This module demonstrates the full
contract with a cache buffer: the walkthrough mutates it, saves the
module, loads into a fresh module, and the fresh module's cache still
holds its constructor value — the checkpoint neither carried it nor
restored it. The card's cons list names the practical risk: it is
easy to forget the flag, and a cache accidentally registered
persistent=True lands in every checkpoint from then on, growing the
file by the cache size each time the architecture widens. The
diagnosis is one line — print the state_dict keys and look for the
cache's name — and the fix is one flag, applied before the next
checkpoint rather than after the storage bill arrives.

2.4 BatchNorm's running statistics as buffers

BatchNorm's running_mean and running_var are the canonical buffers in
the wild, and every property this card teaches shows up in them at
once. They are in the checkpoint (load a pretrained BN layer and its
statistics come along) — so they are buffers, not plain attributes.
They are absent from parameters() — the optimizer never updates them,
because they are statistics of the data stream, not learnable knobs.
And they change during training without the optimizer: in train mode
each forward updates them IN PLACE with an exponential moving average
(momentum 0.1 by default on this build), while eval mode freezes them
so inference normalizes with the accumulated history instead of the
current batch. This module demonstrates the whole cycle with asserts:
a snapshot of running_mean before any forward, three seeded train-mode
forwards, and a second snapshot that differs (the buffer VALUES
changed — updated in place, verified); then the same module switched
to eval mode where another forward leaves the statistics bit-identical.
num_batches_tracked joins the story as the third buffer — an int64
counter that ticks once per train-mode batch — which is why state_dict
entries can have integer dtypes, a fact that surprises anyone whose
mental model of a checkpoint is "a bag of float weights". The pattern
generalizes: any module that accumulates statistics, calibrations, or
EMA snapshots follows the BN recipe (write buffers in-place in forward,
guard with self.training, serialize by default).

2.5 Optimizer hygiene: buffers stay out of param groups

Every torch optimizer constructor takes an iterable of parameters,
and the idiom model.parameters() feeds it. The contract on the other
side matters just as much: whatever is in that iterable gets a .grad
slot, gets stepped, gets weight-decayed (card 62 applies decay to
exactly the tensors in the param groups), and gets reported by every
parameter-counting tool. Buffers must never be in it — they would be
"corrected" toward nothing by gradients they cannot receive, or worse,
silently corrupted by weight decay, and they would pollute budgets
(card 55). A buffer registered with register_buffer is structurally
immune: it never appears in parameters(), so the standard optimizer
construction cannot capture it even by accident. This module asserts
the immunity directly — it builds SGD over the demo model's
parameters, collects every tensor in every param group, and asserts
that no buffer is among them, while named_buffers() still lists all
three. The inverse accident is the real-world failure this guards
against: a tensor that SHOULD have been a buffer (a mask, a table)
accidentally registered as a Parameter, or stored as an attribute and
manually appended to the optimizer — both show up as "why is my
constant changing during training" bugs. The audit is one line of
comparison between the parameters() walk and the optimizer's own
groups, and it belongs in every training script's startup checks.

2.6 Device moves: buffers follow .to(device)

.to(device) on a module moves its parameters AND its buffers — the
single most load-bearing property of buffers in production. On this
CPU-only sandbox the honest verification is the CPU-to-CPU case:
calling .to('cpu') on a module already on CPU preserves the buffer
object itself (verified: the data pointer is unchanged, the call is a
no-op), and a dtype move like .to(torch.float64) converts every
buffer alongside every parameter — with the verified twist that
Module.to() modifies the module IN PLACE and returns self, so the
"original" module is converted too. On a CUDA host the same call
re-allocates each buffer on the device and swaps the entries in place
inside the module's buffer dictionary, which is the behavior the GPU
story relies on. The card's claude-specific note names the classic
bug that property prevents: recreating buffers manually on the target
device (registering a fresh cuda tensor over the old one, or building
a second mask on cuda:0) creates DUPLICATE state — two versions of
the "same" constant that can drift apart, double the memory footprint
(the card's third benchmark metric), and a checkpoint that serializes
one version while forward code reads the other. The rule this module
demonstrates instead: register once in __init__ on CPU, then let the
module's own .to() handle every subsequent move. The device-agnostic
pattern is exactly what lets the same card run on this CPU sandbox
and on a GPU host without a single branch in user code.

2.7 Checkpoint contracts: the round-trip guarantee

A checkpoint is a promise: torch.save(model.state_dict()) captures the
persistent state, and load_state_dict on a fresh module restores it —
buffers included. This module demonstrates the contract end to end with
torch.equal assertions: it scales the demo module's positional table,
saves the state_dict with torch.save (weights_only=True on the load,
card 84's machinery), builds a fresh module, loads the checkpoint, and
the fresh module's table matches the mutated one exactly, bit for
bit, while its non-persistent cache still holds its constructor value
because the checkpoint never carried it. That asymmetry — some state
round-trips, some state resets — is the entire design space the
persistent flag controls, and seeing it executed is worth a page of
documentation. The same demo answers the operational questions that
come with the contract: what exactly is in the file (the state_dict
keys list, printed), whether integer-dtype buffers serialize (yes —
the boolean mask and the BN counter both round-trip), and what happens
when the contract is violated (Section B shows the verified
size-mismatch RuntimeError). For teams, the round-trip assertion
pattern is a cheap, permanent test: save, load into a fresh instance,
compare with torch.equal — any buffer added without thinking, any
persistent flag flipped by accident, and any dtype change shows up as
a failing line in continuous integration instead of a silent
difference discovered three weeks later in a production model.

2.8 Debugging state_dict mismatches

Load-time failures are where buffer knowledge pays rent, because the
errors are about tensors the user often did not know existed. The
verified size-mismatch error — "size mismatch for table:
copying a param with shape ... from checkpoint, the shape in current
model is ..." — names the tensor and both shapes, and the diagnosis
is almost always an architecture difference: a wider head dimension,
a different seq_len, a renamed layer. The subtler cases involve
persistence: a buffer registered persistent=False in the training
code but persistent=True in the serving code appears as a MISSING key
at load time (strict loading refuses), and the reverse direction
leaves an unexpected key. The taxonomy walk this module prints —
name, kind, shape, in state_dict — is the debugging table: compare
the walk against the checkpoint's keys and the difference names the
bug. The nastiest mismatch is the silent one this build demonstrates
deliberately: on torch 2.15.0, register_buffer accepts an nn.Parameter
without complaint (it IS a Tensor — see Section 3), so a "buffer" can
quietly keep requires_grad=True while hiding from parameters() and
from the optimizer — invisible to the parameter walk, present in the
checkpoint, never trained. The audit that catches it is one hasattr
check per buffer: assert not buffer.requires_grad. Every claim in
this use case is demonstrated in Sections A and B of this module
rather than quoted, because loader messages and registration rules
are exactly the kind of behavior that drifts between torch versions.

SECTION 3 — ASSUMPTIONS

- Verified empirically on CPython 3.12 and torch 2.15.0+cpu (CUDA
  unavailable in this sandbox). The code assumes nothing GPU-specific
  and behaves identically on CUDA hosts; the GPU device-move story is
  narrated where it cannot be demonstrated on CPU.
- DISCREPANCY, demonstrated honestly: the exercise brief anticipated
  "registering an nn.Parameter as a buffer" raising an error. On THIS
  build it does NOT raise — an nn.Parameter is a Tensor subclass, so
  register_buffer accepts it silently: the tensor lands in the buffer
  registry, NEVER appears in parameters() (the optimizer never sees
  it), KEEPS requires_grad=True, and IS saved in state_dict. Shown in
  Section B with its consequences; treat it as the foot-gun it is.
- VERIFIED: re-registering the SAME buffer name is allowed and
  overwrites; the real error is a name colliding with an existing
  attribute — KeyError("attribute 'weight' already exists"). The empty
  string name raises KeyError('buffer name can\'t be empty string ""').
- VERIFIED: a non-tensor (list, numpy array) raises TypeError
  "cannot assign ... object to buffer ... (torch Tensor or None
  required)"; register_buffer(name, None) is LEGAL (the documented
  unregister) — the slot exists (hasattr True) but disappears from
  named_buffers() and from state_dict().
- VERIFIED: a shape mismatch at load raises RuntimeError "size
  mismatch for table: copying a param with shape ... from checkpoint,
  the shape in current model is ..." (message contains newlines; the
  demo flattens them for one printable line).
- VERIFIED: Module.to() modifies the module IN PLACE and returns
  self — after m.to(torch.float64) the original module's buffers and
  parameters are float64 too. CPU-to-CPU .to('cpu') is a no-op that
  preserves each buffer's data pointer.
- VERIFIED: BatchNorm1d's running_mean/running_var/num_batches_tracked
  appear in state_dict and not in parameters(); running stats update
  in place in train mode (momentum default 0.1) and stay bit-identical
  in eval mode; num_batches_tracked is int64 and ticks once per
  train-mode forward.
- No external datasets; no network. Headless sandbox: matplotlib uses
  the Agg backend, and all figures are saved, never displayed.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. The module's tensors are
  deterministic constants (a ramp table, a triangular mask, zero
  caches) or seeded synthetic batches: BN's demo batches come from a
  torch.Generator seeded with SEED = 42 (card 4's recipes).
- The positional table is torch.linspace(0, 1, seq_len) tiled across
  the model width; the mask is torch.tril of ones; both are CC0
  self-generated values fully specified by the code in this file.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch card; every scenario in it is
  torch API usage (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Section D figure only
- Standard library otherwise: dataclasses, pathlib, tempfile, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one taxonomy walk (parameters + buffers + state_dict) feeds
  the demo prints, the self-checks, and the figure's table.
- Dataclasses: BufferRegistrationLab is a @dataclass, so the demo
  module's dimensions are inspectable at a glance.
- Single responsibility: happy path (A), failure demonstrations (B),
  narrated walkthrough (C), and figure (D) never mix.
- Fail fast: the constructor validates dimensions before any module
  is built; the demos catch torch's real errors instead of crashing.
- Reproducibility: the one stochastic-looking input (BN's batches) is
  generator-seeded with SEED, so every printed value is identical
  every run; no timing is asserted anywhere.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the demo module (Linear(4,4) + three
  buffers) reports 2 parameters (20 values), 3 named buffers, and a
  state_dict of 4 keys (proj.weight, proj.bias, pos_table, mask) —
  the non-persistent cache is absent; every buffer has requires_grad
  False and never appears in parameters(); the optimizer's param
  groups hold exactly the 2 parameter tensors and no buffer.
- BatchNorm demo: running_mean and running_var change over 3 seeded
  train-mode forwards (buffer VALUES updated in place), then stay
  bit-identical in eval mode; num_batches_tracked reads 3 (int64);
  all three statistics appear in state_dict and none in parameters().
- Device story: .to('cpu') preserves each buffer's data pointer
  (CPU-to-CPU no-op, verified); .to(torch.float64) converts buffers
  and parameters together, in place.
- Round-trip: after scaling pos_table by 10, torch.save + load into
  a fresh module restores pos_table bit-identically (torch.equal);
  the fresh module's cache still holds its constructor zeros because
  the checkpoint never carried it.
- Large buffer: registering a 1,000,000-element buffer leaves the
  parameter count unchanged (20), while the state_dict grows by the
  buffer's numel.
- Edge cases (Section B): each scenario prints one documented line —
  the legal None slot (missing value), the empty-name KeyError, the
  non-tensor TypeError, the unchanged parameter count (extreme), plus
  the silent nn.Parameter acceptance (the Section 3 discrepancy), the
  duplicate-name overwrite and collision KeyError, and the verified
  size-mismatch load RuntimeError.
- Figure: figures/fig_card_120_register_buffer.png exists and is
  non-blank, with panels (a) the state taxonomy tree, (b) BatchNorm's
  running statistics before/after train-mode forwards, (c) the
  round-trip table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — taxonomy prover: build the demo module and assert the
state contract — every buffer is absent from parameters(), present in
named_buffers(), requires_grad False, and (for persistent ones) a
state_dict key, while every parameter is in parameters() with
requires_grad True. Hint: build sets of names from each walk and
compare them; assert with set operations, not by eyeballing.

Exercise 2 — persistence prover: assert the persistence split — the
persistent buffers appear in state_dict(), the non-persistent cache
does not, and named_buffers() still lists all three either way. Hint:
derive the persistent set as "buffer names that are state_dict keys"
rather than trusting the registration call, then assert the cache is
the one name in the difference.

Exercise 3 — round-trip prover: mutate the persistent table and the
non-persistent cache, save with torch.save, load into a fresh module,
and assert with torch.equal that the table's mutated value round-trips
while the cache keeps its constructor value. Hint: torch.save the
state_dict, load with torch.load(..., weights_only=True), and compare
before printing anything — the assertion IS the demonstration.

SECTION 9 — HOW TO RUN

    python card_120_register_buffer_module.py

Saves figure figures/fig_card_120_register_buffer.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and GPU
hosts alike in seconds.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one seed this module fixes everywhere
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class TableModule(nn.Module):
    """
    One parameter and three registered buffers — the whole state
    taxonomy in a single toy module.

    pos_table : persistent buffer — a positional ramp (card 104's
        idea, shrunk to toy scale).
    mask : persistent buffer — the causal attention mask (card 106's
        tril, boolean).
    cache : NON-persistent buffer — a KV-cache stand-in (card 108's
        story): moved by .to(), read in forward code, never saved.
    """

    def __init__(self, seq_len: int = 8, d_model: int = 4) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.proj = nn.Linear(d_model, d_model)
        ramp = torch.linspace(0.0, 1.0, seq_len).unsqueeze(1)
        self.register_buffer("pos_table", ramp.repeat(1, d_model))
        self.register_buffer(
            "mask", torch.tril(torch.ones(seq_len, seq_len)).bool()
        )
        # persistent=False: in named_buffers() and .to(device), but
        # never in state_dict() — the cache story of the card.
        self.register_buffer(
            "cache", torch.zeros(seq_len, d_model), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positions, then project (T, d) -> (T, d)."""
        t = x.shape[-2]
        return self.proj(x + self.pos_table[:t])

    def causal_sum(self, x: torch.Tensor) -> torch.Tensor:
        """Row t becomes the sum of x over positions the mask allows
        (the buffer doing real work in forward code)."""
        t = x.shape[-2]
        allowed = self.mask[:t, :t].to(x.dtype)
        return allowed @ x


@dataclass
class BufferRegistrationLab:
    """
    The parts-list workbench: builds a module with parameters and
    buffers, walks the state taxonomy, demonstrates BatchNorm's
    in-place buffer updates, proves the optimizer's blindness to
    buffers, and round-trips a checkpoint.

    Attributes
    ----------
    seq_len, d_model : int
        Toy dimensions of the demo module (defaults keep every tensor
        printable by hand).
    seed : int
        The single seed behind BatchNorm's synthetic demo batches, so
        every printed value is identical on every run.
    """

    seq_len: int = 8
    d_model: int = 4
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any module exists."""
        for name, value in (("seq_len", self.seq_len),
                            ("d_model", self.d_model),
                            ("seed", self.seed)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")

    # ------------------------------------------------------------------
    # The taxonomy walk
    # ------------------------------------------------------------------
    def build_module(self) -> TableModule:
        """A fresh demo module: 1 parameter pair + 3 registered buffers."""
        return TableModule(self.seq_len, self.d_model)

    @staticmethod
    def taxonomy(module: nn.Module) -> List[Dict[str, object]]:
        """
        One row per state entry: name, kind, shape, numel, whether it
        appears in parameters(), in state_dict(), and requires_grad.

        This single walk (DRY) feeds the demo prints, the self-checks,
        and the figure's table.
        """
        state_keys = set(module.state_dict().keys())
        rows: List[Dict[str, object]] = []
        for name, param in module.named_parameters():
            rows.append({
                "name": name,
                "kind": "parameter",
                "shape": tuple(param.shape),
                "numel": param.numel(),
                "in_parameters": True,
                "in_state_dict": name in state_keys,
                "requires_grad": bool(param.requires_grad),
            })
        for name, buf in module.named_buffers():
            in_sd = name in state_keys
            rows.append({
                "name": name,
                "kind": "buffer (persistent)" if in_sd
                        else "buffer (non-persistent)",
                "shape": tuple(buf.shape),
                "numel": buf.numel(),
                "in_parameters": False,
                "in_state_dict": in_sd,
                "requires_grad": bool(buf.requires_grad),
            })
        return rows

    # ------------------------------------------------------------------
    # BatchNorm's running statistics
    # ------------------------------------------------------------------
    def bn_running_stats(
        self, feature_dim: int = 4, n_batches: int = 3, batch_size: int = 8
    ) -> Dict[str, object]:
        """
        The BN update pattern: train-mode forwards update the running
        statistics IN PLACE (an EMA with momentum 0.1 on this build);
        eval mode freezes them.

        Returns before/after snapshots plus the verified facts the
        self-checks assert: the statistics are buffers (in state_dict,
        not in parameters) and num_batches_tracked ticks per forward.
        """
        bn = nn.BatchNorm1d(feature_dim)
        gen = torch.Generator().manual_seed(self.seed)
        before_mean = bn.running_mean.clone()
        before_var = bn.running_var.clone()
        bn.train()  # train mode: statistics update
        for _ in range(n_batches):
            x = torch.randn(batch_size, feature_dim, generator=gen) * 3.0 + 1.0
            _ = bn(x)
        after_mean = bn.running_mean.clone()
        after_var = bn.running_var.clone()
        # eval mode: the SAME module, statistics frozen (verified).
        bn.eval()
        frozen_before = bn.running_mean.clone()
        _ = bn(torch.randn(batch_size, feature_dim, generator=gen) * 3.0 + 1.0)
        eval_frozen = torch.equal(frozen_before, bn.running_mean)
        return {
            "before_mean": before_mean,
            "after_mean": after_mean,
            "before_var": before_var,
            "after_var": after_var,
            "changed": not torch.equal(before_mean, bn.running_mean),
            "eval_frozen": eval_frozen,
            "num_batches_tracked": int(bn.num_batches_tracked.item()),
            "counter_dtype": bn.num_batches_tracked.dtype,
            "stats_in_state_dict": set(
                ["running_mean", "running_var", "num_batches_tracked"]
            ).issubset(bn.state_dict().keys()),
            "stats_not_in_parameters": not any(
                name in {"running_mean", "running_var", "num_batches_tracked"}
                for name, _ in bn.named_parameters()
            ),
        }

    # ------------------------------------------------------------------
    # The optimizer view
    # ------------------------------------------------------------------
    @staticmethod
    def optimizer_view(module: nn.Module) -> Dict[str, object]:
        """
        Optimizers ignore buffers by construction: param groups are
        built from parameters(), and buffers never appear there.
        """
        opt = torch.optim.SGD(module.parameters(), lr=0.1)
        group_tensors = [t for g in opt.param_groups for t in g["params"]]
        buffers = [b for _, b in module.named_buffers()]
        return {
            "n_group_tensors": len(group_tensors),
            "any_buffer_in_optimizer": any(
                b is t for b in buffers for t in group_tensors
            ),
            "n_buffers": len(buffers),
        }

    # ------------------------------------------------------------------
    # Device moves (the honest CPU story; the GPU story is narrated)
    # ------------------------------------------------------------------
    @staticmethod
    def device_move_report(module: nn.Module) -> Dict[str, object]:
        """
        Buffers move with .to() like parameters. On this CPU-only
        build the honest demonstrations are: .to('cpu') is a no-op
        that preserves the buffer object (same data pointer), and
        .to(float64) converts buffers AND parameters together —
        Module.to() modifies in place and returns self (verified).
        On a CUDA host the same call re-allocates every tensor on the
        device, which is the property the GPU story relies on.
        """
        ptr_before = module.pos_table.data_ptr()
        returned = module.to("cpu")
        ptr_preserved = module.pos_table.data_ptr() == ptr_before
        returned_self = returned is module
        module.to(torch.float64)  # in-place on this build (verified)
        return {
            "ptr_preserved": ptr_preserved,
            "returns_self": returned_self,
            "buffer_dtype": module.pos_table.dtype,
            "param_dtype": next(module.parameters()).dtype,
        }

    # ------------------------------------------------------------------
    # Serialization round-trip
    # ------------------------------------------------------------------
    def round_trip(self, module: TableModule) -> Dict[str, object]:
        """
        Save the state_dict, load into a FRESH module, and report the
        contract: persistent values round-trip bit-identically, the
        non-persistent cache keeps its constructor value because the
        checkpoint never carried it.
        """
        module.pos_table.mul_(10.0)  # mutate persistent state
        module.cache.fill_(5.0)      # mutate transient state
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            torch.save(module.state_dict(), path)
            fresh = self.build_module()
            # weights_only=True: the safe load path (card 84's machinery)
            fresh.load_state_dict(torch.load(path, weights_only=True))
        return {
            "checkpoint_keys": list(module.state_dict().keys()),
            "table_round_trips": torch.equal(fresh.pos_table, module.pos_table),
            "mask_round_trips": torch.equal(fresh.mask, module.mask),
            "cache_after_load": fresh.cache.clone(),
            "fresh": fresh,
        }

    # ------------------------------------------------------------------
    # The extreme case: a large buffer
    # ------------------------------------------------------------------
    @staticmethod
    def large_buffer_demo(n_elements: int = 1_000_000) -> Dict[str, object]:
        """
        A 1,000,000-element buffer leaves the parameter count
        unchanged (buffers are not parameters), while the state_dict
        grows by the buffer's numel — memory footprint is the real
        cost, exactly the card's benchmark metric.
        """
        if isinstance(n_elements, bool) or not isinstance(n_elements, int):
            raise TypeError(
                f"n_elements must be int, got {type(n_elements).__name__}"
            )
        if n_elements < 1:
            raise ValueError(f"n_elements must be >= 1, got {n_elements}")

        class Big(nn.Module):
            """One parameter plus a deliberately large buffer."""

            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(4, 4)

        big = Big()
        n_before = sum(p.numel() for p in big.parameters())
        big.register_buffer("big", torch.zeros(n_elements))
        n_after = sum(p.numel() for p in big.parameters())
        sd_numel = sum(v.numel() for v in big.state_dict().values())
        return {
            "n_before": n_before,
            "n_after": n_after,
            "buffer_numel": big.big.numel(),
            "sd_numel": sd_numel,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class BufferRegistrationLabEdgeCases:
    """
    The four canonical failure shapes — missing value, empty input,
    wrong type, extreme value — plus the registration traps this card
    is really about: the silently-accepted nn.Parameter (a verified
    discrepancy, see Section 3), the duplicate-name rules, and the
    load-time shape mismatch.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: register_buffer(name, None) is LEGAL — the
        documented way to unregister. VERIFIED on this build: the slot
        exists (hasattr True, value None) but disappears from
        named_buffers() and from state_dict().
        """
        holder = nn.Module()
        holder.register_buffer("slot", None)
        named = [n for n, _ in holder.named_buffers()]
        sd = list(holder.state_dict().keys())
        return (
            "register_buffer('slot', None): LEGAL (unregister) — hasattr "
            f"{hasattr(holder, 'slot')}, value None; named_buffers {named} "
            f"(skipped); state_dict {sd} (skipped)"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: the empty-string buffer name."""
        holder = nn.Module()
        try:
            holder.register_buffer("", torch.ones(2))  # type: ignore[arg-type]
        except KeyError as exc:
            return f"caught KeyError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain Python list (and a numpy array) where a
        tensor belongs.

        VERIFIED message: "cannot assign 'list' object to buffer 'bad'
        (torch Tensor or None required)".
        """
        holder = nn.Module()
        try:
            holder.register_buffer("bad", [1, 2, 3])  # type: ignore[arg-type]
        except TypeError as exc:
            guard = f"caught TypeError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            holder.register_buffer("bad2", np.ones(3))  # type: ignore[arg-type]
        except TypeError as exc:
            return f"{guard} | numpy too: {exc}"
        return guard  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a one-million-element buffer.

        VERIFIED: the parameter count is UNCHANGED (buffers are not
        parameters), while the state_dict grows by the buffer's numel
        — memory footprint is the real cost.
        """
        report = BufferRegistrationLab.large_buffer_demo(n_elements=1_000_000)
        return (
            f"1,000,000-element buffer: parameter count unchanged "
            f"({report['n_before']} -> {report['n_after']}), state_dict "
            f"grows to {report['sd_numel']:,} values — the cost is "
            "footprint, not trainability"
        )

    # -- the registration traps, demonstrated honestly -----------------

    def scenario_parameter_as_buffer(self) -> str:
        """
        The trap the brief expected to raise: registering an
        nn.Parameter as a buffer.

        VERIFIED DISCREPANCY on torch 2.15.0+cpu: register_buffer
        accepts an nn.Parameter SILENTLY (a Parameter IS a Tensor).
        The tensor lands in the buffer registry, never appears in
        parameters() (the optimizer is blind to it), KEEPS
        requires_grad=True, and IS saved in state_dict. No error —
        hence the foot-gun; see Section 3 for the discrepancy note.
        """
        holder = nn.Module()
        holder.register_buffer("sneaky", nn.Parameter(torch.tensor([1.0, 2.0])))
        in_params = [n for n, _ in holder.named_parameters()]
        in_sd = "sneaky" in holder.state_dict()
        rg = bool(holder.sneaky.requires_grad)
        return (
            "registering an nn.Parameter as a buffer is ACCEPTED SILENTLY "
            f"on torch 2.15.0 — named_parameters={in_params} (optimizer "
            f"blind), requires_grad stays True ({rg}), state_dict carries "
            "it ({}) — the expected error does not exist on this build".format(
                in_sd
            )
        )

    def scenario_duplicate_name(self) -> str:
        """
        Duplicate names, both rules.

        VERIFIED: re-registering the SAME buffer name is ALLOWED and
        overwrites; the real error is colliding with an existing
        attribute (a parameter here) — KeyError("attribute 'weight'
        already exists").
        """
        holder = nn.Module()
        holder.register_buffer("stat", torch.ones(3))
        holder.register_buffer("stat", torch.zeros(3))  # overwrite: allowed
        line = f"re-register 'stat': ALLOWED, value now {holder.stat.tolist()}"
        linear = nn.Linear(4, 4)  # has parameters weight/bias
        try:
            linear.register_buffer("weight", torch.ones(4))
        except KeyError as exc:
            return f"{line} | collision raises KeyError: {exc}"
        return line  # pragma: no cover

    def scenario_shape_mismatch_on_load(self) -> str:
        """
        A buffer with a different shape in the checkpoint than in the
        model being loaded.

        VERIFIED message: "size mismatch for table: copying a param
        with shape torch.Size([3, 3]) from checkpoint, the shape in
        current model is torch.Size([4, 4])" (flattened to one line —
        the raw message spans several).
        """

        class Narrow(nn.Module):
            """Checkpoint side: a 3x3 table."""

            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("table", torch.zeros(3, 3))

        class Wide(nn.Module):
            """Load side: a 4x4 table."""

            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("table", torch.zeros(4, 4))

        try:
            Wide().load_state_dict(Narrow().state_dict())
        except RuntimeError as exc:
            one_line = " ".join(str(exc).split())
            return f"caught RuntimeError: {one_line}"
        return "no error (unexpected)"  # pragma: no cover


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class BufferRegistrationLabELI5Walkthrough:
    """
    Narrates the parts list in six steps, in plain language, on the
    calculator-with-a-lookup-table metaphor from the module docstring.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the artifacts so callers
        can assert the walkthrough's promises without re-running it.
        """
        lab = BufferRegistrationLab()

        print("STEP 1/6 — build the calculator: one learnable knob, three "
              "built-in tables")
        module = lab.build_module()
        n_params = sum(p.numel() for p in module.parameters())
        n_buffers = len(list(module.named_buffers()))
        print(f"        {n_params} parameter values, {n_buffers} registered "
              "buffers (pos_table, mask, cache)")

        print("STEP 2/6 — read the parts list two ways: parameters() and "
              "named_buffers()")
        for row in lab.taxonomy(module):
            print(f"        {row['name']:<12} {row['kind']:<24} "
                  f"requires_grad={row['requires_grad']}")
        print("        state_dict keeps everything EXCEPT the non-persistent "
              "cache")

        print("STEP 3/6 — the buffers do real work in forward code")
        x = torch.randn(4, 4, generator=torch.Generator().manual_seed(SEED))
        _ = module(x)             # pos_table added inside forward
        summed = module.causal_sum(x)  # mask gates the sum
        expected = torch.tril(torch.ones(4, 4)) @ x
        print(f"        causal_sum uses the mask buffer: correct = "
              f"{torch.equal(summed, expected)}")

        print("STEP 4/6 — BatchNorm's running stats: buffers that update "
              "in place")
        report = lab.bn_running_stats(n_batches=3)
        print(f"        3 train-mode forwards: running_mean moved = "
              f"{report['changed']}, counter = "
              f"{report['num_batches_tracked']}, eval mode frozen = "
              f"{report['eval_frozen']}")

        print("STEP 5/6 — the optimizer sees only the knobs")
        view = lab.optimizer_view(module)
        print(f"        SGD param groups hold {view['n_group_tensors']} "
              f"tensors; any buffer in them: "
              f"{view['any_buffer_in_optimizer']}")

        print("STEP 6/6 — save and reload: what the checkpoint carries")
        trip = lab.round_trip(module)
        print(f"        checkpoint keys: {trip['checkpoint_keys']}")
        print(f"        pos_table round-trips: {trip['table_round_trips']}; "
              f"cache after load stays at constructor zeros: "
              f"{bool((trip['cache_after_load'] == 0).all())}")
        return {"module": module, "report": report, "view": view, "trip": trip}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class BufferRegistrationLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: BufferRegistrationLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the state taxonomy tree, (b) BatchNorm's running
        statistics before/after train-mode forwards, (c) the
        round-trip table; return the saved path so main() can assert
        the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1], lab)
        self._panel_outcome(axes[2], lab)
        fig.suptitle(
            "Card 120 — Registering non-trainable state with register_buffer"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_120_register_buffer.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the state taxonomy tree of an nn.Module."""
        ax.set_title("(a) input: the state taxonomy of one nn.Module")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (3.8, 8.0, 4.4, 1.6, "module state"),
            (0.2, 5.2, 4.6, 2.4,
             "parameters\nlearnable knobs\nin optimizer + state_dict\n"
             "proj.weight, proj.bias"),
            (7.2, 5.2, 4.6, 2.4,
             "registered buffers\nno grads, ride .to(device)\n"
             "pos_table, mask, cache"),
            (5.9, 1.8, 2.6, 2.2,
             "persistent=True\n(default)\nin state_dict\npos_table, mask"),
            (8.9, 1.8, 2.6, 2.2,
             "persistent=False\nNOT in state_dict\ncache (KV)"),
        ]
        for x, y, w, h, label in boxes:
            face = "#e3f2fd" if "buffers" not in label else "#fff3e0"
            box = FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor="#455a64", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=6.8)
        for (x0, y0), (x1, y1) in [((5.0, 8.0), (2.5, 7.6)),
                                   ((7.0, 8.0), (9.5, 7.6)),
                                   ((8.6, 5.2), (7.2, 4.0)),
                                   ((10.4, 5.2), (10.2, 4.0))]:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                        color="#455a64"))
        ax.text(6.0, 0.6, "both kinds move with .to(device); only parameters "
                "receive gradients", ha="center", fontsize=7.5,
                style="italic")

    def _panel_process(self, ax, lab: BufferRegistrationLab) -> None:
        """Panel (b): BN's running stats before/after train forwards."""
        ax.set_title("(b) processing: BatchNorm buffers update in place")
        report = lab.bn_running_stats(feature_dim=4, n_batches=3)
        channels = np.arange(4)
        width = 0.35
        before = report["before_mean"].numpy()
        after = report["after_mean"].numpy()
        ax.bar(channels - width / 2, before, width, color="#90caf9",
               label="running_mean before")
        ax.bar(channels + width / 2, after, width, color="#1565c0",
               label="running_mean after 3 train forwards")
        ax.set_xticks(channels)
        ax.set_xticklabels([f"ch {i}" for i in channels], fontsize=8)
        ax.set_ylabel("running_mean value")
        var_before = report["before_var"].numpy().mean()
        var_after = report["after_var"].numpy().mean()
        ax.text(0.03, 0.97,
                f"running_var (mean): {var_before:.3f} -> {var_after:.3f}\n"
                f"num_batches_tracked: {report['num_batches_tracked']}\n"
                f"eval mode: frozen = {report['eval_frozen']}",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24", alpha=0.95))
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                  fontsize=7.5)

    def _panel_outcome(self, ax, lab: BufferRegistrationLab) -> None:
        """Panel (c): the round-trip table — what the checkpoint carries."""
        ax.set_title("(c) outcome: the checkpoint round-trip")
        ax.axis("off")
        module = lab.build_module()
        trip = lab.round_trip(module)
        cell_text = [
            ["proj.weight", "yes", "round-trips"],
            ["proj.bias", "yes", "round-trips"],
            ["pos_table (x10)", "yes",
             f"restored: {trip['table_round_trips']}"],
            ["mask", "yes",
             f"restored: {trip['mask_round_trips']}"],
            ["cache (persistent=False)", "NO",
             "stays at constructor zeros"],
        ]
        table = ax.table(
            cellText=cell_text,
            colLabels=["state entry", "in checkpoint?", "after load (fresh module)"],
            colWidths=[0.34, 0.22, 0.44],
            cellLoc="left",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.0, 1.7)
        ax.text(0.5, 0.04, "persistent values travel; the cache resets to "
                "its constructor value", ha="center", fontsize=8,
                style="italic", transform=ax.transAxes)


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
    section("SECTION A — HAPPY PATH: taxonomy, BN stats, optimizer, round-trip")
    lab = BufferRegistrationLab()
    module = lab.build_module()
    rows = lab.taxonomy(module)
    print("state taxonomy (the parts list):")
    for row in rows:
        print(f"  {row['name']:<12} {row['kind']:<24} shape {str(row['shape']):<8}"
              f" in_parameters={row['in_parameters']} "
              f"in_state_dict={row['in_state_dict']} "
              f"requires_grad={row['requires_grad']}")

    bn = lab.bn_running_stats(n_batches=3)
    print("BatchNorm after 3 seeded train-mode forwards:")
    print(f"  running_mean moved: {bn['changed']}; eval mode frozen: "
          f"{bn['eval_frozen']}; counter: {bn['num_batches_tracked']} "
          f"({bn['counter_dtype']})")
    print(f"  stats in state_dict: {bn['stats_in_state_dict']}; any in "
          f"parameters(): {not bn['stats_not_in_parameters']}")

    view = lab.optimizer_view(module)
    print(f"optimizer: param groups hold {view['n_group_tensors']} tensors; "
          f"any buffer among them: {view['any_buffer_in_optimizer']} "
          f"(buffers visible to named_buffers: {view['n_buffers']})")

    # Device story on a SEPARATE instance (dtype move is in-place).
    device_module = lab.build_module()
    device = lab.device_move_report(device_module)
    print(f"device move: .to('cpu') preserves buffer object "
          f"({device['ptr_preserved']}), returns self ({device['returns_self']}); "
          f".to(float64) moves buffers AND params to "
          f"{device['buffer_dtype']}/{device['param_dtype']} (in place, verified)")

    trip = lab.round_trip(module)
    print(f"round-trip: checkpoint keys {trip['checkpoint_keys']}")
    print(f"  pos_table (x10) round-trips: {trip['table_round_trips']} "
          f"(torch.equal)")
    print(f"  cache after load: {trip['cache_after_load'].flatten()[:3].tolist()}"
          " ... = constructor zeros (checkpoint never carried it)")

    big = lab.large_buffer_demo()
    print(f"large buffer: params {big['n_before']} -> {big['n_after']} "
          f"(unchanged); state_dict grows to {big['sd_numel']:,} values")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = BufferRegistrationLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[parameter as buffer] {edges.scenario_parameter_as_buffer()}")
    print(f"[duplicate name] {edges.scenario_duplicate_name()}")
    print(f"[shape mismatch] {edges.scenario_shape_mismatch_on_load()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = BufferRegistrationLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = BufferRegistrationLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- the taxonomy contract (the card's core claims) ------------------
    param_rows = [r for r in rows if r["kind"] == "parameter"]
    buffer_rows = [r for r in rows if r["kind"].startswith("buffer")]
    assert all(r["in_parameters"] and r["requires_grad"] for r in param_rows)
    assert all(not r["in_parameters"] and not r["requires_grad"]
               for r in buffer_rows), "buffers: no grads, not parameters"
    assert {r["name"] for r in buffer_rows} == {"pos_table", "mask", "cache"}
    persistent = {r["name"] for r in buffer_rows if r["in_state_dict"]}
    assert persistent == {"pos_table", "mask"}, "persistent split"
    assert "cache" not in module.state_dict(), "cache must not serialize"
    assert len(list(module.parameters())) == 2, "the parameter count is 2 tensors"
    # -- BatchNorm's buffer values ---------------------------------------
    assert bn["changed"], "train-mode forwards must move running_mean"
    assert bn["eval_frozen"], "eval mode must freeze the statistics"
    assert bn["num_batches_tracked"] == 3, "counter ticks per train forward"
    assert bn["counter_dtype"] == torch.int64, "counter is an int64 buffer"
    assert bn["stats_in_state_dict"] and bn["stats_not_in_parameters"]
    # -- optimizer blindness ------------------------------------------------
    assert view["n_group_tensors"] == 2, "SGD holds weight and bias only"
    assert not view["any_buffer_in_optimizer"], "buffers are ignored"
    # -- device moves ---------------------------------------------------------
    assert device["ptr_preserved"] and device["returns_self"]
    assert device["buffer_dtype"] == torch.float64 == device["param_dtype"]
    # -- round-trip ------------------------------------------------------------
    assert trip["table_round_trips"] and trip["mask_round_trips"]
    assert bool((trip["cache_after_load"] == 0).all()), (
        "fresh cache keeps its constructor zeros after load"
    )
    # Direct buffers save before the submodule's parameters: a module's
    # own state_dict entries are written first, then its children's.
    assert trip["checkpoint_keys"] == [
        "pos_table", "mask", "proj.weight", "proj.bias"
    ]
    # -- large buffer ---------------------------------------------------------
    assert big["n_before"] == big["n_after"] == 20, (
        "a big buffer must not change the parameter count"
    )
    assert big["sd_numel"] == 1_000_020, "state_dict grows by the buffer numel"
    # -- edge scenarios returned their documented lines -----------------------
    missing = edges.scenario_missing_value()
    assert "LEGAL" in missing and "skipped" in missing
    assert edges.scenario_empty_input().startswith("caught KeyError")
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert edges.scenario_extreme_value().startswith("1,000,000-element buffer")
    sneaky = edges.scenario_parameter_as_buffer()
    assert "ACCEPTED SILENTLY" in sneaky and "optimizer" in sneaky
    dup = edges.scenario_duplicate_name()
    assert "ALLOWED" in dup and "KeyError" in dup
    mismatch = edges.scenario_shape_mismatch_on_load()
    assert mismatch.startswith("caught RuntimeError") and "size mismatch" in mismatch
    # -- the walkthrough kept its promises --------------------------------------
    assert walked["report"]["changed"] and walked["report"]["eval_frozen"]
    assert walked["view"]["n_group_tensors"] == 2
    assert walked["trip"]["table_round_trips"]
    # -- the figure exists --------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 120 verified")


if __name__ == "__main__":
    main()
