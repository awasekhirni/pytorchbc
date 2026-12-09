"""
====================================================================
 Module Card 118 — Exercise Solutions: Using forward and backward
 hooks for debugging
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 118 (card_118_hooks_debugging_module.py). It imports the core
class HooksDebuggerLab plus SEED, FIGURES_DIR and the input factories
from the module — never duplicating the core implementation — so the
learning module stays the single source of truth (DRY).

Exercise 1 — Capture prover: register a forward hook on one linear
layer, run one seeded input, and prove the captured output is
bit-for-bit identical to replaying the captured input through the
layer, with the hook's input arriving as a 1-tuple and its output as
a plain Tensor.

Exercise 2 — Grad prover: register a full backward hook and prove its
grad_output equals a manual autograd.grad computation (allclose)
while its grad_input equals autograd.grad with respect to the input;
then prove the firing order pre-hook -> forward hook -> backward hook
with an event counter.

Exercise 3 — Probe builder: build a NaN-finder that registers a
forward hook on every linear layer of an MLP and reports the first
layer whose output contains a NaN; poison each of the three layers in
turn and assert the finder locates every one.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic self-generated values (CC0) — the
MLP's weights and Gaussian inputs drawn under the fixed SEED = 42
through the module's local torch.Generator factories, and the
deterministic NaN poison written into chosen weights. No dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 (the card mandates nn.Module hook APIs)
- matplotlib >= 3.5 (the Exercise 3 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the MLP builder, input factory and layer-index helper all
  come from the module via import; the solutions only orchestrate.
- Dataclasses: every exercise is a @dataclass with its own
  configuration, trivially instantiable.
- Determinism asserted, stochastic nothing: every equality, count and
  order below is a deterministic function of SEED = 42, so every
  outcome is asserted and nothing needs an indicative label.
- Fresh graphs for manual comparisons: the autograd.grad truth is
  always computed on a second forward pass, never on the graph the
  hook itself observed.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the captured output is bit-for-bit equal (torch.equal)
  to replaying the captured input through the same layer (asserted);
  the hook's input is the exact model input (asserted torch.equal);
  the arity contract holds — input a 1-tuple, output a plain Tensor
  (asserted types).
- Exercise 2: the full backward hook's grad_output equals both ones
  and a manual autograd.grad of out.sum() wrt out under a sum loss
  (allclose asserted); grad_input equals autograd.grad wrt the input
  (allclose asserted); the event order is pre_hook -> forward_hook ->
  backward_hook with the forward computation in between (asserted as
  the exact list).
- Exercise 3: the NaN-finder reports layer 0, 1 and 2 respectively
  when the poison is planted at layer 0, 1 and 2 (all three asserted);
  the statistics probe reports 3 rows matching a manual replay
  (asserted). Saves a non-blank
  figures/fig_card_118_hooks_debugging_ex3.png showing the NaN counts
  per layer for each poison position.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_118_hooks_debugging_solutions.py

Saves figures/fig_card_118_hooks_debugging_ex3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class and
# its deterministic factories (DRY).
from card_118_hooks_debugging_module import (
    FIGURES_DIR,
    SEED,
    HooksDebuggerLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Capture prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Proves the forward-hook capture is bit-for-bit trustworthy."""

    layer_index: int = 0

    def run(self) -> Dict[str, object]:
        """Capture, replay, and assert exact equality plus the arity contract."""
        lab = HooksDebuggerLab()
        model = lab.build_mlp()
        x = lab.make_input(3, offset=21)
        captured: Dict[str, object] = {}
        target = lab.linear_indices(model)[self.layer_index]

        handle = model[target].register_forward_hook(
            lambda m, inputs, output: captured.update(inputs=inputs, output=output)
        )
        with torch.no_grad():
            model(x)
        handle.remove()  # the microphone comes off before any verification

        with torch.no_grad():
            manual = model[target](captured["inputs"][0])  # type: ignore[index]
        replay_equal = bool(torch.equal(manual, captured["output"]))  # type: ignore[arg-type]
        # At layer 0 the hook's input IS the model input, seen exactly.
        input_is_exact = bool(
            torch.equal(captured["inputs"][0], x)  # type: ignore[index]
        )
        arity = {
            "input_type": type(captured["inputs"]).__name__,  # tuple
            "input_len": len(captured["inputs"]),  # type: ignore[arg-type]
            "output_type": type(captured["output"]).__name__,  # Tensor
        }
        print(f"[Ex1] layer {self.layer_index + 1} capture: input "
              f"{tuple(captured['inputs'][0].shape)} -> output "  # type: ignore[index]
              f"{tuple(captured['output'].shape)}")  # type: ignore[index]
        print(f"[Ex1] replay bit-for-bit equal: {replay_equal}; "
              f"hook input is the exact model input: {input_is_exact}")
        print(f"[Ex1] arity contract: input is a {arity['input_type']} of "
              f"length {arity['input_len']}, output is a plain {arity['output_type']}")

        assert replay_equal, "captured output must equal the manual replay"
        assert input_is_exact, "the hook must see the exact input tensor"
        assert arity == {"input_type": "tuple", "input_len": 1, "output_type": "Tensor"}
        return {"replay_equal": replay_equal, "input_is_exact": input_is_exact,
                "arity": arity}


# ======================================================================
# EXERCISE 2 — Grad prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves the full backward hook's gradients against autograd.grad."""

    def run(self) -> Dict[str, object]:
        """Assert grad_output, grad_input, and the firing order."""
        lab = HooksDebuggerLab()
        model = lab.build_mlp()

        # --- grad_output on the LAST layer: under a sum loss it is ones ---
        captured: Dict[str, object] = {}
        last = lab.linear_indices(model)[-1]
        handle = model[last].register_full_backward_hook(
            lambda m, gi, go: captured.update(grad_output=go[0])
        )
        x = lab.make_input(2, offset=22)
        model(x).sum().backward()
        handle.remove()
        # Manual truth on a FRESH graph — never the one the hook observed.
        x2 = lab.make_input(2, offset=22)
        out2 = model(x2)
        manual_gout, = torch.autograd.grad(out2.sum(), out2)
        grad_output_ok = bool(
            torch.allclose(captured["grad_output"], manual_gout)  # type: ignore[arg-type]
            and torch.equal(captured["grad_output"], torch.ones_like(out2))  # type: ignore[arg-type]
        )
        print(f"[Ex2] grad_output shape {tuple(manual_gout.shape)}: equals ones and "
              f"manual autograd.grad (allclose): {grad_output_ok}")

        # --- grad_input on a standalone first layer, input requires grad ---
        first = model[lab.linear_indices(model)[0]]
        cap_in: Dict[str, object] = {}
        h2 = first.register_full_backward_hook(
            lambda m, gi, go: cap_in.update(grad_input=gi[0])
        )
        x3 = lab.make_input(2, offset=23)
        x3.requires_grad_(True)  # otherwise grad_input holds None entries
        first(x3).sum().backward()
        h2.remove()
        x4 = lab.make_input(2, offset=23)
        x4.requires_grad_(True)
        manual_gin, = torch.autograd.grad(first(x4).sum(), x4)
        grad_input_ok = bool(
            torch.allclose(cap_in["grad_input"], manual_gin)  # type: ignore[arg-type]
        )
        print(f"[Ex2] grad_input matches autograd.grad wrt the input (allclose): "
              f"{grad_input_ok}")

        # --- firing order ---
        events = lab.event_order()
        print(f"[Ex2] event order: {events}")

        assert grad_output_ok, "grad_output must equal the manual computation"
        assert grad_input_ok, "grad_input must equal autograd.grad wrt the input"
        assert events == [
            "before_forward", "pre_hook", "forward_hook",
            "after_forward(loss)", "backward_hook", "after_backward",
        ], "firing order must be pre -> forward -> forward hook -> loss -> backward hook"
        return {"grad_output_ok": grad_output_ok, "grad_input_ok": grad_input_ok,
                "events": events}


# ======================================================================
# EXERCISE 3 — Probe builder
# ======================================================================

@dataclass
class Exercise3Solution:
    """Builds the NaN-finder and proves it locates every poison position."""

    def run(self) -> Dict[str, object]:
        """Poison each layer in turn and assert the finder names it."""
        lab = HooksDebuggerLab()
        nan_tables: Dict[int, Dict[int, int]] = {}
        for poison in (0, 1, 2):
            probe = lab.find_first_nan(poison_layer=poison)
            nan_tables[poison] = probe["nan_counts"]  # type: ignore[index]
            print(f"[Ex3] poison at layer {poison}: counts {probe['nan_counts']}, "
                  f"finder reports {probe['first_nan_layer']}")
            assert probe["first_nan_layer"] == poison, (
                f"finder must report the poisoned layer {poison}"
            )
        stats = lab.probe_activation_stats()
        assert stats["n_layers"] == 3, "the stats table must have one row per layer"
        assert stats["manual_matches"] is True, "stats must match the manual replay"
        # The poisoned layer's own row must show NaN, and every layer
        # before the poison must stay clean (the crime scene logic).
        assert all(
            table[poison] > 0 and all(table[k] == 0 for k in table if k < poison)
            for poison, table in nan_tables.items()
        ), "the poisoned layer must show NaN, earlier layers must stay clean"
        self._plot(nan_tables)
        return {"nan_tables": nan_tables, "n_layers": stats["n_layers"]}

    def _plot(self, nan_tables: Dict[int, Dict[int, int]]) -> None:
        """NaN counts per layer for each poison position, as grouped bars."""
        fig, ax = plt.subplots(figsize=(7.8, 4.4), constrained_layout=True)
        width = 0.26
        colors = {0: "#90caf9", 1: "#1f77b4", 2: "#0d47a1"}
        for j, poison in enumerate(sorted(nan_tables)):
            counts = nan_tables[poison]
            layers = sorted(counts)
            positions = [k + (j - 1) * width for k in range(len(layers))]
            bars = ax.bar(positions, [counts[k] for k in layers], width=width,
                          color=colors[poison],
                          label=f"poison planted at layer {poison}")
            for bar, value in zip(bars, [counts[k] for k in layers]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        str(value), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"linear layer {k}" for k in range(3)])
        ax.set_ylabel("NaN count in the layer's output")
        ax.set_title("Exercise 3 — the NaN-finder locates every poison position")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8)
        target = FIGURES_DIR / "fig_card_118_hooks_debugging_ex3.png"
        fig.savefig(target, dpi=150)
        plt.close(fig)
        print(f"[Ex3] figure saved: {target}")


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Capture prover")
    Exercise1Solution().run()

    section("EXERCISE 2 — Grad prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Probe builder")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_118_hooks_debugging_ex3.png written")


if __name__ == "__main__":
    main()
