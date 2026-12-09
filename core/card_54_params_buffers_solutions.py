"""
====================================================================
 Module Card 54 — Exercise Solutions: Inspecting model parameters
 and named buffers
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 54 (card_54_params_buffers_module.py). It imports
ParameterInspector, the demo models, SEED, FIGURES_DIR and section()
from the module — never copy-pasting them — so the learning module
stays the single source of truth (DRY).

Exercise 1 — describe(model) tool: build describe(model) that returns
one formatted table of every parameter and buffer row (name, kind,
shape, numel, requires_grad) with a footer reporting the row count
and the total numel, and assert both footer numbers against a hand
count written down from the architecture first.

Exercise 2 — buffer prover: prove the persistence contract — assert
every persistent buffer name is a state_dict key, the non-persistent
name is NOT, and named_buffers() still lists all five buffers either
way.

Exercise 3 — freezer: freeze every parameter whose name contains
"bias" on a fresh model, run one backward, and assert the three-part
contract — frozen names have requires_grad False, their .grad is
None, every other parameter has a non-None .grad.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every inspected tensor belongs to the seeded DemoNet built
by ParameterInspector.build_model() with SEED = 42 (6 parameter
tensors / 74 values, 5 buffers / 21 values, 4 of them persistent),
and the backward batch comes from the module's seeded make_batch().
All values are self-generated (CC0 — no license restrictions) and
identical on every run. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (json, dataclasses, pathlib, typing).
- torch >= 2.0 — the card mandates PyTorch: named_parameters(),
  named_buffers(), state_dict(), requires_grad_.
- matplotlib >= 3.5 — one figure per exercise (Agg backend).
- Nothing else; the JSON artifact uses the standard library only.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ParameterInspector, the demo models, SEED and section() come
  from the module via import; the walk logic exists exactly once.
- Dataclasses: every exercise is a @dataclass, trivially configurable
  (the JSON path is injectable so tests never touch build files).
- Hand counts first: Exercise 1's assertions compare against
  constants a human derived from the architecture (11 rows, 74 + 21
  values), not against numbers the walk itself produced — a prover
  that quotes its own subject proves nothing.
- Determinism: every number flows from SEED = 42; the before/after
  weight gradients are asserted bit-equal because freezing a bias
  cannot change the forward pass.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: describe(model) renders the 11-row table (6 parameter
  rows, 5 buffer rows) with a footer; the hand-count assertions
  hold (11 rows, 74 parameter values, 21 buffer values, 95 total);
  inventory_report.json is written with sorted keys and re-loads
  identically; figure
  figures/fig_card_54_params_buffers_ex1.png saved (numel per row,
  colored by kind).
- Exercise 2: every persistent buffer name (step_count,
  bn.running_mean, bn.running_var, bn.num_batches_tracked) is a
  state_dict key whose stored value equals the live buffer tensor
  (asserted); ema_scale is NOT a key (asserted); named_buffers()
  still lists all five (asserted); figure
  figures/fig_card_54_params_buffers_ex2.png saved (the coverage
  chart: four saved, one excluded).
- Exercise 3: on a fresh model frozen by the name pattern, the three
  bias parameters have requires_grad False and .grad None after one
  backward, the two weights keep non-None gradients, and the weight
  gradient norms are bit-equal to the unfrozen run's (freezing a
  bias leaves the forward unchanged); the ndim <= 1 filter is shown
  selecting 4 names (it also catches bn.weight — the card's
  robustness point); figure
  figures/fig_card_54_params_buffers_ex3.png saved.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_54_params_buffers_solutions.py

Writes inventory_report.json and
figures/fig_card_54_params_buffers_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# The module file is the single source of truth for the walk, the
# models, the seed and the section header — import, never duplicate.
from card_54_params_buffers_module import (
    FIGURES_DIR,
    SEED,
    DemoNet,
    ParameterInspector,
    section,
)

# Hand counts derived from the architecture BEFORE running any walk:
# DemoNet(4, 8, 2) has 6 parameter tensors (fc1 32+8, bn 8+8, fc2
# 16+2 = 74 values) and 5 buffers (step_count 1, ema_scale 3,
# bn.running_mean 8, bn.running_var 8, bn.num_batches_tracked 1 =
# 21 values) — 11 rows, 95 values in total.
HAND_ROWS = 11
HAND_PARAM_VALUES = 74
HAND_BUFFER_VALUES = 21


# ======================================================================
# EXERCISE 1 — describe(model) tool
# ======================================================================

def describe(model: nn.Module,
             inspector: Optional[ParameterInspector] = None) -> Tuple[str, Dict[str, int]]:
    """
    One formatted table of every parameter and buffer row plus a
    totals footer; returns (table_text, footer_counts).

    The row walk reuses the module's inventory (DRY); the footer is
    what the assertions compare against the hand counts.
    """
    inspector = inspector if inspector is not None else ParameterInspector()
    rows = inspector.inventory(model)
    header = (f"{'name':<24} {'kind':<10} {'shape':>7} {'numel':>6} "
              f"{'req_grad':>8}")
    lines = [header, "-" * len(header)]
    param_values = buffer_values = 0
    for row in rows:
        req = "-" if row["requires_grad"] is None else str(row["requires_grad"])
        lines.append(
            f"{str(row['name']):<24} {str(row['kind']):<10} "
            f"{str(row['shape']):>7} {int(row['numel']):>6} {req:>8}"
        )
        if row["kind"] == "parameter":
            param_values += int(row["numel"])
        else:
            buffer_values += int(row["numel"])
    footer = {
        "rows": len(rows),
        "param_values": param_values,
        "buffer_values": buffer_values,
        "total_values": param_values + buffer_values,
    }
    lines.append("-" * len(header))
    lines.append(f"{len(rows)} rows — parameters: {param_values} values, "
                 f"buffers: {buffer_values} values, total {footer['total_values']}")
    return "\n".join(lines), footer


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: the describe() tool against the hand count."""

    out_path: Optional[Path] = None  # injectable so tests stay hermetic

    def run(self) -> Dict[str, int]:
        """Render the table, assert the hand counts, write the JSON report."""
        inspector = ParameterInspector()
        model = inspector.build_model()
        table, footer = describe(model, inspector)
        print(table)

        # The proof: the walk's footer equals the hand-derived constants.
        assert footer["rows"] == HAND_ROWS, (
            f"row count {footer['rows']} != hand count {HAND_ROWS}"
        )
        assert footer["param_values"] == HAND_PARAM_VALUES
        assert footer["buffer_values"] == HAND_BUFFER_VALUES
        assert footer["total_values"] == HAND_PARAM_VALUES + HAND_BUFFER_VALUES

        # The JSON artifact: a machine-readable copy of the same facts,
        # written with sorted keys so consecutive runs are diff-able.
        report = {
            "rows": footer["rows"],
            "param_values": footer["param_values"],
            "buffer_values": footer["buffer_values"],
            "total_values": footer["total_values"],
            "names": [str(r["name"]) for r in inspector.inventory(model)],
        }
        target = (Path(self.out_path) if self.out_path
                  else Path(__file__).resolve().parent / "inventory_report.json")
        target.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        # Round-trip immediately: a report that cannot be re-loaded is a
        # false deliverable.
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded == report, "JSON round-trip mismatch"
        print(f"[Ex1] hand count == walk footer: {footer['rows']} rows, "
              f"{footer['param_values']} param values, "
              f"{footer['buffer_values']} buffer values")
        print(f"[Ex1] report written: {target}")
        return footer

    def plot(self, footer: Dict[str, int],
             save_to: Optional[Path] = None) -> Path:
        """The parts list as one bar chart: numel per row, colored by kind."""
        inspector = ParameterInspector()
        rows = inspector.inventory(inspector.build_model())
        names = [str(r["name"]) for r in rows]
        numels = [int(r["numel"]) for r in rows]
        colors = ["#1565c0" if r["kind"] == "parameter" else "#2e7d32"
                  for r in rows]
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        y_pos = list(range(len(rows)))[::-1]
        ax.barh(y_pos, numels, height=0.62, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=7.5)
        for y, numel in zip(y_pos, numels):
            ax.text(numel + 0.6, y, str(numel), va="center", fontsize=7.5)
        ax.set_xlabel("numel (values in the tensor)")
        ax.set_xlim(0, max(numels) * 1.25)
        ax.set_title(f"Exercise 1 — describe(model): {footer['rows']} rows, "
                     f"{footer['total_values']} values")
        ax.grid(True, axis="x", alpha=0.3)
        # Legend outside the axes so bars are never covered.
        handles = [plt.Rectangle((0, 0), 1, 1, color="#1565c0"),
                   plt.Rectangle((0, 0), 1, 1, color="#2e7d32")]
        ax.legend(handles, ["parameter", "buffer"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_54_params_buffers_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — buffer prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: the persistence contract, proven."""

    def run(self) -> Dict[str, object]:
        """Assert every persistence fact on the demo model's buffers."""
        inspector = ParameterInspector()
        model = inspector.build_model()
        sd = model.state_dict()
        buffer_names = [n for n, _ in model.named_buffers()]
        persistent = inspector.persistent_buffers(model)
        non_persistent = inspector.non_persistent_buffers(model)

        # Fact 1: every persistent buffer IS a state_dict key, and the
        # stored value equals the live buffer tensor (not just the name:
        # a prover checks the bytes).
        for name in persistent:
            assert name in sd, f"{name} must be saved"
            assert torch.equal(sd[name], dict(model.named_buffers())[name]), (
                f"{name} stored value must equal the live buffer"
            )
        # Fact 2: the non-persistent buffer is NOT a key (verified).
        assert non_persistent == ["ema_scale"], "exactly one is forgotten"
        assert "ema_scale" not in sd
        # Fact 3: named_buffers() lists BOTH kinds anyway (verified).
        assert len(buffer_names) == 5
        assert set(buffer_names) == set(persistent) | set(non_persistent)
        # Fact 4: the key count is exactly params + persistent buffers.
        assert len(sd) == 6 + len(persistent), "state_dict merge rule"

        print(f"[Ex2] persistent (saved):    {persistent}")
        print(f"[Ex2] non-persistent (gone): {non_persistent}")
        print(f"[Ex2] named_buffers() lists all {len(buffer_names)} either way")
        print(f"[Ex2] state_dict holds {len(sd)} keys = 6 params + "
              f"{len(persistent)} persistent buffers")
        return {
            "persistent": persistent,
            "non_persistent": non_persistent,
            "named_buffers": buffer_names,
            "state_dict_keys": len(sd),
        }

    def plot(self, facts: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """The coverage chart: which buffers a checkpoint keeps."""
        names = list(facts["named_buffers"])  # type: ignore[arg-type]
        saved = [n in set(facts["persistent"])  # type: ignore[arg-type]
                  for n in names]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        y_pos = list(range(len(names)))[::-1]
        colors = ["#2e7d32" if s else "#ef6c00" for s in saved]
        ax.barh(y_pos, [1.0] * len(names), height=0.6, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8)
        for y, s in zip(y_pos, saved):
            ax.text(1.02, y, "saved" if s else "NOT saved",
                    va="center", fontsize=8,
                    color="#1b5e20" if s else "#b71c1c",
                    fontweight="bold")
        ax.set_xlim(0, 1.3)
        ax.set_xticks([])
        ax.set_title("Exercise 2 — buffer prover: state_dict coverage")
        ax.text(0.0, -0.85, "named_buffers() lists all five either way — "
                "persistence decides only what the checkpoint keeps",
                fontsize=8, color="#455a64")
        handles = [plt.Rectangle((0, 0), 1, 1, color="#2e7d32"),
                   plt.Rectangle((0, 0), 1, 1, color="#ef6c00")]
        ax.legend(handles, ["persistent (in state_dict)",
                            "non-persistent (excluded)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_54_params_buffers_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — freezer
# ======================================================================

@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: freeze by name pattern, prove the contract."""

    def run(self) -> Dict[str, object]:
        """Freeze 'bias' names, run one backward, assert the contract."""
        inspector = ParameterInspector()

        # Baseline: an unfrozen run on identical data.
        base_model = inspector.build_model()
        inspector.run_backward(base_model)
        base_norms = inspector.grad_norms(base_model)

        # The freezer, on a fresh twin model.
        model = inspector.build_model()
        frozen = inspector.freeze_by_pattern(model, "bias")
        inspector.run_backward(model)
        norms = inspector.grad_norms(model)

        # Contract part 1: frozen names — and ONLY those — are frozen.
        assert frozen == ["fc1.bias", "bn.bias", "fc2.bias"], (
            "the name pattern selects exactly the three bias parameters"
        )
        for name in frozen:
            assert dict(model.named_parameters())[name].requires_grad is False
        for name, param in model.named_parameters():
            if name not in frozen:
                assert param.requires_grad is True
        # Contract part 2: frozen names have .grad None after backward.
        for name in frozen:
            assert norms[name] is None, f"{name} must have no gradient"
        # Contract part 3: every other parameter still receives one.
        trainable = [n for n in norms if n not in frozen]
        assert all(norms[n] is not None for n in trainable)
        assert inspector.counts(model)["trainable_tensors"] == 3

        # The physics footnote: freezing a bias cannot change the forward
        # pass, so the weight gradients are bit-equal to the baseline.
        for name in trainable:
            assert norms[name] == base_norms[name], (
                f"{name} gradient changed unexpectedly"
            )

        # The card's robustness point: the production filter
        # (param.ndim <= 1) also catches bn.weight — a one-dimensional
        # normalization scale whose NAME does not contain "bias".
        ndim1 = [n for n, p in model.named_parameters() if p.ndim <= 1]
        assert ndim1 == ["fc1.bias", "bn.weight", "bn.bias", "fc2.bias"], (
            "the ndim filter is the brittle name pattern's robust cousin"
        )

        print(f"[Ex3] frozen by name pattern: {frozen}")
        print("[Ex3] after one backward: " + ", ".join(
            f"{n}={'None' if norms[n] is None else f'{norms[n]:.4f}'}"
            for n in norms))
        print(f"[Ex3] trainable_tensors: {inspector.counts(model)['trainable_tensors']}")
        print(f"[Ex3] the robust ndim<=1 filter would freeze: {ndim1}")
        return {"frozen": frozen, "norms": norms, "ndim1": ndim1}

    def plot(self, result: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Gradient norms before freezing; the frozen ones read None."""
        norms: Dict[str, Optional[float]] = result["norms"]  # type: ignore[assignment]
        frozen: List[str] = result["frozen"]  # type: ignore[assignment]
        names = list(norms)
        y_pos = list(range(len(names)))[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        for y, name in zip(y_pos, names):
            if name in frozen:
                ax.text(0.01, y, "grad None (frozen before backward)",
                        va="center", fontsize=8, color="#b71c1c",
                        transform=ax.get_yaxis_transform())
            else:
                ax.barh(y, norms[name], height=0.6, color="#1565c0")
                ax.text(norms[name] + 0.012, y, f"{norms[name]:.4f}",
                        va="center", fontsize=8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("grad L2 norm after one seeded backward")
        ax.set_xlim(0, 0.9)
        ax.set_title("Exercise 3 — freezer: only the bias names stopped learning")
        ax.grid(True, axis="x", alpha=0.3)
        handles = [plt.Rectangle((0, 0), 1, 1, color="#1565c0")]
        ax.legend(handles, ["non-frozen parameter (has .grad)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_54_params_buffers_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — describe(model) tool")
    ex1 = Exercise1Solution()
    footer = ex1.run()
    fig1 = ex1.plot(footer)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — buffer prover")
    ex2 = Exercise2Solution()
    facts = ex2.run()
    fig2 = ex2.plot(facts)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — freezer")
    ex3 = Exercise3Solution()
    result = ex3.run()
    fig3 = ex3.plot(result)
    assert fig3.exists() and fig3.stat().st_size > 0
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("inventory_report.json + figures/fig_card_54_params_buffers_"
          "ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
