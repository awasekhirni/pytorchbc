"""
====================================================================
 Module Card 84 — Exercise Solutions: Saving and loading model
 state_dict properly
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 84 (card_84_state_dict_io_module.py). It imports StateDictManager,
SEED, FIGURES_DIR and section() from the module — never
copy-pasting them — so the learning module stays the single source
of truth (DRY).

Exercise 1 — Round-trip prover: save a trained model's state_dict,
load it into a fresh instance, and assert with torch.equal that
every tensor survived the trip.

Exercise 2 — Key auditor: prove that a model's state_dict keys are
exactly named_parameters() plus named_buffers() — as a set — and
report the ordering fact this build shows.

Exercise 3 — Strict-mode prover: demonstrate the real strict-mode
errors (missing keys, size mismatch) and the strict=False report,
asserting the namedtuple's two fields.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic values (CC0) pinned
by the fixed seeds re-used from the module — the demo architecture
comes from StateDictManager's own seeded builder, and the sibling
models for strict-mode tests are built under fixed seeds. No dataset
name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (one figure per exercise)
- Standard library otherwise: dataclasses, pathlib, tempfile, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: StateDictManager, SEED and section() come from the module via
  import; each solution reuses the module's seeded builders and its
  temp-directory helper instead of rebuilding them.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Assert, then report: each run() ends in assertions over the exact
  deterministic outcomes, so a regression in the module's save/load
  chain fails loudly here too.
- No file left behind: every saved state_dict lives inside a
  temporary directory removed before the method returns.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the freshly-seeded model differs from the source
  before the load; after torch.save -> torch.load ->
  load_state_dict, every one of the 10 tensors compares equal under
  torch.equal and the load reports "All keys matched successfully".
  Saves figures/fig_card_84_state_dict_io_ex1.png, non-blank.
- Exercise 2: set(state_dict keys) == set(named_parameters) |
  set(named_buffers) holds exactly (6 parameters + 4 buffers on the
  demo model), the dictionary is an OrderedDict, and the ORDER is
  the module-tree traversal (parent buffers first), which differs
  from the concatenated lists — asserted and drawn.
  Saves figures/fig_card_84_state_dict_io_ex2.png.
- Exercise 3: loading a deep state into a shallow model raises
  RuntimeError naming "Unexpected key(s)", the reverse names
  "Missing key(s)", a same-key wrong-shape load raises the
  size-mismatch RuntimeError naming both shapes, and strict=False
  returns _IncompatibleKeys whose missing/unexpected lists are
  asserted exactly. Saves figures/fig_card_84_state_dict_io_ex3.png.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_84_state_dict_io_solutions.py

Saves figures/fig_card_84_state_dict_io_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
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

# The module file is the single source of truth for the core class,
# the seed, the figures directory, the section printer and the
# temp-directory helper.
from card_84_state_dict_io_module import (
    FIGURES_DIR,
    SEED,
    StateDictManager,
    _temp_dir,
    section,
)


# ======================================================================
# EXERCISE 1 — ROUND-TRIP PROVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Prove the round trip is lossless: save, load into a fresh model,
    and assert every tensor is bit-identical (torch.equal).
    """

    def run(self) -> Dict[str, object]:
        """Assert the lossless round trip; return the evidence."""
        manager = StateDictManager()
        source = manager.build_model()
        # Train briefly so the weights are worth saving (card 66's
        # loop in miniature — the point here is the state, not the
        # training).
        x, y = manager.make_batch()
        opt = torch.optim.SGD(source.parameters(), lr=0.1)
        for _ in range(5):
            opt.zero_grad()
            ((source(x) - y) ** 2).mean().backward()
            opt.step()
        # A DIFFERENTLY-seeded fresh model: its weights differ before
        # the load, which is what makes the load provable.
        torch.manual_seed(manager.seed + 1)
        from card_84_state_dict_io_module import SmallNet

        fresh = SmallNet(manager.in_features, manager.hidden,
                         manager.out_features)
        differs = not all(
            torch.equal(source.state_dict()[k], fresh.state_dict()[k])
            for k in source.state_dict()
        )
        with _temp_dir("card84_ex1_") as td:
            path = td / "trained.pth"
            torch.save(source.state_dict(), path)
            state = torch.load(path)
            report = fresh.load_state_dict(state)
            keys_equal = [
                torch.equal(source.state_dict()[k], fresh.state_dict()[k])
                for k in source.state_dict()
            ]
        all_equal = all(keys_equal)
        print(f"[Ex1] fresh model differed before load : {differs}")
        print(f"[Ex1] load_state_dict report           : {report!r}")
        print(f"[Ex1] tensors equal after round trip  : "
              f"{sum(keys_equal)}/{len(keys_equal)}")
        assert differs, "fresh model must differ before the load"
        assert all_equal, "round trip changed at least one tensor"
        assert "All keys matched successfully" in repr(report)
        return {"differs": differs, "all_equal": all_equal,
                "keys_equal": keys_equal,
                "keys": list(source.state_dict().keys())}

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Per-key equality flags after the round trip."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        keys = evidence["keys"]  # type: ignore[arg-type]
        flags = evidence["keys_equal"]  # type: ignore[arg-type]
        y = list(range(len(keys)))
        ax.barh(y, [1.0 if f else 0.0 for f in flags],
                color=["#2e7d32" if f else "#c62828" for f in flags])
        ax.set_yticks(y)
        ax.set_yticklabels(keys, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("torch.equal(before, after)")
        ax.set_xticks([0, 1])
        ax.set_title("Exercise 1 — lossless round trip (every key equal)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_84_state_dict_io_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — KEY AUDITOR
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Prove the state_dict keys are exactly the parameters plus the
    buffers — as a set — and document the traversal ordering.
    """

    def run(self) -> Dict[str, object]:
        """Assert the set equality and the ordering fact."""
        manager = StateDictManager()
        model = manager.build_model()
        sd = model.state_dict()
        param_keys = [n for n, _ in model.named_parameters()]
        buffer_keys = [n for n, _ in model.named_buffers()]
        sets_equal = set(sd.keys()) == set(param_keys) | set(buffer_keys)
        no_orphans = (
            len(set(sd.keys()) & set(param_keys) & set(buffer_keys)) == 0
        )
        concat_differs = list(sd.keys()) != param_keys + buffer_keys
        print(f"[Ex2] state_dict type        : {type(sd).__name__}")
        print(f"[Ex2] keys == params | buffers: {sets_equal} "
              f"({len(param_keys)} params + {len(buffer_keys)} buffers, "
              f"{len(sd)} keys)")
        print(f"[Ex2] first key (parent's buffer first): "
              f"{list(sd.keys())[0]!r}")
        print(f"[Ex2] order differs from params+buffers concat: "
              f"{concat_differs}")
        assert sets_equal, "key sets do not match"
        assert no_orphans, "a key is somehow both param and buffer"
        assert len(sd) == 10 and len(param_keys) == 6 and len(buffer_keys) == 4
        assert isinstance(sd, dict) and type(sd).__name__ == "OrderedDict"
        assert concat_differs, "traversal-order fact not demonstrated"
        return {"sets_equal": sets_equal,
                "param_keys": param_keys,
                "buffer_keys": buffer_keys,
                "sd_keys": list(sd.keys()),
                "concat_differs": concat_differs}

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Where each state_dict key comes from, in dictionary order."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        sd_keys = evidence["sd_keys"]  # type: ignore[arg-type]
        params = set(evidence["param_keys"])  # type: ignore[arg-type]
        buffers = set(evidence["buffer_keys"])  # type: ignore[arg-type]
        kinds = ["param" if k in params else "buffer" for k in sd_keys]
        colors = ["#1565c0" if k == "param" else "#ef6c00" for k in kinds]
        y = list(range(len(sd_keys)))
        ax.barh(y, [1] * len(sd_keys), color=colors)
        ax.set_yticks(y)
        ax.set_yticklabels(sd_keys, fontsize=8)
        ax.invert_yaxis()
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["", "present"])
        ax.set_title("Exercise 2 — state_dict keys in dictionary order\n"
                     "(parents' buffers come first: module traversal)")
        from matplotlib.patches import Patch

        ax.legend(
            handles=[Patch(color="#1565c0", label="parameter key"),
                     Patch(color="#ef6c00", label="buffer key")],
            loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2,
            fontsize=8,
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_84_state_dict_io_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — STRICT-MODE PROVER
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Demonstrate the real strict-mode errors and the strict=False
    report, asserting every documented detail on this build.
    """

    def run(self) -> Dict[str, object]:
        """Catch and assert the strict-mode behaviors."""
        torch.manual_seed(SEED)
        deep = nn.Sequential(nn.Linear(6, 12), nn.Linear(12, 3))
        torch.manual_seed(SEED)
        shallow = nn.Sequential(nn.Linear(6, 12))
        outcomes: Dict[str, object] = {}

        try:
            shallow.load_state_dict(deep.state_dict())
        except RuntimeError as exc:
            outcomes["unexpected_error"] = str(exc)
        try:
            deep.load_state_dict(shallow.state_dict())
        except RuntimeError as exc:
            outcomes["missing_error"] = str(exc)
        assert "Unexpected key(s)" in outcomes["unexpected_error"]
        assert "Missing key(s)" in outcomes["missing_error"]

        report = shallow.load_state_dict(deep.state_dict(), strict=False)
        outcomes["strict_false_type"] = type(report).__name__
        outcomes["strict_false_fields"] = tuple(report._fields)
        outcomes["unexpected_keys"] = list(report.unexpected_keys)
        outcomes["missing_keys"] = list(report.missing_keys)
        assert type(report).__name__ == "_IncompatibleKeys"
        assert tuple(report._fields) == ("missing_keys", "unexpected_keys")
        assert report.missing_keys == []
        assert report.unexpected_keys == ["1.weight", "1.bias"]

        torch.manual_seed(SEED)
        source = nn.Linear(3, 4)
        torch.manual_seed(SEED + 1)
        target = nn.Linear(3, 5)
        try:
            target.load_state_dict(source.state_dict())
        except RuntimeError as exc:
            outcomes["size_error"] = str(exc)
        assert "size mismatch for weight" in outcomes["size_error"]

        print(f"[Ex3] unexpected-key error : {outcomes['unexpected_error'][:80]!r}")
        print(f"[Ex3] missing-key error    : {outcomes['missing_error'][:80]!r}")
        print(f"[Ex3] strict=False -> {outcomes['strict_false_type']}"
              f"{outcomes['strict_false_fields']}: missing="
              f"{outcomes['missing_keys']}, unexpected="
              f"{outcomes['unexpected_keys']}")
        print(f"[Ex3] size-mismatch error  : {outcomes['size_error'][:80]!r}")
        return outcomes

    def plot(self, evidence: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """The strict=False report drawn as key-coverage bars."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        labels = ["shallow model's keys\n(loaded fine)",
                  "unexpected keys\n(reported, ignored)",
                  "missing keys\n(reported, kept random)"]
        values = [2, len(evidence["unexpected_keys"]),  # type: ignore[arg-type]
                  len(evidence["missing_keys"])]  # type: ignore[arg-type]
        colors = ["#2e7d32", "#ef6c00", "#c62828"]
        bars = ax.bar(labels, values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, str(value),
                    ha="center", va="bottom", fontsize=10)
        ax.set_ylabel("number of keys")
        ax.set_ylim(0, max(values) * 1.3)
        ax.set_title("Exercise 3 — strict=False loads the intersection and "
                     "reports the rest")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_84_state_dict_io_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — ROUND-TRIP PROVER")
    ex1 = Exercise1Solution()
    evidence1 = ex1.run()
    fig1 = ex1.plot(evidence1)
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — KEY AUDITOR")
    ex2 = Exercise2Solution()
    evidence2 = ex2.run()
    fig2 = ex2.plot(evidence2)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — STRICT-MODE PROVER")
    ex3 = Exercise3Solution()
    evidence3 = ex3.run()
    fig3 = ex3.plot(evidence3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_84_state_dict_io_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
