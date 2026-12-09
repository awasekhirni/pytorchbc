"""
====================================================================
 Module Card 129 — Exercise Solutions: Compiling models for speed
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 129 (card_129_torch_compile_module.py). It imports the core
class TorchCompileLab, SEED, FIGURES_DIR and section() from the
module — never duplicating the core implementation — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Numerics prover: compile a seeded model, run a seeded
input through eager and compiled callables, and assert the outputs
agree; report the observed closeness.

Exercise 2 — Mode prover: verify which compile modes this build
accepts and how it rejects the rest, and verify fullgraph=True
refuses on a breaker.

Exercise 3 — Trainer prover: train the tiny seeded network for 60
steps under torch.compile, assert the loss drops with margin, and
assert agreement with the eager run within an observed tolerance.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every tensor is synthetic and self-generated (CC0 — no
license restrictions) under the fixed SEED = 42 imported from the
module: the seeded TinyMLP weights, generator-seeded input batches,
and a seeded random teacher mapping for the training exercise. No
dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates torch.compile; validated on
  2.15.0+cpu)
- matplotlib >= 3.5 (one figure per exercise, Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab, the seed and the figures directory come from the
  module via import; each solution measures, it never re-implements.
- Dataclasses: every exercise is a @dataclass, trivially
  instantiable with its own configuration.
- Deterministic branches asserted, stochastic values labelled:
  counters, comparisons and exceptions are asserted; the only
  wall-clock number (compile time in Exercise 2) is printed with an
  explicit "stochastic — indicative" label and never asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: eager and compiled outputs are allclose AND
  torch.equal on this build (observed max difference 0.0); the
  figure figures/fig_card_129_torch_compile_ex1.png overlays the
  values on the identity line.
- Exercise 2: the three card-named modes (default,
  reduce-overhead, max-autotune) all compile and run on this CPU
  build; an invalid mode raises RuntimeError listing the accepted
  modes (default, lite, reduce-overhead, max-autotune-no-cudagraphs,
  max-autotune); fullgraph=True compiles a clean function and
  refuses a data-dependent breaker (Unsupported: Data-dependent
  branching on this build); the figure
  figures/fig_card_129_torch_compile_ex2.png records the verified
  mode-acceptance table.
- Exercise 3: the compiled training loss falls from about 0.43 to
  about 0.07 (asserted final < 0.25 x first) and the eager and
  compiled trajectories agree within 3e-8 observed (asserted < 1e-4);
  the figure figures/fig_card_129_torch_compile_ex3.png overlays the
  curves with the tolerance band.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_129_torch_compile_solutions.py

Writes figures/fig_card_129_torch_compile_ex1.png,
fig_card_129_torch_compile_ex2.png and
fig_card_129_torch_compile_ex3.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts
alike; every asserted number is a comparison, a counter or an
exception, never a timing.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

# The module file is the single source of truth for the lab, the seed
# and the figures directory — importing beats duplicating (DRY).
from card_129_torch_compile_module import (
    CARD_MODES,
    FIGURES_DIR,
    SEED,
    TinyMLP,
    TorchCompileLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Numerics prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove the compiled callable computes the eager numbers."""

    lab: TorchCompileLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.lab is None:
            self.lab = TorchCompileLab()

    def run(self) -> Dict[str, object]:
        """Fixed seeded input through eager and compiled; compare."""
        model = self.lab.build_model()
        compiled = torch.compile(model)
        generator = torch.Generator().manual_seed(SEED)
        batch = torch.randn(16, 16, generator=generator)
        reference = model(batch)
        out = compiled(batch)
        max_diff = (out - reference).abs().max().item()
        print(f"[Ex1] allclose: {torch.allclose(out, reference)} | "
              f"bit-exact: {torch.equal(out, reference)} | "
              f"max diff: {max_diff:.1e}")
        assert torch.allclose(out, reference), "compiled output drifted"
        # Raise the bar: this build meets torch.equal on the ReLU network.
        assert torch.equal(out, reference), "expected bit-exact on this build"
        return {"eager": reference, "compiled": out, "max_diff": max_diff}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Scatter compiled-vs-eager values on the identity line."""
        model = self.lab.build_model()
        compiled = torch.compile(model)
        generator = torch.Generator().manual_seed(SEED)
        batch = torch.randn(64, 16, generator=generator)
        eager_vals = model(batch).detach().flatten()
        comp_vals = compiled(batch).detach().flatten()
        lo = float(min(eager_vals.min().item(), comp_vals.min().item()))
        hi = float(max(eager_vals.max().item(), comp_vals.max().item()))
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        ax.fill_between([lo, hi], [lo, hi], hi, color="#c8e6c9", alpha=0.3,
                        label="identity band (perfect agreement)")
        ax.plot([lo, hi], [lo, hi], "--", color="#90a4ae",
                label="identity line")
        ax.plot(eager_vals.tolist(), comp_vals.tolist(), "o", color="#1565c0",
                markersize=5, label="compiled vs eager (64 outputs)")
        ax.set_xlabel("eager output value")
        ax.set_ylabel("compiled output value")
        ax.set_title("Exercise 1 — numerics invariance under torch.compile")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_129_torch_compile_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Mode prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Verify the mode dial and the fullgraph gate on this build."""

    lab: TorchCompileLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.lab is None:
            self.lab = TorchCompileLab()

    def run(self) -> Dict[str, str]:
        """Modes that run, the invalid-mode error, and fullgraph outcomes."""
        results = self.lab.accepted_modes()
        for mode in CARD_MODES:
            assert results[mode].startswith("ran"), f"mode {mode} did not run"
            print(f"[Ex2] mode {mode!r}: {results[mode]}")
        assert "Unrecognized mode" in results["turbo-9000"]
        assert "default" in results["turbo-9000"] and "max-autotune" in results["turbo-9000"]
        print(f"[Ex2] invalid mode: {results['turbo-9000'][:120]}")
        fullgraph = self.lab.fullgraph_demo()
        print(f"[Ex2] fullgraph clean  : {fullgraph['clean']}")
        print(f"[Ex2] fullgraph breaker: {fullgraph['breaker'][:120]}")
        assert "allclose vs eager: True" in fullgraph["clean"]
        assert ("Unsupported" in fullgraph["breaker"]
                or "UserError" in fullgraph["breaker"])
        assert "data-dependent" in fullgraph["breaker"].lower()
        return results

    def plot(self, results: Optional[Dict[str, str]] = None,
             save_to: Optional[Path] = None) -> Path:
        """The verified mode-acceptance table as a figure."""
        results = self.lab.accepted_modes() if results is None else results
        rows = [("mode", "verified on this build")]
        for mode in CARD_MODES:
            rows.append((mode, "compiles and runs (CPU)"))
        rows.append(("turbo-9000", "RuntimeError: Unrecognized mode\n(valid: default, lite, "
                                   "reduce-overhead, max-autotune-no-cudagraphs, max-autotune)"))
        fig, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
        ax.axis("off")
        table = ax.table(
            cellText=[list(r) for r in rows[1:]],
            colLabels=list(rows[0]),
            cellLoc="left",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.8)
        ax.set_title("Exercise 2 — compile modes verified on torch 2.15.0+cpu",
                     pad=20)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_129_torch_compile_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Trainer prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Train under compile; converge like eager, within observed tolerance."""

    lab: TorchCompileLab = None  # type: ignore[assignment]
    drop_threshold: float = 0.25  # final < drop_threshold * first (margin over 0.16)
    tolerance: float = 1e-4  # observed trajectory difference ~3e-8 on this build

    def __post_init__(self) -> None:
        if self.lab is None:
            self.lab = TorchCompileLab()

    def run(self) -> Dict[str, object]:
        """Both trajectories, the drop and the tolerance, asserted."""
        training = self.lab.training_comparison()
        le: List[float] = training["losses_eager"]  # type: ignore[assignment]
        lc: List[float] = training["losses_comp"]  # type: ignore[assignment]
        max_diff = float(training["max_diff"])
        print(f"[Ex3] eager : {le[0]:.4f} -> {le[-1]:.4f} "
              f"(ratio {training['eager_ratio']:.4f})")
        print(f"[Ex3] comp  : {lc[0]:.4f} -> {lc[-1]:.4f} "
              f"(ratio {training['compiled_ratio']:.4f})")
        print(f"[Ex3] trajectory max |diff| = {max_diff:.1e} "
              f"(observed ~3e-8; asserted < {self.tolerance:.0e})")
        assert lc[-1] < self.drop_threshold * lc[0], "no convergence with margin"
        assert max_diff < self.tolerance, "trajectories diverged beyond tolerance"
        assert abs(le[0] - lc[0]) < 1e-6, "first-step losses differ"
        return training

    def plot(self, training: Optional[Dict[str, object]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Eager vs compiled training curves with the tolerance band."""
        if training is None:
            training = self.run()
        le: List[float] = training["losses_eager"]  # type: ignore[assignment]
        lc: List[float] = training["losses_comp"]  # type: ignore[assignment]
        max_diff = float(training["max_diff"])
        steps = range(1, len(le) + 1)
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        # The observed tolerance is ~3e-8, far thinner than the line; the
        # band is drawn at a visible width and labelled with the real value.
        band = max(max_diff * 1e4, 1e-4)
        ax.fill_between(steps, [v - band for v in le], [v + band for v in le],
                        color="#c8e6c9", alpha=0.5,
                        label=f"tolerance band (observed max diff {max_diff:.1e})")
        ax.fill_between(steps, le, color="#ef6c00", alpha=0.15)
        ax.plot(steps, le, color="#ef6c00", linewidth=2.0, label="eager training")
        ax.plot(steps, lc, color="#1565c0", linewidth=1.4, linestyle="--",
                label="compiled training")
        ax.set_xlabel("training step")
        ax.set_ylabel("MSE loss")
        ax.set_title("Exercise 3 — compiled training matches eager")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_129_torch_compile_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Numerics prover")
    ex1 = Exercise1Solution()
    ex1.run()
    path1 = ex1.plot()
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Mode prover")
    ex2 = Exercise2Solution()
    results = ex2.run()
    path2 = ex2.plot(results)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Trainer prover")
    ex3 = Exercise3Solution()
    training = ex3.run()
    path3 = ex3.plot(training)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_129_torch_compile_ex{1,2,3}.png written")


if __name__ == "__main__":
    main()
