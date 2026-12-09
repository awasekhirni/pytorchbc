"""
====================================================================
 Module Card 12 — Exercise Solutions: In-place operations and memory
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 12 (card_12_inplace_ops_module.py). It imports InPlaceOpsLab,
InPlaceOpsLabEdgeCases, SEED, FIGURES_DIR and section() from the module
— never copy-pasting them — so the learning module stays the single
source of truth (DRY).

Exercise 1 — EMA tracker class: maintain a shadow buffer updated in
place under torch.no_grad and prove it matches a pure-functional
reference every step.

Exercise 2 — Gradient-buffer zeroing benchmark: time p.grad.zero_()
against optimizer.zero_grad() on a small model (indicative only) and
prove that zeroing followed by a new backward equals fresh gradients.

Exercise 3 — In-place safety auditor: given any tensor, report
is_leaf, requires_grad, _version and storage-sharing facts, and
demonstrate which mutation attempts raise.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is a self-generated synthetic tensor (CC0) built
with the fixed SEED = 42 imported from the module (the EMA parameter
stream and the small model's seed), or a small literal buffer. No
dataset name, URL, or license is claimed, because none is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; torch.optim powers the
  zeroing benchmark)
- matplotlib >= 3.5 (Exercise 1 and Exercise 2 figures)
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: InPlaceOpsLab, SEED and section() come from the module via
  import; the functional EMA reference exists once and is reused by the
  tracker's verification.
- Dataclasses: every exercise runner is a @dataclass so it is trivially
  instantiable with its own configuration.
- Single responsibility: measure (run) and draw (plot) are separate
  methods; the auditor reports facts, the tracker updates a buffer.
- Determinism where possible, honest labels where not: seeded inputs
  everywhere; the two wall-clock timing prints are labeled
  "stochastic — indicative" and never asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: over 40 seeded steps the in-place EMA tracker matches the
  pure-functional reference at every step (asserted with allclose per
  step), the shadow buffer keeps requires_grad False and its storage
  address across all updates (asserted), and
  figures/fig_card_12_inplace_ops_ex1.png is saved, non-blank, showing
  the parameter stream against the converging shadow.
- Exercise 2: on the seeded two-layer model, the median timing of
  p.grad.zero_() versus optimizer.zero_grad(set_to_none=False) — the
  apples-to-apples zero-writing routes — prints as indicative
  (never asserted); the correctness facts are asserted: after
  zero_() plus a fresh backward the gradients equal the first pass's
  gradients exactly, and optimizer.zero_grad() leaves every .grad
  either None (the torch 2.x default set_to_none=True, verified on
  this build) or all zeros when called with set_to_none=False.
  figures/fig_card_12_inplace_ops_ex2.png is saved, non-blank.
- Exercise 3: the auditor report names is_leaf, requires_grad, version,
  storage address and sharing for a plain buffer, a leaf requiring
  grad, a non-leaf graph tensor and a slice view; the mutation demos
  show the plain buffer and the view mutating successfully, the leaf
  raising RuntimeError, and a bad operand type raising TypeError — all
  caught and returned as printable lines (asserted).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_12_inplace_ops_solutions.py

Saves figures/fig_card_12_inplace_ops_ex1.png and
figures/fig_card_12_inplace_ops_ex2.png (Agg backend — headless-safe,
nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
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

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_12_inplace_ops_module import (
    FIGURES_DIR,
    SEED,
    InPlaceOpsLab,
    InPlaceOpsLabEdgeCases,
    section,
)


# ======================================================================
# EXERCISE 1 — EMA tracker class
# ======================================================================

@dataclass
class EMATracker:
    """
    The exercise's tracker: one shadow buffer, updated in place under
    torch.no_grad with the card's idiom mul_(decay).add_(param, alpha).

    Attributes
    ----------
    decay : float
        Weight of the old shadow per step (0.9 keeps 90% of it).
    shadow : torch.Tensor or None
        The tracked buffer; created lazily from the first parameter so
        the tracker works for any parameter shape.
    """

    decay: float = 0.9
    shadow: Optional[torch.Tensor] = None

    @staticmethod
    def functional_reference(shadow: torch.Tensor, param: torch.Tensor,
                              decay: float) -> torch.Tensor:
        """The pure-functional formula the in-place idiom must match."""
        return decay * shadow + (1.0 - decay) * param

    def update(self, param: torch.Tensor) -> torch.Tensor:
        """
        One in-place EMA step under no_grad. Returns the shadow.
        """
        if self.shadow is None:
            # First step: the shadow starts as a copy of the parameter,
            # a plain detached buffer with its own storage.
            self.shadow = param.detach().clone()
            return self.shadow
        with torch.no_grad():  # the sanctioned context: our own buffer
            self.shadow.mul_(self.decay).add_(param, alpha=1.0 - self.decay)
        return self.shadow


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: track a seeded parameter stream in place."""

    steps: int = 40

    def run(self) -> Dict[str, object]:
        """Update the shadow 40 times and verify against the reference."""
        generator = torch.Generator().manual_seed(SEED)
        tracker = EMATracker(decay=0.9)
        params: List[torch.Tensor] = []
        shadows: List[torch.Tensor] = []
        live_ptrs: List[int] = []
        reference: Optional[torch.Tensor] = None
        for step in range(self.steps):
            # A drifting parameter stream (like a weight being trained).
            param = 0.5 + torch.rand(3, generator=generator)
            shadow = tracker.update(param)
            reference = (
                param.detach().clone()
                if reference is None
                else EMATracker.functional_reference(reference, param, 0.9)
            )
            # The deterministic outcome: the in-place shadow equals the
            # functional reference at EVERY step, not just at the end.
            assert torch.allclose(shadow, reference), (
                f"EMA mismatch at step {step}"
            )
            assert shadow.requires_grad is False, "shadow must stay a buffer"
            params.append(param)
            shadows.append(shadow.detach().clone())  # value snapshot
            live_ptrs.append(tracker.shadow.data_ptr())  # live address
        # The live buffer (not the snapshots) must keep one storage.
        storage_kept = all(ptr == live_ptrs[0] for ptr in live_ptrs)
        assert storage_kept, "the in-place shadow must keep one storage"
        print(f"[Ex1] tracked {self.steps} seeded steps with decay 0.9")
        print(f"[Ex1] in-place == functional reference at every step: True")
        print(f"[Ex1] shadow keeps requires_grad False and one storage "
              f"address: {storage_kept}")
        print(f"[Ex1] final shadow = {[round(v, 4) for v in shadows[-1].tolist()]}")
        return {"params": params, "shadows": shadows,
                "storage_kept": storage_kept}

    def plot(self, artifacts: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Parameter stream versus the converging in-place shadow."""
        fig, ax = plt.subplots(figsize=(6.5, 4.2), constrained_layout=True)
        steps = range(self.steps)
        params = artifacts["params"]
        shadows = artifacts["shadows"]
        ax.plot(list(steps), [p[0].item() for p in params], color="#9e9e9e",
                linestyle=":", linewidth=1.2,
                label="parameter stream (channel 0)")
        ax.plot(list(steps), [s[0].item() for s in shadows],
                color="#2e7d32", linewidth=2.2,
                label="in-place EMA shadow (channel 0)")
        ax.set_xlabel("step")
        ax.set_ylabel("value")
        ax.set_title("Exercise 1 — in-place EMA tracker vs functional reference")
        ax.grid(True, alpha=0.3)
        # Legend outside the axes so curves stay readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_12_inplace_ops_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Gradient-buffer zeroing benchmark
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: zero grads both ways, time them (indicative)."""

    repeats: int = 200

    def _model_and_batch(self) -> Tuple[nn.Module, torch.Tensor]:
        """A small seeded model and its fixed input (same every run)."""
        torch.manual_seed(SEED)
        model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
        generator = torch.Generator().manual_seed(SEED)
        batch = torch.randn(32, 8, generator=generator)
        return model, batch

    def run(self) -> Dict[str, object]:
        """Prove the zeroing correctness; print indicative timings."""
        model, batch = self._model_and_batch()
        loss = model(batch).pow(2).mean()
        loss.backward()  # pass 1: fill every .grad buffer
        first_grads = [p.grad.detach().clone() for p in model.parameters()]

        # Direct route: zero each buffer with the in-place zero_().
        for p in model.parameters():
            p.grad.zero_()
        assert all(torch.equal(p.grad, torch.zeros_like(p.grad))
                   for p in model.parameters()), "zero_() left non-zeros"
        # Fresh backward on the same loss must reproduce pass 1 exactly.
        model(batch).pow(2).mean().backward()
        for p, first in zip(model.parameters(), first_grads):
            assert torch.equal(p.grad, first), (
                "zero_ + backward must equal fresh gradients"
            )

        # Optimizer route. Empirical on torch 2.15: the DEFAULT
        # set_to_none=True nulls the .grad buffers instead of writing
        # zeros. set_to_none=False is the classic zero-writing route —
        # but it only touches buffers that exist, so it is exercised
        # right after a backward (grads present).
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        optimizer.zero_grad(set_to_none=False)
        assert all(torch.equal(
            p.grad, torch.zeros_like(p.grad)
        ) for p in model.parameters()), "set_to_none=False must zero in place"
        optimizer.zero_grad()  # torch 2.x default: nulls the buffers
        assert all(
            p.grad is None or torch.equal(p.grad, torch.zeros_like(p.grad))
            for p in model.parameters()
        ), "zero_grad() must leave grads zero or None"
        # Restore grad buffers for the timing section below.
        model(batch).pow(2).mean().backward()

        # Timings: indicative only — wall clock, never asserted. Both
        # timed routes write zeros, so the comparison is apples to
        # apples (the default set_to_none=True route does less work).
        def time_zero_grad() -> float:
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=False)
            return time.perf_counter() - start

        def time_grad_zero() -> float:
            start = time.perf_counter()
            for p in model.parameters():
                p.grad.zero_()
            return time.perf_counter() - start

        buffer_samples = sorted(time_grad_zero() for _ in range(self.repeats))
        optimizer_samples = sorted(time_zero_grad() for _ in range(self.repeats))
        median_buffer = buffer_samples[len(buffer_samples) // 2] * 1e3
        median_optimizer = optimizer_samples[len(optimizer_samples) // 2] * 1e3
        print(f"[Ex2] correctness: zero_() then fresh backward == first-pass "
              f"gradients: True (exact equality)")
        print(f"[Ex2] optimizer.zero_grad() default sets .grad to None on "
              f"torch 2.x (set_to_none=True); set_to_none=False writes "
              f"zeros like the buffer route (both asserted)")
        print(f"[Ex2] median p.grad.zero_() loop: {median_buffer:.4f} ms "
              "(stochastic — indicative)")
        print(f"[Ex2] median optimizer.zero_grad(set_to_none=False): "
              f"{median_optimizer:.4f} ms (stochastic — indicative)")
        return {"median_buffer_ms": median_buffer,
                "median_optimizer_ms": median_optimizer}

    def plot(self, artifacts: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Indicative timing bars for the two zeroing routes."""
        fig, ax = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
        labels = ["p.grad.zero_() loop",
                  "optimizer.zero_grad(set_to_none=False)"]
        values = [artifacts["median_buffer_ms"],
                  artifacts["median_optimizer_ms"]]
        bars = ax.bar(labels, values, color=["#2e7d32", "#1f77b4"])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.4f} ms", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("median zeroing time (ms)")
        ax.set_title("Exercise 2 — gradient-buffer zeroing routes")
        ax.set_ylim(0, max(values) * 1.25)
        # Legend outside the axes so bars are never covered.
        ax.legend(
            [bars[0]], ["wall-clock medians, stochastic — indicative only"],
            loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8,
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_12_inplace_ops_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — In-place safety auditor
# ======================================================================

@dataclass
class InPlaceSafetyAuditor:
    """
    Reports the facts that decide whether an in-place write is safe,
    and demonstrates the outcomes of the mutation attempts themselves.
    """

    @staticmethod
    def report(name: str, tensor: torch.Tensor) -> str:
        """One printable fact line for an arbitrary tensor."""
        return (
            f"{name}: is_leaf={tensor.is_leaf}, "
            f"requires_grad={tensor.requires_grad}, "
            f"version={tensor._version}, "
            f"data_ptr={tensor.data_ptr()}, shape={tuple(tensor.shape)}"
        )

    @staticmethod
    def shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
        """
        True when two tensors alias the same underlying (untyped)
        storage — the honest aliasing test, independent of slice offsets
        (a view at offset 3 has a different data_ptr but the same
        storage).
        """
        return (a.untyped_storage().data_ptr()
                == b.untyped_storage().data_ptr())

    def demonstrate(self) -> Dict[str, str]:
        """Try three mutations; catch and report what raises."""
        outcomes: Dict[str, str] = {}
        buffer = torch.ones(4)  # plain buffer: always safe to write
        buffer.add_(1.0)
        outcomes["plain buffer add_"] = (
            f"OK — mutated to {buffer.tolist()} (is_leaf=True, "
            "requires_grad=False)"
        )
        leaf = torch.ones(3, requires_grad=True)
        try:
            leaf.add_(1.0)
            outcomes["leaf requiring grad add_"] = "no error (unexpected)"
        except RuntimeError as exc:
            # The immediate refusal; fix is no_grad or out-of-place.
            outcomes["leaf requiring grad add_"] = (
                f"caught RuntimeError: {str(exc)[:70]}..."
            )
        view = buffer[0:2]
        view.add_(5.0)
        outcomes["slice view add_"] = (
            f"OK — and the parent buffer changed too: "
            f"{buffer.tolist()} (shared storage: "
            f"{self.shares_storage(view, buffer)})"
        )
        try:
            buffer.fill_([1, 2])  # type: ignore[arg-type]
            outcomes["bad operand type fill_"] = "no error (unexpected)"
        except TypeError as exc:
            outcomes["bad operand type fill_"] = (
                f"caught TypeError: {str(exc)[:70]}..."
            )
        return outcomes


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: audit four tensors, try four mutations."""

    def run(self) -> Dict[str, str]:
        """Print the audit reports and the mutation outcomes."""
        auditor = InPlaceSafetyAuditor()
        plain = torch.ones(4)
        leaf = torch.ones(3, requires_grad=True)
        graph_tensor = (leaf * 2).sum()  # non-leaf with a recorded op
        view = plain[0:2]
        print(f"[Ex3] {auditor.report('plain buffer', plain)}")
        print(f"[Ex3] {auditor.report('leaf requiring grad', leaf)}")
        print(f"[Ex3] {auditor.report('graph tensor (non-leaf)', graph_tensor)}")
        print(f"[Ex3] {auditor.report('slice view of plain', view)}")
        print(f"[Ex3] view shares plain storage: "
              f"{auditor.shares_storage(view, plain)}")
        outcomes = auditor.demonstrate()
        for label, outcome in outcomes.items():
            print(f"[Ex3] mutation '{label}': {outcome}")
        # Deterministic assertions over the audit's claims.
        assert outcomes["plain buffer add_"].startswith("OK")
        assert "RuntimeError" in outcomes["leaf requiring grad add_"]
        assert outcomes["slice view add_"].startswith("OK")
        assert "TypeError" in outcomes["bad operand type fill_"]
        return outcomes


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — EMA tracker class")
    ex1 = Exercise1Solution()
    artifacts = ex1.run()
    fig1 = ex1.plot(artifacts)
    assert fig1.exists() and fig1.stat().st_size > 0
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Gradient-buffer zeroing benchmark")
    ex2 = Exercise2Solution()
    timings = ex2.run()
    fig2 = ex2.plot(timings)
    assert fig2.exists() and fig2.stat().st_size > 0
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — In-place safety auditor")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_12_inplace_ops_ex1.png and "
          "fig_card_12_inplace_ops_ex2.png written")


if __name__ == "__main__":
    main()
