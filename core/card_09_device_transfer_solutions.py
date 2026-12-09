"""
====================================================================
 Module Card 09 — Exercise Solutions: Move tensors between CPU and GPU
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 09
(card_09_device_transfer_module.py). The core class DeviceMover, SEED,
FIGURES_DIR, and section() are imported from the module — the module
stays the single source of truth (DRY).

Exercise 1 — Structure mover with a move report: extend move_batch
into a recursive mover that walks dict/list/tuple trees of any depth,
validates every leaf's type, and reports each path's device before
and after the move.

Exercise 2 — Pinned-memory explainer: try .pin_memory() on a
CPU-only host, catch and explain the failure, time a .to("cpu") no-op
against a real .clone() copy, and state clearly what non_blocking
buys only on GPU hosts.

Exercise 3 — Meta-device sandbox with a guard: reproduce the
mixed-device error with a meta tensor, then implement
all_same_device(tensors) that raises a helpful ValueError BEFORE
torch does.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
claimed. Every input is a self-generated synthetic tensor (CC0) built
from the fixed SEED = 42: a nested dict/list/tuple batch tree for
Exercise 1, one large zero tensor for Exercise 2's timing story, and
small cpu and meta tensors for Exercise 3's device mismatch. All
generation code lives in this file, so every run is identical except
the wall-clock timings, which are stochastic by nature.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; the meta device and
  DataLoader come with it)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: time, warnings, dataclasses, pathlib,
  typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: DeviceMover, SEED, and FIGURES_DIR come from the module via
  import; the recursive mover SUBCLASSES the module's move_batch so
  the container-walking logic is written once.
- Dataclasses: every exercise is a @dataclass with its own
  configuration, trivially instantiable and inspectable.
- Branch on availability, never assume: Exercise 2 treats a GPU host
  and this CPU-only host as two honest outcomes of the same demo; no
  expected outcome below requires an accelerator.
- Determinism where possible, honest labels where not: tensors are
  seeded; the one timing comparison is printed with an "indicative"
  label and never asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the nested tree moves with every container type
  preserved (dict, tuple, list) and every leaf's values equal; the
  report lists each path with device before and after (all "cpu"
  here, and unchanged); a tree containing a non-tensor leaf raises
  TypeError naming the offending path (caught and printed).
- Exercise 2: on this CPU-only host .pin_memory() raises RuntimeError
  ("Cannot access accelerator device when none is available"),
  caught and explained; a DataLoader with pin_memory=True still
  yields its batches and emits the no-accelerator warning (recorded,
  not silenced); the indicative timing shows .to("cpu") as a no-op
  against .clone() as a real copy (stochastic — never asserted); the
  printout states what non_blocking buys only on GPU hosts.
- Exercise 3: the raw meta-plus-cpu operation raises RuntimeError
  (the actual message printed verbatim, wording varies by build);
  all_same_device([cpu, cpu]) returns the cpu device;
  all_same_device([cpu, meta]) raises ValueError listing both
  devices BEFORE torch is ever called; the figure
  figures/fig_card_09_device_transfer_ex3.png is saved, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_09_device_transfer_solutions.py

Saves figures/fig_card_09_device_transfer_ex3.png (Agg backend —
headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
from torch.utils.data import DataLoader, TensorDataset

# The module file is the single source of truth for the core class,
# the seed, and the figures directory — importing beats duplicating.
from card_09_device_transfer_module import (
    FIGURES_DIR,
    SEED,
    DeviceMover,
    section,
)


# ======================================================================
# EXERCISE 1 — Structure mover with a move report
# ======================================================================

@dataclass
class ReportingMover(DeviceMover):
    """
    move_batch plus a per-path report of every leaf's device journey.

    Subclassing reuses the module's container-walking recursion (DRY):
    only the tensor-leaf step is overridden, to record the shipping
    manifest while the move happens.
    """

    last_report: Optional[List[Dict[str, str]]] = None

    def move_batch(
        self,
        obj: Any,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Any:
        """Move the tree and leave the manifest in ``last_report``."""
        self.last_report: List[Dict[str, str]] = []
        return super().move_batch(obj, device)

    def _move_node(self, node: Any, target: torch.device, path: str) -> Any:
        """Tensor leaves record their journey; containers defer to parent."""
        if isinstance(node, torch.Tensor):
            before = node.device
            after = node.to(target).device
            self.last_report.append(
                {
                    "path": path,
                    "before": str(before),
                    "after": str(after),
                    "changed": str(before != after),
                }
            )
            return node.to(target)
        return super()._move_node(node, target, path)


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: move a nested tree, check types and report."""

    def build_tree(self) -> Dict[str, Any]:
        """A nested dict/list/tuple batch tree with seeded tensors."""
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        return {
            "inputs": {
                "x": torch.rand((2, 3), generator=generator),
                "y": [
                    torch.randn(2, generator=generator),
                    (torch.ones(1), torch.zeros(1)),  # constants: deterministic
                ],
            },
            "labels": torch.tensor([0, 2], dtype=torch.int64),
        }

    def run(self) -> List[Dict[str, str]]:
        """Move the tree, print the manifest, and verify deterministically."""
        mover = ReportingMover()
        tree = self.build_tree()
        moved = mover.move_batch(tree, "cpu")
        for entry in mover.last_report or []:
            print(
                f"[Ex1] {entry['path']:<28} {entry['before']} -> "
                f"{entry['after']} (moved: {entry['changed']})"
            )
        # Types preserved all the way down; values identical.
        assert isinstance(moved, dict) and isinstance(moved["inputs"], dict)
        assert isinstance(moved["inputs"]["y"], list)
        assert isinstance(moved["inputs"]["y"][1], tuple)
        assert torch.equal(moved["inputs"]["x"], tree["inputs"]["x"])
        assert torch.equal(moved["labels"], tree["labels"])
        assert len(mover.last_report or []) == 5  # five leaves in the tree
        # A non-tensor leaf fails loudly, with the offending path named.
        try:
            mover.move_batch({"oops": [torch.zeros(1), "not a tensor"]}, "cpu")
            raise AssertionError("a non-tensor leaf must be rejected")
        except TypeError as exc:
            message = str(exc)  # captured here: `as exc` unbinds after the block
            print(f"[Ex1] caught TypeError from the bad leaf: {message}")
        assert "batch['oops'][1]" in message
        return mover.last_report or []


# ======================================================================
# EXERCISE 2 — Pinned-memory explainer
# ======================================================================

@dataclass
class PinMemoryExplainer:
    """
    What pinning is, why this host cannot do it, and what
    non_blocking would buy where it could.

    Attributes
    ----------
    size : int
        Element count of the timing tensor (float32, so 4 bytes each —
        big enough that a real copy is visible next to a no-op).
    repeats : int
        Timed runs per measurement; the median is reported because a
        single run is dominated by first-call noise.
    """

    size: int = 1_000_000
    repeats: int = 50

    def run(self) -> Dict[str, str]:
        """Demonstrate pinning, the DataLoader warning, and the timings."""
        tensor = torch.zeros(self.size)  # plain pageable host memory

        # 1) Pinned memory needs an accelerator: branch, never assume.
        try:
            pinned = tensor.pin_memory()
            pin_outcome = (
                f"pinned OK: is_pinned()={pinned.is_pinned()} "
                "(this host has an accelerator)"
            )
        except (RuntimeError, AssertionError) as exc:
            pin_outcome = (
                f"caught {type(exc).__name__} from .pin_memory(): {exc}"
            )
        print(f"[Ex2] pin attempt : {pin_outcome}")

        # 2) The DataLoader recipe: pin_memory=True is the data-side half;
        #    without an accelerator it warns (honestly) and just works.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loader = DataLoader(
                TensorDataset(torch.arange(4.0)), batch_size=2, pin_memory=True
            )
            batches = [batch[0].tolist() for batch in loader]
        warning_texts = [str(item.message) for item in caught]
        print(f"[Ex2] DataLoader(pin_memory=True) still yields batches: {batches}")
        for text in warning_texts:
            print(f"[Ex2] its warning  : {text}")

        # 3) The indicative cost: a no-op .to versus a real copy.
        noop_ms = self._median_ms(lambda: tensor.to("cpu"))
        copy_ms = self._median_ms(lambda: tensor.clone())
        print(
            f"[Ex2] indicative   : .to('cpu') no-op {noop_ms:.4f} ms vs "
            f".clone() real copy {copy_ms:.4f} ms "
            "(stochastic — indicative, never asserted)"
        )

        # 4) The caveat, stated where it belongs:
        print(
            "[Ex2] what non_blocking buys: on a GPU host, "
            ".to('cuda', non_blocking=True) from PINNED memory lets the "
            "transfer overlap with compute; without an accelerator there "
            "is nothing to overlap with, so it is a no-op benefit here"
        )
        # Deterministic branches only.
        assert len(batches) == 2
        if not torch.cuda.is_available():
            assert pin_outcome.startswith("caught"), "pinning must fail here"
            assert any("accelerator" in text for text in warning_texts)
        return {"pin": pin_outcome, "noop_ms": f"{noop_ms:.4f}", "copy_ms": f"{copy_ms:.4f}"}

    def _median_ms(self, fn) -> float:
        """Median wall-clock time of fn in ms (stochastic — indicative)."""
        samples: List[float] = []
        for _ in range(self.repeats):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1000.0)
        samples.sort()
        return samples[len(samples) // 2]


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: explain pinned memory honestly."""

    def run(self) -> Dict[str, str]:
        return PinMemoryExplainer().run()


# ======================================================================
# EXERCISE 3 — Meta-device sandbox with a guard
# ======================================================================

def all_same_device(tensors: Sequence[torch.Tensor]) -> torch.device:
    """
    Raise a helpful ValueError BEFORE torch does if the tensors live on
    different devices; otherwise return their shared device.

    This is the exercise's guard: torch's own mixed-device error names
    the devices tersely and arrives mid-kernel; the guard fires first,
    in plain language, at the top of the operation.
    """
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"tensors[{index}] must be a torch.Tensor, "
                f"got {type(tensor).__name__}"
            )
    devices = [str(tensor.device) for tensor in tensors]
    unique = sorted(set(devices))
    if len(unique) > 1:
        raise ValueError(
            f"tensors live on different devices {unique} — move them onto "
            "one device with .to(device) before the operation "
            "(the #1 beginner bug, guarded before torch can raise)"
        )
    return torch.device(devices[0])


@dataclass
class MetaDeviceSandbox:
    """
    Reproduces the mixed-device crash with a meta tensor (the
    sanctioned GPU-free stand-in for a cpu-versus-cuda mix) and shows
    the guard catching it first.
    """

    size: int = 3

    def reproduce_error(self) -> str:
        """Run the raw mixed-device operation and return its error text."""
        try:
            _ = torch.zeros(self.size, device="meta") + torch.zeros(self.size)
        except RuntimeError as exc:
            return f"RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def run(self) -> Tuple[str, str, str]:
        """
        Demonstrate the raw crash, the passing guard, and the firing
        guard; returns all three lines for the tests.
        """
        raw = self.reproduce_error()
        print(f"[Ex3] raw error    : {raw}")

        cpu_a, cpu_b = torch.zeros(2), torch.ones(2)
        shared = all_same_device([cpu_a, cpu_b])
        ok_line = f"guard passed: shared device {shared}"
        print(f"[Ex3] {ok_line}")

        guard_line = "no error (unexpected)"  # pragma: no cover
        try:
            all_same_device([cpu_a, torch.zeros(2, device="meta")])
        except ValueError as exc:
            guard_line = f"caught ValueError from all_same_device: {exc}"
        print(f"[Ex3] {guard_line}")

        # Deterministic branches: the raw crash is real, the guard fires
        # first with both devices named, and same-device lists pass.
        assert raw.startswith("RuntimeError")
        assert shared == torch.device("cpu")
        assert guard_line.startswith("caught ValueError")
        assert "cpu" in guard_line and "meta" in guard_line
        return raw, ok_line, guard_line

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw the guarded tensors, their devices, and both guard verdicts."""
        fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
        ax.set_xlim(0.0, 10.0)
        ax.set_ylim(0.0, 6.0)
        ax.axis("off")
        ax.set_title("Exercise 3 — the mixed-device guard, before torch raises")

        tensor_specs = [
            (0.6, "cpu_a", "cpu", "#e8f5e9", "#2e7d32"),
            (3.8, "cpu_b", "cpu", "#e8f5e9", "#2e7d32"),
            (7.0, "meta_t", "meta", "#fdecea", "#c62828"),
        ]
        for x, name, device, face, edge in tensor_specs:
            box = FancyBboxPatch(
                (x, 4.0), 2.4, 1.4,
                boxstyle="round,pad=0.1", linewidth=1.5,
                edgecolor=edge, facecolor=face,
            )
            ax.add_patch(box)
            ax.text(
                x + 1.2, 4.7, f"{name}\ndevice '{device}'",
                ha="center", va="center", fontsize=9,
            )

        verdicts = [
            (0.6, "all_same_device([cpu_a, cpu_b])\n-> cpu, allowed", "#2e7d32"),
            (5.4, "all_same_device([cpu_a, meta_t])\n-> ValueError, guarded early", "#c62828"),
        ]
        for x, text, color in verdicts:
            box = FancyBboxPatch(
                (x, 1.2), 4.0, 1.6,
                boxstyle="round,pad=0.1", linewidth=1.5,
                edgecolor=color, facecolor="#ffffff",
            )
            ax.add_patch(box)
            ax.text(x + 2.0, 2.0, text, ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold")
        ax.annotate(
            "", xy=(1.8, 4.0), xytext=(2.6, 2.8),
            arrowprops=dict(arrowstyle="->", lw=1.2, color="#2e7d32"),
        )
        ax.annotate(
            "", xy=(8.2, 4.0), xytext=(7.4, 2.8),
            arrowprops=dict(arrowstyle="->", lw=1.2, color="#c62828"),
        )
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_09_device_transfer_ex3.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: crash, guard, and figure."""

    def run(self) -> Path:
        sandbox = MetaDeviceSandbox()
        sandbox.run()
        fig_path = sandbox.plot()
        print(f"[Ex3] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        return fig_path


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Structure mover with a move report")
    Exercise1Solution().run()

    section("EXERCISE 2 — Pinned-memory explainer")
    Exercise2Solution().run()

    section("EXERCISE 3 — Meta-device sandbox with a guard")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_09_device_transfer_ex3.png written")


if __name__ == "__main__":
    main()
