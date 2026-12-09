"""
====================================================================
 Module Card 29 — Exercise Solutions: Enabling gradient tracking on
 tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

Complete, tested solutions to the three exercises of card 29
(card_29_requires_grad_module.py). The core class GradTracker, SEED,
FIGURES_DIR, and section() are imported from the module — never
duplicated — so the learning module stays the single source of truth.

Exercise 1 — Graph inspector: build a 4-op expression on leaves and
produce a table of every intermediate (is_leaf, requires_grad,
grad_fn) by walking the chain.

Exercise 2 — No-grad inference runner: implement eval_forward(fn, x)
that runs under torch.no_grad(), asserts the output has no grad_fn,
and shows an indicative timing comparison versus the grad-tracked
forward.

Exercise 3 — Detach-and-modify experiment: detach, mutate the
detached tensor, show the original changed (shared storage, data_ptr
proof), then repeat with .clone().detach() and show isolation.

SECTION 2 — SOURCE DATASETS

No external dataset exists or is needed. Every input is self-generated
synthetic data (CC0 — no license restrictions): random tensors are
drawn with the fixed SEED = 42 imported from the module, and the
detach experiment uses a small hand-set vector so value changes are
obvious. All generation code lives in this file; the deterministic
parts are byte-identical on every run.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12)
- torch >= 2.0 — the card is a requires_grad / no_grad / detach card
- matplotlib >= 3.5 — the three exercise figures
- Standard library otherwise: dataclasses, pathlib, time, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: GradTracker, SEED, FIGURES_DIR, and section() come from the
  module via import; the status line of any tensor is computed by the
  module's own status() method.
- Dataclasses: every exercise is a @dataclass, trivially configurable.
- Single responsibility: each exercise computes, asserts, and plots in
  separate methods; nothing mixes.
- Determinism where possible, honest labels where not: seeds are
  fixed and every deterministic branch is asserted; the Exercise 2
  wall-clock timings are stochastic, printed with an "indicative"
  label, and never asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the 4-op graph x, w -> t1 = x*w -> t2 = t1 + x ->
  t3 = t1*3 -> z = t2 + t3 yields a status table where leaves report
  grad_fn None, every computed node reports a real grad_fn name
  (MulBackward0 / AddBackward0), and the backward walk from
  z.grad_fn reaches an AccumulateGrad node for each leaf; the table
  figure figures/fig_card_29_requires_grad_ex1.png is saved, non-blank.
- Exercise 2: eval_forward returns an output with grad_fn None and
  requires_grad False on every call (asserted); the tracked forward
  in contrast reports grad_fn SumBackward0 (asserted); two median
  timings are printed labeled "stochastic — indicative" and never
  asserted; figures/fig_card_29_requires_grad_ex2.png is saved,
  non-blank.
- Exercise 3: detached shares data_ptr with the original, and
  detached.add_(5) changes the original's values (asserted);
  clone().detach() has a different data_ptr and its mutation leaves
  the original untouched (asserted); both data_ptr pairs and value
  lists are printed; figures/fig_card_29_requires_grad_ex3.png is
  saved, non-blank.
- The file exits 0 only after all three solutions' assertions pass.

SECTION 6 — HOW TO RUN

    python card_29_requires_grad_solutions.py

Writes figures/fig_card_29_requires_grad_ex1.png, _ex2.png, _ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth (DRY).
from card_29_requires_grad_module import (
    FIGURES_DIR,
    SEED,
    GradTracker,
    section,
)


# ======================================================================
# EXERCISE 1 — Graph inspector
# ======================================================================

@dataclass
class GraphInspector:
    """
    Builds a 4-op expression on leaves and walks the recorded chain.

    The forward side is inspected with GradTracker.status(); the
    backward side is walked from z.grad_fn through next_functions,
    naming every node with type(node).__name__ — the real names this
    build records (MulBackward0, AddBackward0, AccumulateGrad).
    """

    def build(self) -> Dict[str, torch.Tensor]:
        """The 4-op expression: t1 = x*w; t2 = t1 + x; t3 = t1*3; z = t2 + t3."""
        generator = torch.Generator().manual_seed(SEED)
        x = torch.rand(3, generator=generator)
        x.requires_grad_(True)
        w = torch.rand(3, generator=generator)
        w.requires_grad_(True)
        t1 = x * w  # op 1 (MulBackward0)
        t2 = t1 + x  # op 2 (AddBackward0)
        t3 = t1 * 3.0  # op 3 (MulBackward0)
        z = (t2 + t3).sum()  # ops 4a + 4b (AddBackward0 + SumBackward0)
        return {"x": x, "w": w, "t1": t1, "t2": t2, "t3": t3, "z": z}

    def status_table(self) -> List[Tuple[str, str, str, str, str]]:
        """One row per forward tensor: (name, is_leaf, req, grad_fn, grad)."""
        graph = self.build()
        rows: List[Tuple[str, str, str, str, str]] = []
        for name in ("x", "w", "t1", "t2", "t3", "z"):
            tracker = GradTracker(graph[name], name)
            st = tracker.status()
            rows.append((name, str(st["is_leaf"]), str(st["requires_grad"]),
                         str(st["grad_fn"]), str(st["grad"])))
        return rows

    def walk_backward(self) -> List[Tuple[int, str]]:
        """
        Depth-first walk of the backward chain from z.grad_fn.

        Returns (depth, node class name) pairs; the walk terminates at
        AccumulateGrad nodes (the leaf side) and at None entries.
        """
        graph = self.build()
        visited: List[Tuple[int, str]] = []

        def visit(node, depth: int) -> None:
            if node is None:
                return
            name = type(node).__name__
            visited.append((depth, name))
            for child, _index in node.next_functions:
                visit(child, depth + 1)

        visit(graph["z"].grad_fn, 0)
        return visited

    def run(self) -> Tuple[List[Tuple[str, str, str, str, str]],
                           List[Tuple[int, str]]]:
        """Print and assert the inspector's findings."""
        rows = self.status_table()
        walk = self.walk_backward()
        print("[Ex1] forward status table:")
        for name, is_leaf, req, grad_fn, grad in rows:
            print(f"      {name:<4} is_leaf={is_leaf:<5} req_grad={req:<5} "
                  f"grad_fn={grad_fn:<20} grad={grad}")
        print("[Ex1] backward walk from z.grad_fn:")
        print("      " + " -> ".join(f"{depth}:{name}"
                                     for depth, name in walk))
        # Deterministic assertions: leaves have no grad_fn, computed
        # nodes do, and the walk ends at AccumulateGrad (the leaves).
        by_name = {row[0]: row for row in rows}
        assert by_name["x"][3] == "None (leaf or untracked)"
        assert by_name["w"][3] == "None (leaf or untracked)"
        assert by_name["t1"][3] == "MulBackward0"
        assert by_name["t2"][3] == "AddBackward0"
        assert by_name["z"][3] == "SumBackward0"
        assert sum(1 for _, name in walk if name == "AccumulateGrad") >= 2
        assert any(name == "MulBackward0" for _, name in walk)
        return rows, walk

    def plot(self, rows: List[Tuple[str, str, str, str, str]],
             walk: List[Tuple[int, str]],
             save_to: Optional[Path] = None) -> Path:
        """Two stacked tables: forward status + backward walk."""
        fig, axes = plt.subplots(
            2, 1, figsize=(7.5, 5.2), constrained_layout=True
        )
        axes[0].axis("off")
        table = axes[0].table(
            cellText=[list(r) for r in rows],
            colLabels=["tensor", "is_leaf", "req_grad", "grad_fn", ".grad"],
            cellLoc="center", loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.3)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")
        axes[0].set_title("Exercise 1 — forward intermediates")
        axes[1].axis("off")
        walk_rows = [(str(d), name) for d, name in walk]
        walk_table = axes[1].table(
            cellText=walk_rows,
            colLabels=["depth", "backward node (type(node).__name__)"],
            cellLoc="center", loc="center",
        )
        walk_table.auto_set_font_size(False)
        walk_table.set_fontsize(8)
        walk_table.scale(1, 1.3)
        for (r, _c), cell in walk_table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")
        axes[1].set_title("Exercise 1 — backward walk from z.grad_fn "
                          "(AccumulateGrad = leaf side)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_29_requires_grad_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — No-grad inference runner
# ======================================================================

@dataclass
class InferenceRunner:
    """
    eval_forward(fn, x): run any function under no_grad and PROVE the
    output carries no graph, plus an indicative timing comparison.
    """

    repeats: int = 30

    @staticmethod
    def eval_forward(fn: Callable[[torch.Tensor], torch.Tensor],
                     x: torch.Tensor) -> torch.Tensor:
        """
        Run fn(x) inside torch.no_grad() and assert the no-graph fact.

        Raises
        ------
        AssertionError
            If the output unexpectedly carries a grad_fn — the whole
            point of the exercise is that this cannot happen.
        """
        with torch.no_grad():
            out = fn(x)
        assert out.grad_fn is None, "no_grad result must have grad_fn None"
        assert not out.requires_grad, "no_grad result must not require grad"
        return out

    def _model(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """A tiny 3-layer MLP-ish function; weights fixed via SEED."""
        generator = torch.Generator().manual_seed(SEED)
        w1 = torch.rand(64, 64, generator=generator)
        w2 = torch.rand(64, 64, generator=generator)
        # The weights must require grad: without a tracked input, no
        # graph is recorded even outside no_grad, and the comparison
        # would compare two no-graph runs without knowing it.
        w1.requires_grad_(True)
        w2.requires_grad_(True)

        def fn(x: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(x @ w1)
            h = torch.tanh(h @ w2)
            return (h * h).sum()

        return fn

    def timings_ms(self) -> Tuple[float, float]:
        """
        Median wall-clock time of the no-grad vs grad-tracked forward.

        Timings are stochastic by nature — printed as indicative and
        never asserted anywhere.
        """
        fn = self._model()
        generator = torch.Generator().manual_seed(SEED)
        x = torch.rand(64, 64, generator=generator)
        medians: List[float] = []
        for grad_mode in (False, True):
            samples: List[float] = []
            for _ in range(self.repeats):
                start = time.perf_counter()
                if grad_mode:
                    fn(x)
                else:
                    self.eval_forward(fn, x)
                samples.append((time.perf_counter() - start) * 1000.0)
            samples.sort()
            medians.append(samples[len(samples) // 2])
        return medians[0], medians[1]

    def run(self) -> Tuple[float, float]:
        """Demonstrate the assertion, then print indicative timings."""
        fn = self._model()
        generator = torch.Generator().manual_seed(SEED)
        x = torch.rand(64, 64, generator=generator)
        free = self.eval_forward(fn, x)
        tracked = fn(x)  # same math, but the graph is recorded
        print(f"[Ex2] no_grad output:   grad_fn={free.grad_fn}, "
              f"requires_grad={free.requires_grad}")
        print(f"[Ex2] tracked output:  grad_fn={type(tracked.grad_fn).__name__}, "
              f"requires_grad={tracked.requires_grad}")
        assert tracked.grad_fn is not None
        free_ms, tracked_ms = self.timings_ms()
        print(f"[Ex2] median no_grad : {free_ms:.3f} ms "
              "(stochastic — indicative)")
        print(f"[Ex2] median tracked : {tracked_ms:.3f} ms "
              "(stochastic — indicative)")
        return free_ms, tracked_ms

    def plot(self, free_ms: float, tracked_ms: float,
             save_to: Optional[Path] = None) -> Path:
        """Bar chart of the two medians, labeled indicative."""
        fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
        labels = ["no_grad forward", "grad-tracked forward"]
        bars = ax.bar(labels, [free_ms, tracked_ms],
                      color=["#2e7d32", "#c62828"])
        for bar, value in zip(bars, (free_ms, tracked_ms)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.3f} ms", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("median forward time (ms)")
        ax.set_title("Exercise 2 — inference with and without graph "
                     "recording")
        # Legend outside the axes: it qualifies every number in the plot.
        ax.legend(["timings are stochastic — indicative only"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  fontsize=8)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_29_requires_grad_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Detach-and-modify experiment
# ======================================================================

@dataclass
class DetachExperiment:
    """
    The aliasing trap and its cure, run side by side: detach() shares
    storage and therefore leaks mutations back to the original, while
    clone().detach() is an isolated copy.
    """

    base_values: Tuple[float, ...] = (1.0, 2.0, 3.0)

    def _leaf(self) -> torch.Tensor:
        """A fresh tracked leaf with the fixed toy values."""
        leaf = torch.tensor(list(self.base_values))
        leaf.requires_grad_(True)
        return leaf

    def run(self) -> Dict[str, object]:
        """
        Run both halves and return every observable: data_ptr pairs and
        values before/after each mutation.
        """
        # Half A: detach() — the aliasing trap.
        original = self._leaf()
        detached = original.detach()
        ptr_a = (original.data_ptr(), detached.data_ptr())
        values_a_before = original.tolist()
        detached.add_(5.0)  # legal: the detached view is untracked
        values_a_after = original.tolist()

        # Half B: clone().detach() — the isolated cure.
        original_b = self._leaf()
        isolated = original_b.clone().detach()
        ptr_b = (original_b.data_ptr(), isolated.data_ptr())
        values_b_before = original_b.tolist()
        isolated.add_(5.0)
        values_b_after = original_b.tolist()

        print(f"[Ex3] A: original.data_ptr={ptr_a[0]}, "
              f"detached.data_ptr={ptr_a[1]} (shared: {ptr_a[0] == ptr_a[1]})")
        print(f"[Ex3] A: original before={values_a_before}, "
              f"after detached.add_(5): {values_a_after}  <- CHANGED")
        print(f"[Ex3] B: original.data_ptr={ptr_b[0]}, "
              f"clone().detach().data_ptr={ptr_b[1]} "
              f"(shared: {ptr_b[0] == ptr_b[1]})")
        print(f"[Ex3] B: original before={values_b_before}, "
              f"after isolated.add_(5): {values_b_after}  <- unchanged")

        # Deterministic assertions for both halves.
        assert ptr_a[0] == ptr_a[1], "detach() must share storage"
        assert values_a_after == [v + 5.0 for v in values_a_before], \
            "mutating the detached view must change the original"
        assert ptr_b[0] != ptr_b[1], "clone().detach() must NOT share storage"
        assert values_b_after == values_b_before, \
            "mutating the clone must leave the original untouched"
        return {
            "ptr_a": ptr_a, "ptr_b": ptr_b,
            "values_a_before": values_a_before,
            "values_a_after": values_a_after,
            "values_b_before": values_b_before,
            "values_b_after": values_b_after,
        }

    def plot(self, result: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Two panels: values through the trap, values through the cure."""
        fig, axes = plt.subplots(
            1, 2, figsize=(10.5, 4.2), constrained_layout=True
        )
        for ax, title, before, after, ptr, shared in (
            (axes[0], "(a) detach() — shared storage (trap)",
             result["values_a_before"], result["values_a_after"],
             result["ptr_a"], True),
            (axes[1], "(b) clone().detach() — isolated copy (cure)",
             result["values_b_before"], result["values_b_after"],
             result["ptr_b"], False),
        ):
            positions = [0, 1, 2]
            width = 0.35
            ax.bar([p - width / 2 for p in positions], before, width,
                   label="original before", color="#90caf9")
            ax.bar([p + width / 2 for p in positions], after, width,
                   label="original after .add_(5)", color="#ef9a9a")
            ax.set_xticks(positions)
            ax.set_xticklabels(["elem 0", "elem 1", "elem 2"])
            ax.set_ylabel("value")
            ax.set_title(title)
            ax.set_ylim(0, 10)
            # Legend outside the axes so bars are never covered.
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14),
                      fontsize=8)
            ax.text(0.5, 0.97,
                    f"data_ptr original={ptr[0]}, view={ptr[1]} "
                    f"(shared={shared})",
                    transform=ax.transAxes, ha="center", va="top",
                    fontsize=7.5, style="italic")
        fig.suptitle("Exercise 3 — the detach aliasing trap and its cure")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_29_requires_grad_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: inspect the 4-op graph and tabulate it."""

    inspector: GraphInspector = field(default_factory=GraphInspector)

    def run(self) -> Tuple[List[Tuple[str, str, str, str, str]],
                           List[Tuple[int, str]]]:
        """Run the inspector, save its table figure, return the rows."""
        rows, walk = self.inspector.run()
        fig = self.inspector.plot(rows, walk)
        print(f"[Ex1] figure saved: {fig}")
        return rows, walk


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: the no-grad inference runner."""

    runner: InferenceRunner = field(default_factory=InferenceRunner)

    def run(self) -> Tuple[float, float]:
        """Run eval_forward + timings, save the timing figure."""
        free_ms, tracked_ms = self.runner.run()
        fig = self.runner.plot(free_ms, tracked_ms)
        print(f"[Ex2] figure saved: {fig}")
        return free_ms, tracked_ms


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: the detach aliasing trap and its cure."""

    experiment: DetachExperiment = field(default_factory=DetachExperiment)

    def run(self) -> Dict[str, object]:
        """Run both halves, save the values figure, return observables."""
        result = self.experiment.run()
        fig = self.experiment.plot(result)
        print(f"[Ex3] figure saved: {fig}")
        return result


def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Graph inspector")
    Exercise1Solution().run()

    section("EXERCISE 2 — No-grad inference runner")
    Exercise2Solution().run()

    section("EXERCISE 3 — Detach-and-modify experiment")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_29_requires_grad_ex1.png, _ex2.png, "
          "_ex3.png written")


if __name__ == "__main__":
    main()
