"""
====================================================================
 Module Card 130 — Exercise Solutions: Debugging graph breaks
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 130 (card_130_graph_breaks_module.py). It imports the core
class GraphBreaksLab, SEED, FIGURES_DIR and section() from the module
— never duplicating the detector — so the learning module stays the
single source of truth (DRY).

Exercise 1 — Detector prover: run the detector on a clean function
and on each verified breaker, and assert the counts.

Exercise 2 — Fix prover: verify that the torch.where rewrite and at
least one more verified fix reduce the break count to exactly zero.

Exercise 3 — Fullgraph prover: verify that fullgraph=True raises on
a breaker and compiles the fixed function.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. The only input is a generator-seeded batch of shape (4, 8)
under the fixed SEED = 42 imported from the module; the objects
under test are the small probe functions defined inline in this
file. No dataset name, URL, or license is claimed, because none is
used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates torch._dynamo.explain; validated
  on 2.15.0+cpu)
- matplotlib >= 3.5 (one figure per exercise, Agg backend)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the lab's probe method is the only detector; every exercise
  measures through it and asserts on its report, never re-wrapping
  torch._dynamo.explain itself.
- Dataclasses: every exercise is a @dataclass, trivially
  instantiable with its own configuration.
- Determinism throughout: every asserted number is a break count, a
  graph count or a reason string under SEED 42 — nothing is timed,
  so nothing carries an "indicative" disclaimer in this file.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the clean function reports 0 breaks and 1 graph; each
  verified breaker (.item(), if tensor.sum() > 0, print(tensor),
  float(t.numpy().sum())) reports at least 1 break on this build
  with its measured reason string; the figure
  figures/fig_card_130_graph_breaks_ex1.png shows the measured
  break counts as a bar chart.
- Exercise 2: the torch.where rewrite and the hoisting rewrite both
  reduce the break count from 1 to exactly 0; the figure
  figures/fig_card_130_graph_breaks_ex2.png shows the before/after
  bars.
- Exercise 3: fullgraph=True refuses the breaker (Unsupported:
  Data-dependent branching on this build — caught and asserted) and
  compiles the fixed function, whose output matches the eager
  result; the figure figures/fig_card_130_graph_breaks_ex3.png
  records the gate verdicts.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_130_graph_breaks_solutions.py

Writes figures/fig_card_130_graph_breaks_ex1.png, _ex2.png and
_ex3.png (Agg backend — headless-safe, nothing is displayed). Works
offline on CPU-only and GPU hosts alike; every asserted number is a
count or a string, never a timing.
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
from card_130_graph_breaks_module import (
    FIGURES_DIR,
    SEED,
    GraphBreaksLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Detector prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """Prove the detector reads 0 for clean and >= 1 for each breaker."""

    lab: GraphBreaksLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.lab is None:
            self.lab = GraphBreaksLab()

    def breaker_reports(self) -> Dict[str, Dict[str, object]]:
        """One measured report per verified breaker, by name."""
        x = self.lab.fixed_input()

        def f_item(t):
            s = t.sum().item()
            return t * s

        def f_if(t):
            if t.sum() > 0:
                return t * 2
            return t * 3

        def f_print(t):
            y = t * 2
            print("y =", y)
            return y + 1

        def f_numpy(t):
            u = t.numpy()
            return t + float(u.sum()) + 1

        breakers = {
            "tensor.item()": f_item,
            "if tensor.sum() > 0:": f_if,
            "print(tensor)": f_print,
            "float(t.numpy().sum())": f_numpy,
        }
        return {name: self.lab.probe(fn, x) for name, fn in breakers.items()}

    def run(self) -> Dict[str, object]:
        """Assert clean == 0 breaks and every verified breaker >= 1."""
        clean = self.lab.clean_report()
        print(f"[Ex1] clean: {clean['break_count']} breaks, "
              f"{clean['graph_count']} graph")
        assert clean["break_count"] == 0
        assert clean["graph_count"] == 1
        reports = self.breaker_reports()
        for name, report in reports.items():
            print(f"[Ex1] {name:<24} breaks={report['break_count']} "
                  f"reason={str(report['reasons'][0]).splitlines()[0][:46]}")
            assert int(report["break_count"]) >= 1, f"{name} did not break"
            assert int(report["graph_count"]) >= 2
        return {"clean": clean, "breakers": reports}

    def plot(self, reports: Optional[Dict[str, Dict[str, object]]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Measured break counts per verified breaker, as bars."""
        reports = self.breaker_reports() if reports is None else reports
        names = list(reports)
        counts = [int(reports[n]["break_count"]) for n in names]
        short = [n.replace("tensor.sum()", "t.sum()").replace("float(t.", "f(")
                 for n in names]
        fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
        bars = ax.bar(short, counts, color="#ef6c00")
        bars[0].set_color("#ef6c00")
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, count, str(count),
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.axhline(0, color="#2e7d32", linewidth=1.6)
        ax.axhline(1, color="#90a4ae", linewidth=1.0, linestyle="--")
        ax.set_ylabel("measured graph break count")
        ax.set_ylim(0, max(counts) + 0.8)
        ax.set_title("Exercise 1 — measured break counts on this build")
        ax.text(0.5, max(counts) + 0.55,
                "dashed line: the minimum a verified breaker must report",
                ha="center", fontsize=8, color="#607d8b")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_130_graph_breaks_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Fix prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Prove the where rewrite and one more fix reach exactly zero."""

    lab: GraphBreaksLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.lab is None:
            self.lab = GraphBreaksLab()

    def run(self) -> List[Dict[str, object]]:
        """Probe broken and fixed forms; assert 1 -> 0 for each fix."""
        x = self.lab.fixed_input()

        def broken_where(t):
            if t.sum() > 0:
                return t * 2
            return t * 3

        def fixed_where(t):
            return torch.where(t > 0, t * 2, t * 3)

        def broken_hoist(t):
            if t.sum().item() > 0:  # the .item() lives inside the region
                return t * 2
            return t * 3

        def fixed_hoist(t, use_double):
            return t * 2 if use_double else t * 3  # decision passed in

        rows: List[Dict[str, object]] = []
        for name, broken, fixed, fixed_args in (
            ("torch.where rewrite", broken_where, fixed_where, (x,)),
            ("hoisted .item() decision", broken_hoist, fixed_hoist, (x, True)),
        ):
            before = self.lab.probe(broken, x)
            after = self.lab.probe(fixed, *fixed_args)
            rows.append({"pattern": name,
                         "before": int(before["break_count"]),
                         "after": int(after["break_count"])})
            print(f"[Ex2] {name}: {before['break_count']} -> "
                  f"{after['break_count']} breaks")
            assert int(before["break_count"]) >= 1, "broken form should break"
            assert int(after["break_count"]) == 0, "fix did not reach zero"
        return rows

    def plot(self, rows: Optional[List[Dict[str, object]]] = None,
             save_to: Optional[Path] = None) -> Path:
        """Before/after bars for the two verified fixes."""
        rows = self.run() if rows is None else rows
        names = [str(r["pattern"]) for r in rows]
        before = [int(r["before"]) for r in rows]
        after = [int(r["after"]) for r in rows]
        fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True)
        positions = range(len(rows))
        width = 0.36
        ax.bar([p - width / 2 for p in positions], before, width=width,
               color="#ef6c00", label="broken form (measured)")
        ax.bar([p + width / 2 for p in positions], after, width=width,
               color="#2e7d32", label="fixed form (verified: 0)")
        for p, b, a in zip(positions, before, after):
            ax.text(p - width / 2, b, str(b), ha="center", va="bottom", fontsize=9)
            ax.text(p + width / 2, a, str(a), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(list(positions))
        ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=8)
        ax.set_ylabel("graph break count (measured)")
        ax.set_ylim(0, max(before) + 0.7)
        ax.set_title("Exercise 2 — every verified fix reaches exactly 0 breaks")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_130_graph_breaks_ex2.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Fullgraph prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """Prove the fullgraph gate refuses breakers and passes fixes."""

    lab: GraphBreaksLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.lab is None:
            self.lab = GraphBreaksLab()

    def run(self) -> Dict[str, object]:
        """fullgraph=True on a breaker (raises) and on the fix (runs)."""
        checks = self.lab.fullgraph_checks()
        breaker_line = str(checks["breaker"])
        print(f"[Ex3] fullgraph on the broken one: {breaker_line[:90]}")
        print(f"[Ex3] fullgraph on the fixed one: compiles, matches eager "
              f"{checks['clean_compiled']}")
        assert ("Unsupported" in breaker_line or "UserError" in breaker_line)
        assert "data-dependent" in breaker_line.lower()
        assert checks["clean_compiled"] is True
        return checks

    def plot(self, checks: Optional[Dict[str, object]] = None,
             save_to: Optional[Path] = None) -> Path:
        """The gate's two verdicts as a table figure."""
        checks = self.run() if checks is None else checks
        rows = [
            ("broken (if t.sum() > 0)", "REFUSES under fullgraph=True",
             str(checks["breaker"]).splitlines()[0][:70]),
            ("fixed (torch.where)", "compiles + matches eager",
             f"output matches eager: {checks['clean_compiled']}"),
        ]
        fig, ax = plt.subplots(figsize=(10.0, 4.0), constrained_layout=True)
        ax.axis("off")
        table = ax.table(
            cellText=[[r[0], r[1], r[2]] for r in rows],
            colLabels=["function", "fullgraph=True verdict", "evidence"],
            cellLoc="left",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 2.2)
        for (row, _col), cell in table.get_celld().items():
            # Dark header + tinted verdict rows so the table carries real ink
            # (colored text alone left the figure too pale at 0.048).
            cell.set_edgecolor("#b0bec5")
            if row == 0:
                cell.set_facecolor("#37474f")
                cell.get_text().set_color("white")
                cell.get_text().set_fontweight("bold")
            if row == 1:
                cell.set_facecolor("#fdecea")
                cell.get_text().set_color("#c62828")
            if row == 2:
                cell.set_facecolor("#e8f5e9")
                cell.get_text().set_color("#2e7d32")
        ax.set_title("Exercise 3 — the fullgraph=True gate, measured on this build",
                     pad=20)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_130_graph_breaks_ex3.png"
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
    section("EXERCISE 1 — Detector prover")
    ex1 = Exercise1Solution()
    result1 = ex1.run()
    path1 = ex1.plot(result1["breakers"])  # type: ignore[index]
    print(f"[Ex1] figure saved: {path1}")

    section("EXERCISE 2 — Fix prover")
    ex2 = Exercise2Solution()
    rows = ex2.run()
    path2 = ex2.plot(rows)
    print(f"[Ex2] figure saved: {path2}")

    section("EXERCISE 3 — Fullgraph prover")
    ex3 = Exercise3Solution()
    checks = ex3.run()
    path3 = ex3.plot(checks)
    print(f"[Ex3] figure saved: {path3}")

    section("DONE")
    print("figures/fig_card_130_graph_breaks_ex{1,2,3}.png written")


if __name__ == "__main__":
    main()
