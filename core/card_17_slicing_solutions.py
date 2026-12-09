"""
====================================================================
 Module Card 17 — Exercise Solutions: Indexing and slicing
 multi-dimensional tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 17 (card_17_slicing_module.py). It imports TensorSlicer, SEED,
FIGURES_DIR and section() from the module — never copy-pasting them —
so the learning module stays the single source of truth (DRY).

Exercise 1 — Sliding-window builder: turn a 1-D series into a
(num_windows, w) window matrix with x.unfold(0, w, 1) AND with a
slicing loop; assert the two results are identical and the shape is
correct.

Exercise 2 — View/copy auditor: given a list of (name, tensor)
indexing results, report for each whether it aliases the source
storage, is contiguous, and its shape — verified with data_ptr
checks.

Exercise 3 — Image channel ops: on a seeded (H, W, 3) tensor,
extract the red channel with x[..., 0], downsample with
x[::2, ::2, :], promote axes with x[None] and x[:, None], and show
the .contiguous() effect on the strided view.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. Every input is synthetic and self-generated (CC0 — no license
restrictions): a seeded 1-D time series for Exercise 1, the module's
own 4x5 snippet grid plus a seeded dataset matrix for Exercise 2,
and a seeded (H, W, 3) image block for Exercise 3. All generation
code lives in this file or in the module, so every run is
reproducible. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (the Exercise 2 table figure and the Exercise 3
  channel figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the core class, SEED and section() come from the module via
  import; the audit record shape is produced once by the module's
  audit() and reused by the Exercise 2 report.
- Dataclasses: every exercise solution is a @dataclass so it is
  trivially instantiable with its own configuration.
- Fail fast: every exercise asserts its deterministic outcomes inside
  run(), so a silent wrong answer cannot pass as a success.
- Reproducibility: the single seeded generator fixes every random
  input; nothing is timed, so nothing is stochastic here.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: x.unfold(0, w, 1) and the slicing loop produce
  byte-identical window matrices of shape (n - w + 1, w); the
  first window equals the first w values (asserted).
- Exercise 2: the audit table reports shape, aliasing and
  contiguity for every expression, with the data_ptr-verified
  verdicts: basic slices alias the source, advanced (list) results
  do not. Saves figures/fig_card_17_slicing_ex2.png (non-blank)
  rendering the table.
- Exercise 3: the red channel drops the last axis, the strided
  downsample halves both spatial axes, x[None] prepends a batch axis
  and x[:, None] inserts a size-1 axis; the strided view is
  non-contiguous until .contiguous() is called, and values are
  preserved (asserted). Saves figures/fig_card_17_slicing_ex3.png
  (non-blank).
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_17_slicing_solutions.py

Saves figures/fig_card_17_slicing_ex2.png and
fig_card_17_slicing_ex3.png (Agg backend — headless-safe, nothing is
displayed).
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

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_17_slicing_module import (
    FIGURES_DIR,
    SEED,
    TensorSlicer,
    section,
)


# ======================================================================
# EXERCISE 1 — Sliding-window builder
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Builds sliding windows two ways — unfold and a slicing loop — and
    asserts they are identical.

    Attributes
    ----------
    n : int
        Length of the 1-D series.
    w : int
        Window width.
    """

    n: int = 12
    w: int = 4

    def run(self) -> torch.Tensor:
        """Build the window matrix both ways and cross-verify."""
        generator = torch.Generator().manual_seed(SEED)
        series = torch.randn(self.n, generator=generator)

        # Way 1: torch's unfold — a view stacking every window.
        via_unfold = series.unfold(0, self.w, 1)

        # Way 2: the explicit slicing loop the formula describes.
        windows: List[torch.Tensor] = []
        for t in range(self.n - self.w + 1):
            windows.append(series[t:t + self.w])
        via_loop = torch.stack(windows)

        assert via_unfold.shape == (self.n - self.w + 1, self.w), \
            "window matrix must be (num_windows, w)"
        assert torch.equal(via_unfold.contiguous(), via_loop), \
            "unfold and the slicing loop must agree entry for entry"
        assert torch.equal(via_unfold[0], series[:self.w]), \
            "window 0 must equal the first w values"

        print(f"[Ex1] series length {self.n}, window {self.w} -> "
              f"{tuple(via_unfold.shape)} windows")
        for t in range(3):
            print(f"[Ex1] window {t}: {[f'{v:.2f}' for v in via_unfold[t].tolist()]}")
        print(f"[Ex1] unfold == slicing loop: True (asserted); window 0 "
              "== series[:w]: True (asserted)")
        return via_unfold


# ======================================================================
# EXERCISE 2 — View/copy auditor
# ======================================================================

@dataclass
class Exercise2Solution:
    """
    Audits a spread of indexing expressions: shape, aliasing,
    contiguity — every verdict verified with data_ptr checks.
    """

    def run(self) -> List[Dict[str, object]]:
        """Produce the audit table for the expressions under test."""
        grid = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        lab = TensorSlicer(grid)
        # (name, expression result) pairs — the audit subjects.
        subjects: List[Tuple[str, torch.Tensor]] = [
            ("x[1]  (row)", grid[1]),
            ("x[:, 0]  (column)", grid[:, 0]),
            ("x[1:3, 2:4]  (block)", grid[1:3, 2:4]),
            ("x[::2, ::2]  (strided)", grid[::2, ::2]),
            ("x[:, None]  (newaxis)", grid[:, None]),
            ("x[[0, 2]]  (list)", grid[[0, 2]]),
            ("x[1, [0, 2, 4]]  (mixed)", grid[1, [0, 2, 4]]),
        ]
        report: List[Dict[str, object]] = []
        for name, result in subjects:
            rec = lab.audit(name, result)
            # data_ptr verification of the aliasing verdict itself.
            aliases = (result.untyped_storage().data_ptr()
                       == grid.untyped_storage().data_ptr())
            assert aliases == rec["shares_storage"], \
                f"audit verdict for {name} must match the pointer check"
            report.append(rec)
            print(f"[Ex2] {name:<22} shape={str(rec['shape']):<9} "
                  f"aliases={str(rec['shares_storage']):<5} "
                  f"contiguous={rec['contiguous']}")
        basic = [r for r in report if r["shares_storage"]]
        advanced = [r for r in report if not r["shares_storage"]]
        assert len(basic) == 5 and len(advanced) == 2, \
            "five basic views and two advanced copies are expected"
        print(f"[Ex2] verdict: {len(basic)} expressions alias the source "
              f"(views), {len(advanced)} are copies (advanced indexing)")
        return report

    def plot(self, report: List[Dict[str, object]],
             save_to: Optional[Path] = None) -> Path:
        """Render the audit table as a figure."""
        fig, ax = plt.subplots(figsize=(7.5, 3.8), constrained_layout=True)
        rows = [
            (str(rec["name"]), str(rec["shape"]),
             "yes" if rec["shares_storage"] else "NO (copy)",
             "yes" if rec["contiguous"] else "no")
            for rec in report
        ]
        ax.axis("off")
        table = ax.table(
            cellText=rows,
            colLabels=["indexing expression", "shape",
                       "aliases source", "contiguous"],
            cellLoc="left", loc="upper center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        ax.set_title("Exercise 2 — view/copy audit of indexing expressions",
                     fontsize=10)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_17_slicing_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Image channel ops
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Channel extraction, strided downsampling, axis promotion and the
    contiguity fix, on a seeded (H, W, 3) image block.

    Attributes
    ----------
    height : int
        Image height H.
    width : int
        Image width W.
    """

    height: int = 6
    width: int = 8

    def run(self) -> Dict[str, object]:
        """Run every channel op and assert every shape and value."""
        generator = torch.Generator().manual_seed(SEED)
        image = torch.rand(self.height, self.width, 3, generator=generator)

        red = image[..., 0]              # ellipsis: all leading axes
        down = image[::2, ::2, :]        # halve both spatial axes
        batched = image[None]            # prepend a batch axis
        promoted = image[:, None]        # (H, 1, W, 3)
        red_by_index = image[:, :, 0]    # the explicit spelling

        assert red.shape == (self.height, self.width), \
            "the channel axis must disappear"
        assert torch.equal(red, red_by_index), \
            "ellipsis and explicit spellings must agree"
        assert torch.equal(red, image[:, :, 0]), \
            "the red plane must equal the generated red values"
        assert down.shape == (self.height // 2, self.width // 2, 3), \
            "the strided downsample halves both spatial axes"
        assert torch.equal(down, image[::2, ::2, :]), "identity re-check"
        assert not down.is_contiguous(), \
            "the strided view must be non-contiguous"
        assert down.contiguous().is_contiguous(), \
            ".contiguous() must restore the layout promise"
        assert torch.equal(down.contiguous(), down), \
            "the contiguity fix must preserve values"
        assert batched.shape == (1, self.height, self.width, 3), \
            "x[None] prepends a size-1 batch axis"
        assert promoted.shape == (self.height, 1, self.width, 3), \
            "x[:, None] inserts a size-1 axis after rows"

        print(f"[Ex3] image shape            {tuple(image.shape)}")
        print(f"[Ex3] red = x[..., 0]        {tuple(red.shape)} "
              "(channel axis gone)")
        print(f"[Ex3] down = x[::2, ::2, :]  {tuple(down.shape)} "
              f"(contiguous: {down.is_contiguous()})")
        print(f"[Ex3] down.contiguous()       "
              f"contiguous: {down.contiguous().is_contiguous()}, "
              "values preserved (asserted)")
        print(f"[Ex3] x[None]                {tuple(batched.shape)} "
              "(batch axis)")
        print(f"[Ex3] x[:, None]             {tuple(promoted.shape)} "
              "(size-1 axis for broadcasting)")
        return {"image": image, "red": red, "down": down}

    def plot(self, results: Dict[str, object],
             save_to: Optional[Path] = None) -> Path:
        """Visualize the three channels and the downsampled grid."""
        image = results["image"]
        down = results["down"]
        fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6),
                                 constrained_layout=True)
        axes[0].imshow(image.numpy())
        axes[0].set_title(f"x (H, W, 3), {tuple(image.shape)}", fontsize=9)
        names = ("red x[..., 0]", "green x[..., 1]", "blue x[..., 2]")
        for ax, name, channel in zip(axes[1:4], names,
                                     (0, 1, 2)):
            ax.imshow(image[..., channel].numpy(), cmap="gray")
            ax.set_title(f"{name}: {tuple(image[..., channel].shape)}",
                         fontsize=9)
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle("Exercise 3 — image channel ops "
                     f"(downsampled grid: {tuple(down.shape)})")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_17_slicing_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Sliding-window builder")
    Exercise1Solution().run()

    section("EXERCISE 2 — View/copy auditor")
    ex2 = Exercise2Solution()
    report = ex2.run()
    fig2 = ex2.plot(report)
    print(f"[Ex2] figure saved: {fig2}")
    assert fig2.exists() and fig2.stat().st_size > 0

    section("EXERCISE 3 — Image channel ops")
    ex3 = Exercise3Solution()
    out3 = ex3.run()
    fig3 = ex3.plot(out3)
    print(f"[Ex3] figure saved: {fig3}")
    assert fig3.exists() and fig3.stat().st_size > 0

    section("DONE")
    print("figures/fig_card_17_slicing_ex2.png and "
          "fig_card_17_slicing_ex3.png written; "
          "all exercise self-checks passed")


if __name__ == "__main__":
    main()
