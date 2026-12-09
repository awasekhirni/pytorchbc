"""
====================================================================
 Module Card 03 — Exercise Solutions: Initialize zero, ones, and
 empty tensors
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 03 (card_03_zeros_ones_empty_module.py). It imports the core
class ConstantTensorFactory, SEED, FIGURES_DIR and section() from
the module — never copy-pasting them — so the learning module stays
the single source of truth (DRY).

Exercise 1 — Allocation-time scaling benchmark: measure median
allocation times for zeros, ones and empty across sizes 10^5, 10^6
and 10^7 and plot the scaling.

Exercise 2 — Image-canvas factory: build a zeros((H, W, 3)) float32
canvas and paint a two-channel gradient plus a constant channel
using slicing.

Exercise 3 — Safe allocator with an acknowledgement flag: implement
alloc(shape, fill) that refuses to return an unread empty tensor
unless acknowledge_uninitialized=True is passed.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed — the card's input is a shape tuple plus dtype. All inputs
are self-generated synthetic values (CC0): fixed size triples for
the benchmark, a deterministic gradient canvas, and one seeded
eight-element random buffer (fixed SEED = 42 imported from the
module) that proves the allocate-then-overwrite pattern with
assertable data. No dataset name, URL or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 1 and Exercise 2 figures)
- Standard library otherwise: dataclasses, pathlib, typing.
- numpy is deliberately absent, exactly as in the module: nothing in
  this card consumes arrays.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ConstantTensorFactory, SEED, FIGURES_DIR and section() come
  from the module via import; the safe allocator delegates every
  happy path to the factory's public methods instead of duplicating
  validation.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration (sizes, canvas geometry).
- Dependency injection: SafeAllocator holds the factory it delegates
  to, so tests can inject a differently configured factory.
- Determinism where possible, honest labels where not: the seeded
  buffer, canvas corners and fill values are asserted; wall-clock
  timings are stochastic and are printed as indicative and never
  asserted.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: prints the median allocation time of zeros, ones and
  empty at each of three sizes (on this sandbox zeros/ones grow into
  the single-digit milliseconds at 10^7 while empty stays effectively
  free — stochastic — indicative, never asserted), verifies each
  allocated tensor's shape element count (asserted), and saves
  figures/fig_card_03_zeros_ones_empty_ex1.png, a log-log scaling
  plot.
- Exercise 2: a (48, 64, 3) float32 canvas whose red channel rises
  left-to-right, green channel top-to-bottom and blue channel holds
  0.25; the four corner pixels are exactly ([0, 0, 0.25], [1, 0,
  0.25], [0, 1, 0.25], [1, 1, 0.25]) — asserted — and
  figures/fig_card_03_zeros_ones_empty_ex2.png shows the canvas.
- Exercise 3: the allocator refuses an empty request with
  ValueError naming the acknowledgement flag (asserted), honors the
  flag, serves zeros/ones/number fills with correct values (asserted)
  and forwards shape validation to the factory (negative dimension
  raises ValueError — asserted).
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_03_zeros_ones_empty_solutions.py

Saves figures/fig_card_03_zeros_ones_empty_ex1.png and
figures/fig_card_03_zeros_ones_empty_ex2.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file stays the single source of truth for the core class,
# the seed and the figures directory — importing beats duplicating (DRY).
from card_03_zeros_ones_empty_module import (
    FIGURES_DIR,
    SEED,
    ConstantTensorFactory,
    section,
)


def _median_ms(fn: Callable[[], object], repeats: int = 5) -> float:
    """Median wall-clock duration of fn() in ms — indicative, never asserted."""
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


# ======================================================================
# EXERCISE 1 — Allocation-time scaling benchmark
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Measures how allocation time scales with element count for
    zeros, ones and empty, and plots the trend.

    Attributes
    ----------
    sizes : tuple of int
        Element counts spanning three decades; 10^7 float32 values
        is ~40 MB, large enough to see the linear trend while the
        whole benchmark stays seconds-fast.
    repeats : int
        Timed runs per (kind, size); the median is reported.
    """

    sizes: Tuple[int, ...] = (10**5, 10**6, 10**7)
    repeats: int = 5

    def run(self) -> Dict[str, Dict[int, float]]:
        """
        Time every (kind, size) pair and return the medians.

        Deterministic facts are asserted (each allocation really has
        the requested element count, and a seeded overwrite into a
        fresh empty block round-trips exactly); timings are printed
        as stochastic — indicative and never asserted.
        """
        factory = ConstantTensorFactory(dtype=torch.float32)
        kinds: Dict[str, Callable[[int], torch.Tensor]] = {
            "zeros": factory.zeros,
            "ones": factory.ones,
            "empty": factory.empty,
        }
        medians: Dict[str, Dict[int, float]] = {}
        for size in self.sizes:
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ValueError(f"sizes must be positive ints, got {size!r}")
        for name, allocator in kinds.items():
            medians[name] = {}
            for size in self.sizes:
                medians[name][size] = _median_ms(
                    lambda n=size, fn=allocator: fn((n,)), self.repeats)
                print(f"[Ex1] {name:<6} {size:>9,} elements: median "
                      f"{medians[name][size]:.3f} ms (stochastic — indicative)")
            # Structural check: the allocator honours the size it was given.
            assert allocator((self.sizes[-1],)).numel() == self.sizes[-1], name

        # Seeded input proving the intended use of empty: allocate the
        # block, then overwrite every element before the first read.
        generator = torch.Generator().manual_seed(SEED)
        source = torch.rand(8, generator=generator)
        block = factory.empty((8,))
        block.copy_(source)  # overwrite BEFORE reading — the safe pattern
        assert torch.equal(block, source), "seeded overwrite must round-trip"
        print(f"[Ex1] seeded overwrite into an empty block: "
              f"{block.tolist()[:3]}... (deterministic, asserted)")
        return medians

    def plot(self, medians: Dict[str, Dict[int, float]],
             save_to: Optional[Path] = None) -> Path:
        """Log-log scaling plot: median time vs element count."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        colors = {"zeros": "#1f77b4", "ones": "#2e7d32", "empty": "#ef6c00"}
        for name, per_size in medians.items():
            sizes = sorted(per_size)
            ax.plot(sizes, [per_size[s] for s in sizes], marker="o",
                    color=colors.get(name, "#333333"), label=name)
        ax.set_xscale("log")
        ax.set_yscale("log")
        # Gridlines: log-log trends are hard to read — and to verify —
        # without decade guides.
        ax.grid(True, which="major", alpha=0.4)
        ax.grid(True, which="minor", alpha=0.15)
        ax.set_xlabel("elements allocated (log scale)")
        ax.set_ylabel("median allocation time (ms, log scale)")
        ax.set_title("Exercise 1 — allocation-time scaling (stochastic — indicative)")
        # Legend outside the axes: the data lines stay visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_03_zeros_ones_empty_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Image-canvas factory
# ======================================================================

@dataclass
class ImageCanvasFactory:
    """
    Builds a zeros((H, W, 3)) float32 canvas and paints it with
    slicing: a horizontal red gradient, a vertical green gradient
    and a constant blue channel.

    Attributes
    ----------
    height, width : int
        Canvas geometry in pixels.
    """

    height: int = 48
    width: int = 64

    def __post_init__(self) -> None:
        """Validate the geometry before allocating anything."""
        for name, value in (("height", self.height), ("width", self.width)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

    def build(self, factory: Optional[ConstantTensorFactory] = None
              ) -> torch.Tensor:
        """
        Return the painted canvas (deterministic: every pixel is
        exactly computable from the slicing assignments).
        """
        factory = factory if factory is not None else ConstantTensorFactory(
            dtype=torch.float32)
        canvas = factory.zeros((self.height, self.width, 3))
        # Broadcasting stretches a row vector across every row...
        canvas[:, :, 0] = torch.linspace(0.0, 1.0, self.width)
        # ...and a column vector down every column.
        canvas[:, :, 1] = torch.linspace(0.0, 1.0, self.height)[:, None]
        canvas[:, :, 2] = 0.25  # a constant channel via a plain scalar
        return canvas


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: build the canvas, verify it, show it."""

    def run(self) -> torch.Tensor:
        """Build the canvas and assert its deterministic corners."""
        canvas = ImageCanvasFactory().build()
        assert canvas.shape == (48, 64, 3), "canvas shape"
        assert canvas.dtype == torch.float32, "explicit dtype discipline"
        assert not bool(torch.isnan(canvas).any()), "canvas must be finite"
        corners = {
            "top-left": canvas[0, 0].tolist(),
            "top-right": canvas[0, -1].tolist(),
            "bottom-left": canvas[-1, 0].tolist(),
            "bottom-right": canvas[-1, -1].tolist(),
        }
        for name, rgb in corners.items():
            print(f"[Ex2] {name:>13} corner: {rgb}")
        assert corners["top-left"] == [0.0, 0.0, 0.25]
        assert corners["top-right"] == [1.0, 0.0, 0.25]
        assert corners["bottom-left"] == [0.0, 1.0, 0.25]
        assert corners["bottom-right"] == [1.0, 1.0, 0.25]
        print(f"[Ex2] channels painted by slicing; blue channel constant "
              f"{canvas[0, 0, 2].item()} everywhere")
        assert bool((canvas[:, :, 2] == 0.25).all()), "constant channel"
        return canvas

    def plot(self, canvas: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """Render the painted canvas as an image."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        ax.imshow(canvas.numpy())
        ax.set_xlabel("x (red gradient left to right)")
        ax.set_ylabel("y (green gradient top to bottom)")
        ax.set_title("Exercise 2 — zeros((H, W, 3)) canvas painted by slicing")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_03_zeros_ones_empty_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — Safe allocator with an acknowledgement flag
# ======================================================================

@dataclass
class SafeAllocator:
    """
    An allocator that refuses to hand back an unread empty tensor
    unless the caller explicitly acknowledges the risk.

    Every happy path delegates to the module's public factory methods,
    so shape validation and the always-explicit dtype discipline are
    reused, not duplicated.
    """

    factory: ConstantTensorFactory = field(
        default_factory=lambda: ConstantTensorFactory(dtype=torch.float32))

    def alloc(self, shape, fill: Union[str, int, float, None] = "zeros",
              acknowledge_uninitialized: bool = False) -> torch.Tensor:
        """
        Allocate a tensor filled according to ``fill``.

        Parameters
        ----------
        shape : tuple of int
            Validated by the factory (negative/float/bool dimensions
            raise before torch is called).
        fill : "zeros" | "ones" | number | None
            None means torch.empty — permitted only when
            acknowledge_uninitialized is True.
        acknowledge_uninitialized : bool
            The caller's written proof that every element will be
            overwritten before the first read.

        Raises
        ------
        ValueError
            If fill is None and the caller has not acknowledged the
            uninitialized-memory risk.
        TypeError
            If fill is not one of the documented options, or if the
            factory rejects the shape or fill value.
        """
        if fill is None:
            if not acknowledge_uninitialized:
                raise ValueError(
                    "refusing to return an unread empty tensor of shape "
                    f"{shape}: pass acknowledge_uninitialized=True only "
                    "after guaranteeing every element is overwritten "
                    "before the first read"
                )
            return self.factory.empty(shape)
        if fill == "zeros":
            return self.factory.zeros(shape)
        if fill == "ones":
            return self.factory.ones(shape)
        if isinstance(fill, bool) or not isinstance(fill, (int, float)):
            raise TypeError(
                "fill must be 'zeros', 'ones', None (empty, acknowledged) "
                f"or a number, got {fill!r}"
            )
        return self.factory.full(shape, fill)


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: refusal, acknowledgement, happy paths."""

    def run(self) -> None:
        """Demonstrate and assert every branch of the safe allocator."""
        allocator = SafeAllocator()

        try:
            allocator.alloc((2, 2), fill=None)
        except ValueError as exc:
            print(f"[Ex3] refusal: {exc}")
            assert "acknowledge_uninitialized" in str(exc), "flag named"
        else:  # pragma: no cover — the refusal must fire
            raise AssertionError("unacknowledged empty was not refused")

        acknowledged = allocator.alloc((2, 2), fill=None,
                                       acknowledge_uninitialized=True)
        assert acknowledged.shape == (2, 2), "acknowledged empty shape"
        print(f"[Ex3] acknowledged empty -> shape {tuple(acknowledged.shape)}, "
              "values still not guaranteed — overwrite before reading")
        acknowledged.fill_(0.0)  # the safe pattern, applied immediately
        assert bool((acknowledged == 0).all()), "overwrite made it readable"

        zeros = allocator.alloc((3,), fill="zeros")
        ones = allocator.alloc((3,), fill="ones")
        number = allocator.alloc((3,), fill=2.5)
        assert bool((zeros == 0).all()) and zeros.shape == (3,)
        assert bool((ones == 1).all()), "ones fill"
        assert bool((number == 2.5).all()), "number fill"
        print("[Ex3] fills served: zeros / ones / 2.5 — all asserted")

        try:
            allocator.alloc((-1, 3), fill="zeros")
        except ValueError as exc:
            print(f"[Ex3] factory validation forwarded: {exc}")
            assert "non-negative" in str(exc), "negative dimension named"
        else:  # pragma: no cover
            raise AssertionError("negative dimension was not rejected")

        try:
            allocator.alloc((2,), fill="nope")
        except TypeError as exc:
            print(f"[Ex3] unknown fill rejected: {exc}")
        else:  # pragma: no cover
            raise AssertionError("unknown fill was not rejected")


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Allocation-time scaling benchmark")
    ex1 = Exercise1Solution()
    medians = ex1.run()
    fig1 = ex1.plot(medians)
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — Image-canvas factory")
    ex2 = Exercise2Solution()
    canvas = ex2.run()
    fig2 = ex2.plot(canvas)
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — Safe allocator with an acknowledgement flag")
    Exercise3Solution().run()

    section("DONE")
    print("figures/fig_card_03_zeros_ones_empty_ex1.png + "
          "figures/fig_card_03_zeros_ones_empty_ex2.png written")


if __name__ == "__main__":
    main()
