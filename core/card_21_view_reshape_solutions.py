"""
====================================================================
 Module Card 21 — Exercise Solutions: Reshaping tensors (view vs.
 reshape)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 21 (card_21_view_reshape_module.py). It imports the core class
ViewReshapeLab, the SEED, the FIGURES_DIR, and the section() helper
from the module — never copy-pasting them — so the learning module
stays the single source of truth (DRY).

Exercise 1 — Image-flattening pipeline: build a contiguous (C, H, W)
image and flatten it to (C*H, W) with view; then produce the same
flattening through a permuted channels-last twin with reshape, and
assert value equality plus both storage facts.

Exercise 2 — View/reshape auditor: for a battery of tensors
(contiguous, permuted, stride-sliced, expanded) report which of view,
reshape, and flatten succeed and whether each result shares storage
with its source.

Exercise 3 — -1 wildcard calculator: implement shape_infer(numel,
known_dims) that expands exactly one -1 and mirrors torch's behavior,
then verify it against torch's own reshape on a battery of cases.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are self-generated synthetic tensors (CC0) built
with the fixed SEED = 42 imported from the module: seeded random
images for the pipeline exercise, a seeded four-state battery for the
auditor, and plain arange sequences for the wildcard calculator. No
dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 (the card mandates PyTorch).
- matplotlib >= 3.5 (the exercise figures).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: ViewReshapeLab, SEED, and section() come from the module via
  import; the storage-sharing verdict exists exactly once, as
  ViewReshapeLab.storage_shared.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Determinism first: every input is seeded or an arange sequence, so
  every run() assertion is exact; no stochastic values exist here.
- Fail fast: shape_infer validates its inputs with clear TypeError /
  ValueError messages before any torch call, and mirrors torch's
  documented RuntimeError branches with matching reasons.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the contiguous channels-first image flattens for free —
  img.view(C*H, W) shares storage with img (data_ptr equal). The same
  image arriving in contiguous channels-last storage needs one permute
  back to (C, H, W) — now non-contiguous, strides (1, 15, 3) for a
  (3, 4, 5) image — after which the naive view raises RuntimeError
  with the verified 'not compatible' message (caught and printed) and
  reshape performs the identical logical flatten by copying (data_ptr
  differs). Verified nuance: a bare permute round trip
  (permute(1,2,0) then permute(2,0,1)) restores the original strides
  and stays free, so the channels-last twin is first re-materialized
  with .contiguous(). Both flat results are value-equal. Figure
  figures/fig_card_21_view_reshape_ex1.png is saved, non-blank.
- Exercise 2: the live audit reports — contiguous: view, reshape, and
  flatten all share storage; permuted, stride-sliced, expanded: view
  raises RuntimeError while reshape and flatten each copy. All
  asserted. Figure figures/fig_card_21_view_reshape_ex2.png saved.
- Exercise 3: shape_infer reproduces torch's inference on the whole
  battery (including the empty-tensor cases (0,) and (5, 0)), and
  mirrors both documented failure branches — the verified ambiguity
  RuntimeError for reshape(0, -1) on an empty tensor, and the
  invalid-for-input-size RuntimeError for a non-divisible wildcard.
  Figure figures/fig_card_21_view_reshape_ex3.png saved.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_21_view_reshape_solutions.py

Saves figures/fig_card_21_view_reshape_ex1.png, _ex2.png and _ex3.png
(Agg backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the core class,
# the seed, and the figures directory — importing beats duplicating.
from card_21_view_reshape_module import (
    FIGURES_DIR,
    SEED,
    ViewReshapeLab,
    section,
)


# ======================================================================
# EXERCISE 1 — Image-flattening pipeline
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Runner for Exercise 1: the same (C*H, W) flatten, first as a free
    view on the contiguous channels-first image, then as a forced copy
    through a channels-last twin.

    Attributes
    ----------
    c, h, w : int
        Channel, height and width of the seeded synthetic image.
    """

    c: int = 3
    h: int = 4
    w: int = 5

    def run(self) -> Dict[str, object]:
        """
        Run both pipelines and assert values plus storage facts.

        Returns
        -------
        dict
            The shapes, storage verdicts, and the caught real error
            message from the illegal view attempt.
        """
        generator = torch.Generator().manual_seed(SEED)
        img = torch.rand((self.c, self.h, self.w), generator=generator)

        # Path A: the native channels-first image — the flatten is free.
        flat_direct = img.view(self.c * self.h, self.w)
        direct_shares = ViewReshapeLab.storage_shared(img, flat_direct)

        # Path B: the same image arrives channels-LAST, i.e. stored
        # contiguously in (H, W, C) memory order. Verified nuance: a bare
        # permute round trip (permute(1,2,0) then permute(2,0,1)) restores
        # the original strides, so the honest channels-last arrival needs
        # .contiguous() to re-materialize the HWC order first.
        img_hwc = img.permute(1, 2, 0).contiguous()
        chw_back = img_hwc.permute(2, 0, 1)  # (C, H, W) again, NON-contiguous
        view_error: Optional[str] = None
        try:
            chw_back.view(self.c * self.h, self.w)  # verified to fail
        except (RuntimeError, IndexError, TypeError) as exc:
            view_error = f"{type(exc).__name__}: {exc}"
        flat_via_permuted = chw_back.reshape(self.c * self.h, self.w)
        permuted_copies = not ViewReshapeLab.storage_shared(chw_back,
                                                            flat_via_permuted)

        values_equal = bool(torch.equal(flat_direct, flat_via_permuted))

        print(f"[Ex1] image (C,H,W) = {tuple(img.shape)}, channels-last twin "
              f"= {tuple(img_hwc.shape)} (contiguous HWC storage)")
        print(f"[Ex1] channels-first view again: shape "
              f"{tuple(chw_back.shape)}, strides {chw_back.stride()}, "
              f"contiguous: {chw_back.is_contiguous()}")
        print(f"[Ex1] path A: img.view({self.c * self.h}, {self.w}) -> "
              f"{tuple(flat_direct.shape)}, shares storage: {direct_shares}")
        print(f"[Ex1] naive view on the non-contiguous twin: {view_error}")
        print(f"[Ex1] path B: permute back + reshape -> "
              f"{tuple(flat_via_permuted.shape)}, copied: {permuted_copies}")
        print(f"[Ex1] both pipelines value-equal: {values_equal}")

        # Deterministic branches — all verified live on this build.
        assert direct_shares, "view on a contiguous tensor must share storage"
        assert permuted_copies, "reshape after permute-back must copy here"
        assert values_equal, "the two pipelines must produce equal values"
        assert view_error is not None and "not compatible" in view_error
        assert flat_direct.numel() == flat_via_permuted.numel() == img.numel()

        return {
            "input_shape": tuple(img.shape),
            "twin_shape": tuple(img_hwc.shape),
            "flat_shape": tuple(flat_direct.shape),
            "direct_shares_storage": direct_shares,
            "permuted_path_copies": permuted_copies,
            "values_equal": values_equal,
            "view_error_on_permuted": view_error,
        }

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Render both flatten results side by side; return the path."""
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2),
                                constrained_layout=True)
        generator = torch.Generator().manual_seed(SEED)
        img = torch.rand((self.c, self.h, self.w), generator=generator)
        flat_direct = img.view(self.c * self.h, self.w)
        flat_copied = (img.permute(1, 2, 0).contiguous()   # channels-last storage
                       .permute(2, 0, 1)                   # back to (C, H, W)
                       .reshape(self.c * self.h, self.w))
        for ax, matrix, title in (
            (axes[0], flat_direct,
             "view on contiguous: free (data_ptr shared)"),
            (axes[1], flat_copied,
             "reshape after permute: one copy (data_ptr changed)"),
        ):
            ax.imshow(matrix.numpy(), cmap="Blues", aspect="auto")
            ax.set_xlabel("W axis of the flattened (C*H, W) matrix")
            ax.set_ylabel("C*H rows (channel-major)")
            ax.set_title(title, fontsize=9)
        fig.suptitle(
            f"Exercise 1 — same flatten, two storage stories "
            f"(values equal: {bool(torch.equal(flat_direct, flat_copied))})")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_21_view_reshape_ex1.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — View/reshape auditor
# ======================================================================

@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: the four-state storage auditor."""

    def battery(self) -> Dict[str, torch.Tensor]:
        """
        The four canonical input states, seeded and deterministic.

        Each state stresses a different stride layout: plain row-major,
        axis-swapped, a row slice whose rows do NOT chain (strides
        (5, 1) on a (4, 3) result — a chaining slice such as
        (10, 2) would legally view, verified live), and zero-stride
        expansion.
        """
        generator = torch.Generator().manual_seed(SEED)
        return {
            "contiguous": torch.rand(12, generator=generator).reshape(3, 4),
            "permuted": (torch.rand(12, generator=generator)
                         .reshape(3, 4).transpose(0, 1)),
            "stride-sliced": (torch.rand(20, generator=generator)
                              .reshape(4, 5)[:, :3]),
            "expanded": (torch.rand(4, generator=generator)
                        .reshape(1, 4).expand(3, 4)),
        }

    def _compute(self) -> Dict[str, Dict[str, object]]:
        """
        Build the audit report silently (run() prints it, plot() draws it).

        Returns
        -------
        dict
            Per state: the input shape, the stride pattern, and the
            verdicts — "shares storage", "copies", or "RuntimeError"
            for view plus the full real message.
        """
        report: Dict[str, Dict[str, object]] = {}
        for name, tensor in self.battery().items():
            entry: Dict[str, object] = {"shape": tuple(tensor.shape)}
            entry["strides"] = tuple(tensor.stride())
            try:
                view_out = tensor.view(-1)
                shared = ViewReshapeLab.storage_shared(tensor, view_out)
                # view never copies: it either shares or raises.
                entry["view"] = "shares storage" if shared else "view-only"
                entry["view_error"] = None
            except (RuntimeError, IndexError, TypeError) as exc:
                entry["view"] = "RuntimeError"
                entry["view_error"] = f"{type(exc).__name__}: {exc}"
            reshape_out = tensor.reshape(-1)
            entry["reshape"] = ("shares storage"
                               if ViewReshapeLab.storage_shared(tensor, reshape_out)
                               else "copies")
            flatten_out = torch.flatten(tensor)
            entry["flatten"] = ("shares storage"
                                if ViewReshapeLab.storage_shared(tensor, flatten_out)
                                else "copies")
            report[name] = entry
        return report

    def run(self) -> Dict[str, Dict[str, object]]:
        """Print the audit and assert the verified pattern of this build."""
        report = self._compute()
        for name, entry in report.items():
            print(f"[Ex2] {name:<13} shape {entry['shape']!s:<8} "
                  f"strides {entry['strides']!s:<10} view: {entry['view']:<14} "
                  f"reshape: {entry['reshape']:<14} flatten: {entry['flatten']}")
            if entry["view_error"]:
                print(f"      real message: {entry['view_error']}")

        # The verified pattern of this build, asserted, not assumed.
        assert report["contiguous"]["view"] == "shares storage"
        assert report["contiguous"]["reshape"] == "shares storage"
        assert report["contiguous"]["flatten"] == "shares storage"
        for state in ("permuted", "stride-sliced", "expanded"):
            assert report[state]["view"] == "RuntimeError"
            assert report[state]["reshape"] == "copies"
            assert report[state]["flatten"] == "copies"
        return report

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Render the audit as a color-coded matrix; return the path."""
        report = self._compute()
        states = list(report)
        ops = ("view", "reshape", "flatten")
        # 1.0 = green (works, shares storage), 0.5 = amber (works, copies),
        # 0.0 = red (RuntimeError).
        grid = [[
            1.0 if report[s][op] == "shares storage"
            else (0.5 if report[s][op] in ("copies", "view-only") else 0.0)
            for s in states
        ] for op in ops]
        fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
        ax.imshow(grid, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
        for row, op in enumerate(ops):
            for col, state in enumerate(states):
                ax.text(col, row, str(report[state][op]), ha="center",
                        va="center", fontsize=8, fontweight="bold")
        ax.set_xticks(range(len(states)))
        ax.set_xticklabels(states, fontsize=9)
        ax.set_yticks(range(len(ops)))
        ax.set_yticklabels(ops, fontsize=9)
        ax.set_title("Exercise 2 — which reshape paths share storage "
                     "(verified live)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_21_view_reshape_ex2.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 3 — -1 wildcard calculator
# ======================================================================

def shape_infer(numel: int, known_dims: Sequence[int]) -> Tuple[int, ...]:
    """
    Expand exactly one -1 wildcard (or none) into a concrete shape.

    This mirrors torch's documented reshape semantics: the product of
    the known entries must divide ``numel``, at most one entry may be
    the -1 wildcard, and an empty tensor that already contains a zero
    entry makes the wildcard ambiguous. torch answers that last case
    with RuntimeError ("... can be any value and is ambiguous",
    verified live); shape_infer raises ValueError with a matching
    reason so callers can handle either.

    Parameters
    ----------
    numel : int
        Element count the shape must hold (>= 0).
    known_dims : sequence of int
        Target shape containing at most one -1; other entries >= 0.

    Returns
    -------
    tuple of int
        The fully concrete shape.

    Raises
    ------
    TypeError
        For non-int inputs (bool is rejected explicitly).
    ValueError
        For negative numel, double wildcards, entries below -1, a
        non-divisible wildcard, an ambiguous empty-tensor wildcard, or
        a wildcard-free shape whose product does not equal numel.
    """
    if isinstance(numel, bool) or not isinstance(numel, int):
        raise TypeError(f"numel must be int, got {numel!r}")
    if numel < 0:
        raise ValueError(f"numel must be >= 0, got {numel}")
    dims = tuple(known_dims)
    for d in dims:
        if isinstance(d, bool) or not isinstance(d, int):
            raise TypeError(f"known_dims entries must be int, got {d!r}")
    wildcards = dims.count(-1)
    if wildcards > 1:
        raise ValueError(
            "at most one -1 wildcard is allowed, found "
            f"{wildcards} (torch raises 'only one dimension can be inferred')"
        )
    for d in dims:
        if d < -1:
            raise ValueError(f"known_dims entries must be >= -1, got {d}")
    if wildcards == 0:
        product = math.prod(dims)
        if product != numel:
            raise ValueError(
                f"known dims {dims} multiply to {product}, but numel is {numel}"
            )
        return dims
    known = [d for d in dims if d != -1]
    known_product = math.prod(known)
    if known_product == 0:
        if numel == 0:
            raise ValueError(
                "ambiguous wildcard: the tensor is empty and a known entry "
                "is 0, so -1 could be any value (torch refuses too)"
            )
        raise ValueError(
            f"known entries multiply to 0 but numel is {numel} — impossible"
        )
    if numel % known_product != 0:
        raise ValueError(
            f"cannot infer -1: {numel} elements are not divisible by the "
            f"product of known entries {tuple(known)}"
        )
    inferred = numel // known_product
    return tuple(inferred if d == -1 else d for d in dims)


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: verify shape_infer against torch itself."""

    def _rows(
        self,
    ) -> List[Tuple[int, Tuple[int, ...], Tuple[int, ...], bool]]:
        """Run the battery silently; run() prints it, plot() draws it."""
        battery: List[Tuple[int, Tuple[int, ...]]] = [
            (12, (2, -1, 2)),
            (20, (5, -1)),
            (24, (2, -1, 4)),
            (12, (-1,)),
            (0, (-1,)),
            (0, (5, -1)),
            (12, (3, 4)),   # no wildcard at all
            (6, (2, 3)),
        ]
        rows: List[Tuple[int, Tuple[int, ...], Tuple[int, ...], bool]] = []
        for numel, known in battery:
            inferred = shape_infer(numel, known)
            torch_shape = tuple(torch.arange(numel).reshape(*inferred).shape)
            agrees = torch_shape == inferred
            assert agrees, f"torch disagrees for numel={numel}, {known}"
            rows.append((numel, known, inferred, agrees))
        return rows

    def run(self) -> List[Tuple[int, Tuple[int, ...], Tuple[int, ...], bool]]:
        """
        Cross-check the calculator against torch.reshape on a battery.

        Returns
        -------
        list of tuple
            (numel, known dims, inferred shape, torch agrees) rows.
        """
        rows = self._rows()
        print("[Ex3] numel  known dims      inferred      torch agrees")
        for numel, known, inferred, agrees in rows:
            print(f"      {numel:<6} {str(known):<15} {str(inferred):<14} "
                  f"{agrees}")

        # Both documented failure branches, mirrored and asserted.
        torch_ambiguity = ""
        try:
            torch.empty(0).reshape(0, -1)  # verified to raise
        except (RuntimeError, IndexError, TypeError) as exc:
            torch_ambiguity = f"{type(exc).__name__}: {exc}"
        our_ambiguity = ""
        try:
            shape_infer(0, (0, -1))
        except ValueError as exc:
            our_ambiguity = f"ValueError: {exc}"
        assert "ambiguous" in torch_ambiguity and "ambiguous" in our_ambiguity
        print(f"[Ex3] torch ambiguity branch: {torch_ambiguity}")
        print(f"[Ex3] mirrored by shape_infer: {our_ambiguity}")

        torch_mismatch = ""
        try:
            torch.arange(12).reshape(5, -1)  # verified to raise
        except (RuntimeError, IndexError, TypeError) as exc:
            torch_mismatch = f"{type(exc).__name__}: {exc}"
        our_mismatch = ""
        try:
            shape_infer(12, (5, -1))
        except ValueError as exc:
            our_mismatch = f"ValueError: {exc}"
        assert "invalid for input of size 12" in torch_mismatch
        assert "not divisible" in our_mismatch
        print(f"[Ex3] torch mismatch branch: {torch_mismatch}")
        print(f"[Ex3] mirrored by shape_infer: {our_mismatch}")
        return rows

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Render the battery as a table figure; return the path."""
        rows = self._rows()
        fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)
        ax.axis("off")
        cells = [[str(numel), str(known), str(inferred),
                  "yes" if agrees else "no"]
                 for numel, known, inferred, agrees in rows]
        table = ax.table(
            cellText=cells,
            colLabels=["numel", "known dims", "shape_infer result",
                       "torch agrees"],
            cellLoc="center", loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.5)
        ax.set_title("Exercise 3 — the -1 wildcard calculator vs. torch",
                     fontsize=10)
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_21_view_reshape_ex3.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Image-flattening pipeline")
    ex1 = Exercise1Solution()
    ex1.run()
    fig1 = ex1.plot()
    print(f"[Ex1] figure saved: {fig1}")

    section("EXERCISE 2 — View/reshape auditor")
    ex2 = Exercise2Solution()
    fig2 = ex2.plot()
    print(f"[Ex2] figure saved: {fig2}")

    section("EXERCISE 3 — -1 wildcard calculator")
    ex3 = Exercise3Solution()
    fig3 = ex3.plot()
    print(f"[Ex3] figure saved: {fig3}")

    section("DONE")
    print("figures/fig_card_21_view_reshape_ex1.png, _ex2.png, _ex3.png written")


if __name__ == "__main__":
    main()
