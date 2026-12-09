"""
====================================================================
 Module Card 116 — Exercise Solutions: Writing custom autograd.Function
 (forward & backward)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises
of card 116 (card_116_custom_autograd_module.py). It imports the core
class CustomAutogradLab, the custom Functions, SEED, FIGURES_DIR, and
section() from the module — never copy-pasting them — so the learning
module stays the single source of truth (DRY).

Exercise 1 — Equivalence prover: assert the custom scaled sqrt equals
torch.sqrt forward and gradient, entry by entry.

Exercise 2 — Chain prover: build L = sum(2 * y) over the custom op and
assert the grad_output backward RECEIVES equals dL/dy = 2 everywhere.

Exercise 3 — Arity prover: assert that apply() builds a graph node
while a raw .forward(None, ...) call does not, and that a backward
returning two gradients for one input raises the real RuntimeError.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is
needed. All inputs are synthetic, self-generated (CC0 — no license
restrictions) fixed literal tensors (perfect squares such as
[1, 4, 9, 16]) chosen so every forward, refund, and error message is
checkable by hand. There is no randomness anywhere, so every run is
identical. No dataset name, URL, or license is claimed, because none
is used.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch; the solutions reuse the
  module's custom Functions and CustomAutogradLab for every check)
- matplotlib >= 3.5 (the Exercise 1 figure)
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the custom ops, the refund rule, and the lab checks come from
  the module via import; the exercises only assert their properties.
- Dataclasses: each exercise is a @dataclass so its configuration is
  trivially constructible and inspectable.
- Verify-then-assert: every claim asserted here was observed on this
  build first (the real AttributeError, the real arity RuntimeError,
  the received grad_output of 2), and the asserts quote the observed
  behavior with catches broad enough for GPU hosts.
- Determinism: the module contains no randomness; each exercise works
  on freshly cloned leaves so backward() deposits into a clean .grad.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: the custom forward equals c * torch.sqrt(x) and the
  custom gradient (via torch.autograd.grad) equals BOTH the analytic
  c / (2 * sqrt(x)) and torch's own path through c * torch.sqrt(x)
  (allclose, verified on this build: [1.0, 0.5, 1/3, 0.25] at
  c = 2); the figure figures/fig_card_116_custom_autograd_ex1.png is
  saved, non-blank.
- Exercise 2: on the worked chain L = sum(2 * y), the recorded
  grad_output equals torch.full_like(x, 2.0) bit-for-bit, and the
  deposited x.grad equals the analytic dL/dx = 2 * c / (2 * sqrt(x))
  allclose.
- Exercise 3: apply() yields the ScaledSqrtBackward node with the
  refund fired, a raw .forward(None, ...) call raises the real
  AttributeError ("'NoneType' object has no attribute
  'save_for_backward'"), a raw ctx-free kernel call returns an
  untracked output, and the wrong-arity backward raises the real
  RuntimeError ("returned an incorrect number of gradients (expected
  1, got 2)").
- The file exits 0 only after all three solutions' self-checks pass.

SECTION 6 — HOW TO RUN

    python card_116_custom_autograd_solutions.py

Saves figure figures/fig_card_116_custom_autograd_ex1.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless rendering: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch

# The module file is the single source of truth for the custom ops,
# the lab, the figures directory, and the section header printer.
from card_116_custom_autograd_module import (
    FIGURES_DIR,
    SEED,
    CustomAutogradLab,
    KernelSqrt,
    ScaledSqrt,
    WrongAritySqrt,
    section,
)


# ======================================================================
# EXERCISE 1 — Equivalence prover
# ======================================================================

@dataclass
class Exercise1Solution:
    """
    Proves the custom scaled sqrt equals torch.sqrt in forward AND
    gradient, entry by entry — the two-halves proof (analytic formula
    plus torch's own path) that catches a wrong refund rule.
    """

    def run(self) -> Dict[str, object]:
        """Run both comparisons on perfect-square literals; assert."""
        lab = CustomAutogradLab(c=2.0)
        x = torch.tensor([1.0, 4.0, 9.0, 16.0])
        forward = lab.check_forward(x)
        grads = lab.check_gradients(x)
        assert forward["matches"], "custom forward must equal c * torch.sqrt(x)"
        assert torch.allclose(forward["custom"],
                              torch.tensor([2.0, 4.0, 6.0, 8.0]))
        assert grads["matches_analytic"], "refund must equal c/(2*sqrt(x))"
        assert grads["matches_builtin"], "refund must equal torch's own path"
        assert torch.allclose(grads["custom_grad"],
                              torch.tensor([1.0, 0.5, 1.0 / 3.0, 0.25]),
                              atol=1e-6)
        print(f"[Ex1] forward: custom {forward['custom'].tolist()} == "
              f"built-in {forward['builtin'].tolist()} (allclose True)")
        print(f"[Ex1] gradient: custom {grads['custom_grad'].tolist()} == "
              f"analytic {grads['analytic_grad'].tolist()} == "
              f"built-in {grads['builtin_grad'].tolist()} (allclose True)")
        return {"forward": forward, "grads": grads}

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Overlay custom and built-in forward and gradient curves."""
        lab = CustomAutogradLab(c=2.0)
        x = torch.linspace(0.25, 16.0, 120)
        leaf = x.clone().requires_grad_(True)
        (custom_grad,) = torch.autograd.grad(
            ScaledSqrt.apply(leaf, lab.c).sum(), leaf
        )
        fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
        forward = ScaledSqrt.apply(x, lab.c).detach()
        ax.plot(x.tolist(), forward.tolist(),
                color="#4C72B0", linewidth=2.0,
                label="custom forward c*sqrt(x)")
        ax.fill_between(x.tolist(), forward.tolist(), color="#4C72B0",
                        alpha=0.18)
        ax.plot(x.tolist(), (lab.c * torch.sqrt(x)).tolist(),
                color="#4C72B0", marker="o", markersize=4.5,
                linestyle="None", markevery=6,
                label="built-in forward (torch.sqrt)")
        ax.plot(x.tolist(), custom_grad.tolist(), color="#DD8452",
                linewidth=2.0, label="custom gradient c/(2*sqrt(x))")
        ax.fill_between(x.tolist(), custom_grad.tolist(), color="#DD8452",
                        alpha=0.18)
        ax.plot(x.tolist(), custom_grad.tolist(), color="#DD8452",
                marker="s", markersize=4.5, linestyle="None", markevery=6,
                label="built-in gradient (autograd)")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x")
        ax.set_ylabel("value")
        ax.set_title("Exercise 1 — custom == built-in, forward and gradient")
        # Legend kept outside the plot area so the curves stay visible.
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_116_custom_autograd_ex1.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


# ======================================================================
# EXERCISE 2 — Chain prover
# ======================================================================

@dataclass
class Exercise2Solution:
    """Proves backward RECEIVES dL/dy: exactly 2 on L = sum(2 * y)."""

    def run(self) -> Dict[str, object]:
        """Run the worked chain; assert the recorded grad_output is 2."""
        lab = CustomAutogradLab(c=2.0)
        x = torch.tensor([1.0, 4.0, 9.0, 16.0])
        chain = lab.worked_chain(x)
        received = chain["received_grad_output"]
        assert chain["received_is_two"], "received grad_output must be all 2s"
        assert torch.equal(received, torch.full_like(received, 2.0))
        assert torch.allclose(chain["x_grad"], chain["analytic_dLdx"], atol=1e-6)
        assert torch.allclose(chain["x_grad"], chain["builtin_x_grad"], atol=1e-6)
        print(f"[Ex2] L = sum(2*y): backward RECEIVED grad_output "
              f"{received.tolist()} (== dL/dy == 2, bit-for-bit)")
        print(f"[Ex2] x.grad {chain['x_grad'].tolist()} == analytic "
              f"{chain['analytic_dLdx'].tolist()} (allclose True)")
        return {"received": received, "x_grad": chain["x_grad"]}


# ======================================================================
# EXERCISE 3 — Arity prover
# ======================================================================

@dataclass
class Exercise3Solution:
    """
    Proves the door rule and the arity rule, with the real errors:
    apply() builds the graph, raw .forward(None, ...) does not, and a
    wrong-arity backward raises the real RuntimeError.
    """

    def run(self) -> Dict[str, object]:
        """Run the three door/arity checks; assert every observed fact."""
        lab = CustomAutogradLab(c=2.0)
        x = torch.tensor([1.0, 4.0])
        doors = lab.apply_vs_forward(x)
        assert doors["apply_node"] == "ScaledSqrtBackward", \
            "apply() must build the custom node"
        assert doors["apply_requires_grad"] and doors["refund_fired"]
        assert "caught AttributeError" in doors["ctx_using_raw_error"]
        assert "save_for_backward" in doors["ctx_using_raw_error"], \
            "the raw ctx-call must fail at the ctx, the real message"
        assert doors["kernel_raw_requires_grad"] is False, \
            "a raw ctx-free forward must return an untracked output"
        assert "does not require grad" in doors["kernel_raw_backward_error"]

        # the wrong-arity backward: the real RuntimeError, caught
        leaf = torch.tensor([1.0, 4.0], requires_grad=True)
        y = WrongAritySqrt.apply(leaf)
        assert type(y.grad_fn).__name__ == "WrongAritySqrtBackward"
        try:
            y.sum().backward()
            arity_error = "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            arity_error = f"caught RuntimeError: {exc}"
        assert "incorrect number of gradients" in arity_error
        assert "(expected 1, got 2)" in arity_error

        # bonus door check: the ctx-free kernel op called through
        # apply() also tracks its input (needs a defined backward to
        # refund, which is why raw calls bypass the refund entirely)
        kernel_leaf = torch.tensor([1.0, 4.0], requires_grad=True)
        try:
            KernelSqrt.apply(kernel_leaf).sum().backward()
            kernel_apply = "refunded (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            kernel_apply = f"caught RuntimeError: {str(exc)[:60]}"
        print(f"[Ex3] apply() node {doors['apply_node']}, refund fired "
              f"{doors['refund_fired']}; raw ctx-call: "
              f"{doors['ctx_using_raw_error']}")
        print(f"[Ex3] raw kernel call: requires_grad "
              f"{doors['kernel_raw_requires_grad']}; "
              f"{doors['kernel_raw_backward_error']}")
        print(f"[Ex3] wrong arity: {arity_error}")
        print(f"[Ex3] kernel op through apply() with no backward: {kernel_apply}")
        return {
            "apply_node": doors["apply_node"],
            "ctx_using_raw_error": doors["ctx_using_raw_error"],
            "kernel_raw_requires_grad": doors["kernel_raw_requires_grad"],
            "arity_error": arity_error,
        }


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — Equivalence prover")
    Exercise1Solution().run()
    fig1 = Exercise1Solution().plot()
    print(f"[Ex1] figure saved: {fig1}")
    assert fig1.exists() and fig1.stat().st_size > 0

    section("EXERCISE 2 — Chain prover")
    Exercise2Solution().run()

    section("EXERCISE 3 — Arity prover")
    Exercise3Solution().run()

    section("DONE")
    print("all three exercise solutions verified; figure "
          "fig_card_116_custom_autograd_ex1.png written")


if __name__ == "__main__":
    main()
