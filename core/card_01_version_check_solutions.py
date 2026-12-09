"""
====================================================================
 Module Card 01 — Exercise Solutions: Check PyTorch version & CUDA
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — EXERCISE RECAP

This file contains complete, tested solutions to the three exercises of
card 01 (card_01_version_check_module.py). It imports the core class
EnvironmentProbe from the module — never copy-pasting it — so the
learning module stays the single source of truth (DRY).

Exercise 1 — JSON environment report: extend EnvironmentProbe with a
to_dict() method that is JSON-serializable and write it to
environment_report.json with sorted keys.

Exercise 2 — Compute-capability gate: implement
require_compute_capability(min_major, min_minor) that returns the
detected capability tuple, or raises RuntimeError when CUDA is absent
or the GPU is older than requested.

Exercise 3 — Cross-device speed probe: time a small matrix
multiplication on every available device and plot the result.

SECTION 2 — SOURCE DATASETS

Same provenance as the module: no external dataset exists or is needed.
All inputs are self-generated synthetic values (CC0) built with the
fixed SEED = 42 imported from the module: one random square matrix for
the timing exercise and injected capability tuples for deterministic
gate tests. No dataset name, URL, or license is claimed.

SECTION 3 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 (the card mandates PyTorch)
- matplotlib >= 3.5 (Exercise 3 figure)
- Standard library otherwise: json, time, dataclasses, pathlib, typing.

SECTION 4 — DESIGN PRINCIPLES

- DRY: the EnvironmentProbe and SEED come from the module via import;
  the JSON writer exists once; the device list is computed once per run.
- Dataclasses: every exercise is a @dataclass so it is trivially
  instantiable with its own configuration.
- Dependency injection: CapabilityGate accepts an injected capability
  tuple, making deterministic tests possible without monkey-patching
  torch internals.
- Determinism where possible, honest labels where not: seeds are fixed;
  wall-clock timings are stochastic and are printed as indicative only.

SECTION 5 — EXPECTED OUTCOMES

- Exercise 1: writes environment_report.json next to this file with
  sorted keys; on this CPU-only sandbox it contains "cuda_available":
  false and a torch_version like "2.15.0+cpu"; re-loading the file with
  json.loads succeeds.
- Exercise 2: on a CUDA host the gate returns the real capability
  tuple; on this CPU-only sandbox require() raises RuntimeError("...
  no CUDA device ...") which the demo catches and prints; an injected
  old capability (6, 1) also raises, and (8, 0) against a minimum of
  (7, 0) passes — both verified deterministically.
- Exercise 3: prints one median timing per available device (only
  "cpu" on this sandbox, tolerance: timings vary run to run) and saves
  figures/fig_card_01_version_check_ex3.png, non-blank.
- The file exits 0 only after all three solution self-checks pass.

SECTION 6 — HOW TO RUN

    python card_01_version_check_solutions.py

Writes environment_report.json and figures/fig_card_01_version_check_ex3.png
(Agg backend — headless-safe, nothing is displayed).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import json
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

# The module file is the single source of truth for the core class, the
# seed, and the figures directory — importing beats duplicating (DRY).
from card_01_version_check_module import (
    FIGURES_DIR,
    SEED,
    EnvironmentProbe,
    section,
)


# ======================================================================
# EXERCISE 1 — JSON environment report
# ======================================================================

@dataclass
class JsonEnvironmentProbe(EnvironmentProbe):
    """
    An EnvironmentProbe whose report survives a round-trip through JSON.

    Subclassing keeps the original module untouched while reusing every
    fact it already collects — the object-oriented way to "extend with
    a to_dict() method".
    """

    def to_dict(self) -> Dict[str, object]:
        """
        Return the environment report as a JSON-serializable dict.

        json.dumps chokes on tuples and None-in-mixed contexts is fine,
        but tuples are not: the capability becomes a "major.minor"
        string, which is also the friendlier format for humans.
        """
        report = self.report()
        capability = report.get("compute_capability")
        if isinstance(capability, tuple):
            report["compute_capability"] = ".".join(str(part) for part in capability)
        # Anything still non-JSON-native is stringified defensively:
        # a report writer must never crash on a surprising value type.
        return {
            key: (value if isinstance(value, (str, int, float, bool, type(None)))
                  else str(value))
            for key, value in report.items()
        }

    def save(self, path: Optional[Path] = None) -> Path:
        """
        Write the report with sorted keys; return the path written.

        Sorted keys make consecutive runs diff-able — two reports from
        the same machine differ only where the machine truly differs.
        """
        target = Path(path) if path else Path(__file__).resolve().parent / "environment_report.json"
        target.write_text(
            json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return target


@dataclass
class Exercise1Solution:
    """Runner for Exercise 1: produce and verify the JSON report."""

    out_path: Optional[Path] = None

    def run(self) -> Dict[str, object]:
        """Write environment_report.json and return the parsed round-trip."""
        probe = JsonEnvironmentProbe()
        written = probe.save(self.out_path)
        # Round-trip immediately: a report that cannot be re-loaded is a
        # false deliverable, and catching that here costs one line.
        loaded = json.loads(written.read_text(encoding="utf-8"))
        assert loaded == probe.to_dict(), "JSON round-trip mismatch"
        print(f"[Ex1] report written: {written}")
        print(f"[Ex1] cuda_available = {loaded['cuda_available']}, "
              f"torch_version = {loaded['torch_version']}")
        assert written.exists() and written.stat().st_size > 0
        return loaded


# ======================================================================
# EXERCISE 2 — Compute-capability gate
# ======================================================================

@dataclass
class CapabilityGate:
    """
    Raises RuntimeError unless the GPU's compute capability is new enough.

    The capability can be injected: real hardware probing when
    ``capability`` is None, deterministic injected tuples for tests.
    Dependency injection replaces fragile monkey-patching of torch.
    """

    min_major: int = 7
    min_minor: int = 0
    capability: Optional[Tuple[int, int]] = None  # None -> probe the real device

    def detected(self) -> Optional[Tuple[int, int]]:
        """Real probed capability, or the injected one for testing."""
        if self.capability is not None:
            return self.capability
        return EnvironmentProbe().compute_capability()

    def require(self) -> Tuple[int, int]:
        """
        Return the capability tuple, or raise RuntimeError with a reason.

        Raises
        ------
        RuntimeError
            When CUDA is absent, or when the detected capability is
            older than (min_major, min_minor). Tuples compare
            lexicographically, which is exactly the version-ordering
            semantics capability numbers need.
        """
        cap = self.detected()
        if cap is None:
            raise RuntimeError(
                "compute capability unavailable: no CUDA device is visible"
            )
        if cap < (self.min_major, self.min_minor):
            raise RuntimeError(
                f"GPU capability {cap} is below the required "
                f"minimum ({self.min_major}, {self.min_minor})"
            )
        return cap


@dataclass
class Exercise2Solution:
    """Runner for Exercise 2: demonstrate every branch of the gate."""

    def run(self) -> Dict[str, str]:
        """Exercise the gate on real hardware plus two injected cases."""
        outcomes: Dict[str, str] = {}

        # Real hardware branch: on this CPU-only sandbox this raises.
        gate = CapabilityGate(min_major=7, min_minor=0)
        try:
            cap = gate.require()
            outcomes["real device"] = f"allowed, capability {cap}"
        except RuntimeError as exc:
            outcomes["real device"] = f"RuntimeError: {exc}"

        # Injected old GPU: must raise, deterministically.
        try:
            CapabilityGate(min_major=7, min_minor=0,
                           capability=(6, 1)).require()
            outcomes["old GPU (6,1)"] = "allowed (WRONG — should have raised)"
        except RuntimeError as exc:
            outcomes["old GPU (6,1)"] = f"RuntimeError: {exc}"

        # Injected modern GPU: must pass, deterministically.
        allowed = CapabilityGate(min_major=7, min_minor=0,
                                 capability=(8, 0)).require()
        outcomes["modern GPU (8,0)"] = f"allowed, capability {allowed}"

        for label, result in outcomes.items():
            print(f"[Ex2] {label:<18} -> {result}")

        # The two deterministic branches must hold on every machine.
        assert "RuntimeError" in outcomes["old GPU (6,1)"]
        assert outcomes["modern GPU (8,0)"].startswith("allowed")
        assert "real device" in outcomes
        return outcomes


# ======================================================================
# EXERCISE 3 — Cross-device speed probe
# ======================================================================

@dataclass
class DeviceSpeedProbe:
    """
    Times one small matmul per available device and plots the medians.

    Attributes
    ----------
    n : int
        Side length of the demo matrix.
    repeats : int
        Timed runs per device; the median is reported because a single
        first call is dominated by lazy-initialization overhead.
    """

    n: int = 256
    repeats: int = 20

    def available_devices(self) -> List[str]:
        """Devices worth timing: cpu always, cuda only when present."""
        probe = EnvironmentProbe()
        devices = ["cpu"]
        if probe.cuda_available():
            devices.append("cuda")  # a second timed GPU would be cuda:1 etc.
        return devices

    def timings_ms(self) -> Dict[str, float]:
        """Median matmul time in ms for each available device."""
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        matrix = torch.rand((self.n, self.n), generator=generator)
        results: Dict[str, float] = {}
        for device in self.available_devices():
            local = matrix.to(device)
            samples: List[float] = []
            for _ in range(self.repeats):
                start = time.perf_counter()
                _ = local @ local
                if device.startswith("cuda"):
                    # CUDA launches return before finishing: synchronize
                    # or the timer measures launch overhead, not the matmul.
                    torch.cuda.synchronize()
                samples.append((time.perf_counter() - start) * 1000.0)
            samples.sort()
            results[device] = samples[len(samples) // 2]
        return results

    def plot(self, timings: Dict[str, float], save_to: Optional[Path] = None) -> Path:
        """Bar chart of the medians; returns the saved path."""
        fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
        devices = list(timings)
        bars = ax.bar(devices, [timings[d] for d in devices],
                      color=["#1f77b4", "#2e7d32"][: len(devices)])
        for bar, device in zip(bars, devices):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{timings[device]:.2f} ms", ha="center", va="bottom",
                    fontsize=10)
        ax.set_ylabel("median matmul time (ms, indicative)")
        ax.set_xlabel("device")
        ax.set_title("Exercise 3 — matmul speed per available device")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_01_version_check_ex3.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)
        return target


@dataclass
class Exercise3Solution:
    """Runner for Exercise 3: measure, print, and plot device timings."""

    def run(self) -> Path:
        """Time every available device and save the comparison figure."""
        probe = DeviceSpeedProbe()
        timings = probe.timings_ms()
        for device, ms in timings.items():
            print(f"[Ex3] {device}: median {ms:.2f} ms "
                  f"over {probe.repeats} runs (stochastic — indicative)")
        fig_path = probe.plot(timings)
        print(f"[Ex3] figure saved: {fig_path}")
        assert fig_path.exists() and fig_path.stat().st_size > 0
        assert len(timings) >= 1, "at least the cpu must be measurable"
        return fig_path


# ======================================================================
# DRIVER
# ======================================================================

def main() -> None:
    """Run all three solutions with clear headers."""
    section("EXERCISE 1 — JSON environment report")
    Exercise1Solution().run()

    section("EXERCISE 2 — Compute-capability gate")
    Exercise2Solution().run()

    section("EXERCISE 3 — Cross-device speed probe")
    Exercise3Solution().run()

    section("DONE")
    print("environment_report.json + figures/fig_card_01_version_check_ex3.png written")


if __name__ == "__main__":
    main()
