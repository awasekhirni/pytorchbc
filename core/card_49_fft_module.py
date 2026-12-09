"""
====================================================================
 Module Card 49 — Fast Fourier Transform (FFT) basics
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The FFT is like splitting a chord into its individual notes: you
hand it a list of samples of a signal, and it tells you which pure
sine waves, at which strengths, add up to that signal. Every output
number is complex — a rotating arrow whose magnitude says how strong
a frequency is and whose angle says how that wave is aligned in time.
The inverse FFT plays the chord backwards, rebuilding the original
samples from the recipe, and a round-trip through both directions
costs almost nothing numerically. This module plays a two-note chord
on seeded data, finds both notes by bin number, proves the manual
sum-of-rotating-arrows formula against the fast library call for
single bins, and documents the exact scaling convention this build
uses for energy bookkeeping.

SECTION 2 — USE CASES

2.1 Audio and vibration spectral analysis

Every sound you have ever heard is a sum of pure tones, and spectral
analysis is the act of reading that recipe off a recording. A
microphone samples air pressure a fixed number of times per second —
say forty-eight thousand — and the FFT turns those samples into a
spectrum: a list of how much energy sits at every frequency the
recording can represent, up to half the sampling rate. Reading that
spectrum is how engineers answer the questions that matter. A
five-hundred-hertz spike in a vibration record names the failing
bearing, because each bearing defect has a characteristic fault
frequency. A hum at the mains frequency in an audio track names a
grounding problem in the recording chain. A broadband carpet of
energy says friction or noise instead of a discrete fault. This
module builds the smallest complete version of that workflow: a
seeded signal made of two known tones, a transform, and the recovery
of both tone frequencies from the spectrum by bin index. The
frequency of bin k is not k — it is k times the resolution, the
reciprocal of the total sampling window, so tone identification is
bin number times resolution, and the module teaches that arithmetic
with concrete numbers: sixty-four samples spanning one millisecond
give a resolution of 15.625 hertz, so bin eight is one hundred
twenty-five hertz. The tone-detector exercise then generalizes the
recipe to any integer-period tone.

2.2 Filtering in the frequency domain (convolution theorem)

The convolution theorem is the superpower of frequency-domain work:
convolution in time is multiplication in frequency, and
multiplication in time is convolution in frequency. Filtering in
the time domain means sliding a kernel over every sample — an
operation quadratic in the naive form and still costly in the
optimized one — while filtering in the frequency domain means three
cheap steps: transform the signal, multiply the spectrum by a mask,
and transform back. A low-pass mask keeps bins below a cutoff and
zeroes the rest; a notch mask removes exactly one frequency bin,
the classic fix for mains hum; a de-emphasis mask scales bins by a
smooth curve. This module's round-trip machinery is precisely the
skeleton that workflow hangs on — the inverse transform must rebuild
the filtered signal as faithfully as it rebuilds the original, and
the round-trip error printed in the outcome panel is the noise floor
any such filter inherits for free. The complex spectrum is also the
honest data structure for masks: a filter that shifts a signal in
time multiplies every bin by a unit-magnitude complex arrow — an
operation invisible to a magnitude-only view — and the real and
imaginary parts this module prints are exactly where that
information lives. Learners who continue to filtering will reuse
the rfft half-spectrum taught here, because a real signal's
spectrum is redundant: the upper half mirrors the lower.

2.3 Spectral methods for PDE solvers in differentiable physics

Physics simulations often need derivatives, and the Fourier
transform turns differentiation into multiplication: the derivative
of a signal is the inverse transform of its spectrum multiplied by
i times the frequency. A partial differential equation that would
need a careful finite-difference stencil per grid point becomes a
pointwise multiplication in frequency space, one operation per
spectral coefficient, and the result is exact for band-limited
functions rather than second-order accurate. This is the foundation
of spectral solvers for heat, wave and Navier-Stokes equations, and
torch's FFT is differentiable, which means a spectral step inside a
neural network trains end to end — the basis of Fourier neural
operators and differentiable physics engines. The practical demands
of that world are exactly what this module drills. Round-trip
fidelity must be better than solver tolerance, and the round-trip
error asserted here is at floating-point noise level. The
convention of normalization matters because energy bookkeeping in a
spectral solver depends on it, and this build's default forward
transform is unnormalized, so energies compare only after dividing
by the sample count — verified live in the Parseval check. The
fftshift centering taught here exists because spectral solvers
prefer frequencies arranged symmetrically around zero, negative on
the left, positive on the right, before multiplying by i-times-
frequency derivatives.

2.4 Tone detection and signal identification

Finding a known tone in noise is the hello-world of signal
processing, and the FFT makes it a one-line argmax for a pure signal.
Build a sine with an integer number of periods across the window,
transform it, take the magnitude of the spectrum, and the strongest
bin's index IS the tone's period count — verified live in this
module with a seeded tone and asserted, not eyeballed. Two tones
stack linearly, because the transform is linear, so a chord of two
notes produces exactly two peaks, and the two largest bins of the
half-spectrum name both injected frequencies. The module asserts
that too: the top two bins of its two-tone demo are exactly the two
frequencies that went in. Integer periods matter because a whole
number of cycles fits the window perfectly — the sine completes and
returns to its start, so the signal behaves as if it were periodic,
and all its energy concentrates in one bin. A non-integer period
leaves a discontinuity at the window boundary; the energy then
smears into neighboring bins — spectral leakage — and the module
demonstrates that honestly: a tone of ten point three periods peaks
at bin ten, one off the true frequency, with visible shoulders in
its neighbors. Detecting real-world tones therefore pairs this
recipe with windowing (Hann, Hamming) taught in every spectral
analysis course, which trades a little resolution for far less
leakage.

2.5 Reading the complex output: real, imaginary, magnitude, angle

The FFT's output surprises every beginner: the input is plain
numbers, the output is complex, one real-plus-imaginary pair per
bin. This build returns complex128 for float64 input and complex64
for float32 input — asserted in this module — and the pair is
meaningful, not decoration. The magnitude of a bin says how strong
its frequency is; the angle says how the wave is aligned, its phase;
the real part alone is the in-phase component and the imaginary
part the quadrature one, the language of radio and lock-in
amplifiers. This module renders the pipeline signal to complex
spectrum to magnitude explicitly so the complex stage is a visible,
inspected stop rather than a black box. Two conventions matter
when reading values. First, a real input's spectrum is conjugate
symmetric: bin n minus k mirrors bin k with an equal magnitude and
a negated angle, which is why the half-spectrum carries all the
information. Second, DC lives at bin zero — a constant signal of
value c transforms to a single spike of n times c at bin zero,
asserted live, and after fftshift that spike moves to the center of
the axis, which is why centered plots look so different from raw
ones. The exercises keep the complex story concrete: the slow-DFT
prover computes one bin by hand as an explicit sum of rotating
arrows, and its agreement with the library call is asserted to
floating-point tolerance.

2.6 rfft: the real-input shortcut and its halved spectrum

Real input carries redundant spectral information: the upper half
of the spectrum mirrors the lower half, so storing it doubles the
memory for no new knowledge. torch's rfft exploits that — it accepts
a real tensor and returns only the non-redundant half, one bin
fewer than half plus one, so a sixty-four-sample real signal yields
thirty-three complex bins instead of sixty-four. The inverse,
irfft, rebuilds a real signal from that half, and this module
asserts the full round trip to floating-point tolerance. The catch
that bites every practitioner is on the inverse side: irfft
genuinely needs the original length, because the half-spectrum
cannot reveal whether the original had an even or odd count.
Forget the length and torch guesses even — two times bins minus
two — which happens to be right for even inputs and silently wrong
for odd ones. This module demonstrates that trap live: a
seven-sample signal goes to four bins, and calling irfft without
the length returns six samples, one short, while passing n=7
restores exactly seven — verified, printed, and left as a warning
in the missing-value scenario. The payoff is real though: half the
output memory, roughly half the transform compute on real data,
and a spectrum whose bins line up one-to-one with representable
frequencies of a real signal. The module's tables print both
spectra side by side for the same demo signal so the halving is
seen, not asserted blind.

2.7 Round-trip integrity and Parseval's bookkeeping

A transform pair is only useful if what goes in comes back out, and
this module asserts exactly that across lengths eight, sixteen,
the prime ninety-seven, and the degenerate one — the last a
special case worth seeing because a single sample is its own
spectrum, and this build returns it unchanged, complex wrapper
included. The round-trip error is at the floating-point noise
floor, on the order of one part in ten to the fifteen for float64.
The deeper integrity check is Parseval's identity, the
conservation of energy between domains, and its exact statement
depends on the normalization convention — the fact the technical
card flags as a key hyperparameter. This build's default, called
backward, keeps the forward transform unnormalized and the inverse
normalized by one over n, and the honest consequence is that
spectrum energies overcount by a factor of n: sum of squared
samples equals one over n times the sum of squared magnitudes.
This module verifies that scaling EMPIRICALLY on seeded data and
then asserts it, documenting the convention instead of assuming a
textbook version that a different norm setting would contradict.
The same bookkeeping extends to the zero-length argument: calling
fft with an explicit n longer than the signal zero-pads the input,
which changes the spectrum's resolution but not its energy
convention, and the module round-trips the original prefix to
prove the padded path is faithful too.

2.8 Resolution and leakage: the window is the promise

Two numbers decide what a spectrum can and cannot tell you, and
both come from the sampling window, not from the transform. The
resolution — the frequency spacing between neighboring bins — is
the reciprocal of the total window duration: sixty-four samples at
one millisecond each span sixty-four milliseconds and resolve
15.625 hertz apart; double the window and the bins halve apart.
That is why long recordings resolve close tones and short ones
cannot, a fact that no amount of cleverness in the transform can
undo. The second number is how many periods of your tone fit the
window. An integer period completes its cycle and concentrates all
energy into one bin, but a fractional period leaves a seam where
the signal jumps, and the spectrum pays for the seam by smearing
energy into neighbors — spectral leakage, honest physics, not a
bug. This module demonstrates both numbers concretely. The
resolution arithmetic is taught with a worked example and asserted,
and a deliberately non-periodic tone of ten point three periods is
transformed to show its peak at bin ten — one off the true
frequency — with measurable shoulders in bins nine and eleven,
asserted only as within one of the injected frequency because the
peak bin is deterministic but the exact smearing pattern is a
numerical detail. Windowing functions, the standard mitigation,
are named as the follow-up topic rather than implemented, keeping
the module's scope on the transform basics the card defines.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu, CUDA unavailable on
  this sandbox; numpy 2.1.3 and matplotlib 3.9.2 installed. All
  code is CPU logic; nothing below assumes CUDA, and behavior is
  identical on GPU hosts.
- EMPIRICAL (verified on this build): fft returns complex128 for
  float64 input, complex64 for float32 input, and complex64 for
  int32/int64 input — integer tensors are PROMOTED (through the
  default float type), NOT rejected. The technical card's snippet
  implies casting; this build makes casting optional. The edge
  case catches (TypeError, RuntimeError) broadly so it stays
  correct on builds that reject integers instead.
- EMPIRICAL: the default norm is unnormalized forward ("backward"
  convention), so Parseval reads sum|x|^2 == (1/n) * sum|X|^2.
  Verified numerically here, then asserted with it; norm='ortho'
  would make both sides equal, and an invalid norm string raises
  RuntimeError "Invalid normalization mode".
- EMPIRICAL: fft on an EMPTY (0,) tensor raises RuntimeError
  "Invalid number of data points (0) specified" (same for rfft and
  for n=0); a non-tensor input raises TypeError; n as a float
  raises TypeError; an out-of-range dim raises IndexError.
- EMPIRICAL: a length-1 signal transforms to itself (complex
  wrapper); a prime length (97) round-trips cleanly; fft(x, n)
  with n > length zero-pads and with n < length truncates; both
  verified live.
- EMPIRICAL: irfft WITHOUT n assumes an even original length
  (2 * (bins - 1)); on an odd-length original (7 -> 4 bins) it
  silently returns 6 samples, so production code must pass n. The
  missing-value scenario demonstrates this trap live.
- fft without a dim argument transforms the LAST dim of a batched
  tensor; this module always passes dim explicitly.
- Frequencies of integer-period tones are asserted exactly; the
  non-integer-period leakage demo asserts only that the peak is
  within one bin of the injected frequency.
- Scope: 1-D transforms only (fft2/stft are named as follow-ups);
  windowing functions are discussed but not implemented.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is "a
  tensor (1-D signal or batched N-D)". Every signal is
  self-generated synthetic data (CC0 — no license restrictions):
  exact integer-period sinusoids built with torch.arange and
  math constants, plus seeded noise-free demo signals from the
  fixed SEED = 42 (torch.Generator().manual_seed(SEED)), identical
  on every run.
- No dataset name, URL, or license is claimed, because none is
  used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch.fft call plus the verification machinery around it.
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: cmath, dataclasses, math, typing.
  numpy is not required by this card's demos (the FFT is native
  torch here).

SECTION 6 — DESIGN PRINCIPLES

- DRY: the tone-building recipe (integer-period sinusoid) lives
  once in tone(); the demo, the detector and the exercises all
  call it instead of re-deriving phase arithmetic.
- Dataclasses: FFTEngine carries its validated norm convention
  once; the walkthrough/edge-case holders are dataclass types too.
- Single responsibility: forward, inverse, real-spectrum,
  magnitude, detection, Parseval, the manual bin and the visualizer
  are separate methods that never merge.
- Fail fast with actionable messages: the constructor validates
  the norm string; every method validates tensor-ness, dtype
  (floating/complex), positivity of n and dim bounds before
  calling torch.
- Reproducibility: SEED = 42 fixes every demo signal; nothing
  stochastic is asserted anywhere, and the only tolerances in
  play are floating-point allclose bounds.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the two-tone demo's top two half-spectrum
  bins are exactly the injected frequencies {15, 40}; round trips
  allclose for lengths 8, 16, 97 and 1 (float64, ~1e-12 worst
  error); rfft gives n//2 + 1 = 33 bins for n = 64 and round-trips
  through irfft; dtypes: float64 -> complex128, float32 ->
  complex64; Parseval holds as sum|x|^2 == (1/n) * sum|X|^2
  (exact on this build); a constant signal peaks at DC bin 0 and
  fftshift centers it at n//2; the manual one-bin DFT equals
  fft(x)[k] for k = 0, 1 and n//2; resolution df = 1/(n*T) is
  printed with the worked 64-sample, 1-ms example; zero-padding
  with fft(x, n=8) round-trips the original 3-sample prefix.
- Edge cases (Section B): each scenario returns a printable line —
  missing value (irfft without n on an odd-length original)
  returns one sample short, demonstrated with the n=7 trap;
  empty input catches RuntimeError "Invalid number of data
  points"; wrong type (list input, float n) catches TypeError;
  extreme value (10.3-period tone) leaks into neighbors with the
  peak within one bin of the truth; plus n=1 identity, prime
  length, integer input promotion and the invalid-norm rejection,
  all verified live.
- ELI5 walkthrough: six "STEP k/6" lines narrate the chord,
  spectrum, magnitudes, bin naming, round trip and the rfft
  shortcut on toy data.
- Figure: figures/fig_card_49_fft.png exists and is non-blank,
  with panels (a) the two-tone time-domain signal, (b) the
  pipeline with the manual single-bin DFT check, (c) the magnitude
  spectrum with both peaks annotated plus the ifft overlay and
  the printed round-trip error.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Round-trip prover: assert allclose(ifft(fft(x)).real,
x) for the lengths 8, 16, 97 and 1. Hint: take the real part of the
inverse (tiny imaginary residues at the 1e-15 scale are expected);
use float64 and atol=1e-10.

Exercise 2 — Tone detector: build x = sin(2*pi*f*t/n) with a known
integer-period f and assert argmax(|fft(x)|[:n//2]) == f; then do
a two-tone version and assert the top-2 magnitude bins are exactly
the two injected frequencies. Hint: keep the tone's frequency an
integer so whole cycles fit the window; use torch.topk for the
top-2 bins.

Exercise 3 — Slow-DFT prover: implement dft_bin(x, k) with an
explicit loop over t computing x[t] * exp(-2*pi*i*k*t/n), and
assert allclose to fft(x)[k] for k = 0, 1 and n//2. Hint:
torch.exp on a complex exponent works, or build the arrow with
torch.polar(1.0, angle); keep n modest (<= 512) so the loop stays
fast.

SECTION 9 — HOW TO RUN

    python card_49_fft_module.py

Saves figure figures/fig_card_49_fft.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every demo signal is identical every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The norm conventions torch.fft accepts on this build (verified live;
# anything else raises RuntimeError "Invalid normalization mode").
_VALID_NORMS: Tuple[str, ...] = ("backward", "forward", "ortho")

# Catch broadly: exact fft error classes can vary by build and backend,
# and the demos must stay correct on both CPU-only and GPU hosts.
_FFT_ERROR_TYPES = (RuntimeError, TypeError, IndexError, ValueError)

TWO_PI = 2.0 * math.pi


def _require_signal(x: object, where: str) -> torch.Tensor:
    """Fail fast unless ``x`` is a floating or complex torch tensor."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(
            f"{where} expects a torch.Tensor, got {type(x).__name__}"
        )
    if not (x.dtype.is_floating_point or x.dtype.is_complex):
        raise TypeError(
            f"{where} expects a float or complex tensor, got {x.dtype}; "
            "cast integers with .double() (this build would otherwise "
            "promote them silently through float32)"
        )
    return x


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class FFTEngine:
    """
    The "chord splitter": turns signals into spectra and back, with
    every claim about this build's conventions verified live.

    This is the happy-path core of the card. The forward and inverse
    transforms, the real-input half-spectrum pair, magnitude spectra,
    tone detection, the Parseval energy check, fftshift centering, the
    manual single-bin DFT and the resolution arithmetic each live in
    exactly one method (DRY).

    Attributes
    ----------
    norm : str
        Normalization convention passed to every torch.fft call.
        "backward" (default, verified) means the forward transform is
        UNNORMALIZED, so sum|x|^2 == (1/n) * sum|X|^2.
    """

    norm: str = "backward"

    def __post_init__(self) -> None:
        """Validate the convention — fail fast with a readable message."""
        if self.norm not in _VALID_NORMS:
            raise ValueError(
                f"norm must be one of {_VALID_NORMS}, got {self.norm!r}"
            )

    # ------------------------------------------------------------------
    # The transform pair
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, n: Optional[int] = None,
                dim: int = -1) -> torch.Tensor:
        """
        torch.fft.fft with validation: float64 in -> complex128 out,
        float32 in -> complex64 out (asserted in main).

        ``n`` longer than the signal zero-pads; shorter truncates
        (both verified in the edge scenarios).
        """
        x = _require_signal(x, "forward")
        if n is not None and (isinstance(n, bool) or not isinstance(n, int)
                               or n <= 0):
            raise ValueError(f"n must be a positive int, got {n!r}")
        return torch.fft.fft(x, n=n, dim=dim, norm=self.norm)

    def inverse(self, spectrum: torch.Tensor, n: Optional[int] = None,
                dim: int = -1) -> torch.Tensor:
        """torch.fft.ifft — the backwards half of the round trip."""
        spectrum = _require_signal(spectrum, "inverse")
        return torch.fft.ifft(spectrum, n=n, dim=dim, norm=self.norm)

    def rforward(self, x: torch.Tensor, n: Optional[int] = None,
                 dim: int = -1) -> torch.Tensor:
        """
        torch.fft.rfft: the real-input shortcut returning ONLY the
        non-redundant half — n//2 + 1 bins for even n (asserted).
        """
        x = _require_signal(x, "rforward")
        if x.dtype.is_complex:
            raise TypeError("rforward expects a REAL tensor, got complex")
        return torch.fft.rfft(x, n=n, dim=dim, norm=self.norm)

    def rinverse(self, spectrum: torch.Tensor, n: int,
                 dim: int = -1) -> torch.Tensor:
        """
        torch.fft.irfft — pass ``n``, always: the half-spectrum cannot
        reveal the original length, and torch assumes an EVEN one
        (verified trap: 7 samples -> 4 bins -> irfft without n gives 6).
        """
        spectrum = _require_signal(spectrum, "rinverse")
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError(f"n must be a positive int, got {n!r}")
        return torch.fft.irfft(spectrum, n=n, dim=dim, norm=self.norm)

    # ------------------------------------------------------------------
    # Reading the spectrum
    # ------------------------------------------------------------------
    @staticmethod
    def magnitude(spectrum: torch.Tensor) -> torch.Tensor:
        """|X| — how strong each frequency bin is (a real tensor)."""
        return spectrum.abs()

    def detect_tone(self, x: torch.Tensor) -> int:
        """
        argmax of the magnitude half-spectrum: the bin index of the
        strongest frequency. Equals the injected period count for an
        integer-period tone (asserted in main).
        """
        spectrum = self.forward(x)
        half = self.magnitude(spectrum)[..., : x.shape[-1] // 2]
        return int(torch.argmax(half, dim=-1))

    def top_bins(self, x: torch.Tensor, k: int = 2) -> List[int]:
        """
        Indices of the k strongest half-spectrum bins, ascending —
        for the two-tone demo these are exactly the injected tones.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive int, got {k!r}")
        spectrum = self.forward(x)
        half = self.magnitude(spectrum)[..., : x.shape[-1] // 2]
        return sorted(torch.topk(half, k, dim=-1).indices.tolist())

    def roundtrip_error(self, x: torch.Tensor) -> float:
        """max |ifft(fft(x)) - x| — the round-trip noise floor."""
        rebuilt = self.inverse(self.forward(x)).real
        return float((rebuilt - x).abs().max())

    def parseval_check(self, x: torch.Tensor) -> Dict[str, float]:
        """
        Energy bookkeeping under this build's default convention
        (verified EMPIRICALLY, then relied on): sum|x|^2 equals
        (1/n) * sum|X|^2 — the forward transform is unnormalized.
        """
        spectrum = self.forward(x)
        time_energy = float(x.abs().pow(2).sum())
        freq_energy = float(spectrum.abs().pow(2).sum()) / x.shape[-1]
        return {
            "time_energy": time_energy,
            "freq_energy_over_n": freq_energy,
            "match": math.isclose(time_energy, freq_energy,
                                  rel_tol=1e-10, abs_tol=1e-10),
        }

    def centered_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        """fftshift(|fft(x)|): DC moved to the middle (index n//2)."""
        return torch.fft.fftshift(self.magnitude(self.forward(x)))

    # ------------------------------------------------------------------
    # Teaching helpers
    # ------------------------------------------------------------------
    @staticmethod
    def tone(f: float, n: int) -> torch.Tensor:
        """
        An integer-period sinusoid: sin(2*pi*f*t/n) completes f whole
        cycles across the n-sample window, so all its energy lands in
        bin f (the recipe shared by the demo and the exercises).
        """
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError(f"n must be a positive int, got {n!r}")
        t = torch.arange(n, dtype=torch.float64)
        return torch.sin(TWO_PI * f * t / n)

    @staticmethod
    def dft_bin(x: torch.Tensor, k: int) -> torch.Tensor:
        """
        The slow, honest DFT for ONE bin: sum over t of
        x[t] * exp(-2*pi*i*k*t/n) — the sum-of-rotating-arrows formula,
        asserted equal to fft(x)[k] for k = 0, 1, n//2. cmath.exp
        returns a plain Python complex, which promotes each product
        to the matching complex tensor type.
        """
        import cmath

        x = _require_signal(x, "dft_bin")
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError(f"k must be a non-negative int, got {k!r}")
        n = x.shape[-1]
        if k >= n:
            raise ValueError(f"k={k} out of range for n={n}")
        total = torch.zeros((), dtype=torch.complex128 if x.dtype
                            == torch.float64 else torch.complex64)
        for t in range(n):
            arrow = cmath.exp(-1j * TWO_PI * k * t / n)
            total = total + x[..., t] * arrow
        return total

    @staticmethod
    def resolution(n: int, sample_spacing: float) -> float:
        """
        df = 1 / (n * T): the frequency spacing between neighboring
        bins — decided by the window duration alone, not the transform.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError(f"n must be a positive int, got {n!r}")
        if not isinstance(sample_spacing, (int, float)) or sample_spacing <= 0:
            raise ValueError(
                f"sample_spacing must be positive, got {sample_spacing!r}"
            )
        return 1.0 / (n * float(sample_spacing))


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class FFTEngineEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the card-specific
    lessons (the n=1 identity, prime lengths, integer promotion, the
    invalid norm, and the zero-padding argument n).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: forgetting ``n`` on irfft. The half-spectrum
        cannot reveal the original length, so torch assumes an EVEN
        one — a 7-sample signal comes back 6 samples long, one short.
        The verified trap (and the fix: always pass n).
        """
        x = torch.arange(7, dtype=torch.float64)
        half = torch.fft.rfft(x)
        wrong = torch.fft.irfft(half)  # n missing
        right = torch.fft.irfft(half, n=7)
        return (
            f"irfft without n: len {x.numel()} -> {half.numel()} bins -> "
            f"{wrong.numel()} samples (WRONG, even assumed); "
            f"with n=7 -> {right.numel()} samples (fixed)"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: a (0,) signal has no data points to transform."""
        try:
            torch.fft.fft(torch.tensor([], dtype=torch.float64))
        except _FFT_ERROR_TYPES as exc:
            return f"caught {type(exc).__name__}: {exc}"
        return "empty input accepted (unexpected on this build)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a Python list instead of a tensor, and a float n
        instead of an int — both TypeError on this build.
        """
        lines: List[str] = []
        try:
            torch.fft.fft([1.0, 2.0, 3.0])  # type: ignore[arg-type]
        except _FFT_ERROR_TYPES as exc:
            lines.append(f"list input -> {type(exc).__name__}: {exc}")
        try:
            torch.fft.fft(torch.arange(4.0), n=8.0)  # type: ignore[arg-type]
        except _FFT_ERROR_TYPES as exc:
            lines.append(f"float n -> {type(exc).__name__}: {exc}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 10.3-period tone does not fit the window —
        spectral leakage smears its energy into neighbor bins. The
        peak bin is asserted within one of the truth, honestly.
        """
        engine = FFTEngine()
        n = 128
        true_f = 10.3
        t = torch.arange(n, dtype=torch.float64)
        leaked = torch.sin(TWO_PI * true_f * t / n)
        peak = engine.detect_tone(leaked)
        mags = engine.magnitude(engine.forward(leaked))[: n // 2]
        assert abs(peak - true_f) <= 1.0  # the only honest claim
        return (
            f"10.3-period tone -> peak bin {peak} (within 1 of truth); "
            f"neighbor magnitudes 9:{mags[9]:.1f} 10:{mags[10]:.1f} "
            f"11:{mags[11]:.1f} — energy smeared across all three"
        )

    # ------------------------------------------------------------------
    # Card-specific lessons (each verified live on this build)
    # ------------------------------------------------------------------
    def scenario_single_sample(self) -> str:
        """n = 1: the sample is its own spectrum (identity transform)."""
        x = torch.tensor([3.5])
        spectrum = torch.fft.fft(x)
        assert torch.equal(spectrum.real, x)
        return f"fft([3.5]) = {spectrum[0].item():.1f} (the sample itself)"

    def scenario_prime_length(self) -> str:
        """Prime length 97: modern FFT round-trips cleanly anyway."""
        x = torch.arange(97, dtype=torch.float64)
        engine = FFTEngine()
        error = engine.roundtrip_error(x)
        assert error < 1e-10
        return (f"n=97 round-trip error {error:.2e} — non-power-of-2 "
                "lengths are fine on this build")

    def scenario_integer_input_promotes(self) -> str:
        """
        Integer input: this build does NOT reject it — int64 promotes
        to complex64 (through the default float type). Caught broadly
        so the demo stays correct on builds that error instead.
        """
        try:
            out = torch.fft.fft(torch.arange(8))
            return (f"int64 input PROMOTED -> {out.dtype} on this build "
                    "(cast with .double() for complex128 control)")
        except _FFT_ERROR_TYPES as exc:
            return f"int input rejected on this build: {type(exc).__name__}: {exc}"

    def scenario_invalid_norm(self) -> str:
        """A typo in the norm string fails fast, both in torch and here."""
        try:
            torch.fft.fft(torch.arange(4.0), norm="weird")  # type: ignore[arg-type]
        except _FFT_ERROR_TYPES as exc:
            line = f"caught {type(exc).__name__}: {exc}"
        else:  # pragma: no cover — this build raises
            line = "invalid norm accepted (unexpected on this build)"
        try:
            FFTEngine(norm="weird")  # type: ignore[arg-type]
        except ValueError as exc:
            return f"{line} | FFTEngine rejects it early: {exc}"
        return line  # pragma: no cover

    def scenario_zero_padding_argument(self) -> str:
        """
        The n argument of fft: longer zero-pads (finer resolution),
        shorter truncates — both verified round-trip-faithful.
        """
        x = torch.tensor([1.0, 2.0, 3.0])
        padded = torch.fft.fft(x, n=8)
        truncated = torch.fft.fft(x, n=2)
        rebuilt = torch.fft.ifft(padded, n=8).real
        assert torch.allclose(rebuilt[:3], x, atol=1e-12)
        return (f"len 3: fft(n=8) -> {padded.numel()} bins (zero-padded), "
                f"fft(n=2) -> {truncated.numel()} bins (truncated); "
                "first 3 samples round-trip exactly")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class FFTEngineELI5Walkthrough:
    """
    Narrates the chord-splitting in six steps, in plain language, on
    a two-note toy chord (5 and 12 cycles across 64 samples).
    """

    def run(self) -> FFTEngine:
        """
        Walk through the analysis and return the engine so the caller
        can reuse it instead of building a second one (DRY).
        """
        engine = FFTEngine()
        n = 64
        f_low, f_high = 5, 12

        print("STEP 1/6 — listen to the chord: two notes, 5 and 12 cycles")
        chord = engine.tone(f_low, n) + 0.5 * engine.tone(f_high, n)
        print(f"        64 samples, first 6: "
              f"{[round(v, 2) for v in chord[:6].tolist()]}")

        print("STEP 2/6 — unweave it: one complex number per frequency bin")
        spectrum = engine.forward(chord)
        print(f"        dtype {spectrum.dtype}, {spectrum.numel()} bins")

        print("STEP 3/6 — measure each note's strength: |X|, the magnitude")
        mags = engine.magnitude(spectrum)
        print(f"        strongest bins: {engine.top_bins(chord, k=2)} "
              "(exactly 5 and 12)")

        print("STEP 4/6 — name the notes: bin k means frequency k * df")
        df = engine.resolution(n, sample_spacing=0.001)
        print(f"        df = 1/(64 * 0.001s) = {df:.3f} Hz; "
              f"bin 12 = {12 * df:.1f} Hz")

        print("STEP 5/6 — play it backwards: ifft rebuilds the chord")
        rebuilt = engine.inverse(spectrum).real
        print(f"        round-trip error: {float((chord - rebuilt).abs().max()):.2e}")

        print("STEP 6/6 — the shortcut: rfft stores only the useful half")
        half = engine.rforward(chord)
        print(f"        full spectrum {spectrum.numel()} bins -> rfft "
              f"{half.numel()} bins (n//2 + 1)")
        print("        (real signals are mirrored, so half is enough)")
        return engine


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class FFTEngineVisualizer:
    """Renders the card's story: signal -> pipeline -> spectrum."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the two-tone time-domain signal, (b) the pipeline
        with the manual single-bin DFT check, (c) the magnitude
        spectrum with both peaks annotated plus the ifft overlay.
        Returns the saved path so main() can assert existence.
        """
        fig = plt.figure(figsize=(13.0, 4.8), constrained_layout=True)
        gs = fig.add_gridspec(2, 3)
        ax_signal = fig.add_subplot(gs[:, 0])
        ax_pipeline = fig.add_subplot(gs[:, 1])
        ax_spectrum = fig.add_subplot(gs[0, 2])
        ax_overlay = fig.add_subplot(gs[1, 2])

        engine = FFTEngine()
        n, f1, f2 = 256, 15, 40
        chord = engine.tone(f1, n) + 0.5 * engine.tone(f2, n)
        spectrum = engine.forward(chord)
        mags = engine.magnitude(spectrum)[: n // 2]
        error = engine.roundtrip_error(chord)

        self._panel_signal(ax_signal, chord, n)
        self._panel_pipeline(ax_pipeline, engine, chord, spectrum, n)
        self._panel_spectrum(ax_spectrum, mags, f1, f2, n)
        self._panel_overlay(ax_overlay, engine, chord, spectrum, error)

        fig.suptitle(
            "Card 49 — FFT basics: a two-note chord, split and rebuilt",
            fontsize=12,
        )
        target = save_to if save_to else FIGURES_DIR / "fig_card_49_fft.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_signal(self, ax, chord: torch.Tensor, n: int) -> None:
        """Panel (a): the two-tone signal in the time domain."""
        ax.plot(range(n), chord.tolist(), color="#1565c0", linewidth=0.9)
        ax.set_title(f"(a) input: two-tone signal (n={n})", fontsize=10)
        ax.set_xlabel("sample index t", fontsize=9)
        ax.set_ylabel("amplitude", fontsize=9)
        ax.set_ylim(-1.6, 1.6)
        ax.grid(True, alpha=0.3)

    def _panel_pipeline(self, ax, engine: FFTEngine, chord: torch.Tensor,
                        spectrum: torch.Tensor, n: int) -> None:
        """Panel (b): the pipeline, with the manual one-bin DFT check."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        ax.set_title("(b) processing: signal -> complex X -> |X|",
                     fontsize=10)
        boxes = [
            (0.4, "signal\nx[t]"),
            (3.4, "fft\nX[k] (complex)"),
            (6.6, "|X[k]|\nmagnitude"),
        ]
        for x0, label in boxes:
            ax.add_patch(FancyBboxPatch(
                (x0, 3.6), 2.6, 1.4, boxstyle="round,pad=0.08",
                facecolor="#e8eaf6", edgecolor="#3949ab", linewidth=1.4,
            ))
            ax.text(x0 + 1.3, 4.3, label, ha="center", va="center",
                    fontsize=9)
        for x_start in (3.0, 6.2):
            ax.annotate("", xy=(x_start + 0.42, 4.3), xytext=(x_start, 4.3),
                        arrowprops=dict(arrowstyle="->", linewidth=1.5,
                                        color="#455a64"))
        # The manual check: the DFT formula computed by hand for k=40.
        k = 40
        manual = engine.dft_bin(chord, k)
        fast = spectrum[k]
        assert torch.isclose(manual, fast, atol=1e-10)
        ax.text(
            5.0, 2.9,
            f"manual check, bin k={k}:\n"
            "X[k] = sum_t x[t] * exp(-2*pi*i*k*t/n)\n"
            f"manual {manual.real.item():.2f}{manual.imag.item():+.2f}j "
            f"== fft {fast.real.item():.2f}{fast.imag.item():+.2f}j  (ok)",
            ha="center", va="center", fontsize=8.5,
        )
        ax.text(
            5.0, 1.0,
            "energy bookkeeping (verified):\n"
            "sum|x|^2 == (1/n) * sum|X|^2  (forward unnormalized)",
            ha="center", va="center", fontsize=8.5, color="#6a1b9a",
        )

    def _panel_spectrum(self, ax, mags: torch.Tensor, f1: int, f2: int,
                        n: int) -> None:
        """Panel (c) top: the magnitude spectrum with both peaks."""
        ax.plot(range(len(mags)), mags.tolist(), color="#2e7d32",
                linewidth=1.2)
        peak1, peak2 = mags[f1].item(), mags[f2].item()
        ax.annotate(
            f"f1 = {f1} cycles", xy=(f1, peak1),
            xytext=(f1 + 18, peak1 * 1.02), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="#c62828"),
        )
        ax.annotate(
            f"f2 = {f2} cycles (amp 0.5)", xy=(f2, peak2),
            xytext=(f2 + 18, peak2 * 1.06), fontsize=9,
            arrowprops=dict(arrowstyle="->", color="#c62828"),
        )
        ax.set_title("(c) outcome: magnitude spectrum (two peaks)",
                     fontsize=10)
        ax.set_xlabel("frequency bin k (of n//2 bins)", fontsize=9)
        ax.set_ylabel("|X[k]|", fontsize=9)
        ax.grid(True, alpha=0.3)

    def _panel_overlay(self, ax, engine: FFTEngine, chord: torch.Tensor,
                       spectrum: torch.Tensor, error: float) -> None:
        """Panel (c) bottom: the ifft overlay on the original."""
        rebuilt = engine.inverse(spectrum).real
        ax.plot(range(80), chord[:80].tolist(), "o", markersize=3.5,
                color="#37474f", label="original signal")
        ax.plot(range(80), rebuilt[:80].tolist(), "-", linewidth=1.4,
                color="#ef6c00", label="ifft(fft(x))")
        ax.set_title(
            f"(c) outcome: round-trip overlay (max error {error:.1e})",
            fontsize=10,
        )
        ax.set_xlabel("sample index t (first 80 shown)", fontsize=9)
        ax.set_ylabel("amplitude", fontsize=9)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
        ax.grid(True, alpha=0.3)


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================

def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    engine = FFTEngine()

    section("SECTION A — HAPPY PATH: split a chord, name the notes")
    n, f1, f2 = 256, 15, 40
    chord = engine.tone(f1, n) + 0.5 * engine.tone(f2, n)

    # (1) tone detection: the two strongest bins ARE the injected tones.
    assert engine.detect_tone(engine.tone(f1, n)) == f1
    assert engine.top_bins(chord, k=2) == [f1, f2]
    print(f"two-tone top-2 bins: {engine.top_bins(chord, k=2)} == "
          f"({f1}, {f2}) injected")

    # (2) complex output dtypes (verified on this build).
    d64 = engine.forward(torch.zeros(8, dtype=torch.float64)).dtype
    d32 = engine.forward(torch.zeros(8, dtype=torch.float32)).dtype
    assert d64 == torch.complex128 and d32 == torch.complex64
    print(f"dtypes: float64 -> {d64}, float32 -> {d32}")

    # (3) round trips: 8, 16, 97 (prime), 1 (degenerate).
    for length in (8, 16, 97, 1):
        x = torch.arange(length, dtype=torch.float64)
        assert torch.allclose(engine.inverse(engine.forward(x)).real, x,
                              atol=1e-10), length
    print("round trips OK for lengths 8, 16, 97, 1; worst error "
          f"{engine.roundtrip_error(torch.arange(97, dtype=torch.float64)):.1e}")

    # (4) rfft: the halved spectrum + its round trip (n passed, always).
    signal = engine.tone(10, 64)
    half = engine.rforward(signal)
    assert half.numel() == 64 // 2 + 1
    assert torch.allclose(engine.rinverse(half, n=64), signal, atol=1e-12)
    print(f"rfft: 64 samples -> {half.numel()} bins (n//2+1); "
          "irfft(n=64) round-trips exactly")

    # (5) Parseval under this build's verified unnormalized convention.
    check = engine.parseval_check(signal)
    assert check["match"]
    print(f"Parseval: sum|x|^2 = {check['time_energy']:.4f} == "
          f"(1/n) * sum|X|^2 = {check['freq_energy_over_n']:.4f}")

    # (6) DC and fftshift: a constant peaks at bin 0, centered at n//2.
    constant = torch.full((16,), 2.5)
    assert engine.detect_tone(constant) == 0
    top = int(torch.argmax(engine.magnitude(engine.forward(constant))))
    centered = int(torch.argmax(engine.centered_magnitude(constant)))
    assert top == 0 and centered == 16 // 2
    print(f"constant signal: DC peak at bin {top}; fftshift centers it "
          f"at {centered}")

    # (7) the manual single-bin DFT vs the fast call.
    for k in (0, 1, n // 2):
        manual = engine.dft_bin(chord, k)
        fast = engine.forward(chord)[k]
        assert torch.isclose(manual, fast, atol=1e-8), k
    print("manual DFT bin == fft(x)[k] for k = 0, 1, n//2")

    # (8) resolution arithmetic with concrete numbers.
    df = engine.resolution(64, sample_spacing=0.001)
    assert abs(df - 15.625) < 1e-12
    print(f"resolution: 1/(64 * 0.001 s) = {df:.3f} Hz per bin; "
          f"bin 8 = {8 * df:.1f} Hz")

    # (9) zero-padding via the n argument round-trips the original prefix.
    short = torch.tensor([1.0, 2.0, 3.0])
    padded = engine.forward(short, n=8)
    assert padded.numel() == 8
    assert torch.allclose(engine.inverse(padded, n=8).real[:3], short,
                          atol=1e-12)
    print("fft(x, n=8) zero-pads; the first 3 samples round-trip exactly")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = FFTEngineEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[n = 1         ] {edges.scenario_single_sample()}")
    print(f"[prime length  ] {edges.scenario_prime_length()}")
    print(f"[int promotes  ] {edges.scenario_integer_input_promotes()}")
    print(f"[invalid norm  ] {edges.scenario_invalid_norm()}")
    print(f"[n argument     ] {edges.scenario_zero_padding_argument()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = FFTEngineELI5Walkthrough().run()
    assert walked.norm == engine.norm

    section("SECTION D — VISUALIZATION")
    fig_path = FFTEngineVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every claim above is re-checked here.
    assert engine.top_bins(chord, k=2) == [f1, f2]
    assert engine.detect_tone(engine.tone(7, 128)) == 7
    assert engine.rforward(signal).numel() == 33
    assert engine.parseval_check(signal)["match"]
    assert engine.resolution(64, 0.001) == 15.625
    assert edges.scenario_missing_value().startswith("irfft without n")
    assert "6 samples (WRONG" in edges.scenario_missing_value()
    assert edges.scenario_empty_input().startswith("caught RuntimeError")
    assert edges.scenario_wrong_type().count("TypeError") == 2
    assert "within 1 of truth" in edges.scenario_extreme_value()
    assert "3.5" in edges.scenario_single_sample()
    assert "PROMOTED" in edges.scenario_integer_input_promotes()
    assert edges.scenario_invalid_norm().startswith("caught RuntimeError")
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 49 verified")


if __name__ == "__main__":
    main()
