"""Phase-vocoder time-stretch: change duration without changing pitch.

A plain phase vocoder advances each frequency bin's phase independently.
For speech that produces the classic "metallic / phasey / underwater"
artifact: bins belonging to the same harmonic drift out of alignment, so
the vertical (across-frequency) phase coherence that defines a crisp
transient is destroyed.

The fix here is **identity phase locking** (Laroche and Dolson, "Improved
Phase Vocoder Time-Scale Modification of Audio", IEEE TSAP 1999): each
analysis frame is segmented into regions of influence around its spectral
peaks, and every bin in a region is rotated rigidly with its peak. The
peak's phase is propagated by the usual true-frequency advance; the
surrounding bins keep their original phase *relative* to the peak. This
preserves intra-harmonic phase coherence and removes most of the
phasiness, getting close to a high-quality library implementation with
no dependency beyond numpy.

Tuned for 24 kHz speech: a 1024-sample window (~43 ms) tracks consonant
transients better than the 2048 default, with 75% overlap.
"""
from __future__ import annotations
import numpy as np


_FFT_SIZE = 1024                # ~43 ms at 24 kHz; good for speech transients
_ANALYSIS_HOP = _FFT_SIZE // 4  # 75% overlap


def time_stretch(pcm: np.ndarray, speed: float) -> np.ndarray:
    """Return `pcm` resampled to play `speed`x as fast (1.5 = 1.5x faster /
    66.6% of original duration), with pitch preserved.

    `pcm` is float32 mono in [-1, 1]. Returns float32 mono. speed=1.0 is a
    pass-through (returns the input unchanged).
    """
    if speed == 1.0:
        return pcm
    if speed <= 0:
        raise ValueError(f"speed must be > 0, got {speed}")
    if pcm.size == 0:
        return pcm

    analysis_hop = _ANALYSIS_HOP
    synth_hop = max(1, int(round(_ANALYSIS_HOP / speed)))
    window = np.hanning(_FFT_SIZE).astype(np.float32)

    pad = _FFT_SIZE // 2
    padded = np.pad(pcm, (pad, pad), mode="constant")

    n_input_frames = 1 + (len(padded) - _FFT_SIZE) // analysis_hop
    if n_input_frames <= 1:
        return pcm

    input_frames = np.empty((n_input_frames, _FFT_SIZE), dtype=np.float32)
    for i in range(n_input_frames):
        start = i * analysis_hop
        input_frames[i] = padded[start:start + _FFT_SIZE] * window
    input_spec = np.fft.rfft(input_frames, axis=1)

    input_mag   = np.abs(input_spec).astype(np.float32)
    input_phase = np.angle(input_spec).astype(np.float32)

    n_bins = input_spec.shape[1]
    bin_phase_advance = (
        2.0 * np.pi * analysis_hop * np.arange(n_bins, dtype=np.float32) / _FFT_SIZE
    )

    n_output_frames = max(1, int(round(n_input_frames / speed)))

    output_phase = input_phase[0].copy()
    output_spec = np.empty((n_output_frames, n_bins), dtype=np.complex64)
    output_spec[0] = input_mag[0] * np.exp(1j * output_phase)

    for j in range(1, n_output_frames):
        src = j * (n_input_frames - 1) / (n_output_frames - 1) if n_output_frames > 1 else 0
        i0 = int(np.floor(src))
        i1 = min(i0 + 1, n_input_frames - 1)
        frac = src - i0

        mag = (1 - frac) * input_mag[i0] + frac * input_mag[i1]

        # Per-bin true-frequency phase advance (the standard vocoder step).
        dphi = input_phase[i1] - input_phase[i0] - bin_phase_advance
        dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
        true_freq = bin_phase_advance + dphi
        advanced = output_phase + true_freq * (synth_hop / analysis_hop)

        # --- identity phase locking ---
        # Lock each bin's phase to its nearest spectral peak so harmonics
        # stay phase-coherent. Peaks are local maxima of the (interpolated)
        # magnitude spectrum; every bin adopts its peak's advanced phase
        # plus its own original offset from that peak.
        peaks = _find_peaks(mag)
        if peaks.size:
            owner = _nearest_peak(peaks, n_bins)
            # phase relative to the source frame's peak (use i1, the frame
            # the magnitude leans toward)
            rel = input_phase[i1] - input_phase[i1][owner]
            locked = advanced[owner] + rel
            output_phase = locked
        else:
            output_phase = advanced

        output_spec[j] = mag * np.exp(1j * output_phase)

    out_len = (n_output_frames - 1) * synth_hop + _FFT_SIZE
    out = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    for j in range(n_output_frames):
        frame = np.fft.irfft(output_spec[j], n=_FFT_SIZE).astype(np.float32)
        start = j * synth_hop
        out[start:start + _FFT_SIZE] += frame * window
        wsum[start:start + _FFT_SIZE] += window * window
    out = np.divide(out, wsum, out=out, where=wsum > 1e-6)

    out = out[pad:len(out) - pad]
    target = max(1, int(round(len(pcm) / speed)))
    if len(out) > target:
        out = out[:target]
    elif len(out) < target:
        out = np.pad(out, (0, target - len(out)), mode="constant")
    return out.astype(np.float32, copy=False)


def _find_peaks(mag: np.ndarray) -> np.ndarray:
    """Return indices of local maxima in a magnitude spectrum.

    A bin is a peak if it is strictly greater than its two neighbors on
    each side (a 5-point window, as in Laroche-Dolson). Very low-energy
    bins are ignored so noise floor ripple doesn't create spurious peaks.
    """
    if mag.size < 5:
        return np.array([int(np.argmax(mag))]) if mag.size else np.array([], dtype=int)
    thresh = mag.max() * 1e-3
    center = mag[2:-2]
    is_peak = (
        (center > mag[1:-3]) & (center > mag[3:-1]) &
        (center > mag[0:-4]) & (center > mag[4:]) &
        (center > thresh)
    )
    peaks = np.nonzero(is_peak)[0] + 2
    if peaks.size == 0:
        return np.array([int(np.argmax(mag))], dtype=int)
    return peaks


def _nearest_peak(peaks: np.ndarray, n_bins: int) -> np.ndarray:
    """For each bin 0..n_bins-1, return the index of the nearest peak bin.

    Boundaries between two peaks fall at the midpoint, so each peak owns
    the bins in its "region of influence" -- the valley-to-valley span
    around it.
    """
    owner = np.empty(n_bins, dtype=int)
    # Midpoints between consecutive peaks delimit regions.
    bounds = (peaks[:-1] + peaks[1:]) // 2
    start = 0
    for k, peak in enumerate(peaks):
        end = bounds[k] + 1 if k < len(bounds) else n_bins
        owner[start:end] = peak
        start = end
    return owner
