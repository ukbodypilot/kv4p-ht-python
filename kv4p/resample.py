"""Stateful 3:1 resampling between the 16 kHz wire rate (firmware 2.x) and 48 kHz.

Windowed-sinc FIR low-pass at 7 kHz (below the 8 kHz Nyquist of the wire
rate), applied with history carried between calls so block edges are seamless.
"""

from __future__ import annotations

import numpy as np

RATIO = 3
_TAPS = 63


def _lowpass(cutoff_hz: float, fs: float, taps: int) -> np.ndarray:
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * cutoff_hz / fs * n) * np.blackman(taps)
    return h / h.sum()


_H = _lowpass(7000.0, 48000.0, _TAPS)


class _Fir:
    def __init__(self) -> None:
        self._hist = np.zeros(_TAPS - 1, dtype=np.float64)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self._hist, x])
        self._hist = buf[-(_TAPS - 1):]
        return np.convolve(buf, _H, mode="valid")


class Upsampler:
    """16 kHz int16 -> 48 kHz int16."""

    def __init__(self) -> None:
        self._fir = _Fir()

    def process(self, pcm16k: np.ndarray) -> np.ndarray:
        x = np.zeros(len(pcm16k) * RATIO, dtype=np.float64)
        x[::RATIO] = np.asarray(pcm16k, dtype=np.float64) * RATIO
        return np.clip(np.rint(self._fir(x)), -32768, 32767).astype(np.int16)


class Downsampler:
    """48 kHz int16 -> 16 kHz int16. Keeps the phase across calls."""

    def __init__(self) -> None:
        self._fir = _Fir()
        self._phase = 0

    def process(self, pcm48k: np.ndarray) -> np.ndarray:
        y = self._fir(np.asarray(pcm48k, dtype=np.float64))
        out = y[self._phase::RATIO]
        self._phase = (self._phase - len(y)) % RATIO
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16)
