"""IMA ADPCM (mono IMA WAV block layout), as KV4P firmware 2.x puts on the wire.

A block is a 4-byte header (int16 first sample, uint8 step index, 0) followed
by nibbles, low nibble first. A 128-byte block holds 1 + 124*2 = 249 samples.

This is a line-for-line port of the kv4p-ht Android app's ImaAdpcm.java
(v2.1.0.0), including its encoder's magnitude/delta arithmetic, so what we
send decodes on the radio exactly as the app's audio does. The encoder keeps
its step index across blocks like the app's ImaAdpcm.Encoder.
"""

from __future__ import annotations

import struct

import numpy as np

INDEX_TABLE = (-1, -1, -1, -1, 2, 4, 6, 8,
               -1, -1, -1, -1, 2, 4, 6, 8)

STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
)


def encoded_size(samples: int) -> int:
    return 4 + samples // 2


def _clamp16(v: int) -> int:
    return 32767 if v > 32767 else (-32768 if v < -32768 else v)


def _clamp_index(i: int) -> int:
    return 0 if i < 0 else (88 if i > 88 else i)


def decode_block(block: bytes, max_samples: int = 249) -> np.ndarray:
    """Decode one block to int16 samples (249 for a 128-byte block)."""
    if len(block) < 4 or max_samples <= 0:
        return np.zeros(0, dtype=np.int16)
    pred = struct.unpack_from("<h", block)[0]
    index = _clamp_index(block[2])
    out = [pred]
    for packed in block[4:]:
        for code in (packed & 0x0F, (packed >> 4) & 0x0F):
            if len(out) >= max_samples:
                break
            step = STEP_TABLE[index]
            delta = step >> 3
            if code & 4:
                delta += step
            if code & 2:
                delta += step >> 1
            if code & 1:
                delta += step >> 2
            pred = _clamp16(pred - delta if code & 8 else pred + delta)
            index = _clamp_index(index + INDEX_TABLE[code])
            out.append(pred)
        if len(out) >= max_samples:
            break
    return np.asarray(out, dtype=np.int16)


class Encoder:
    """Stateful block encoder: the step index carries over between blocks."""

    def __init__(self) -> None:
        self.step_index = 0

    def reset(self) -> None:
        self.step_index = 0

    def encode_block(self, pcm) -> bytes:
        """Encode int16 samples (an odd count, normally 249) into one block."""
        pcm = np.asarray(pcm, dtype=np.int16)
        n = len(pcm)
        if n == 0:
            return b""
        pred = int(pcm[0])
        index = self.step_index
        out = bytearray(struct.pack("<hBB", pred, index, 0))
        packed = 0
        high = False
        for s in pcm[1:].tolist():
            step = STEP_TABLE[index]
            diff = s - pred
            mag = min(7, abs(diff) * 4 // step)
            code = mag | (8 if diff < 0 else 0)
            delta = step * (2 * mag + 1) // 8
            pred = _clamp16(pred - delta if diff < 0 else pred + delta)
            index = _clamp_index(index + INDEX_TABLE[code])
            if not high:
                packed = code & 0x0F
                high = True
            else:
                out.append(packed | (code << 4))
                high = False
        if high:
            out.append(packed)
        self.step_index = index
        return bytes(out)
