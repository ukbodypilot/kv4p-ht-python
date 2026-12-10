"""KV4P HT protocol for firmware 2.x (kv4p-ht v2.0.0.0 and later).

Firmware 2.x replaced the 1.x DEADBEEF framing with KISS. Standard KISS DATA
frames carry AX.25 packets (the radio is a KISS TNC); everything kv4p-specific
travels in KISS SETHARDWARE vendor frames:

    FEND 0x06 'K' 'V' '4' 'P' <proto ver 0x01> <command> <payload...> FEND

with the usual KISS escaping (FEND -> FESC TFEND, FESC -> FESC TFESC).

Radio control is one idempotent HostDesiredState snapshot (frequencies,
CTCSS, squelch, PTT, power, filters, ...) instead of 1.x's PTT/GROUP/FILTERS
commands. The device answers with DeviceState snapshots. Audio is 16 kHz IMA
WAV ADPCM, one 128-byte block (249 samples) per frame.

Source of truth: microcontroller-src/kv4p_ht_esp32_wroom_32/protocol.h and
the Android app's radio/Protocol.java + RadioModuleController.java, as of
kv4p-ht v2.1.0.0 (FIRMWARE_VER 18).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from enum import IntEnum, IntFlag
from typing import Optional

# ── KISS framing ────────────────────────────────────────────────────

FEND = 0xC0
FESC = 0xDB
TFEND = 0xDC
TFESC = 0xDD

KISS_CMD_DATA = 0x00
KISS_CMD_TXDELAY = 0x01
KISS_CMD_PERSIST = 0x02
KISS_CMD_SLOTTIME = 0x03
KISS_CMD_SETHARDWARE = 0x06

VENDOR_PREFIX = b"KV4P"
PROTOCOL_VERSION = 0x01
PROTO_MTU = 2048

# Audio on the wire
WIRE_SAMPLE_RATE = 16000
FRAME_SAMPLES = 249          # one ADPCM block = 249 samples at 16 kHz
FRAME_BYTES = 128            # 4-byte header + 124 bytes of nibbles
FRAME_SECONDS = FRAME_SAMPLES / WIRE_SAMPLE_RATE   # 15.5625 ms
TX_AUDIO_TIMEOUT_S = 100 * FRAME_SAMPLES / WIRE_SAMPLE_RATE  # firmware drops PTT after ~1.56 s


class HostCommand2(IntEnum):
    TX_AUDIO = 0x0C
    DESIRED_STATE = 0x0D
    TX_DIGITAL = 0x0E
    TX_AX25 = 0x0F


class DeviceCommand2(IntEnum):
    DEBUG_INFO = 0x01
    DEBUG_ERROR = 0x02
    DEBUG_WARN = 0x03
    DEBUG_DEBUG = 0x04
    DEBUG_TRACE = 0x05
    HELLO = 0x06
    WINDOW_UPDATE = 0x09
    DEVICE_STATE = 0x0B
    RX_AUDIO = 0x0C
    RX_DIGITAL = 0x0E
    DEVICE_IDENTITY = 0x10


class Features2(IntFlag):
    HAS_HL = 1 << 0
    HAS_PHY_PTT = 1 << 1
    HAS_ESP32_AFSK = 1 << 2
    HAS_FREEDV_2400B = 1 << 3
    HAS_DEVICE_IDENTITY = 1 << 4
    HAS_NVS_STATUS = 1 << 5
    NVS_MISSING = 1 << 6


class StateFlags(IntFlag):
    """HOST_STATE_* (what the host wants) and DEVICE_STATE_* (what it is)."""
    RADIO_CONFIG_VALID = 1 << 0
    PTT_REQUESTED = 1 << 1
    RX_AUDIO_OPEN = 1 << 2
    HIGH_POWER = 1 << 3
    RSSI_ENABLED = 1 << 4
    FILTER_PRE = 1 << 5
    FILTER_HIGH = 1 << 6
    FILTER_LOW = 1 << 7
    PHYS_PTT_DOWN = 1 << 8        # device only
    TX_ACTIVE = 1 << 9            # device only
    SQUELCHED = 1 << 10           # device only
    TX_ALLOWED = 1 << 11
    ENABLE_STATUS_REPORTS = 1 << 12
    FREEDV_2400B = 1 << 13
    PHYS_PTT2_DOWN = 1 << 14      # device only
    SQ_OPEN_OVERRIDE = 1 << 15


# Flags a host may set (RadioModuleController.DESIRED_DEVICE_FLAGS_MASK)
HOST_FLAGS_MASK = (StateFlags.RADIO_CONFIG_VALID | StateFlags.PTT_REQUESTED
                   | StateFlags.RX_AUDIO_OPEN | StateFlags.HIGH_POWER
                   | StateFlags.RSSI_ENABLED | StateFlags.FILTER_PRE
                   | StateFlags.FILTER_HIGH | StateFlags.FILTER_LOW
                   | StateFlags.TX_ALLOWED | StateFlags.ENABLE_STATUS_REPORTS
                   | StateFlags.FREEDV_2400B | StateFlags.SQ_OPEN_OVERRIDE)


class DeviceMode(IntEnum):
    TX = 0
    RX = 1
    STOPPED = 2


class DeviceError(IntEnum):
    NONE = 0
    RADIO_CONFIG_FAILED = 1
    FILTERS_FAILED = 2


# ── Structures (all packed, little-endian) ──────────────────────────

_VERSION = struct.Struct("<HcIBffB")             # 17 bytes
_DEVICE_STATE = struct.Struct("<IiHBffBBBcBBB")   # 26 bytes
_DESIRED = struct.Struct("<IiHBffBBB")            # 22 bytes


@dataclass(frozen=True)
class FirmwareVersion2:
    firmware_version: int
    radio_module_present: bool
    window_size: int
    rf_module_type: int
    min_freq: float
    max_freq: float
    features: Features2

    SIZE = _VERSION.size

    @classmethod
    def unpack(cls, data: bytes, offset: int = 0) -> "FirmwareVersion2":
        ver, status, win, rf, fmin, fmax, feat = _VERSION.unpack_from(data, offset)
        return cls(ver, status == b"f", win, rf, fmin, fmax, Features2(feat))


@dataclass(frozen=True)
class DeviceState:
    applied_sequence: int
    memory_id: int
    flags: StateFlags
    bw: int
    freq_tx: float
    freq_rx: float
    ctcss_tx: int
    squelch: int
    ctcss_rx: int
    radio_module_present: bool
    mode: int
    last_error: int
    latest_rssi: int

    SIZE = _DEVICE_STATE.size

    @classmethod
    def unpack(cls, data: bytes, offset: int = 0) -> "DeviceState":
        (seq, mem, flags, bw, ftx, frx, ctx, sq, crx, status, mode, err,
         rssi) = _DEVICE_STATE.unpack_from(data, offset)
        return cls(seq, mem, StateFlags(flags), bw, ftx, frx, ctx,
                   sq, crx, status == b"f", mode, err, rssi)


@dataclass(frozen=True)
class Hello2:
    version: FirmwareVersion2
    device_state: DeviceState

    SIZE = FirmwareVersion2.SIZE + DeviceState.SIZE    # 43 bytes

    @classmethod
    def unpack(cls, data: bytes) -> "Hello2":
        if len(data) < cls.SIZE:
            raise ValueError(f"HELLO payload too short: {len(data)} < {cls.SIZE}")
        return cls(FirmwareVersion2.unpack(data, 0),
                   DeviceState.unpack(data, FirmwareVersion2.SIZE))


@dataclass(frozen=True)
class HostDesiredState:
    sequence: int = 0
    memory_id: int = -1
    flags: StateFlags = StateFlags(0)
    bw: int = 1
    freq_tx: float = 0.0
    freq_rx: float = 0.0
    ctcss_tx: int = 0
    squelch: int = 0
    ctcss_rx: int = 0

    SIZE = _DESIRED.size

    def pack(self) -> bytes:
        return _DESIRED.pack(self.sequence & 0xFFFFFFFF, self.memory_id,
                             int(self.flags) & 0xFFFF, self.bw, self.freq_tx,
                             self.freq_rx, self.ctcss_tx, self.squelch,
                             self.ctcss_rx)

    def with_flag(self, flag: StateFlags, on: bool) -> "HostDesiredState":
        return replace(self, flags=(self.flags | flag) if on else (self.flags & ~flag))


@dataclass(frozen=True)
class DeviceIdentity:
    chip_id: int
    name: str

    @classmethod
    def unpack(cls, data: bytes) -> "DeviceIdentity":
        if len(data) < 5:
            raise ValueError("DEVICE_IDENTITY payload too short")
        chip, n = struct.unpack_from("<IB", data)
        return cls(chip, data[5:5 + n].decode("utf-8", "replace"))


def unpack_window_update(data: bytes) -> int:
    return struct.unpack_from("<I", data)[0]


# ── Frame encode / decode ───────────────────────────────────────────

def _escape(data: bytes) -> bytes:
    return data.replace(bytes([FESC]), bytes([FESC, TFESC])).replace(
        bytes([FEND]), bytes([FESC, TFEND]))


def encode_kiss(kiss_command: int, payload: bytes = b"") -> bytes:
    return bytes([FEND]) + _escape(bytes([kiss_command & 0xFF]) + payload) + bytes([FEND])


def encode_vendor(command: int, payload: bytes = b"") -> bytes:
    """A kv4p command as an encoded KISS SETHARDWARE vendor frame."""
    if len(payload) > PROTO_MTU:
        raise ValueError(f"payload {len(payload)} exceeds MTU {PROTO_MTU}")
    return encode_kiss(KISS_CMD_SETHARDWARE,
                       VENDOR_PREFIX + bytes([PROTOCOL_VERSION, command & 0xFF]) + payload)


@dataclass
class Frame2:
    """A decoded frame: either a kv4p vendor command or a KISS DATA (AX.25) frame."""
    command: Optional[int]      # kv4p command for vendor frames, None for KISS DATA
    payload: bytes
    kiss_command: int = KISS_CMD_SETHARDWARE

    def __repr__(self) -> str:
        if self.command is None:
            return f"Frame2(KISS 0x{self.kiss_command:02x}, {len(self.payload)}B)"
        try:
            name = DeviceCommand2(self.command).name
        except ValueError:
            name = f"0x{self.command:02x}"
        return f"Frame2({name}, {len(self.payload)}B)"


class KissParser:
    """Incremental KISS decoder for the device->host byte stream.

    Bytes outside a frame (the ESP32 boot ROM text and the firmware's ASCII
    banner) are ignored, as the firmware's own parser does.
    """

    MAX_FRAME = PROTO_MTU + 1 + 6

    def __init__(self) -> None:
        self._frame = bytearray()
        self._in_frame = False
        self._escape = False
        self._drop = False

    def feed(self, data: bytes) -> list[Frame2]:
        out: list[Frame2] = []
        for b in data:
            if b == FEND:
                if self._in_frame and self._frame and not self._drop:
                    f = self._decode(bytes(self._frame))
                    if f is not None:
                        out.append(f)
                self._frame.clear()
                self._in_frame = True
                self._escape = False
                self._drop = False
            elif not self._in_frame or self._drop:
                continue
            elif self._escape:
                self._escape = False
                if b == TFEND:
                    self._append(FEND)
                elif b == TFESC:
                    self._append(FESC)
                else:
                    self._drop = True
            elif b == FESC:
                self._escape = True
            else:
                self._append(b)
        return out

    def _append(self, b: int) -> None:
        if len(self._frame) >= self.MAX_FRAME:
            self._drop = True
        else:
            self._frame.append(b)

    @staticmethod
    def _decode(frame: bytes) -> Optional[Frame2]:
        port, cmd = frame[0] >> 4, frame[0] & 0x0F
        if port != 0:
            return None
        body = frame[1:]
        if cmd == KISS_CMD_SETHARDWARE:
            if (len(body) < 6 or body[:4] != VENDOR_PREFIX
                    or body[4] != PROTOCOL_VERSION):
                return None
            return Frame2(command=body[5], payload=body[6:])
        return Frame2(command=None, payload=body, kiss_command=cmd)
