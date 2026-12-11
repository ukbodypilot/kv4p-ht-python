"""High-level KV4P HT radio interface, for firmware 1.x and 2.x.

``open()`` resets the ESP32 (the USB bridge's RTS line, as esptool does) and
reads the HELLO it sends on boot. The HELLO's framing says which firmware is
running:

* 1.x (DEADBEEF framing, Opus audio): the original protocol, unchanged.
* 2.x (KISS + "KV4P" vendor frames, 16 kHz IMA ADPCM audio, one desired-state
  snapshot for all radio settings): kv4p-ht v2.0.0.0 and later.

The same methods work on both: ``tune``, ``set_filters``, ``set_power``,
``enable_smeter``, ``ptt_on``/``ptt_off``, ``stop``. For audio use the PCM
interface, which hides the codec: ``on_rx_pcm`` receives 48 kHz mono int16
bytes and ``send_pcm`` takes them. ``on_rx_audio``/``send_audio`` still pass
raw codec frames (Opus on 1.x, ADPCM blocks on 2.x).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import Callable, Optional

import numpy as np
import serial

from . import adpcm
from . import protocol_v2 as p2
from .protocol import (
    CapabilityFlags,
    DeviceCommand,
    FiltersConfig,
    GroupConfig,
    HostCommand,
    Packet,
    PacketParser,
    RfModuleType,
    VersionInfo,
    build_packet,
)
from .resample import Downsampler, Upsampler

log = logging.getLogger(__name__)

# Callbacks
AudioCallback = Callable[[bytes], None]       # raw codec frame (Opus or ADPCM)
PcmCallback = Callable[[bytes], None]         # 48 kHz mono int16 PCM
SmeterCallback = Callable[[int], None]        # RSSI 0-255
PttCallback = Callable[[bool], None]          # physical PTT state
StateCallback = Callable[[p2.DeviceState], None]
Ax25Callback = Callable[[bytes], None]

OPUS_FRAME_SAMPLES = 1920                     # 40 ms at 48 kHz (1.x)
V2_FRAME_SAMPLES_48K = p2.FRAME_SAMPLES * 3   # 747
V2_KEEPALIVE_S = 0.1                          # silence while keyed and idle
V2_AUDIO_WAIT_S = 0.1                         # drop a TX audio frame after this flow-control stall
V2_STATE_WAIT_S = 1.0


class KV4PRadio:
    """
    Headless driver for the KV4P HT radio over USB serial.

    Usage::

        radio = KV4PRadio("/dev/ttyUSB0")
        radio.on_rx_pcm = handle_48k_pcm
        radio.open()
        radio.tune(GroupConfig(tx_freq=146.520, rx_freq=146.520))
        ...
        radio.close()
    """

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.05,
                 reset_on_open: bool = True):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.reset_on_open = reset_on_open

        self._ser: Optional[serial.Serial] = None
        self._parser = PacketParser()
        self._kiss = p2.KissParser()
        self._reader_thread: Optional[threading.Thread] = None
        self._running = False
        self._write_lock = threading.Lock()

        # Detected protocol: 1, 2, or None before the handshake
        self.protocol: Optional[int] = None
        self._detect_event = threading.Event()

        # 1.x state
        self.version: Optional[VersionInfo] = None
        self._handshake_event = threading.Event()
        self._version_event = threading.Event()
        self._tx_window = 0
        self._tx_window_lock = threading.Condition()

        # 2.x state
        self.hello2: Optional[p2.Hello2] = None
        self.device_state: Optional[p2.DeviceState] = None
        self.identity: Optional[p2.DeviceIdentity] = None
        self._desired = p2.HostDesiredState()
        self._state_lock = threading.Lock()
        self._state_retries = 0
        self._window = 0
        self._window_stuck = False
        self._window_cv = threading.Condition()
        self._last_phys_ptt = False
        self._last_tx_frame = 0.0
        self._keepalive: Optional[threading.Thread] = None

        # PCM codec state (created lazily)
        self._opus_enc = None
        self._opus_dec = None
        self._adpcm_enc = adpcm.Encoder()
        self._up = Upsampler()
        self._down = Downsampler()
        self._pcm_tx = np.zeros(0, dtype=np.int16)      # 1.x: 48 kHz pending
        self._pcm16_tx = np.zeros(0, dtype=np.int16)    # 2.x: 16 kHz pending
        self._pcm_lock = threading.Lock()

        # Counters (read them; nothing resets them while open)
        self.stats = {
            "rx_frames": 0, "tx_frames": 0, "tx_dropped": 0,
            "keepalive_frames": 0, "state_reports": 0, "state_sent": 0,
            "state_retries": 0, "state_adopted": 0, "window_stalls": 0, "state_forced": 0, "debug_msgs": 0,
        }

        # User callbacks
        self.on_rx_audio: Optional[AudioCallback] = None
        self.on_rx_pcm: Optional[PcmCallback] = None
        self.on_smeter: Optional[SmeterCallback] = None
        self.on_phys_ptt: Optional[PttCallback] = None
        self.on_device_state: Optional[StateCallback] = None
        self.on_ax25: Optional[Ax25Callback] = None

    # ── Connection lifecycle ────────────────────────────────────────

    def open(self, handshake_timeout: float = 20.0) -> VersionInfo:
        """Open the port, detect the firmware, handshake; return version info.

        ``handshake_timeout`` bounds the wait for the boot HELLO. Firmware 2.x
        sends its HELLO after the radio module answers, which can take several
        seconds on a cold start.
        """
        self._ser = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.timeout,
        )
        self._ser.reset_input_buffer()
        self._ser.reset_output_buffer()
        self._parser = PacketParser()
        self._kiss = p2.KissParser()
        self.protocol = None
        self._detect_event.clear()
        self._handshake_event.clear()

        if self.reset_on_open:
            self._reset_esp32()

        self._running = True
        self._reader_thread = threading.Thread(
            target=self._reader_loop, daemon=True, name="kv4p-reader")
        self._reader_thread.start()

        log.info("Waiting for device HELLO...")
        self._detect_event.wait(timeout=handshake_timeout)

        if self.protocol == 2:
            return self._open_v2()
        if self.protocol is None:
            log.info("No HELLO; trying the 1.x handshake on a running device.")
            self.protocol = 1
        return self._open_v1()

    def _reset_esp32(self) -> None:
        """Hard-reset via the auto-reset circuit: EN low with IO0 high (normal boot)."""
        try:
            self._ser.dtr = False
            self._ser.rts = True
            time.sleep(0.1)
            self._ser.rts = False
        except (OSError, serial.SerialException) as e:
            log.warning("ESP32 reset failed (%s); continuing without it", e)

    def _open_v1(self) -> VersionInfo:
        # Send STOP to ensure clean state, then CONFIG to get VERSION
        self._send(HostCommand.STOP)
        time.sleep(0.2)
        self._ser.reset_input_buffer()
        self._parser = PacketParser()

        self._version_event.clear()
        self._send(HostCommand.CONFIG, bytes([1]))

        if not self._version_event.wait(timeout=5.0):
            log.warning("No VERSION response — device may be running older firmware")
            if self.version is None:
                self.version = VersionInfo()
        else:
            log.info("Connected (fw 1.x protocol): fw=%d, rf=%s, caps=%s",
                     self.version.firmware_version,
                     self.version.rf_module_type.name,
                     self.version.capability_flags)
        return self.version

    def _open_v2(self) -> VersionInfo:
        h = self.hello2
        with self._window_cv:
            self._window = h.version.window_size
        with self._state_lock:
            # Continue from the device's sequence (it is global across
            # USB/BT/BLE hosts and a lower one is ignored). Keep its stored
            # radio config; open RX audio and status reports for this session.
            ds = h.device_state
            flags = p2.StateFlags(int(ds.flags) & int(p2.HOST_FLAGS_MASK))
            flags &= ~(p2.StateFlags.PTT_REQUESTED | p2.StateFlags.SQ_OPEN_OVERRIDE
                       | p2.StateFlags.FREEDV_2400B)
            flags |= (p2.StateFlags.RX_AUDIO_OPEN | p2.StateFlags.ENABLE_STATUS_REPORTS
                      | p2.StateFlags.TX_ALLOWED)
            self._desired = p2.HostDesiredState(
                sequence=ds.applied_sequence, memory_id=ds.memory_id, flags=flags,
                bw=ds.bw, freq_tx=ds.freq_tx, freq_rx=ds.freq_rx,
                ctcss_tx=ds.ctcss_tx, squelch=ds.squelch, ctcss_rx=ds.ctcss_rx)
            self.device_state = ds
        self.version = self._version_from_hello(h)
        if not h.version.radio_module_present:
            log.warning("Firmware reports the radio module was NOT found")
        self._push_state()
        self._keepalive = threading.Thread(target=self._keepalive_loop, daemon=True,
                                           name="kv4p-tx-keepalive")
        self._keepalive.start()
        log.info("Connected (fw 2.x protocol): fw=%d, rf=%s, %.1f-%.1f MHz, features=%s",
                 h.version.firmware_version, self.version.rf_module_type.name,
                 h.version.min_freq, h.version.max_freq, h.version.features)
        return self.version

    @staticmethod
    def _version_from_hello(h: p2.Hello2) -> VersionInfo:
        v = h.version
        try:
            rf = RfModuleType(v.rf_module_type)
        except ValueError:
            log.warning("Unknown rf_module byte %d; reporting SA818_VHF", v.rf_module_type)
            rf = RfModuleType.SA818_VHF
        caps = CapabilityFlags(0)
        if v.features & p2.Features2.HAS_PHY_PTT:
            caps |= CapabilityFlags.HAS_PHYS_PTT
        if v.features & p2.Features2.HAS_HL:
            caps |= CapabilityFlags.HAS_HL_POWER
        if v.radio_module_present:
            caps |= CapabilityFlags.RADIO_DETECTED
        return VersionInfo(
            firmware_version=v.firmware_version,
            radio_module_present=v.radio_module_present,
            window_size=v.window_size,
            rf_module_type=rf,
            capability_flags=caps,
            is_valid=True,
        )

    def close(self) -> None:
        """Stop the radio and close the serial port."""
        if self._ser and self._ser.is_open:
            try:
                if self.protocol == 2:
                    self._update_state(lambda s: replace(
                        s, flags=s.flags & ~(p2.StateFlags.PTT_REQUESTED
                                             | p2.StateFlags.RX_AUDIO_OPEN
                                             | p2.StateFlags.ENABLE_STATUS_REPORTS)))
                    time.sleep(0.1)
                else:
                    self._send(HostCommand.STOP)
            except Exception:
                log.debug("stop on close failed", exc_info=True)
        self._running = False
        if self._ser and self._ser.is_open:
            self._ser.close()
        with self._window_cv:
            self._window_cv.notify_all()
        if self._reader_thread:
            self._reader_thread.join(timeout=2.0)
        if self._keepalive:
            self._keepalive.join(timeout=1.0)
        log.info("Connection closed.")

    # ── Radio control ───────────────────────────────────────────────

    def tune(self, group: GroupConfig) -> None:
        """Set TX/RX frequency, CTCSS, squelch, and bandwidth."""
        if self.protocol == 2:
            self._update_state(lambda s: replace(
                s, bw=group.bandwidth, freq_tx=group.tx_freq, freq_rx=group.rx_freq,
                ctcss_tx=group.ctcss_tx, squelch=group.squelch, ctcss_rx=group.ctcss_rx,
                flags=s.flags | p2.StateFlags.RADIO_CONFIG_VALID))
        else:
            self._send(HostCommand.GROUP, group.pack())
        log.info("Tuned to TX=%.4f RX=%.4f MHz", group.tx_freq, group.rx_freq)

    def set_filters(self, filters: FiltersConfig) -> None:
        """Set audio filters (pre-emphasis, highpass, lowpass)."""
        if self.protocol == 2:
            def f(s):
                s = s.with_flag(p2.StateFlags.FILTER_PRE, filters.pre_emphasis)
                s = s.with_flag(p2.StateFlags.FILTER_HIGH, filters.highpass)
                return s.with_flag(p2.StateFlags.FILTER_LOW, filters.lowpass)
            self._update_state(f)
        else:
            self._send(HostCommand.FILTERS, filters.pack())

    def set_power(self, high: bool) -> None:
        """Set transmit power level (high or low)."""
        if self.protocol == 2:
            self._update_state(lambda s: s.with_flag(p2.StateFlags.HIGH_POWER, high))
        else:
            self._send(HostCommand.HL_POWER, bytes([int(high)]))

    def enable_smeter(self, enabled: bool = True) -> None:
        """Enable or disable periodic RSSI/S-meter reports."""
        if self.protocol == 2:
            self._update_state(lambda s: s.with_flag(p2.StateFlags.RSSI_ENABLED, enabled))
        else:
            self._send(HostCommand.RSSI_ENABLE, bytes([int(enabled)]))

    def start_rx(self) -> None:
        """Enter receive mode. RX audio arrives via on_rx_pcm / on_rx_audio."""
        if self.protocol == 2:
            self._update_state(lambda s: s.with_flag(p2.StateFlags.RX_AUDIO_OPEN, True))
        log.info("Entering RX mode.")

    def stop(self) -> None:
        """Return radio to idle/stopped mode."""
        if self.protocol == 2:
            self._update_state(lambda s: replace(
                s, flags=s.flags & ~(p2.StateFlags.PTT_REQUESTED | p2.StateFlags.RX_AUDIO_OPEN)))
        else:
            self._send(HostCommand.STOP)
        log.info("Radio stopped.")

    # ── Transmit ────────────────────────────────────────────────────

    def ptt_on(self) -> None:
        """Key the transmitter (PTT down)."""
        with self._pcm_lock:
            self._pcm_tx = np.zeros(0, dtype=np.int16)
            self._pcm16_tx = np.zeros(0, dtype=np.int16)
        if self.protocol == 2:
            self._last_tx_frame = time.monotonic()
            self._update_state(lambda s: replace(
                s, flags=s.flags | p2.StateFlags.PTT_REQUESTED | p2.StateFlags.TX_ALLOWED))
        else:
            self._send(HostCommand.PTT_DOWN)
        log.info("PTT ON")

    def ptt_off(self) -> None:
        """Unkey the transmitter (PTT up)."""
        if self.protocol == 2:
            self._update_state(lambda s: s.with_flag(p2.StateFlags.PTT_REQUESTED, False))
        else:
            self._send(HostCommand.PTT_UP)
        log.info("PTT OFF")

    @property
    def ptt_requested(self) -> bool:
        return self.protocol == 2 and bool(self._desired.flags & p2.StateFlags.PTT_REQUESTED)

    def send_audio(self, frame: bytes) -> None:
        """Send one raw TX audio frame: Opus on 1.x, a 128-byte ADPCM block on 2.x."""
        if self.protocol == 2:
            self._send_v2_audio(frame)
        else:
            self._send(HostCommand.TX_AUDIO, frame)

    def send_pcm(self, pcm48k: bytes) -> int:
        """Queue 48 kHz mono int16 PCM for transmit; whole frames are sent now.

        Returns the number of frames sent. Call it in real time (as audio is
        produced); the radio plays frames as they arrive.
        """
        x = np.frombuffer(pcm48k, dtype=np.int16)
        sent = 0
        if self.protocol == 2:
            with self._pcm_lock:
                self._pcm16_tx = np.concatenate([self._pcm16_tx, self._down.process(x)])
                blocks = []
                while len(self._pcm16_tx) >= p2.FRAME_SAMPLES:
                    blocks.append(self._adpcm_enc.encode_block(self._pcm16_tx[:p2.FRAME_SAMPLES]))
                    self._pcm16_tx = self._pcm16_tx[p2.FRAME_SAMPLES:]
            for b in blocks:
                # Once a frame has been dropped, don't wait again until the
                # radio acks something: a stuck window must not slow the caller.
                if self._send_v2_audio(b, 0.0 if self._window_stuck else V2_AUDIO_WAIT_S):
                    sent += 1
                    self._window_stuck = False
                else:
                    self._window_stuck = True
        else:
            enc = self._opus_encoder()
            with self._pcm_lock:
                self._pcm_tx = np.concatenate([self._pcm_tx, x])
                frames = []
                while len(self._pcm_tx) >= OPUS_FRAME_SAMPLES:
                    frames.append(enc.encode(self._pcm_tx[:OPUS_FRAME_SAMPLES].tobytes(),
                                             OPUS_FRAME_SAMPLES))
                    self._pcm_tx = self._pcm_tx[OPUS_FRAME_SAMPLES:]
            for f in frames:
                self._send(HostCommand.TX_AUDIO, f)
                sent += 1
        return sent

    @property
    def pcm_frame_samples(self) -> int:
        """48 kHz samples per wire frame: 1920 (1.x Opus) or 747 (2.x ADPCM)."""
        return V2_FRAME_SAMPLES_48K if self.protocol == 2 else OPUS_FRAME_SAMPLES

    def transmit_frames(self, frames: list[bytes], frame_ms: Optional[float] = None) -> int:
        """Send raw codec frames with wall-clock pacing. Returns frames sent."""
        if frame_ms is None:
            frame_ms = p2.FRAME_SECONDS * 1000 if self.protocol == 2 else 40.0
        sent = 0
        t0 = time.monotonic()
        for i, frame in enumerate(frames):
            self.send_audio(frame)
            sent += 1
            target = t0 + (i + 1) * (frame_ms / 1000.0)
            now = time.monotonic()
            if target > now:
                time.sleep(target - now)
        return sent

    def send_ax25(self, ax25: bytes) -> None:
        """2.x only: transmit an AX.25 frame (no FCS) on the current channel."""
        if self.protocol != 2:
            raise RuntimeError("AX.25 TX needs firmware 2.x")
        self._write_v2(p2.encode_kiss(p2.KISS_CMD_DATA, ax25), V2_STATE_WAIT_S)

    # ── 2.x internals ───────────────────────────────────────────────

    def _update_state(self, change) -> None:
        with self._state_lock:
            nxt = change(self._desired)
            if nxt == self._desired:
                return
            self._desired = nxt
        self._push_state()

    def _push_state(self) -> None:
        with self._state_lock:
            self._desired = replace(self._desired, sequence=self._desired.sequence + 1)
            frame = p2.encode_vendor(p2.HostCommand2.DESIRED_STATE, self._desired.pack())
            self._state_retries = 0
        self.stats["state_sent"] += 1
        if self._write_v2(frame, V2_STATE_WAIT_S):
            return
        if not self._desired.flags & p2.StateFlags.PTT_REQUESTED:
            # Never let flow control keep the radio keyed: send the unkey
            # anyway. 2026-12-10, real radio: RF into the USB link at full
            # power stopped the window acks, and the PTT release was dropped.
            # A small frame past the window is the lesser risk.
            log.warning("flow-control window full; sending the PTT release anyway")
            self.stats["state_forced"] += 1
            with self._window_cv:
                self._window = max(0, self._window - len(frame))
            self._write(frame)
        else:
            log.warning("desired state not sent: flow-control window stayed full")

    def _send_v2_audio(self, block: bytes, max_wait: float = V2_AUDIO_WAIT_S) -> bool:
        ok = self._write_v2(p2.encode_vendor(p2.HostCommand2.TX_AUDIO, block), max_wait)
        if ok:
            self.stats["tx_frames"] += 1
            self._last_tx_frame = time.monotonic()
        else:
            self.stats["tx_dropped"] += 1
        return ok

    def _write_v2(self, frame: bytes, max_wait: float) -> bool:
        deadline = time.monotonic() + max_wait
        with self._window_cv:
            stalled = False
            while self._window < len(frame):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._running:
                    return False
                stalled = True
                self._window_cv.wait(remaining)
            if stalled:
                self.stats["window_stalls"] += 1
            self._window -= len(frame)
        self._write(frame)
        return True

    def _keepalive_loop(self) -> None:
        """Firmware 2.x drops PTT after ~1.56 s without a TX frame: send silence."""
        silent = np.zeros(p2.FRAME_SAMPLES, dtype=np.int16)
        while self._running:
            time.sleep(V2_KEEPALIVE_S / 2)
            if (self.ptt_requested
                    and time.monotonic() - self._last_tx_frame >= V2_KEEPALIVE_S):
                if self._send_v2_audio(adpcm.Encoder().encode_block(silent)):
                    self.stats["keepalive_frames"] += 1

    def _on_device_state(self, ds: p2.DeviceState) -> None:
        """Follow the app's RadioModuleController.updateDeviceState()."""
        self.device_state = ds
        self.stats["state_reports"] += 1
        resend = None
        adopted = False
        with self._state_lock:
            if ds.applied_sequence > self._desired.sequence:
                # The firmware changed state itself (its TX watchdog or the
                # 200 s runaway-TX limit released PTT) or another host did.
                # Adopt its state, keeping our session flags: re-asserting
                # would defeat the firmware's TX safety limits.
                session = (p2.StateFlags.RX_AUDIO_OPEN | p2.StateFlags.ENABLE_STATUS_REPORTS
                           | p2.StateFlags.SQ_OPEN_OVERRIDE)
                glob = p2.StateFlags(int(ds.flags) & int(p2.HOST_FLAGS_MASK)) & ~session
                self._desired = replace(
                    self._desired, sequence=ds.applied_sequence,
                    flags=glob | (self._desired.flags & session),
                    **({} if not ds.flags & p2.StateFlags.RADIO_CONFIG_VALID else dict(
                        memory_id=ds.memory_id, bw=ds.bw, freq_tx=ds.freq_tx,
                        freq_rx=ds.freq_rx, ctcss_tx=ds.ctcss_tx, squelch=ds.squelch,
                        ctcss_rx=ds.ctcss_rx)))
                self._state_retries = 0
                adopted = True
            elif (ds.applied_sequence == self._desired.sequence and not self._in_sync(ds)
                  and self._state_retries < 3):
                self._state_retries += 1
                resend = p2.encode_vendor(p2.HostCommand2.DESIRED_STATE, self._desired.pack())
        if adopted:
            self.stats["state_adopted"] += 1
            log.info("Device changed state itself (seq %d, ptt=%s); adopted",
                     ds.applied_sequence, bool(ds.flags & p2.StateFlags.PTT_REQUESTED))
        if resend is not None:
            self.stats["state_retries"] += 1
            self._write_v2(resend, V2_STATE_WAIT_S)

        if self.on_device_state:
            self.on_device_state(ds)
        phys = bool(ds.flags & p2.StateFlags.PHYS_PTT_DOWN)
        if phys != self._last_phys_ptt:
            self._last_phys_ptt = phys
            if self.on_phys_ptt:
                self.on_phys_ptt(phys)
        if (self.on_smeter and ds.flags & p2.StateFlags.RSSI_ENABLED
                and not ds.flags & p2.StateFlags.TX_ACTIVE):
            self.on_smeter(ds.latest_rssi)

    def _in_sync(self, ds: p2.DeviceState) -> bool:
        d = self._desired
        if ds.last_error != 0:
            return False
        mask = int(p2.HOST_FLAGS_MASK)
        if (int(ds.flags) & mask) != (int(d.flags) & mask):
            return False
        if not d.flags & p2.StateFlags.RADIO_CONFIG_VALID:
            return True
        return (ds.bw == d.bw and ds.freq_tx == np.float32(d.freq_tx)
                and ds.freq_rx == np.float32(d.freq_rx) and ds.ctcss_tx == d.ctcss_tx
                and ds.squelch == d.squelch and ds.ctcss_rx == d.ctcss_rx)

    def _dispatch_v2(self, f: p2.Frame2) -> None:
        if f.command is None:
            # Only once 2.x is confirmed: during detection a 1.x Opus payload
            # can contain 0xC0 and look like a KISS frame.
            if self.protocol == 2 and f.kiss_command == p2.KISS_CMD_DATA and self.on_ax25:
                self.on_ax25(f.payload)
            return
        cmd = f.command
        if cmd == p2.DeviceCommand2.RX_AUDIO:
            self.stats["rx_frames"] += 1
            if self.on_rx_audio:
                self.on_rx_audio(f.payload)
            if self.on_rx_pcm:
                pcm16 = adpcm.decode_block(f.payload, p2.FRAME_SAMPLES)
                self.on_rx_pcm(self._up.process(pcm16).tobytes())
        elif cmd == p2.DeviceCommand2.WINDOW_UPDATE and len(f.payload) >= 4:
            with self._window_cv:
                self._window += p2.unpack_window_update(f.payload)
                self._window_stuck = False
                self._window_cv.notify_all()
        elif cmd == p2.DeviceCommand2.DEVICE_STATE and len(f.payload) >= p2.DeviceState.SIZE:
            self._on_device_state(p2.DeviceState.unpack(f.payload))
        elif cmd == p2.DeviceCommand2.HELLO:
            try:
                self.hello2 = p2.Hello2.unpack(f.payload)
            except ValueError:
                log.exception("Bad 2.x HELLO")
                return
            if self.protocol is None:
                self.protocol = 2
                self._detect_event.set()
        elif cmd == p2.DeviceCommand2.DEVICE_IDENTITY:
            try:
                self.identity = p2.DeviceIdentity.unpack(f.payload)
            except ValueError:
                log.debug("bad DEVICE_IDENTITY")
        elif p2.DeviceCommand2.DEBUG_INFO <= cmd <= p2.DeviceCommand2.DEBUG_TRACE:
            self.stats["debug_msgs"] += 1
            log.debug("fw: %s", f.payload.decode("utf-8", "replace").strip())

    # ── 1.x internals / shared I/O ──────────────────────────────────

    def _opus_encoder(self):
        if self._opus_enc is None:
            import opuslib
            self._opus_enc = opuslib.Encoder(48000, 1, opuslib.APPLICATION_VOIP)
        return self._opus_enc

    def _opus_decoder(self):
        if self._opus_dec is None:
            import opuslib
            self._opus_dec = opuslib.Decoder(48000, 1)
        return self._opus_dec

    def _write(self, data: bytes) -> None:
        if not self._ser or not self._ser.is_open:
            raise ConnectionError("Serial port not open")
        with self._write_lock:
            self._ser.write(data)
            self._ser.flush()

    def _send(self, cmd: HostCommand, payload: bytes = b"") -> None:
        """Build and transmit a 1.x framed packet."""
        self._write(build_packet(cmd, payload))

    def _reader_loop(self) -> None:
        """Background thread: read serial data and dispatch packets."""
        while self._running:
            try:
                if not self._ser or not self._ser.is_open:
                    break
                data = self._ser.read(4096)
                if not data:
                    continue
                if self.protocol in (None, 1):
                    for pkt in self._parser.feed(data):
                        self._dispatch(pkt)
                if self.protocol in (None, 2):
                    for f in self._kiss.feed(data):
                        self._dispatch_v2(f)
            except (serial.SerialException, TypeError, OSError) as e:
                if self._running:
                    log.error("Serial error: %s", e)
                break
            except Exception:
                log.exception("Reader thread error")
        self._running = False

    def _dispatch(self, pkt: Packet) -> None:
        """Route an incoming 1.x packet to the appropriate handler."""
        try:
            cmd = DeviceCommand(pkt.command)
        except ValueError:
            log.debug("Unknown device command 0x%02x (%dB)",
                      pkt.command, len(pkt.payload))
            return

        if cmd == DeviceCommand.HELLO:
            log.debug("Received HELLO")
            self._handshake_event.set()
            if self.protocol is None:
                self.protocol = 1
                self._detect_event.set()

        elif cmd == DeviceCommand.VERSION:
            try:
                self.version = VersionInfo.unpack(pkt.payload)
                self._version_event.set()
            except Exception:
                log.exception("Failed to parse VERSION")

        elif cmd == DeviceCommand.RX_AUDIO:
            self.stats["rx_frames"] += 1
            if self.on_rx_audio:
                self.on_rx_audio(pkt.payload)
            if self.on_rx_pcm:
                try:
                    self.on_rx_pcm(self._opus_decoder().decode(pkt.payload, OPUS_FRAME_SAMPLES))
                except ImportError:
                    log.error("opuslib not installed: 1.x RX audio cannot be decoded")
                    self.on_rx_pcm = None

        elif cmd == DeviceCommand.SMETER_REPORT:
            if pkt.payload and self.on_smeter:
                self.on_smeter(pkt.payload[0])

        elif cmd == DeviceCommand.WINDOW_UPDATE:
            if len(pkt.payload) >= 2:
                import struct
                with self._tx_window_lock:
                    self._tx_window = struct.unpack("<H", pkt.payload[:2])[0]
                    self._tx_window_lock.notify_all()

        elif cmd == DeviceCommand.PHYS_PTT_DOWN:
            if self.on_phys_ptt:
                self.on_phys_ptt(True)

        elif cmd == DeviceCommand.PHYS_PTT_UP:
            if self.on_phys_ptt:
                self.on_phys_ptt(False)

        else:
            log.debug("Unhandled: %s", pkt)

    # ── Context manager ─────────────────────────────────────────────

    def __enter__(self) -> KV4PRadio:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
