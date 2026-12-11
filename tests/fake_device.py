"""Simulated KV4P radios on a pseudo-terminal, for tests without hardware.

FakeV2 mirrors firmware 2.1's protocol logic (kv4p_ht_esp32_wroom_32.ino):
boot banner + HELLO, a window ack for every host frame, the desired-state
sequence rule, status reports, RX audio while RX audio is open, TX while PTT
is requested and allowed, and the TX watchdog that releases PTT after ~1.56 s
without a TX frame. FakeV1 speaks the 1.x DEADBEEF protocol and records what
the host sends.
"""

import os
import struct
import threading
import time

import numpy as np

from kv4p import adpcm
from kv4p import protocol_v2 as p2
from kv4p.protocol import PacketParser, build_packet

F = p2.StateFlags


class _Pty:
    def __init__(self):
        self.master, slave = os.openpty()
        self.port = os.ttyname(slave)
        self._slave = slave
        self.running = True
        self.rx = bytearray()

    def write(self, data):
        os.write(self.master, data)

    def close(self):
        self.running = False
        for fd in (self.master, self._slave):
            try:
                os.close(fd)
            except OSError:
                pass


class FakeV2(_Pty):
    def __init__(self, applied_sequence=41, tone_hz=1000.0, watchdog=True, clock=1.0,
                 hello_delay=0.3):
        super().__init__()
        self.lock = threading.Lock()
        self.desired = p2.HostDesiredState(sequence=applied_sequence, memory_id=-1,
                                           flags=F.HIGH_POWER, bw=1)
        self.session_flags = F(0)
        self.mode = p2.DeviceMode.STOPPED
        self.tx_pcm16 = []
        self.desired_log = []
        self.last_tx_frame = 0.0
        self.watchdog = watchdog
        self.watchdog_fired = 0
        self.tone_hz = tone_hz
        self.clock = clock              # >1: the radio's audio clock runs fast
        self.hello_delay = hello_delay  # boot time before the HELLO
        self.ack = True                 # False: stop window acks (RF into USB, 2026-12-10)
        self._enc = adpcm.Encoder()
        self._n = 0
        self._kiss = p2.KissParser()
        self._dirty = True
        threading.Thread(target=self._run, daemon=True).start()

    def device_state(self):
        flags = self.desired.flags | (self.session_flags & (F.RX_AUDIO_OPEN | F.ENABLE_STATUS_REPORTS
                                                            | F.SQ_OPEN_OVERRIDE))
        if self.mode == p2.DeviceMode.TX:
            flags |= F.TX_ACTIVE
        d = self.desired
        return struct.pack("<IiHBffBBBcBBB", d.sequence, d.memory_id, int(flags) & 0xFFFF, d.bw,
                           d.freq_tx, d.freq_rx, d.ctcss_tx, d.squelch, d.ctcss_rx, b"f",
                           int(self.mode), 0, 77)

    def _send(self, cmd, payload):
        self.write(p2.encode_vendor(cmd, payload))

    def _reconcile(self):
        want_tx = bool(self.desired.flags & F.PTT_REQUESTED) and bool(self.desired.flags & F.TX_ALLOWED)
        new = (p2.DeviceMode.TX if want_tx else
               p2.DeviceMode.RX if self.session_flags & F.RX_AUDIO_OPEN else p2.DeviceMode.STOPPED)
        if new == p2.DeviceMode.TX and self.mode != p2.DeviceMode.TX:
            self.last_tx_frame = time.monotonic()
        self.mode = new
        self._dirty = True

    def _handle(self, f):
        if f.command == p2.HostCommand2.DESIRED_STATE:
            inc = struct.unpack("<IiHBffBBB", f.payload)
            seq, flags = inc[0], F(inc[2])
            with self.lock:
                self.desired_log.append(inc)
                old_session = self.session_flags
                self.session_flags = flags & (F.RX_AUDIO_OPEN | F.ENABLE_STATUS_REPORTS | F.SQ_OPEN_OVERRIDE)
                changed = seq > self.desired.sequence
                if changed:
                    self.desired = p2.HostDesiredState(
                        sequence=seq, memory_id=inc[1],
                        flags=flags & ~(F.RX_AUDIO_OPEN | F.ENABLE_STATUS_REPORTS | F.SQ_OPEN_OVERRIDE),
                        bw=inc[3], freq_tx=inc[4], freq_rx=inc[5], ctcss_tx=inc[6], squelch=inc[7],
                        ctcss_rx=inc[8])
                if changed or old_session != self.session_flags:
                    self._reconcile()
        elif f.command == p2.HostCommand2.TX_AUDIO:
            with self.lock:
                if self.mode == p2.DeviceMode.TX:
                    self.tx_pcm16.append(adpcm.decode_block(f.payload))
                    self.last_tx_frame = time.monotonic()

    def _run(self):
        time.sleep(self.hello_delay)
        self.write(b"\r\n===== kv4p serial output =====\r\n")
        ds = self.device_state()
        hello = struct.pack("<HcIBffB", 18, b"f", 4096, 0, 134.0, 174.0, 0x13) + ds
        self._send(p2.DeviceCommand2.HELLO, hello)
        self._send(p2.DeviceCommand2.DEVICE_IDENTITY, struct.pack("<IB", 0xABCDEF, 11) + b"kv4p-ABCDEF")
        os.set_blocking(self.master, False)
        next_audio = next_report = time.monotonic()
        while self.running:
            try:
                data = os.read(self.master, 4096)
            except BlockingIOError:
                data = b""
            except OSError:
                return
            if data:
                # window ack per complete frame = its encoded length
                for f, enc_len in self._frames(data):
                    self._handle(f)
                    if self.ack:
                        self._send(p2.DeviceCommand2.WINDOW_UPDATE, struct.pack("<I", enc_len))
            now = time.monotonic()
            with self.lock:
                if (self.watchdog and self.mode == p2.DeviceMode.TX
                        and now - self.last_tx_frame >= p2.TX_AUDIO_TIMEOUT_S):
                    self.desired = self.desired.with_flag(F.PTT_REQUESTED, False)
                    self.desired = p2.HostDesiredState(**{**self.desired.__dict__,
                                                          "sequence": self.desired.sequence + 1})
                    self.watchdog_fired += 1
                    self._reconcile()
                report = self.session_flags & F.ENABLE_STATUS_REPORTS and (self._dirty or now >= next_report)
                state = self.device_state() if report else None
                if report:
                    self._dirty = False
                    next_report = now + 0.5
                send_audio = self.mode == p2.DeviceMode.RX and now >= next_audio
            if state:
                self._send(p2.DeviceCommand2.DEVICE_STATE, state)
            if send_audio:
                t = (self._n + np.arange(p2.FRAME_SAMPLES)) / p2.WIRE_SAMPLE_RATE
                self._n += p2.FRAME_SAMPLES
                pcm = (8000 * np.sin(2 * np.pi * self.tone_hz * t)).astype(np.int16)
                self._send(p2.DeviceCommand2.RX_AUDIO, self._enc.encode_block(pcm))
                next_audio += p2.FRAME_SECONDS / self.clock
            time.sleep(0.002)

    def _frames(self, data):
        """Yield (frame, encoded length) the way the firmware counts it."""
        out = []
        self.rx.extend(data)
        while True:
            try:
                start = self.rx.index(p2.FEND)
                end = self.rx.index(p2.FEND, start + 1)
            except ValueError:
                return out
            raw = bytes(self.rx[start:end + 1])
            del self.rx[:end]          # keep the closing FEND as the next opener
            if end == start + 1:
                continue
            for f in p2.KissParser().feed(raw):
                out.append((f, len(raw)))


class FakeV1(_Pty):
    """1.x radio: HELLO on start, VERSION on CONFIG; records host packets."""

    def __init__(self):
        super().__init__()
        self.packets = []
        self.raw = bytearray()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        time.sleep(0.3)
        self.write(build_packet(0x06))
        parser = PacketParser()
        while self.running:
            try:
                data = os.read(self.master, 4096)
            except OSError:
                return
            self.raw.extend(data)
            for pkt in parser.feed(data):
                self.packets.append(pkt)
                if pkt.command == 0x06:     # CONFIG -> VERSION
                    self.write(build_packet(0x08, struct.pack("<HcIBB", 13, b"f", 1024, 0, 3)))
