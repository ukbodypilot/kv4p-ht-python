"""KV4PRadio end to end against simulated 1.x and 2.x radios (no hardware).

    python3 tests/test_radio_sim.py
"""
import os

OLD_REV = "0607607"   # last 1.x-only driver (before 2.x support, 99d1d1e)
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_device import FakeV1, FakeV2  # noqa: E402
from kv4p import radio as radio_mod  # noqa: E402
from kv4p import protocol_v2 as p2  # noqa: E402
from kv4p.protocol import FiltersConfig, GroupConfig  # noqa: E402

F = p2.StateFlags
failed = False


def check(name, ok, detail=""):
    global failed
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    failed |= not ok


def wait(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def peak_hz(pcm, rate):
    x = np.asarray(pcm, dtype=np.float64)
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / rate)[int(np.argmax(spec))]


def tone48(hz, seconds, amp=12000):
    t = np.arange(int(48000 * seconds)) / 48000
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.int16)


# ── 2.x ─────────────────────────────────────────────────────────────
dev = FakeV2(applied_sequence=41, tone_hz=1000.0)
r = radio_mod.KV4PRadio(dev.port, reset_on_open=False)
rx = []
smeter = []
r.on_rx_pcm = rx.append
r.on_smeter = smeter.append
v = r.open(handshake_timeout=3)
check("2.x detected from the HELLO framing", r.protocol == 2)
check("version from HELLO", v.is_valid and v.firmware_version == 18 and v.rf_module_type.name == "SA818_VHF"
      and r.hello2.version.max_freq == 174.0, str(v))
check("device identity read", r.identity is not None and r.identity.name == "kv4p-ABCDEF")
check("first snapshot continues the device sequence (41 -> 42)",
      wait(lambda: dev.desired.sequence == 42), str(dev.desired.sequence))
check("RX audio + status reports opened, TX allowed",
      wait(lambda: dev.session_flags & F.RX_AUDIO_OPEN and dev.session_flags & F.ENABLE_STATUS_REPORTS
           and dev.desired.flags & F.TX_ALLOWED))

r.tune(GroupConfig(tx_freq=147.435, rx_freq=146.52, bandwidth=1, ctcss_tx=12, squelch=3, ctcss_rx=0))
r.set_filters(FiltersConfig(pre_emphasis=True, highpass=True, lowpass=False))
r.set_power(False)
r.enable_smeter(True)
ok = wait(lambda: abs(dev.desired.freq_rx - 146.52) < 1e-3 and abs(dev.desired.freq_tx - 147.435) < 1e-3
          and dev.desired.ctcss_tx == 12 and dev.desired.squelch == 3
          and dev.desired.flags & F.RADIO_CONFIG_VALID and dev.desired.flags & F.FILTER_PRE
          and dev.desired.flags & F.FILTER_HIGH and not dev.desired.flags & F.FILTER_LOW
          and not dev.desired.flags & F.HIGH_POWER and dev.desired.flags & F.RSSI_ENABLED)
check("tune/filters/power/smeter land in the device's desired state", ok, str(dev.desired))
check("S-meter from status reports", wait(lambda: 77 in smeter))

rx.clear()
time.sleep(1.0)
pcm = np.frombuffer(b"".join(rx), dtype=np.int16)
check("RX: ~1 s of 48 kHz PCM from ADPCM frames", 40000 < len(pcm) < 56000, f"{len(pcm)} samples")
check("RX: the radio's 1 kHz tone survives decode + upsample",
      len(pcm) > 4800 and abs(peak_hz(pcm[2000:], 48000) - 1000) < 15,
      f"{peak_hz(pcm[2000:], 48000):.0f} Hz" if len(pcm) > 4800 else "")
lvl = np.sqrt(np.mean(pcm[2000:].astype(float) ** 2)) if len(pcm) > 4800 else 0
check("RX: level kept (8000 peak sine -> ~5650 rms)", 4500 < lvl < 6500, f"{lvl:.0f} rms")

# TX: real-time 48 kHz chunks like the gateway's 50 ms tick
r.ptt_on()
check("PTT on keys the device", wait(lambda: dev.mode == p2.DeviceMode.TX))
src = tone48(700, 1.0)
for i in range(0, len(src), 2400):
    r.send_pcm(src[i:i + 2400].tobytes())
    time.sleep(0.05)
time.sleep(0.1)
r.ptt_off()
check("PTT off unkeys", wait(lambda: dev.mode != p2.DeviceMode.TX))
got = np.concatenate(dev.tx_pcm16) if dev.tx_pcm16 else np.zeros(0)
check("TX: the device decoded ~1 s of 16 kHz audio", 14000 < len(got) < 18500, f"{len(got)} samples")
check("TX: 700 Hz arrives as 700 Hz", len(got) > 3000 and abs(peak_hz(got[500:], 16000) - 700) < 15,
      f"{peak_hz(got[500:], 16000):.0f} Hz" if len(got) > 3000 else "")
check("TX: no frames dropped by flow control", r.stats["tx_dropped"] == 0, str(r.stats))

# Keyed with no audio: the keepalive must hold the firmware watchdog off
dev.tx_pcm16.clear()
r.ptt_on()
time.sleep(2.5)
check("keyed and silent 2.5 s: device still transmitting (watchdog held off)",
      dev.mode == p2.DeviceMode.TX and dev.watchdog_fired == 0)
check("keepalive frames were silence", r.stats["keepalive_frames"] > 10
      and np.abs(np.concatenate(dev.tx_pcm16)).max() == 0, str(r.stats["keepalive_frames"]))
r.ptt_off()
wait(lambda: dev.mode != p2.DeviceMode.TX)

# The firmware releasing PTT itself is adopted, not fought
radio_mod.V2_KEEPALIVE_S = 99
r.ptt_on()
check("watchdog fires without keepalive", wait(lambda: dev.watchdog_fired == 1, 4))
check("host adopts the device's PTT release", wait(lambda: not r.ptt_requested) and r.stats["state_adopted"] >= 1)
time.sleep(0.6)
check("and does not re-key the radio", dev.mode != p2.DeviceMode.TX)
r.ptt_on()
check("next PTT press keys again (sequence caught up)", wait(lambda: dev.mode == p2.DeviceMode.TX))
r.ptt_off()
radio_mod.V2_KEEPALIVE_S = 0.1

# Window acks stop while keyed (seen on hardware: RF into USB at full power).
r.ptt_on()
check("keyed before the acks stop", wait(lambda: dev.mode == p2.DeviceMode.TX))
dev.ack = False
silence = np.zeros(4800, np.int16).tobytes()
t_send = time.monotonic()
for _ in range(10):                      # 1 s of audio: more than the window holds
    r.send_pcm(silence)
check("send_pcm does not block per dropped frame", time.monotonic() - t_send < 0.6,
      f"{time.monotonic() - t_send:.2f}s, dropped {r.stats['tx_dropped']}")
with r._window_cv:
    r._window = 0                        # exhausted, as on the hardware
r.ptt_off()
check("PTT release still reaches the radio with the window full",
      wait(lambda: dev.mode != p2.DeviceMode.TX) and r.stats["state_forced"] == 1, str(r.stats["state_forced"]))
dev.ack = True

r.close()
check("close stops RX audio and reports", wait(lambda: not dev.session_flags & F.RX_AUDIO_OPEN))
dev.close()


# ── 1.x: byte-identical to the library before this change ──────────
def run_v1(mod_radio):
    d = FakeV1()
    rr = mod_radio.KV4PRadio(d.port) if mod_radio is not radio_mod else mod_radio.KV4PRadio(d.port, reset_on_open=False)
    ver = rr.open(handshake_timeout=3)
    rr.tune(GroupConfig(tx_freq=147.435, rx_freq=146.52, bandwidth=1, ctcss_tx=12, squelch=3))
    rr.set_filters(FiltersConfig(True, True, True))
    rr.set_power(True)
    rr.enable_smeter(True)
    rr.ptt_on()
    rr.send_audio(b"\x01\x02\x03")
    rr.ptt_off()
    time.sleep(0.3)
    rr.close()
    time.sleep(0.2)
    d.close()
    return ver, bytes(d.raw)


old_dir = tempfile.mkdtemp()
os.makedirs(os.path.join(old_dir, "kv4p_old"))
for name in ("__init__", "radio", "protocol", "audio", "tx_audio"):
    src = subprocess.run(["git", "-C", ROOT, "show", f"{OLD_REV}:kv4p/{name}.py"], capture_output=True,
                         text=True).stdout
    open(os.path.join(old_dir, "kv4p_old", f"{name}.py"), "w").write(src)
sys.path.insert(0, old_dir)
import kv4p_old.radio as old_radio  # noqa: E402

ver_new, bytes_new = run_v1(radio_mod)
ver_old, bytes_old = run_v1(old_radio)
check("1.x detected and VERSION read", ver_new.is_valid and ver_new.firmware_version == 13, str(ver_new))
check("1.x: host bytes identical to the old library", bytes_new == bytes_old and len(bytes_new) > 40,
      f"{len(bytes_new)} vs {len(bytes_old)} bytes")

print("FAILED" if failed else "OK")
sys.exit(1 if failed else 0)
