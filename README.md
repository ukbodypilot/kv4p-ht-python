# kv4p-ht-python

Python driver for headless control of the [KV4P HT](https://kv4p.com) ham radio over USB serial.

Lets you control the KV4P HT from a Linux box (Raspberry Pi, etc.) without the Android app.

## Install

```bash
pip install -e .

# With Opus audio support:
pip install -e ".[audio]"
```

## Firmware 1.x and 2.x

Works with both generations of the KV4P HT firmware, and picks the right one
by itself: `open()` resets the ESP32 and reads the HELLO it sends on boot.

| | 1.x (up to v1.9.9.x) | 2.x (v2.0.0.0 and later, tested against v2.1.0.0) |
|---|---|---|
| Framing | `DEADBEEF` + command + length | KISS, kv4p commands in `KV4P` SETHARDWARE vendor frames |
| Control | PTT / GROUP / FILTERS / ... commands | one desired-state snapshot, sequence-numbered |
| Audio | Opus, 48 kHz, 40 ms frames | IMA ADPCM, 16 kHz, 128-byte blocks (15.6 ms) |
| Extras | | KISS TNC (AX.25 in and out), device state reports, flow-control window |

The same methods drive both. Use the PCM interface for audio and the codec is
handled for you: 48 kHz mono int16 in and out (Opus needs `opuslib`, 1.x only).

On 2.x the firmware releases PTT if no TX audio arrives for ~1.5 s, so the
driver sends silence while keyed. If the firmware releases PTT itself (its
200 s runaway-TX limit), the driver follows it rather than re-keying.

## Quick start

```python
from kv4p import KV4PRadio, GroupConfig

radio = KV4PRadio("/dev/ttyUSB0")
radio.on_rx_pcm = lambda pcm48k: handle_audio(pcm48k)     # bytes, int16 mono
radio.on_smeter = lambda rssi: print(f"S-meter: {rssi}")

version = radio.open()            # detects firmware 1.x or 2.x
print(radio.protocol, version.firmware_version)
radio.tune(GroupConfig(tx_freq=146.520, rx_freq=146.520, squelch=4))
radio.enable_smeter(True)

# TX: feed 48 kHz PCM in real time
radio.ptt_on()
radio.send_pcm(pcm48k_chunk)
radio.ptt_off()

radio.close()
```

`on_rx_audio` / `send_audio` still pass raw codec frames (Opus on 1.x, ADPCM
blocks on 2.x). On 2.x, `on_ax25` and `send_ax25` give the KISS TNC, and
`radio.stats` counts frames, drops, keepalives and state resends.

## CLI

```bash
kv4p /dev/ttyUSB0 -f 146.520 --smeter -v
```

## Protocol

Based on the [KV4P HT firmware](https://github.com/VanceVagell/kv4p-ht) serial protocol
(115200 baud, 8N1; SA818/DRA818 radio module controlled by an ESP32). The 2.x
implementation follows `protocol.h` and the Android app's `Protocol.java`,
`RadioModuleController.java` and `ImaAdpcm.java` from kv4p-ht v2.1.0.0.

## Tests

```bash
python3 tests/test_radio_sim.py
```

Runs the driver against simulated 1.x and 2.x radios on a pseudo-terminal
(handshake, tuning, RX/TX audio, keepalive, firmware PTT release) and checks
that 1.x traffic is byte-identical to the driver before 2.x support. During
development the ADPCM codec was also checked byte-for-byte against the app's
`ImaAdpcm.java`, and the framing against the firmware's own `protocol.h`
compiled on the host.

## License

GPL-3.0 — same as the KV4P HT project.
