"""KV4P HT Python driver — headless control over USB serial."""

from .radio import KV4PRadio
from .protocol import (
    DELIMITER,
    HostCommand,
    DeviceCommand,
    RfModuleType,
    CapabilityFlags,
    GroupConfig,
    FiltersConfig,
    VersionInfo,
)
from . import adpcm, protocol_v2
from .protocol_v2 import DeviceState, HostDesiredState, StateFlags
from .audio import (
    DCOffsetRemover,
    VolumeRamp,
    ClickRemover,
    OpusEncoder,
    OpusDecoder,
)

__version__ = "0.2.0"
__all__ = [
    "KV4PRadio",
    "adpcm",
    "protocol_v2",
    "DeviceState",
    "HostDesiredState",
    "StateFlags",
    "DELIMITER",
    "HostCommand",
    "DeviceCommand",
    "RfModuleType",
    "CapabilityFlags",
    "GroupConfig",
    "FiltersConfig",
    "VersionInfo",
    "DCOffsetRemover",
    "VolumeRamp",
    "OpusEncoder",
    "OpusDecoder",
]
