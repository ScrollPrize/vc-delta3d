"""numcodecs adapter for VC-Delta3D."""

from __future__ import annotations

import numcodecs
import numpy as np

from . import _codec


class Delta3D(numcodecs.abc.Codec):
    """Compress a 3D uint8/uint16/int8/int16 chunk, or a 4D one with a channel axis.

    ``channel_axis`` ("first" or "last") codes each channel's z, y, x field on its
    own; leave it unset for 3D chunks. Signed values are
    coded as their bytes and must stay lossless (``quant=1``).

    ``predictor`` names the encoder preset, from fastest to smallest: ``delta``,
    ``faster``, ``fast`` (default), ``balanced``, ``small``, ``slower``; also
    ``medium`` and ``slow``, the menu-search presets of 0.3.x. It only affects
    encoding. Frames describe themselves, so an array written with any preset
    decodes with any setting, and a name this version does not encode (for
    example one from a newer version) never prevents opening an array; it
    raises on encode.

    For 16-bit data or quantization, presets automatically use legacy Delta3D
    encoding and its complete D3D1 framing (including multi-channel containers).
    Odd-sized lossless 8-bit inputs use NGI2 with padded NCF1 leaves and
    automatic cropping. Decoding detects the framing, including older data.

    """

    codec_id = "vc-delta3d"
    _PRESETS = ("delta", "faster", "fast", "balanced", "small", "slower", "medium", "slow")
    _UNSIGNED = {1: np.uint8, 2: np.uint16}

    def __init__(
        self,
        codec: str = "rans",
        quant: int = 1,
        predictor: str = "fast",
        channel_axis: str | None = None,
    ):
        if codec != "rans":
            raise ValueError("vc-delta3d only supports rANS entropy coding")
        if not 1 <= int(quant) <= 255:
            raise ValueError("quant must be in [1, 255]")
        if not isinstance(predictor, str):
            raise ValueError("predictor must be a preset name")
        if channel_axis not in (None, "first", "last"):
            raise ValueError('channel_axis must be None, "first" or "last"')
        self.quant = int(quant)
        self.predictor = predictor
        self.channel_axis = channel_axis

    def _encoder(self) -> str:
        """The preset to encode with; the stored name stays as written."""
        if self.predictor in self._PRESETS:
            return self.predictor
        raise ValueError(f"this version cannot encode with preset {self.predictor!r}")

    def encode(self, buf):
        array = np.asarray(buf)
        if array.dtype not in (np.uint8, np.uint16, np.int8, np.int16):
            raise ValueError("vc-delta3d supports uint8, uint16, int8 and int16 chunks")
        if array.dtype.kind == "i" and self.quant > 1:
            raise ValueError("quantization is defined for unsigned data only; signed chunks need quant=1")
        array = np.ascontiguousarray(array).view(self._UNSIGNED[array.dtype.itemsize])
        if self.channel_axis is None:
            if array.ndim != 3:
                raise ValueError("vc-delta3d expects 3D chunks (set channel_axis for 4D chunks)")
            return _codec.compress_array(array, self.quant, self._encoder())
        if array.ndim != 4:
            raise ValueError("channel_axis needs 4D chunks")
        last = self.channel_axis == "last"
        channels = array.shape[-1] if last else array.shape[0]
        z, y, x = array.shape[:3] if last else array.shape[1:]
        return _codec.compress_channels(
            array.tobytes(), z, y, x, channels, last, array.itemsize, self.quant, self._encoder()
        )

    def decode(self, buf, out=None):
        payload = buf if isinstance(buf, bytes) else bytes(memoryview(buf))
        expected_size = _decoded_size(payload)
        if out is not None:
            out_bytes = np.frombuffer(out, dtype=np.uint8)
            if out_bytes.size != expected_size:
                raise ValueError(
                    f"output buffer has {out_bytes.size} bytes, "
                    f"expected {expected_size}"
                )
            _codec.decompress_into(payload, out_bytes)
            return out
        return _codec.decompress(payload, expected_size)

    def get_config(self):
        config = {"id": self.codec_id, "quant": self.quant}
        # Explicit even for fast: old readers must not silently encode delta.
        config["predictor"] = self.predictor
        if self.channel_axis is not None:
            config["channel_axis"] = self.channel_axis
        return config


def register() -> None:
    """Register the VC-Delta3D codec identifier."""

    numcodecs.register_codec(Delta3D)


def _decoded_size(payload) -> int:
    """Read the native frame's own metadata; no additional envelope."""
    size = _codec.decoded_size(payload)
    if size is None:
        raise ValueError("not a VC-Delta3D payload")
    return size


register()
