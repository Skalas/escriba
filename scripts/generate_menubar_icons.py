#!/usr/bin/env python3
"""Generate Escriba's monochrome menu bar template icons (stdlib only).

Writes 36x36 RGBA PNGs (18pt @2x): a pure-black glyph on a transparent
background. macOS tints template images for the light and dark menu bar,
so only the alpha channel carries the shape.

    uv run python scripts/generate_menubar_icons.py [OUTPUT_DIR]
"""

from __future__ import annotations

import math
import struct
import sys
import zlib
from collections.abc import Callable
from pathlib import Path

ICON_SIZE_PX = 36
SUPERSAMPLE = 4
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_BIT_DEPTH = 8
PNG_COLOR_TYPE_RGBA = 6
PNG_FILTER_NONE = b"\x00"
GLYPH_RGB = (0, 0, 0)

IDLE_FILENAME = "menubar-idle.png"
REC_FILENAME = "menubar-rec.png"

# Waveform: five capsule bars, tallest in the middle.
WAVE_BAR_HEIGHTS = (10.0, 19.0, 28.0, 19.0, 10.0)
WAVE_BAR_SPACING = 6.5
WAVE_BAR_RADIUS = 1.9

# Recording: solid dot inside a thin ring.
REC_RING_RADIUS = 15.0
REC_RING_HALF_WIDTH = 1.4
REC_DOT_RADIUS = 8.5

Shape = Callable[[float, float], bool]


def _capsule(x0: float, y0: float, x1: float, y1: float, radius: float) -> Shape:
    """Points within ``radius`` of the segment (x0, y0)-(x1, y1)."""
    dx, dy = x1 - x0, y1 - y0
    length_sq = dx * dx + dy * dy

    def inside(px: float, py: float) -> bool:
        t = 0.0 if length_sq == 0 else ((px - x0) * dx + (py - y0) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy)) <= radius

    return inside


def waveform_shape() -> Shape:
    center = ICON_SIZE_PX / 2
    first_x = center - WAVE_BAR_SPACING * (len(WAVE_BAR_HEIGHTS) - 1) / 2
    bars = []
    for index, height in enumerate(WAVE_BAR_HEIGHTS):
        x = first_x + index * WAVE_BAR_SPACING
        half = height / 2 - WAVE_BAR_RADIUS
        bars.append(_capsule(x, center - half, x, center + half, WAVE_BAR_RADIUS))
    return lambda px, py: any(bar(px, py) for bar in bars)


def recording_shape() -> Shape:
    center = ICON_SIZE_PX / 2

    def inside(px: float, py: float) -> bool:
        distance = math.hypot(px - center, py - center)
        on_ring = abs(distance - REC_RING_RADIUS) <= REC_RING_HALF_WIDTH
        return on_ring or distance <= REC_DOT_RADIUS

    return inside


def rasterize(shape: Shape, size: int = ICON_SIZE_PX) -> list[bytes]:
    """Anti-aliased RGBA rows: alpha = supersampled shape coverage."""
    samples = SUPERSAMPLE * SUPERSAMPLE
    rows = []
    for y in range(size):
        row = bytearray()
        for x in range(size):
            hits = sum(
                shape(x + (sx + 0.5) / SUPERSAMPLE, y + (sy + 0.5) / SUPERSAMPLE)
                for sy in range(SUPERSAMPLE)
                for sx in range(SUPERSAMPLE)
            )
            row += bytes(GLYPH_RGB) + bytes([round(255 * hits / samples)])
        rows.append(bytes(row))
    return rows


def _chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def encode_png(rows: list[bytes]) -> bytes:
    """Encode square RGBA rows as a PNG file."""
    height = len(rows)
    width = len(rows[0]) // 4
    header = struct.pack(
        ">IIBBBBB", width, height, PNG_BIT_DEPTH, PNG_COLOR_TYPE_RGBA, 0, 0, 0
    )
    raw = b"".join(PNG_FILTER_NONE + row for row in rows)
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 9))
        + _chunk(b"IEND", b"")
    )


def generate(output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, shape in (
        (IDLE_FILENAME, waveform_shape()),
        (REC_FILENAME, recording_shape()),
    ):
        path = output_dir / filename
        path.write_bytes(encode_png(rasterize(shape)))
        written.append(path)
    return written


def main(argv: list[str]) -> int:
    default_dir = Path(__file__).resolve().parent.parent / "resources"
    output_dir = Path(argv[1]) if len(argv) > 1 else default_dir
    for path in generate(output_dir):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
