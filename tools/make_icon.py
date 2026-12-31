"""Draws the Swaraj icon (saffron disc with a microphone) without extra libraries."""
import struct
import sys
import zlib

import numpy as np


def draw(size: int) -> bytes:
    scale = 4
    n = size * scale
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 100
    disc = (x - 50) ** 2 + (y - 50) ** 2 <= 48 ** 2

    def capsule(cx, top, bottom, radius):
        nearest = np.clip(y, top, bottom)
        return (x - cx) ** 2 + (y - nearest) ** 2 <= radius ** 2

    ring = (x - 50) ** 2 + (y - 48) ** 2
    ink = (capsule(50, 31, 48, 11) | ((y >= 48) & (ring <= 22 ** 2) & (ring >= 17 ** 2))
           | ((abs(x - 50) <= 2.5) & (y >= 68) & (y <= 79)) | ((abs(x - 50) <= 12) & (abs(y - 79) <= 2.5)))
    rgba = np.zeros((n, n, 4))
    rgba[disc] = (255, 153, 51, 255)
    rgba[disc & ink] = (20, 22, 29, 255)
    small = rgba.reshape(size, scale, size, scale, 4).mean(axis=(1, 3)).astype(np.uint8)
    raw = b"".join(b"\x00" + small[row].tobytes() for row in range(size))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def main(target):
    sizes = (16, 24, 32, 48, 64, 128, 256)
    images = [draw(s) for s in sizes]
    offset = 6 + 16 * len(sizes)
    header, body = struct.pack("<HHH", 0, 1, len(sizes)), b""
    for size, image in zip(sizes, images):
        header += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(image), offset)
        offset += len(image)
        body += image
    with open(target, "wb") as handle:
        handle.write(header + body)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "swaraj/swaraj.ico")
