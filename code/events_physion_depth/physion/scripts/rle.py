"""Pure-numpy COCO compressed-RLE decoder (port of pycocotools maskApi rleFrString/rleDecode)."""
import numpy as np


def counts_from_string(s):
    cnts = []
    p = 0
    while p < len(s):
        x = 0; k = 0; more = 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1f) << (5 * k)
            more = c & 0x20
            p += 1; k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def decode(rle):
    h, w = rle['size']
    counts = rle['counts']
    if isinstance(counts, str):
        counts = counts_from_string(counts)
    flat = np.zeros(h * w, dtype=np.uint8)
    pos = 0; val = 0
    for c in counts:
        if val:
            flat[pos:pos + c] = 1
        pos += c; val ^= 1
    assert pos == h * w, (pos, h * w)
    return flat.reshape((w, h)).T
