# vendored from FA26AI71-vision-adas@f4332e7:src/adas_baselines/lane/rv2/bdd_stream.py
"""Memory-light streaming reader for the BDD100K list-of-images label JSON."""
# Vendored by scripts/lane/vendor_rv2.py from dv_bdd_marking_20261003/bdd_stream.py (sha256 0ca7447f9f8a34c6d23076e2101fb63232bdf37a7d3cebf7a1683f52da012f6a).
# Only imports and the HERE anchor were rewritten; logic is unchanged. Do not edit by hand - re-vendor.

import json


def iter_images(path, limit=None, chunk=1 << 22):
    dec = json.JSONDecoder()
    n, buf = 0, ""
    with open(path, encoding="utf-8") as fh:
        buf = fh.read(chunk).lstrip()
        assert buf[0] == "["
        buf = buf[1:]
        while True:
            buf = buf.lstrip().lstrip(",").lstrip()
            if buf.startswith("]"):
                return
            try:
                obj, end = dec.raw_decode(buf)
            except json.JSONDecodeError:
                more = fh.read(chunk)
                if not more:
                    return
                buf += more
                continue
            yield obj
            n += 1
            if limit and n >= limit:
                return
            buf = buf[end:]
            if len(buf) < chunk // 4:
                buf += fh.read(chunk)
