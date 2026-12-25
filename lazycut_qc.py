"""Visual checks for an opaque, zero-based PNG sequence before video encoding.

The optional reference must show the same ticks at the same resolution. Tests
of temporal continuity alone cannot establish that the poses are correct.
"""
import hashlib
import io
import struct
import time
import zlib
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


def _issue(code, frame, source="output", **values):
    return dict(code=code, frame=frame, source=source, **values)


def _extras(root, count, source, errors):
    """Allow logs and a background plate, but no additional numbered PNGs."""
    try:
        for path in sorted(root.iterdir()):
            name = path.stem
            if path.suffix.lower() != ".png" or not name.isdecimal():
                continue
            n = int(name)
            if n >= count or path.name != f"{n:04d}.png":
                errors.append(_issue("extra", n, source, file=path.name))
    except OSError as exc:
        errors.append(_issue("directory", None, source, detail=type(exc).__name__))


def _decode(payload, size, n, source, errors):
    stream = io.BytesIO(payload)
    # verify() checks PNG chunk checksums. Reopen for actual pixel decoding.
    with Image.open(stream, formats=["PNG"]) as image:
        if image.size != size:
            errors.append(_issue("resolution", n, source, actual=list(image.size)))
            return None
        if getattr(image, "n_frames", 1) != 1:
            errors.append(_issue("corrupt", n, source, detail="animated PNG"))
            return None
        image.verify()
    stream.seek(0)
    with Image.open(stream, formats=["PNG"]) as image:
        if "A" in image.getbands() or "transparency" in image.info:
            alpha = image.convert("RGBA").getchannel("A")
            if alpha.getextrema()[0] != 255:
                errors.append(_issue("transparency", n, source))
                return None
        rgb = image.convert("RGB")
    limits = rgb.getextrema()
    if max(hi for _, hi in limits) <= 3:
        errors.append(_issue("black", n, source))
        return None
    elif all(hi - lo <= 1 for lo, hi in limits):
        errors.append(_issue("blank", n, source))
        return None
    return np.asarray(rgb)


def _read(root, size, n, source, errors, reuse=None):
    try:
        data = (root / f"{n:04d}.png").read_bytes()
        if reuse is not None and reuse[0] == data and reuse[1] is not None:
            return reuse
        pixels = _decode(data, size, n, source, errors)
        return data, pixels
    except FileNotFoundError:
        errors.append(_issue("missing", n, source))
    except (OSError, ValueError, SyntaxError, EOFError, IndexError, struct.error,
            Image.DecompressionBombError, zlib.error) as exc:
        errors.append(_issue("corrupt", n, source, detail=type(exc).__name__))
    return None, None


def _local_fault(delta):
    # A one-pixel line or a small corrupt tile can be nearly invisible in MAE.
    damaged = delta > 32
    for axis, label in ((1, "row"), (0, "column")):
        counts = damaged.sum(axis=axis)
        index = int(counts.argmax())
        if counts[index] >= 0.60 * delta.shape[axis]:
            return "stripe", {label: index}
    # Four offset grids guarantee >=36 hits for an 8x8 solid defect, even
    # close to a border. Padding allows partial edge tiles to participate.
    strong = delta > 64
    if np.count_nonzero(strong) >= 36:
        padded = np.pad(strong, 4)
        h, w = padded.shape
        for y in (0, 4):
            for x in (0, 4):
                rows, cols = (h-y)//8, (w-x)//8
                tiles = padded[y:y+rows*8, x:x+cols*8].reshape(rows, 8, cols, 8)
                hits = tiles.sum(axis=(1, 3))
                if hits.size and hits.max() >= 36:
                    i, j = np.unravel_index(hits.argmax(), hits.shape)
                    return "block", {"x": max(0, int(j)*8+x-4), "y": max(0, int(i)*8+y-4)}
    return None, {}


def _compare(actual, golden, n):
    delta = np.subtract(actual, golden, dtype=np.int16)
    np.abs(delta, out=delta)
    mae = float(delta.mean())
    peak = np.maximum(np.maximum(delta[..., 0], delta[..., 1]), delta[..., 2])
    changed = 100 * np.count_nonzero(peak > 8) / peak.size
    code, location = _local_fault(peak)
    if code is None:
        code = "mismatch" if mae > 1.0 or changed > 2.0 else "drift"
    return _issue(code, n, mae_rgb=mae, changed_gt8_pct=changed,
                  max_channel=int(peak.max()), **location)


def _temporal(history, n, pixels, digest, matched, warnings):
    # Sample a small grid of luma values for a one-frame exposure excursion.
    h, w = pixels.shape[:2]
    grid = pixels[::max(1, h//36), ::max(1, w//64)].astype(np.float32)
    luma = .299*grid[..., 0] + .587*grid[..., 1] + .114*grid[..., 2]
    if history and history[-1][0] == digest and not (matched and history[-1][2]):
        warnings.append(_issue("repeat", n, previous=n-1))
    if len(history) == 2 and not (matched and history[0][2] and history[1][2]):
        before, middle = history[0][1], history[1][1]
        excursion = (middle - np.maximum(before, luma) > 32) | (
            np.minimum(before, luma) - middle > 32)
        if excursion.mean() > .65 and np.abs(before - luma).mean() < 16:
            warnings.append(_issue("flash", n-1))
    history.append((digest, luma, matched))


def inspect_sequence(directory, count, width, height, reference=None):
    """Return JSON-safe issues and metrics for frames 0000.png through count-1.

    An unusable frame, a substituted frame or a large difference blocks export.
    Drift, possible freeze and isolated flash are review warnings. A matching
    reference can confirm deliberate holds and flashes. Inputs are read-only.
    """
    if not all(type(x) is int and x > 0 for x in (count, width, height)):
        raise ValueError("count, width and height must be positive integers")
    start = time.perf_counter()
    target = Path(directory)
    ref = Path(reference) if reference is not None else None
    errors, warnings = [], []
    _extras(target, count, "output", errors)
    if ref is not None:
        _extras(ref, count, "reference", errors)
    history = deque(maxlen=2)
    golden_index, different = {}, []
    checked = compared = png_identical = rgb_identical = 0
    size = (width, height)
    missing_directory = any(e["code"] == "directory" for e in errors)
    for n in range(0 if missing_directory else count):
        output = _read(target, size, n, "output", errors)
        actual = output[1]
        matched = False
        digest = None if actual is None else hashlib.sha256(actual).digest()
        if ref is not None:
            control = _read(ref, size, n, "reference", errors, output)
            golden = control[1]
            if golden is not None:
                same_png = control is output
                key = digest if same_png else hashlib.sha256(golden).digest()
                golden_index.setdefault(key, n)
                if actual is not None:
                    compared += 1
                    png_identical += int(same_png)
                    matched = key == digest
                    rgb_identical += int(matched)
                    if not matched:
                        different.append((digest, _compare(actual, golden, n)))
        if actual is None:
            history.clear()
            continue
        checked += 1
        _temporal(history, n, actual, digest, matched, warnings)

    # Look for exact replacements even if two adjacent poses barely differ.
    for digest, issue in different:
        if digest in golden_index:
            issue.update(code="substituted", matches_frame=golden_index[digest])
        (warnings if issue["code"] == "drift" else errors).append(issue)

    summary = dict(expected=count, checked=checked, width=width, height=height,
                   compared=compared, png_identical=png_identical, rgb_identical=rgb_identical)
    for metric in ("mae_rgb", "changed_gt8_pct"):
        values = [item[metric] for _, item in different]
        summary["mean_" + metric] = sum(values)/compared if compared else None
        summary["max_" + metric] = max(values, default=0.0) if compared else None
    summary["elapsed_s"] = round(time.perf_counter() - start, 4)
    return dict(ok=not errors, errors=errors, warnings=warnings, summary=summary)
