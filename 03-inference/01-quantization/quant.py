"""Symmetric affine quantization: int8/int4, per-tensor and per-channel scales, int4 packing."""

_BITS_QMAX = {4: 7, 8: 127}


def _qmax(bits):
    if bits not in _BITS_QMAX:
        raise ValueError("bits must be 4 or 8")
    return _BITS_QMAX[bits]


def _row_max_abs(row):
    return max((abs(v) for v in row), default=0.0)


def compute_scale(x, bits=8, axis=None):
    """Compute scale from max-abs: per tensor (axis=None), per row (axis=1), or per column (axis=0)."""
    qmax = _qmax(bits)
    if axis is None:
        return max((_row_max_abs(row) for row in x), default=0.0) / qmax
    if axis == 1:
        return [_row_max_abs(row) / qmax for row in x]
    if axis == 0:
        if not x:
            return []
        return [max(abs(row[j]) for row in x) / qmax for j in range(len(x[0]))]
    raise ValueError("axis must be None, 0, or 1")


def _quant_value(v, scale, qmax):
    if scale == 0:
        return 0
    q = round(v / scale)
    return max(-qmax, min(qmax, q))


def quantize(x, bits=8, axis=None):
    """Quantize a 2D matrix; returns (integer matrix, scale or per-channel scale list)."""
    qmax = _qmax(bits)
    scales = compute_scale(x, bits, axis)
    if axis is None:
        q = [[_quant_value(v, scales, qmax) for v in row] for row in x]
    elif axis == 1:
        q = [[_quant_value(v, s, qmax) for v in row] for row, s in zip(x, scales)]
    elif axis == 0:
        q = [[_quant_value(v, scales[j], qmax) for j, v in enumerate(row)] for row in x]
    else:
        raise ValueError("axis must be None, 0, or 1")
    return q, scales


def dequantize(q, scales, axis=None):
    """Undo quantization with a tensor scale or per-channel scale list."""
    if axis is None:
        return [[v * scales for v in row] for row in q]
    if axis == 1:
        return [[v * s for v in row] for row, s in zip(q, scales)]
    if axis == 0:
        return [[v * scales[j] for j, v in enumerate(row)] for row in q]
    raise ValueError("axis must be None, 0, or 1")


def pack_int4(values):
    """Pack signed int4 values (-8..7) into bytes, two nibbles per byte (low nibble first)."""
    out = bytearray()
    for i in range(0, len(values), 2):
        lo = int(values[i]) + 8
        hi = int(values[i + 1]) + 8 if i + 1 < len(values) else 0
        if not (0 <= lo <= 15 and 0 <= hi <= 15):
            raise ValueError("int4 values must be in [-8, 7]")
        out.append(lo | (hi << 4))
    return bytes(out)


def unpack_int4(packed, count=None):
    """Unpack bytes into signed int4 values; pass count to drop padding from an odd-length input."""
    total = len(packed) * 2
    if count is None:
        count = total
    if count < 0 or count > total:
        raise ValueError("count out of range")
    out = []
    for byte in packed:
        out.append((byte & 0x0F) - 8)
        if len(out) >= count:
            break
        out.append((byte >> 4) - 8)
    return out[:count]


def check_error_bound(original, restored, scales, axis=None, tol=1e-9):
    """Return True iff every element's absolute error is within scale/2 (zero scale requires zero error)."""
    if axis is None:
        scale_at = lambda i, j: scales
    elif axis == 1:
        scale_at = lambda i, j: scales[i]
    elif axis == 0:
        scale_at = lambda i, j: scales[j]
    else:
        raise ValueError("axis must be None, 0, or 1")
    for i, (orig_row, rest_row) in enumerate(zip(original, restored)):
        for j, (a, b) in enumerate(zip(orig_row, rest_row)):
            scale = scale_at(i, j)
            bound = 0.0 if scale == 0 else scale / 2
            if abs(a - b) > bound + tol * max(1.0, abs(a)):
                return False
    return True
