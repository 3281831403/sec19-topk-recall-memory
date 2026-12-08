"""Bounded candidate retriever (initial implementation).

Only a fixed number of candidates are indexed.  Small candidate sets are
covered completely; larger ones are ranked from the indexed prefix only.
"""

import struct

_MAGIC = b"TK1"
_CAPACITY = 24
_SCALE = 64.0


def fit(samples):
    dim = len(samples[0]) if samples else 0
    codes = bytearray()
    for vector in samples[:_CAPACITY]:
        for value in vector:
            quantized = int(round(float(value) * _SCALE))
            if quantized < -128:
                quantized = -128
            elif quantized > 127:
                quantized = 127
            codes.append(quantized & 0xFF)
    return {"dim": dim, "codes": bytes(codes)}


def score(model, queries):
    dim = model["dim"]
    codes = model["codes"]
    if dim <= 0:
        return [[] for _ in queries]
    count = len(codes) // dim
    out = []
    for query in queries:
        query_vector = [float(value) for value in query]
        ranked = []
        for index in range(count):
            base = index * dim
            dot = 0.0
            for j in range(dim):
                raw = codes[base + j]
                value = (raw - 256 if raw > 127 else raw) / _SCALE
                dot += query_vector[j] * value
            ranked.append((-dot, index))
        ranked.sort()
        out.append([index for _, index in ranked[:5]])
    return out


def serialize(model):
    dim = model["dim"]
    count = len(model["codes"]) // dim if dim else 0
    return _MAGIC + struct.pack(">HB", count, dim) + model["codes"]


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported retriever format")
    count, dim = struct.unpack(">HB", data[3:6])
    return {"dim": int(dim), "codes": data[6:6 + count * dim]}
