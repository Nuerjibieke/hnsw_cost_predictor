"""Per-vector INT8 quantization for sampled background distances only."""

from __future__ import annotations

import ctypes
import numpy as np


class QuantizedCorpus:
    def __init__(self, vectors, library=None):
        self.n, self.d = vectors.shape
        self.padded = 64 * ((self.d + 63) // 64)
        if self.padded * 255 * 127 >= np.iinfo(np.int32).max:
            raise ValueError("dimension exceeds the safe INT32 accumulation range")
        self.codes = np.zeros((self.n, self.padded), dtype=np.int8)
        self.scales = np.empty(self.n, dtype=np.float32)
        for start in range(0, self.n, 4096):
            rows = np.asarray(vectors[start:start + 4096], dtype=np.float32)
            scales = np.max(np.abs(rows), axis=1) / np.float32(127)
            scales[scales == 0] = 1.0
            self.scales[start:start + len(rows)] = scales
            self.codes[start:start + len(rows), :self.d] = np.rint(rows / scales[:, None]).clip(-127, 127).astype(np.int8)
        self.sums = self.codes.sum(axis=1, dtype=np.int32)
        self.native = None
        if library is not None:
            self.library = ctypes.CDLL(str(library))
            self.native = self.library.geocost_int8_scores
            self.native.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
            self.native.restype = None

    def scores(self, query, ids):
        query = np.asarray(query, dtype=np.float32)
        ids = np.ascontiguousarray(ids, dtype=np.int64)
        if query.shape != (self.d,) or np.any(ids < 0) or np.any(ids >= self.n):
            raise ValueError("invalid query shape or sample IDs")
        scale = np.float32(np.max(np.abs(query)) / np.float32(127))
        if scale == 0:
            scale = np.float32(1)
        signed = np.zeros(self.padded, dtype=np.int32)
        signed[:self.d] = np.rint(query / scale).clip(-127, 127).astype(np.int32)
        result = np.empty(len(ids), dtype=np.float32)
        if self.native is not None:
            unsigned = np.ascontiguousarray(signed + 128, dtype=np.uint8)
            self.native(self.codes.ctypes.data, self.scales.ctypes.data, self.sums.ctypes.data,
                        unsigned.ctypes.data, ids.ctypes.data, len(ids), self.padded,
                        float(scale), result.ctypes.data)
        else:
            for start in range(0, len(ids), 1024):
                chosen = ids[start:start + 1024]
                dot = self.codes[chosen].astype(np.int32) @ signed
                result[start:start + len(chosen)] = dot.astype(np.float32) * self.scales[chosen] * scale
        return result
