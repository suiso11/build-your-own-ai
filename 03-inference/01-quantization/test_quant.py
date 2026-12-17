import math
import unittest

import quant


def skewed_matrix():
    return [
        [1000.0, -750.0, 250.0, 500.0],
        [1.0, -0.75, 0.25, 0.5],
        [0.1, 0.05, -0.08, 0.02],
    ]


class TestQuant(unittest.TestCase):
    def test_per_tensor_error_bound(self):
        x = skewed_matrix()
        for bits in (8, 4):
            q, scale = quant.quantize(x, bits=bits)
            restored = quant.dequantize(q, scale)
            self.assertTrue(quant.check_error_bound(x, restored, scale))
            qmax = 127 if bits == 8 else 7
            max_err = max(abs(a - b) for ra, rb in zip(x, restored) for a, b in zip(ra, rb))
            self.assertLessEqual(max_err, scale / 2 + 1e-9)
            self.assertEqual(scale, max(abs(v) for row in x for v in row) / qmax)

    def test_per_channel_beats_per_tensor_on_skewed_data(self):
        x = skewed_matrix()
        for axis in (1, 0):
            q_t, s_t = quant.quantize(x, bits=8)
            err_t = max(abs(a - b) for ra, rb in zip(x, quant.dequantize(q_t, s_t)) for a, b in zip(ra, rb))
            q_c, s_c = quant.quantize(x, bits=8, axis=axis)
            restored = quant.dequantize(q_c, s_c, axis=axis)
            err_c = max(abs(a - b) for ra, rb in zip(x, restored) for a, b in zip(ra, rb))
            self.assertLessEqual(err_c, err_t)
            self.assertTrue(quant.check_error_bound(x, restored, s_c, axis=axis))

    def test_int4_pack_unpack_roundtrip(self):
        values = [-8, -1, 0, 7, 3, -3, 7]
        packed = quant.pack_int4(values)
        self.assertEqual(len(packed), 4)
        self.assertEqual(quant.unpack_int4(packed, len(values)), values)
        with self.assertRaises(ValueError):
            quant.pack_int4([8])
        with self.assertRaises(ValueError):
            quant.unpack_int4(packed, 99)

    def test_zero_tensor_handling(self):
        x = [[0.0, 0.0], [0.0, 0.0]]
        for bits in (8, 4):
            for axis in (None, 0, 1):
                q, scales = quant.quantize(x, bits=bits, axis=axis)
                restored = quant.dequantize(q, scales, axis=axis)
                self.assertEqual(restored, x)
                self.assertTrue(quant.check_error_bound(x, restored, scales, axis=axis))
        scale = quant.compute_scale(x, bits=8)
        self.assertEqual(scale, 0.0)
        self.assertTrue(math.isclose(quant.compute_scale([[3.0, -6.0]], bits=8), 6.0 / 127))


if __name__ == "__main__":
    unittest.main()
