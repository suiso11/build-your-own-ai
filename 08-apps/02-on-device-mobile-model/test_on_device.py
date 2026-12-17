"""Tests for the on-device quantized MLP runtime."""

import tempfile
import unittest
from pathlib import Path

from on_device import MemoryBudgetError, OnDeviceModel, QuantizedTensor, mlp_forward

# 2 -> 3 (ReLU) -> 1; 6 + 3 + 3 + 1 = 13 parameters across 4 tensors
SPEC = [
    {
        "weights": [[0.5, -0.25], [0.1, 0.8], [-0.3, 0.2]],
        "biases": [0.1, 0.5, 0.05],
        "relu": True,
    },
    {
        "weights": [[1.2, -0.5, 0.7]],
        "biases": [0.1],
        "relu": False,
    },
]


class OnDeviceTest(unittest.TestCase):
    def test_quantized_forward_close_to_float(self):
        model = OnDeviceModel.from_spec(SPEC)
        x = [1.5, -0.5]
        got = model.forward(x)
        expected = mlp_forward(SPEC, x)
        self.assertEqual(len(got), len(expected))
        for g, e in zip(got, expected):
            self.assertLess(abs(g - e), 0.15)

    def test_bundle_save_load_roundtrip(self):
        model = OnDeviceModel.from_spec(SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.json"
            model.save(path)
            loaded = OnDeviceModel.load(path)
        self.assertEqual(loaded.forward([1.5, -0.5]), model.forward([1.5, -0.5]))
        self.assertEqual(loaded.memory_bytes(), model.memory_bytes())

    def test_int8_storage_and_memory_formula(self):
        tensor = QuantizedTensor.from_values([1.0, -0.5, 0.25])
        self.assertTrue(all(isinstance(v, int) and -127 <= v <= 127 for v in tensor.data))
        model = OnDeviceModel.from_spec(SPEC)
        # 13 int8 values + 4 tensors * 4-byte float32 scale
        self.assertEqual(model.memory_bytes(), 13 + 4 * 4)

    def test_budget_check(self):
        model = OnDeviceModel.from_spec(SPEC)
        used = model.memory_bytes()
        self.assertEqual(model.check_budget(used), used)
        with self.assertRaises(MemoryBudgetError):
            model.check_budget(used - 1)

    def test_predict_top1(self):
        model = OnDeviceModel.from_spec([
            {
                "weights": [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]],
                "biases": [0.0, 0.0, 0.0],
                "relu": False,
            },
        ])
        self.assertEqual(model.predict([2.0, 0.5]), 0)
        self.assertEqual(model.predict([0.0, 3.0]), 1)


if __name__ == "__main__":
    unittest.main()
