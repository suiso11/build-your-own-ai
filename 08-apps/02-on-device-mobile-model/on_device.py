"""On-device tiny MLP runtime with int8 per-tensor quantized weights and JSON bundles."""

import json
from pathlib import Path

INT8_MIN = -127
INT8_MAX = 127
SCALE_BYTES = 4  # float32 scale stored alongside each int8 tensor


class MemoryBudgetError(Exception):
    """Raised when a model does not fit the device memory budget."""


def _flatten(values):
    if isinstance(values, (list, tuple)):
        flat = []
        for item in values:
            flat.extend(_flatten(item))
        return flat
    return [float(values)]


def _shape(values):
    shape = []
    while isinstance(values, (list, tuple)):
        shape.append(len(values))
        values = values[0] if values else []
    return tuple(shape)


class QuantizedTensor:
    """Symmetric per-tensor int8 quantization: q = round(v / scale)."""

    def __init__(self, data, scale, shape):
        self.data = list(data)
        self.scale = float(scale)
        self.shape = tuple(shape)

    @classmethod
    def from_values(cls, values):
        flat = _flatten(values)
        shape = _shape(values)
        scale = 0.0
        max_abs = max((abs(v) for v in flat), default=0.0)
        scale = max_abs / INT8_MAX if max_abs > 0 else 1.0
        data = [
            max(INT8_MIN, min(INT8_MAX, int(round(v / scale))))
            for v in flat
        ]
        return cls(data, scale, shape)

    def dequantize(self):
        return [q * self.scale for q in self.data]

    def nbytes(self):
        return len(self.data) + SCALE_BYTES

    def to_dict(self):
        return {"shape": list(self.shape), "scale": self.scale, "data": self.data}

    @classmethod
    def from_dict(cls, payload):
        return cls(payload["data"], payload["scale"], tuple(payload["shape"]))


def _normalize_layers(layers):
    """Default: ReLU on every layer except the last unless explicitly set."""
    normalized = []
    for i, layer in enumerate(layers):
        normalized.append({
            "weights": layer["weights"],
            "biases": layer["biases"],
            "relu": bool(layer.get("relu", i < len(layers) - 1)),
        })
    return normalized


def mlp_forward(layers, x):
    """Reference float forward pass used to compare against quantized inference."""
    out = [float(v) for v in x]
    for layer in _normalize_layers(layers):
        weights = layer["weights"]
        biases = layer["biases"]
        out_dim, in_dim = len(biases), len(out)
        if len(weights) != out_dim or any(len(row) != in_dim for row in weights):
            raise ValueError("layer dimension mismatch")
        nxt = []
        for row, bias in zip(weights, biases):
            total = sum(w * v for w, v in zip(row, out)) + float(bias)
            nxt.append(max(0.0, total) if layer["relu"] else total)
        out = nxt
    return out


class OnDeviceModel:
    """MLP whose weights and biases live as int8 tensors; inference dequantizes on the fly."""

    def __init__(self, layers):
        self.layers = layers

    @classmethod
    def from_spec(cls, layers):
        """Build from float layers: [{'weights': 2D, 'biases': 1D, 'relu': optional}]."""
        qlayers = []
        for layer in _normalize_layers(layers):
            qlayers.append({
                "weights": QuantizedTensor.from_values(layer["weights"]),
                "biases": QuantizedTensor.from_values(layer["biases"]),
                "relu": layer["relu"],
            })
        return cls(qlayers)

    def forward(self, x):
        out = [float(v) for v in x]
        for layer in self.layers:
            weights = layer["weights"].dequantize()
            biases = layer["biases"].dequantize()
            shape = layer["weights"].shape
            if len(shape) != 2 or shape[1] != len(out):
                raise ValueError("layer dimension mismatch")
            out_dim, in_dim = shape
            if len(biases) != out_dim:
                raise ValueError("bias dimension mismatch")
            nxt = []
            for row in range(out_dim):
                offset = row * in_dim
                total = sum(weights[offset + i] * out[i] for i in range(in_dim))
                total += biases[row]
                nxt.append(max(0.0, total) if layer["relu"] else total)
            out = nxt
        return out

    def predict(self, x):
        """Return the argmax output index (top-1)."""
        scores = self.forward(x)
        return max(range(len(scores)), key=scores.__getitem__)

    def memory_bytes(self):
        """Estimated footprint: 1 byte per int8 value plus 4 bytes per tensor scale."""
        return sum(
            tensor.nbytes()
            for layer in self.layers
            for tensor in (layer["weights"], layer["biases"])
        )

    def check_budget(self, budget_bytes):
        """Return bytes used, or raise MemoryBudgetError when over budget."""
        used = self.memory_bytes()
        if used > budget_bytes:
            raise MemoryBudgetError(f"model needs {used} bytes, budget is {budget_bytes}")
        return used

    def to_dict(self):
        return {
            "format": "int8-mlp-v1",
            "layers": [
                {
                    "weights": layer["weights"].to_dict(),
                    "biases": layer["biases"].to_dict(),
                    "relu": layer["relu"],
                }
                for layer in self.layers
            ],
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        layers = [
            {
                "weights": QuantizedTensor.from_dict(entry["weights"]),
                "biases": QuantizedTensor.from_dict(entry["biases"]),
                "relu": bool(entry["relu"]),
            }
            for entry in payload["layers"]
        ]
        return cls(layers)
