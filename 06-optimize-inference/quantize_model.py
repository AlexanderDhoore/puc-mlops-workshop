"""Create a separate INT8 model and check that dense layers really changed."""
import os
import tempfile
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from workload import FP32, INT8, STATE, session


def quantize():
    if not FP32.exists():
        raise SystemExit("Run python export_model.py first.")
    with tempfile.TemporaryDirectory(dir=STATE) as folder:
        prepared = Path(folder) / "prepared.onnx"
        output = Path(folder) / INT8.name
        quant_pre_process(str(FP32), str(prepared), skip_optimization=True)
        quantize_dynamic(str(prepared), str(output), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)
        graph = onnx.load(output)
        layers = sum(node.op_type == "MatMulInteger" for node in graph.graph.node)
        if not layers:
            raise RuntimeError("The export contains no quantized dense layers.")
        onnx.checker.check_model(graph)
        session(output)
        os.replace(output, INT8)
    print(f"Saved {INT8.name} with {layers} integer matrix multiplications.")


if __name__ == "__main__":
    quantize()
