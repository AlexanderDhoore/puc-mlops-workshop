"""Export the trained checkpoint and verify the graph before accepting it."""
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch

from workload import City, FP32, NAMES, STATE, load_checkpoint, map_inputs, session


@torch.inference_mode()
def export():
    city = City()
    model, _ = load_checkpoint(city.zones)
    inputs = map_inputs(city, city.validation[0])
    example = tuple(torch.from_numpy(inputs[name][:1]) for name in NAMES)
    # The legacy PyTorch 2.7 exporter needs the standard ONNX operator for asinh.
    torch.onnx.register_custom_op_symbolic("aten::asinh", lambda graph, x: graph.op("Asinh", x), 17)
    STATE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STATE) as folder:
        path = Path(folder) / FP32.name
        torch.onnx.export(model, example, str(path), dynamo=False, opset_version=17,
                          input_names=list(NAMES), output_names=["expected"],
                          dynamic_axes={key: {0: "batch"} for key in (*NAMES, "expected")})
        onnx.checker.check_model(str(path))
        runtime = session(path)
        for size in (1, len(city.zones)):
            batch = {name: value[:size] for name, value in inputs.items()}
            reference = model(*(torch.from_numpy(batch[name]) for name in NAMES)).numpy()
            result = runtime.run(["expected"], batch)[0]
            np.testing.assert_allclose(result, reference, rtol=1e-4, atol=1e-3)
            print(f"Batch {size}: parity passed, largest difference {np.max(np.abs(result-reference)):.6f} pickups")
        os.replace(path, FP32)
    print(f"Exported {FP32}")


if __name__ == "__main__":
    export()
