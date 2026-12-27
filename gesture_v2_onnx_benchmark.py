"""Benchmark optional ONNX providers without changing the V2 preview runtime."""

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def benchmark(ort, model, provider, directory, device=None):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    options.enable_profiling = True
    options.profile_file_prefix = str(Path(directory) / model.stem)
    providers = [(provider, {"device_id": device}), "CPUExecutionProvider"] if device is not None else [provider]
    session = ort.InferenceSession(str(model), options, providers=providers)
    if provider not in session.get_providers():
        return {"error": "requested provider did not initialize", "active": session.get_providers()}
    input_ = session.get_inputs()[0]
    dims = [value if isinstance(value, int) and value > 0 else 1 for value in input_.shape]
    data = np.random.default_rng(17).random(dims, dtype=np.float32)
    times = []
    for index in range(20):
        start = perf_counter()
        outputs = session.run(None, {input_.name: data})
        if index >= 5:
            times.append((perf_counter() - start)*1000)
    graph = {}
    for event in json.loads(Path(session.end_profiling()).read_text(encoding="utf-8")):
        engine = event.get("args", {}).get("provider")
        if event.get("cat") == "Node" and engine:
            graph[engine] = graph.get(engine, 0) + 1
    return {"median_ms": round(median(times), 2), "profiled_operations": graph,
            "output_shapes": [list(array.shape) for array in outputs]}


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    available = ort.get_available_providers()
    print("Available ONNX Runtime providers", available, flush=True)
    with TemporaryDirectory(prefix="jarvis-v2-ort-") as directory:
        for model in args.models:
            engines = [("CPUExecutionProvider", None)]
            if "DmlExecutionProvider" in available:
                engines.extend(("DmlExecutionProvider", index) for index in (0, 1))
            if "CUDAExecutionProvider" in available:
                engines.append(("CUDAExecutionProvider", 0))
            for engine, index in engines:
                try:
                    result = benchmark(ort, model, engine, directory, index)
                except Exception as error:
                    result = {"error": str(error)}
                print(model.name, engine, index, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
