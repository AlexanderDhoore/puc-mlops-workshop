# 6 · Would you deploy the smaller model?

On New Year’s Eve, Times Square recorded **two pickups** in an hour when your autoencoder expected hundreds. Now imagine deploying that map on a CPU. Could you ship a smaller, faster model and still see the same shortfall?

You already trained the weights in assignment 5. Here you’ll keep them fixed, change how the network runs, and make a deployment decision using three measurements: **how long inference takes, how large the model file is, and how far the reconstructed counts are from the records**.

## Export the model you actually trained

An ONNX file describes the operations and learned weights needed for inference. ONNX Runtime can execute that graph without calling the PyTorch model’s Python `forward()` method. Our map still needs the hourly counts and the code that prepares the inputs.

In the Remote SSH terminal on your LXC:

```bash
# Work in assignment 6, alongside your completed assignment 5.
cd /root/puc-mlops-workshop/06-optimize-inference

# Install ONNX and the CPU runtime in the Python environment that already has PyTorch.
bash setup.sh
source ../05-reconstruct-a-city-map/.venv/bin/activate

# Read your denoiser.pt checkpoint and write state/city-fp32.onnx.
python export_model.py
```

**Why check the export before timing it?** A fast model that gives different answers could change which zones appear on the map. The exporter feeds identical inputs to PyTorch and ONNX Runtime, first for one hidden zone, then for all 263. It checks every output against the PyTorch reference. Look for two **parity passed** lines. Tiny floating-point differences are expected.

![The same inputs pass through PyTorch and ONNX Runtime before their predictions are compared.](images/onnx-parity.svg)

## Your task · Get the Times Square estimate from ONNX Runtime

Open [inspect_hour.py](inspect_hour.py). The script prepares the four inputs you saw in assignment 5: **visible counts, the mask, the historical baseline and the clock**. Your job is to make the inference call in `run_hour()`.

The session is called `runtime`. Its `run(output_names, input_dict)` method takes a list of output names and returns one array per requested output. Ask for `"expected"`, pass the supplied `inputs` dictionary, and return the first array.

<details><summary>Show the one-line implementation</summary>

```python
return runtime.run(["expected"], inputs)[0]
```

</details>

```bash
python inspect_hour.py
```

**Read the result.** For the workshop checkpoint you should see about **837 expected**, **2 recorded** and a gap near **−835**. The output array has 263 rows because each row hides a different zone. For Times Square the script takes the Times Square column from the row where Times Square was hidden. That is the same reconstruction as the map in assignment 5.

## Try 8-bit weights

The dense layers do most of their work by multiplying matrices. FP32 uses four bytes for each weight. With **dynamic quantization**, we store those weights as 8-bit integers and determine the activation scales during inference. The inputs, outputs and parts of the graph still use floating point. Before you run it, predict which change you’re most confident about: a smaller file, a faster request, or the same pickup estimate.

```bash
# Create state/city-int8.onnx alongside the FP32 file.
python quantize_model.py

# Ask exactly the same question using the new file.
python inspect_hour.py --model int8
```

Open [quantize_model.py](quantize_model.py) and find `quantize_dynamic(...)`. We select the dense matrix operations and give each output channel its own weight scale. The script reports how many matrix multiplications actually became integer operations. Does Times Square still look like an anomaly?

## Benchmark the workload the map has to serve

One lookup and a whole map put different demands on the runtime. In one case we hide one zone. In the other we pass **263 masked copies of one hour** through the model in a single call. A speedup for one workload needn’t carry over to the other.

```bash
# Run PyTorch, ONNX FP32 and ONNX INT8 side by side. Save state/benchmark.csv.
python compare.py --int8
```

- **Latency.** All three run on the same CPU with one compute thread. After ten warm-ups, the script interleaves 100 timed calls per runtime and batch size. Median is the typical call. P95 is the time within which about 95% of calls finish. Timing starts with the four arrays prepared and ends when the runtime returns the output. HTTP, map rendering and model loading are outside that measurement.
- **File size.** KiB is the size of the saved assignment 5 checkpoint or ONNX model file. The PyTorch checkpoint includes a little training metadata. Library installations are separate.
- **Reconstruction MAE.** For each of the **1,463 held-out hours** in November and December, hide each zone in turn. Score only its hidden count against the recorded pickups. These **384,769 zone-hours** are identical across runtimes. This map workload differs from assignment 5’s training report, which scored a random mask. Both batch-size rows show the same full-map quality measurement.
- **Maximum drift.** MAE tells us how close we are to reality on average. Drift asks a different question: how much did switching runtime change any individual estimate relative to PyTorch?

<details><summary>Compare with one run on machine 13</summary>

| Runtime | Model size | One zone, median | Whole map, median | Reconstruction MAE | Largest shift from PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 550.9 KiB | 0.039 ms | 0.873 ms | 12.436 pickups | — |
| ONNX Runtime FP32 | 550.0 KiB | 0.017 ms | 0.817 ms | 12.436 pickups | 0.0005 pickups |
| ONNX Runtime INT8 | 150.4 KiB | 0.015 ms | 0.560 ms | 12.433 pickups | 11.03 pickups |

On this host, switching to INT8 cut file size by about **73%** and whole-map inference time by about **36%** compared with PyTorch. The average error hardly moved. Look at the final line of *your* benchmark: which zone-hour changed the most?

</details>

## Would you ship it?

In the review run, the largest shift appeared at **LaGuardia on 28 November at 23:00**. Revisit that one estimate before making your choice:

```bash
python inspect_hour.py --model fp32 --hour 2024-11-28T23:00 --zone 138
python inspect_hour.py --model int8 --hour 2024-11-28T23:00 --zone 138
```

Compare the two estimates with the recorded count. Would the difference matter to someone investigating an airport surge? What if an automated alert fired as soon as the pickup gap crossed a fixed threshold?

**Put your choice on the map.** Choose `fp32` or `int8` in the command below. Open `http://10.26.50.N:8003` in your browser, replacing `N` with your LXC number. This map uses the chosen ONNX file. The assignment 5 map on port 8002 can run alongside it. Select the same hour in both to compare. Press `Ctrl+C` in the terminal to stop your server.

```bash
MAP_MODEL=int8 python -m uvicorn serve:app --host 0.0.0.0 --port 8003
```

Which file would you deploy for **this** map? Use your measured whole-map latency and one zone whose estimate changed to explain your choice.

[ONNX Runtime’s guide to quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
