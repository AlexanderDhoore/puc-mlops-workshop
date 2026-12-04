# MLOps in Practice

**VIVES Bruges · 4 December 2026**

How many rides will start in a New York City taxi zone next hour? Begin with a notebook, turn its forecast into a web app, then give the app a data assistant and measure what changes when you optimize inference.

![NYC trip records flow through a DuckDB notebook into a forecast dashboard. In the afternoon, the same app gains a data assistant, a neural forecast and optimized inference.](images/workshop-overview.svg)

Read the assignments here on GitHub. Open `/root/puc-mlops-workshop` in VS Code using **Remote SSH** and work individually on your LXC. The `data/` folder in the Explorer contains the prepared data on your machine and is ignored by Git. The first two assignments are hands-on Python. You’ll configure **VS Code Chat** in assignment 3.

## Morning · From notebooks to ML services

1. [Explore NYC pickups in a notebook](01-explore-trips/README.md) · Query Parquet with DuckDB and make a first forecast.
2. [Turn the notebook into a web app](02-serve-a-forecast/README.md) · Connect the notebook logic to FastAPI and a Vue.js frontend.
3. [Extend the app with VS Code Chat](03-extend-with-chat/README.md) · Add a comparison to the chart with Qwen.

## Afternoon · Build and optimize an ML application

4. [Give your app a data assistant](04-build-a-data-assistant/README.md) · Add a prediction tool to a working chat that already looks up recorded pickups.
5. [Train and serve a neural forecast](05-train-a-neural-forecast/README.md) · Compare a small PyTorch network with the morning baseline.
6. [Optimize inference with ONNX Runtime](06-optimize-inference/README.md) · Measure the trade-offs of ONNX export and quantization.

[Lecture slides](slides/README.md) · [NYC TLC trip records and data dictionaries](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
