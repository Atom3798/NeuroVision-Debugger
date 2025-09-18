# NeuroVision Debugger

**ONNX Runtime · PyTorch · NumPy**

Tools to:
1) Convert **PyTorch** models to **ONNX** for cross-platform deployment (Linux/Windows).
2) **Automate profiling** of ONNX models: latency (p50/p95), throughput, and memory usage to identify bottlenecks.

> Internal benchmark harness demonstrated up to **~18% perf improvement** after diagnosing I/O and execution provider issues (results depend on model/hardware).

## Features
- 🔁 PyTorch → ONNX exporter (`dynamic axes`, opset configurable)
- ⚙️ ONNX Runtime inference with CPU/CUDA EP selection
- ⏱ Latency stats (mean, std, p50, p95), **throughput (RPS)**, warmups
- 🧠 Memory (RSS) tracking with `psutil`
- 📊 CSV + Markdown summaries

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
