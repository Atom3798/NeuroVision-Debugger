from setuptools import setup, find_packages

setup(
    name="neurovision-debugger",
    version="0.1.0",
    description="PyTorch→ONNX exporter and ONNX Runtime profiler (latency, memory, throughput)",
    packages=find_packages(),
    python_requires=">=3.9",
)
