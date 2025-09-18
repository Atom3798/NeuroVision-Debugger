import argparse
from pathlib import Path
from typing import Tuple
import torch
from torchvision import models
from .exporter import export_torch_to_onnx
from .ort_runner import make_session
from .profiler import ProfileConfig, profile_session
from .report import write_markdown_summary

def parse_hw_shape(s: str) -> Tuple[int, int, int, int]:
    # "1 3 224 224" -> tuple[int]
    parts = [int(x) for x in s.split()]
    if len(parts) != 4:
        raise ValueError("input shape must be 'B C H W', e.g., '1 3 224 224'")
    return tuple(parts)  # type: ignore

def cli():
    ap = argparse.ArgumentParser(description="NeuroVision Debugger pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # export
    e = sub.add_parser("export", help="Export PyTorch → ONNX")
    e.add_argument("--model", default="resnet18", help="torchvision model name")
    e.add_argument("--onnx", required=True, help="output ONNX path")
    e.add_argument("--opset", type=int, default=17)
    e.add_argument("--input", default="1 3 224 224", help="'B C H W'")

    # profile
    p = sub.add_parser("profile", help="Profile an ONNX model with ORT")
    p.add_argument("--onnx", required=True)
    p.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--input", default="1 3 224 224")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--csv", default="out/profile.csv")
    p.add_argument("--md", default="out/summary.md")

    args = ap.parse_args()
    Path("out").mkdir(exist_ok=True, parents=True)

    if args.cmd == "export":
        # simple demo: torchvision model factory
        if not hasattr(models, args.model):
            raise SystemExit(f"Unknown model {args.model}. Try resnet18, mobilenet_v3_small, etc.")
        net = getattr(models, args.model)(weights=None)
        shape = parse_hw_shape(args.input)
        export_torch_to_onnx(net, args.onnx, input_shape=shape, opset=args.opset)
        print(f"Exported {args.model} → {args.onnx}")

    elif args.cmd == "profile":
        shape = parse_hw_shape(args.input)
        sess = make_session(args.onnx, provider=args.provider)
        cfg = ProfileConfig(runs=args.runs, warmup=args.warmup, batch=args.batch)
        result = profile_session(sess, shape, cfg, csv_path=args.csv)
        write_markdown_summary(result, args.md)
        print(f"Wrote CSV to {args.csv} and summary to {args.md}")

if __name__ == "__main__":
    cli()
