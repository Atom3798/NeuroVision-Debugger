from neurovision.pipeline import cli

# Convenience wrapper so you can run:
#   python scripts/export_to_onnx.py --model resnet18 --onnx out/resnet18.onnx
if __name__ == "__main__":
    import sys
    sys.argv = ["nv", "export"] + sys.argv[1:]
    cli()
