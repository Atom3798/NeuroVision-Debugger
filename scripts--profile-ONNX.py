from neurovision.pipeline import cli

# Convenience wrapper so you can run:
#   python scripts/profile_onnx.py --onnx out/resnet18.onnx --provider cpu --runs 200
if __name__ == "__main__":
    import sys
    sys.argv = ["nv", "profile"] + sys.argv[1:]
    cli()
