from pathlib import Path
from typing import Tuple, Optional, Iterable
import torch
import torch.nn as nn

def export_torch_to_onnx(
    model: nn.Module,
    onnx_path: str,
    input_shape: Tuple[int, ...],
    opset: int = 17,
    dynamic_axes: Optional[dict] = None,
    input_names: Iterable[str] = ("input",),
    output_names: Iterable[str] = ("output",),
    use_eval: bool = True,
) -> None:
    """
    Export a PyTorch model to ONNX with sensible defaults for cross-platform deployment.
    """
    Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)
    model = model.eval() if use_eval else model
    dummy = torch.randn(*input_shape)

    if dynamic_axes is None:
        # default: batch dimension dynamic for first input/output
        dynamic_axes = {input_names[0]: {0: "batch"}, output_names[0]: {0: "batch"}}

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
