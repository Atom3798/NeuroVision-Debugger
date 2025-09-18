from typing import Dict, Optional, Any, List
import onnxruntime as ort
import numpy as np

def make_session(
    onnx_path: str,
    provider: str = "cpu",
    session_options: Optional[ort.SessionOptions] = None,
    provider_options: Optional[Dict[str, Any]] = None,
) -> ort.InferenceSession:
    """
    Create ORT session with the requested execution provider.
    provider: "cpu" | "cuda"
    """
    if session_options is None:
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 0  # let ORT decide
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if provider.lower() == "cuda":
        providers = [("CUDAExecutionProvider", provider_options or {}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    return ort.InferenceSession(onnx_path, sess_options=session_options, providers=providers)

def run_inference(session: ort.InferenceSession, batch: np.ndarray) -> List[np.ndarray]:
    inputs = {session.get_inputs()[0].name: batch}
    outputs = session.run(None, inputs)
    return outputs
