from dataclasses import dataclass
from typing import Dict, Any, Optional
import time
import numpy as np
import pandas as pd
import psutil
from tqdm import trange

@dataclass
class ProfileConfig:
    runs: int = 200
    warmup: int = 20
    batch: int = 1

@dataclass
class ProfileResult:
    mean_ms: float
    std_ms: float
    p50_ms: float
    p95_ms: float
    throughput_rps: float
    start_rss_mb: float
    peak_rss_mb: float

def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 2)

def profile_session(
    session,
    input_shape,
    config: ProfileConfig,
    csv_path: Optional[str] = None,
) -> ProfileResult:
    """
    Profiles latency and memory for an ORT session.
    input_shape: e.g. (batch, 3, 224, 224)
    """
    import numpy as np
    from .ort_runner import run_inference

    # Warmup
    warm = np.random.randn(*input_shape).astype(np.float32)
    for _ in range(config.warmup):
        run_inference(session, warm)

    start_rss = _rss_mb()
    times = []
    peak_rss = start_rss

    for _ in trange(config.runs, desc="Profiling"):
        x = np.random.randn(*input_shape).astype(np.float32)
        t0 = time.perf_counter()
        _ = run_inference(session, x)
        dt = (time.perf_counter() - t0) * 1000.0  # ms
        times.append(dt)
        peak_rss = max(peak_rss, _rss_mb())

    times = np.array(times)
    mean_ms = float(times.mean())
    std_ms = float(times.std())
    p50_ms = float(np.percentile(times, 50))
    p95_ms = float(np.percentile(times, 95))
    throughput_rps = float(config.batch * 1000.0 / mean_ms)

    if csv_path:
        df = pd.DataFrame({"latency_ms": times})
        df.to_csv(csv_path, index=False)

    return ProfileResult(
        mean_ms=mean_ms,
        std_ms=std_ms,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
        throughput_rps=throughput_rps,
        start_rss_mb=start_rss,
        peak_rss_mb=peak_rss,
    )
