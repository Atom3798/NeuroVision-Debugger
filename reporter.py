from .profiler import ProfileResult
from pathlib import Path

def write_markdown_summary(res: ProfileResult, out_path: str) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    md = f"""# NeuroVision Debugger — Profile Summary

- **Mean latency:** {res.mean_ms:.2f} ms
- **Std latency:** {res.std_ms:.2f} ms
- **p50 latency:** {res.p50_ms:.2f} ms
- **p95 latency:** {res.p95_ms:.2f} ms
- **Throughput:** {res.throughput_rps:.2f} req/s
- **Start RSS:** {res.start_rss_mb:.1f} MB
- **Peak RSS:** {res.peak_rss_mb:.1f} MB
"""
    p.write_text(md, encoding="utf-8")
