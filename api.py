from __future__ import annotations
import os, sys, uuid, time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from exporter import export_torch_to_onnx
from runner import make_session, run_inference
import psutil

# ── storage ────────────────────────────────────────────────────────────────────
jobs: dict[str, dict] = {}
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

TORCHVISION_MODELS = [
    "alexnet",
    "densenet121", "densenet169", "densenet201",
    "efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "efficientnet_b3",
    "googlenet",
    "inception_v3",
    "mnasnet0_5", "mnasnet1_0",
    "mobilenet_v2", "mobilenet_v3_large", "mobilenet_v3_small",
    "resnet18", "resnet34", "resnet50", "resnet101", "resnet152",
    "shufflenet_v2_x0_5", "shufflenet_v2_x1_0",
    "squeezenet1_0", "squeezenet1_1",
    "vgg11", "vgg13", "vgg16", "vgg19",
    "wide_resnet50_2", "wide_resnet101_2",
]

def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 ** 2)

def _new_job(job_type: str, name: str) -> dict:
    jid = str(uuid.uuid4())
    job = {
        "id": jid,
        "type": job_type,
        "name": name,
        "status": "running",
        "progress": 0,
        "message": "Starting...",
        "created_at": time.time(),
        "result": None,
        "error": None,
    }
    jobs[jid] = job
    return job

# ── app ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="NeuroVision Debugger")


@app.get("/api/models")
def list_models():
    return {"models": TORCHVISION_MODELS}


class ExportRequest(BaseModel):
    model_name: str = "resnet18"
    opset: int = 17
    batch: int = 1
    channels: int = 3
    height: int = 224
    width: int = 224


@app.post("/api/export")
def start_export(req: ExportRequest, background_tasks: BackgroundTasks):
    job = _new_job("export", req.model_name)
    background_tasks.add_task(_run_export, job["id"], req)
    return {"job_id": job["id"]}


def _run_export(job_id: str, req: ExportRequest):
    job = jobs[job_id]
    try:
        from torchvision import models as tv
        if not hasattr(tv, req.model_name):
            raise ValueError(f"Unknown model: {req.model_name}")
        job.update({"message": f"Loading {req.model_name}...", "progress": 10})
        net = getattr(tv, req.model_name)(weights=None)
        job.update({"message": "Exporting to ONNX...", "progress": 40})
        onnx_path = str(ARTIFACTS / f"{job_id}_{req.model_name}.onnx")
        shape = (req.batch, req.channels, req.height, req.width)
        export_torch_to_onnx(net, onnx_path, input_shape=shape, opset=req.opset)
        size_mb = round(Path(onnx_path).stat().st_size / (1024 * 1024), 2)
        job.update({
            "status": "done", "progress": 100, "message": "Export complete.",
            "result": {
                "model_name": req.model_name,
                "onnx_path": onnx_path,
                "file_size_mb": size_mb,
                "input_shape": list(shape),
                "opset": req.opset,
            },
        })
    except Exception as exc:
        job.update({"status": "error", "error": str(exc), "message": f"Failed: {exc}"})


@app.post("/api/profile")
async def start_profile(
    background_tasks: BackgroundTasks,
    onnx_file: UploadFile = File(...),
    provider: str = Form("cpu"),
    batch: int = Form(1),
    channels: int = Form(3),
    height: int = Form(224),
    width: int = Form(224),
    runs: int = Form(200),
    warmup: int = Form(20),
):
    if provider not in ("cpu", "cuda"):
        raise HTTPException(400, f"Invalid provider '{provider}'. Must be 'cpu' or 'cuda'.")
    job = _new_job("profile", onnx_file.filename or "model.onnx")
    onnx_path = str(ARTIFACTS / f"{job['id']}_upload.onnx")
    with open(onnx_path, "wb") as f:
        f.write(await onnx_file.read())
    background_tasks.add_task(
        _run_profile, job["id"], onnx_path, provider,
        batch, channels, height, width, runs, warmup,
    )
    return {"job_id": job["id"]}


def _run_profile(job_id, onnx_path, provider, batch, channels, height, width, runs, warmup):
    job = jobs[job_id]
    try:
        input_shape = (batch, channels, height, width)
        job.update({"message": "Creating ORT session...", "progress": 2})
        sess = make_session(onnx_path, provider=provider)

        job.update({"message": f"Warming up ({warmup} iters)...", "progress": 5})
        warm = np.random.randn(*input_shape).astype(np.float32)
        for _ in range(warmup):
            run_inference(sess, warm)

        start_rss = _rss_mb()
        latencies: list[float] = []
        peak_rss = start_rss

        for i in range(runs):
            x = np.random.randn(*input_shape).astype(np.float32)
            t0 = time.perf_counter()
            run_inference(sess, x)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            peak_rss = max(peak_rss, _rss_mb())
            job["progress"] = 5 + int(94 * (i + 1) / runs)
            if i % 20 == 0:
                job["message"] = f"Profiling… {i + 1}/{runs} runs"

        arr = np.array(latencies)
        csv_path = str(ARTIFACTS / f"{job_id}_latencies.csv")
        import pandas as pd
        pd.DataFrame({"latency_ms": latencies}).to_csv(csv_path, index=False)

        job.update({
            "status": "done", "progress": 100, "message": "Profiling complete.",
            "result": {
                "mean_ms": round(float(arr.mean()), 3),
                "std_ms": round(float(arr.std()), 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "throughput_rps": round(float(batch * 1000.0 / arr.mean()) if arr.mean() > 0 else 0.0, 2),
                "start_rss_mb": round(start_rss, 1),
                "peak_rss_mb": round(peak_rss, 1),
                "input_shape": list(input_shape),
                "provider": provider,
                "runs": runs,
                "csv_path": csv_path,
                "latencies": latencies,
            },
        })
    except Exception as exc:
        job.update({"status": "error", "error": str(exc), "message": f"Failed: {exc}"})


def _strip_latencies(job: dict) -> dict:
    j = dict(job)
    if j.get("result") and "latencies" in j["result"]:
        j["result"] = {k: v for k, v in j["result"].items() if k != "latencies"}
    return j


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return _strip_latencies(jobs[job_id])


@app.get("/api/jobs/{job_id}/full")
def get_job_full(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}/download/onnx")
def download_onnx(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    j = jobs[job_id]
    if j["type"] != "export" or j["status"] != "done":
        raise HTTPException(400, "ONNX not ready")
    return FileResponse(
        j["result"]["onnx_path"],
        filename=f"{j['result']['model_name']}.onnx",
        media_type="application/octet-stream",
    )


@app.get("/api/jobs/{job_id}/download/csv")
def download_csv(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    j = jobs[job_id]
    if j["type"] != "profile" or j["status"] != "done":
        raise HTTPException(400, "CSV not ready")
    return FileResponse(j["result"]["csv_path"], filename="latencies.csv", media_type="text/csv")


@app.get("/api/jobs")
def list_jobs():
    result = [_strip_latencies(j) for j in jobs.values()]
    result.sort(key=lambda x: x["created_at"], reverse=True)
    return {"jobs": result}


# static files — must be mounted last
app.mount("/", StaticFiles(directory=str(ROOT / "static"), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
