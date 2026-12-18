"""Multimodal retrieval web app powered by the student's NumPy OpenCLIP."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from clip import CLIP

ROOT = Path(__file__).resolve().parent
GALLERY = ROOT / "gallery"
STATIC = ROOT / "static"
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_BYTES = 8 * 1024 * 1024
MAX_TOP_K = 20

app = FastAPI(title="NumPy CLIP 图文检索")

model = CLIP()

if not (GALLERY / "features.npz").exists() or not (GALLERY / "records.json").exists():
    raise RuntimeError("缺少图库特征：请先运行 python -B build_gallery.py")

records = json.loads((GALLERY / "records.json").read_text(encoding="utf-8"))
with np.load(GALLERY / "features.npz", allow_pickle=False) as data:
    image_features = data["img_features"].astype("float32")
    text_features = data["text_features"].astype("float32")
if not (len(records) == image_features.shape[0] == text_features.shape[0]):
    raise RuntimeError("图库记录数与特征行数不一致，请重新运行 build_gallery.py")

app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
app.mount("/gallery", StaticFiles(directory=str(GALLERY)), name="gallery")


def clamp_top_k(top_k):
    try:
        value = int(top_k)
    except (TypeError, ValueError):
        value = 5
    return max(1, min(value, MAX_TOP_K))


def ranked(scores, top_k):
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [(int(i), float(scores[int(i)])) for i in order]


def build_image_results(scores, top_k):
    items = []
    for rank, (idx, score) in enumerate(ranked(scores, top_k), start=1):
        row = records[idx]
        items.append({
            "rank": rank,
            "score": round(score, 4),
            "image_url": "/gallery/" + row["img"],
            "caption": row.get("caption", ""),
            "headline": row.get("headline", ""),
            "attribution": row.get("attribution", ""),
            "url": row.get("url", ""),
        })
    return items


def build_text_results(scores, top_k):
    items = []
    for rank, (idx, score) in enumerate(ranked(scores, top_k), start=1):
        row = records[idx]
        items.append({
            "rank": rank,
            "score": round(score, 4),
            "caption": row.get("caption", ""),
            "headline": row.get("headline", ""),
            "attribution": row.get("attribution", ""),
            "image_url": "/gallery/" + row["img"],
            "url": row.get("url", ""),
        })
    return items


def meta():
    return {
        "gallery_size": len(records),
        "caption_count": len(records),
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        **meta(),
        "model": "OpenCLIP ViT-B/32",
        "runtime": "NumPy · CPU",
    }


@app.post("/api/search/text")
def search_text(query: str = Form(""), top_k: int = Form(5)):
    query = query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="请输入英文描述或问题")
    k = clamp_top_k(top_k)

    started = time.perf_counter()
    text_vec = model.encode_text(query)[0].astype("float32")
    scores = image_features @ text_vec
    elapsed = time.perf_counter() - started

    return {
        "mode": "text",
        "query": query,
        "elapsed": round(elapsed, 2),
        **meta(),
        "image_results": build_image_results(scores, k),
    }


@app.post("/api/search/image")
def search_image(file: UploadFile = File(...), top_k: int = Form(5)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 JPEG、PNG、WEBP、BMP 图片")
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="请选择要检索的图片")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="图片超过 8 MB 限制")
    k = clamp_top_k(top_k)

    tmp_path = Path(tempfile.gettempdir()) / f"clip_query_{uuid.uuid4().hex}{suffix}"
    tmp_path.write_bytes(data)

    started = time.perf_counter()
    try:
        try:
            image_vec = model.encode_image(str(tmp_path))[0].astype("float32")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法读取该图片：{exc}")
    finally:
        tmp_path.unlink(missing_ok=True)

    image_scores = image_features @ image_vec
    text_scores = text_features @ image_vec
    elapsed = time.perf_counter() - started

    return {
        "mode": "image",
        "query": file.filename or "image",
        "elapsed": round(elapsed, 2),
        **meta(),
        "image_results": build_image_results(image_scores, k),
        "text_results": build_text_results(text_scores, k),
    }


@app.post("/api/shutdown")
def shutdown():
    """Local demo helper: stop the uvicorn process after responding."""
    threading.Timer(0.6, lambda: os._exit(0)).start()
    return {"ok": True}
