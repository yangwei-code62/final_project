"""Build the gallery feature cache: gallery/records.json + gallery/features.npz

默认读取 demo_data/cases.json 的 10 条演示图文；若存在 gallery/index.csv，
则优先使用其中的图片与英文描述（表头至少包含 img,text，可选 caption,headline）。
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from clip import CLIP

ROOT = Path(__file__).resolve().parent
GALLERY = ROOT / "gallery"
IMAGES = GALLERY / "images"
TEXT_BATCH = 8
SOURCE = "The New York Times"

TOPIC_NAMES = {
    "arts_culture": "Arts & Culture",
    "food": "Food",
    "health_science": "Health & Science",
    "homes_lifestyle": "Homes & Lifestyle",
    "society_economy": "Society & Economy",
    "sports": "Sports",
    "technology_transport": "Technology & Transport",
    "travel": "Travel",
}


def load_index_rows():
    """Read gallery/index.csv when present."""
    index = GALLERY / "index.csv"
    if not index.exists():
        return None

    rows = []
    with index.open(encoding="utf-8-sig", newline="") as f:
        for line_no, item in enumerate(csv.DictReader(f), start=2):
            raw = (item.get("img") or "").strip()
            if not raw:
                continue
            src = Path(raw)
            if not src.is_absolute():
                src = ROOT / raw if (ROOT / raw).is_file() else IMAGES / raw
            if not src.is_file():
                raise SystemExit(f"index.csv 第 {line_no} 行找不到图片: {raw}")

            dst = IMAGES / src.name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)

            text = (item.get("text") or item.get("caption") or "").strip()
            caption = (item.get("caption") or text).strip()
            headline = (item.get("headline") or "").strip()
            rows.append({
                "article_id": (item.get("article_id") or dst.stem).strip(),
                "img": f"images/{dst.name}",
                "text": text,
                "caption": caption,
                "headline": headline,
                "attribution": (item.get("attribution") or "自定义图库").strip(),
                "url": (item.get("url") or "").strip(),
            })
    return rows


def load_demo_rows():
    """Default: ten curated demo pairs from demo_data/cases.json."""
    cases = json.loads((ROOT / "demo_data" / "cases.json").read_text(encoding="utf-8"))
    rows = []
    for item in cases["gallery"]:
        src = ROOT / "demo_data" / item["image"]
        dst = IMAGES / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
        topic = TOPIC_NAMES.get(item.get("topic", ""), item.get("topic", ""))
        rows.append({
            "article_id": item["article_id"],
            "img": f"images/{src.name}",
            "text": item["text"],
            "caption": item["caption"],
            "headline": item["headline"],
            "attribution": f"{SOURCE} · {topic}".strip(" ·"),
            "url": item.get("url", ""),
        })
    return rows


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)

    # 默认演示数据会直接拷贝图片；自建 index.csv 时至少清掉旧的演示图片
    rows = load_index_rows()
    if rows is None:
        rows = load_demo_rows()
    if not rows:
        raise SystemExit("图库为空：请填写 gallery/index.csv 或保留 demo_data/cases.json")

    print(f"共 {len(rows)} 条记录，加载模型……", flush=True)
    model = CLIP()

    image_features = []
    for i, row in enumerate(rows, 1):
        vec = model.encode_image(GALLERY / row["img"])[0]
        image_features.append(vec.astype("float32"))
        print(f"图片 {i}/{len(rows)}", flush=True)
    image_features = np.stack(image_features)

    text_features = []
    for start in range(0, len(rows), TEXT_BATCH):
        texts = [r["text"] for r in rows[start:start + TEXT_BATCH]]
        text_features.append(model.encode_text(texts).astype("float32"))
        print(f"文本 {min(start + TEXT_BATCH, len(rows))}/{len(rows)}", flush=True)
    text_features = np.concatenate(text_features)

    np.savez(
        GALLERY / "features.npz",
        img_features=image_features,
        text_features=text_features,
    )
    (GALLERY / "records.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("特征形状：", image_features.shape, text_features.shape)
    print("已写入 gallery/features.npz 与 gallery/records.json")


if __name__ == "__main__":
    main()
