"""Ingest real-world public handwriting & signature datasets from Hugging Face Hub.

Sources (un-gated academic/Kaggle-mirrored corpora):
1. Teklia/IAM-line (IAM Handwritten Forms Database) -> multi-line real human handwriting sheets
2. rakshitdabral/Signature-Verification-Dataset (CEDAR + BHSig260 offline signatures) -> diverse writers
3. Francesco/signatures-xc8up -> real scanned document signatures
4. Yash141414/Devanagari-Characters-Image -> real handwritten Devanagari strokes

Runs Pillow + PyTorch StrokeVisionEncoder feature extraction on every real image
to compute empirical human benchmarks (`data/real_world_benchmarks.json`) and saves
curated interactive samples into `static/samples/`.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dl_vision import extract_handwriting_features, extract_signature_features

REAL_DIR = ROOT / "data" / "real_world"
SAMPLES_DIR = ROOT / "static" / "samples"


def _compose_iam_multiline(images: list[Image.Image], padding_x: int = 44, line_gap: int = 18) -> bytes:
    """Stack 3 real IAM handwritten lines onto an unruled white page with natural margin."""
    resized: list[Image.Image] = []
    target_w = 680
    for im in images:
        gray = ImageOps.grayscale(im)
        scale = min(1.0, (target_w - padding_x * 2) / max(1, gray.width))
        new_h = max(24, int(gray.height * scale))
        new_w = max(40, int(gray.width * scale))
        resized.append(gray.resize((new_w, new_h), Image.Resampling.BILINEAR))

    total_h = padding_x + sum(r.height + line_gap for r in resized) + padding_x
    canvas = Image.new("RGB", (target_w, total_h), (252, 252, 250))
    y = padding_x
    for r in resized:
        canvas.paste(r.convert("RGB"), (padding_x, y))
        y += r.height + line_gap

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _compose_devanagari_sheet(char_images: list[Image.Image]) -> bytes:
    """Arrange real handwritten Devanagari character scans into clean multi-line words."""
    canvas = Image.new("RGB", (620, 260), (252, 252, 250))
    x, y = 48, 42
    for idx, im in enumerate(char_images):
        g = ImageOps.grayscale(im)
        # Yash141414 images are white strokes on black bg -> invert if dark mean
        if np.asarray(g).mean() < 127:
            g = ImageOps.invert(g)
        g = g.resize((34, 34), Image.Resampling.BILINEAR)
        canvas.paste(g.convert("RGB"), (x, y))
        x += 36
        if (idx + 1) % 4 == 0:
            x += 18  # word gap
        if x > 540:
            x = 48
            y += 62
            if y > 200:
                break
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def _ensure_white_paper_png(raw_bytes: bytes) -> bytes:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        g = ImageOps.grayscale(im)
        if np.asarray(g).mean() < 120:
            g = ImageOps.invert(g)
        buf = io.BytesIO()
        g.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()


def ingest_all() -> dict[str, object]:
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # 1. Teklia/IAM-line -> 150 real multi-line English handwriting sheets (450 real IAM lines)
    print("Loading Teklia/IAM-line validation parquet...")
    iam_path = hf_hub_download("Teklia/IAM-line", "data/validation.parquet", repo_type="dataset")
    iam_tbl = pq.read_table(iam_path)
    iam_rows = iam_tbl.to_pylist()

    hw_records: list[dict[str, object]] = []
    curated_samples: list[dict[str, str]] = []

    num_sheets = min(150, len(iam_rows) // 3)
    for i in range(num_sheets):
        triplet = iam_rows[i * 3 : i * 3 + 3]
        pil_lines = [Image.open(io.BytesIO(r["image"]["bytes"])) for r in triplet]
        sheet_bytes = _compose_iam_multiline(pil_lines)
        extracted = extract_handwriting_features(sheet_bytes, script_type="English")
        rec = {
            "sample_id": f"IAM-{i+1:03d}",
            "source_dataset": "Teklia/IAM-line",
            "script_type": "English",
            "text_preview": " / ".join(str(r["text"])[:45] for r in triplet),
            **extracted["features"],
            **extracted["dl_metrics"],
        }
        hw_records.append(rec)

        if i in (0, 12, 35):
            fname = f"real_iam_handwriting_{len([s for s in curated_samples if s['kind']=='HW'])+1}.png"
            (SAMPLES_DIR / fname).write_bytes(sheet_bytes)
            curated_samples.append(
                {
                    "id": fname.replace(".png", ""),
                    "kind": "HW",
                    "label": f"Real IAM Handwriting #{len([s for s in curated_samples if s['kind']=='HW'])+1} (English)",
                    "source": "IAM Handwritten Forms Database (Teklia/IAM-line)",
                    "script_type": "English",
                    "suggested_name": f"IAM Writer {i + 1}",
                    "url": f"/samples/{fname}",
                }
            )

    # 2. Yash141414/Devanagari-Characters-Image -> real Devanagari handwritten composite sheets
    print("Fetching Yash141414/Devanagari-Characters-Image samples...")
    dev_files = [f for f in api.list_repo_files("Yash141414/Devanagari-Characters-Image", repo_type="dataset") if f.endswith(".png")]
    dev_sample_imgs: list[Image.Image] = []
    # Pick evenly across folders (up to 60 real handwritten Devanagari characters)
    step = max(1, len(dev_files) // 60)
    for fpath in dev_files[::step][:60]:
        local_f = hf_hub_download("Yash141414/Devanagari-Characters-Image", fpath, repo_type="dataset")
        dev_sample_imgs.append(Image.open(local_f))

    if len(dev_sample_imgs) >= 16:
        for sheet_idx in range(3):
            chunk = dev_sample_imgs[sheet_idx * 16 : sheet_idx * 16 + 16]
            if len(chunk) < 12:
                continue
            dev_bytes = _compose_devanagari_sheet(chunk)
            extracted = extract_handwriting_features(dev_bytes, script_type="Hindi (Devanagari)")
            hw_records.append(
                {
                    "sample_id": f"DEV-{sheet_idx+1:03d}",
                    "source_dataset": "Yash141414/Devanagari-Characters-Image",
                    "script_type": "Hindi (Devanagari)",
                    "text_preview": "Real Devanagari handwritten glyphs",
                    **extracted["features"],
                    **extracted["dl_metrics"],
                }
            )
            if sheet_idx == 0:
                fname = "real_devanagari_handwriting_1.png"
                (SAMPLES_DIR / fname).write_bytes(dev_bytes)
                curated_samples.append(
                    {
                        "id": "real_devanagari_handwriting_1",
                        "kind": "HW",
                        "label": "Real Devanagari Handwriting Sample (Hindi)",
                        "source": "Devanagari Handwritten Character Dataset",
                        "script_type": "Hindi (Devanagari)",
                        "suggested_name": "Priya Sharma",
                        "url": f"/samples/{fname}",
                    }
                )

    # 3. rakshitdabral/Signature-Verification-Dataset -> 80 distinct writers
    print("Fetching rakshitdabral/Signature-Verification-Dataset samples across writers...")
    all_sig_files = [
        f for f in api.list_repo_files("rakshitdabral/Signature-Verification-Dataset", repo_type="dataset") if f.endswith(".png")
    ]
    seen_persons: set[str] = set()
    chosen_sig_files: list[str] = []
    for fpath in all_sig_files:
        parts = fpath.split("/")
        person = parts[-2] if len(parts) >= 2 else fpath
        if person not in seen_persons and "sig1" in parts[-1]:
            seen_persons.add(person)
            chosen_sig_files.append(fpath)
        if len(chosen_sig_files) >= 80:
            break

    sig_records: list[dict[str, object]] = []
    saved_styles: set[str] = set()
    for idx, fpath in enumerate(chosen_sig_files):
        local_f = hf_hub_download("rakshitdabral/Signature-Verification-Dataset", fpath, repo_type="dataset")
        raw_sig = _ensure_white_paper_png(Path(local_f).read_bytes())
        extracted = extract_signature_features(raw_sig)
        style = str(extracted["signature_style"])
        sig_records.append(
            {
                "sample_id": f"SIG-BHSIG-{idx+1:03d}",
                "source_dataset": "rakshitdabral/Signature-Verification-Dataset (CEDAR+BHSig260)",
                "signature_style": style,
                **extracted["signature_metrics"],
                **extracted["dl_metrics"],
            }
        )
        if style not in saved_styles and len([s for s in curated_samples if s["kind"] == "SIG"]) < 4:
            saved_styles.add(style)
            sig_num = len([s for s in curated_samples if s["kind"] == "SIG"]) + 1
            fname = f"real_signature_{sig_num}.png"
            (SAMPLES_DIR / fname).write_bytes(raw_sig)
            curated_samples.append(
                {
                    "id": fname.replace(".png", ""),
                    "kind": "SIG",
                    "label": f"Real Signature #{sig_num} ({style})",
                    "source": "CEDAR + BHSig260 Offline Signature Dataset",
                    "detected_style": style,
                    "suggested_name": f"Aarav Signer {sig_num}",
                    "url": f"/samples/{fname}",
                }
            )

    # 4. Francesco/signatures-xc8up -> add 40 real document signature crops
    print("Loading Francesco/signatures-xc8up parquet...")
    xc_path = hf_hub_download("Francesco/signatures-xc8up", "data/test-00000-of-00001-acf5b67e3c7ca657.parquet", repo_type="dataset")
    xc_rows = pq.read_table(xc_path).to_pylist()[:40]
    for idx, row in enumerate(xc_rows):
        raw_xc = _ensure_white_paper_png(row["image"]["bytes"])
        extracted = extract_signature_features(raw_xc)
        sig_records.append(
            {
                "sample_id": f"SIG-DOC-{idx+1:03d}",
                "source_dataset": "Francesco/signatures-xc8up",
                "signature_style": str(extracted["signature_style"]),
                **extracted["signature_metrics"],
                **extracted["dl_metrics"],
            }
        )

    hw_df = pd.DataFrame(hw_records)
    sig_df = pd.DataFrame(sig_records)
    hw_df.to_csv(ROOT / "data" / "real_world_handwriting_features.csv", index=False)
    sig_df.to_csv(ROOT / "data" / "real_world_signature_features.csv", index=False)

    hw_num_cols = [
        "letter_size_mm", "slant_angle_deg", "baseline_angle_deg", "word_spacing_mm",
        "line_spacing_mm", "pressure_index", "left_margin_pct", "loop_ratio",
        "writing_speed_wpm", "t_bar_height_ratio", "shirorekha_consistency",
    ]
    sig_num_cols = [
        "aspect_ratio", "ink_density", "underline_score", "enclosure_score",
        "terminal_dot_score", "first_letter_dominance", "slant_angle_deg",
    ]

    def _quantiles(frame: pd.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for col in cols:
            s = frame[col].astype(float)
            out[col] = {
                "mean": round(float(s.mean()), 3),
                "median": round(float(s.median()), 3),
                "std": round(float(s.std()), 3),
                "p10": round(float(s.quantile(0.10)), 3),
                "p25": round(float(s.quantile(0.25)), 3),
                "p75": round(float(s.quantile(0.75)), 3),
                "p90": round(float(s.quantile(0.90)), 3),
            }
        return out

    benchmarks = {
        "sources": [
            {"name": "IAM Handwritten Forms Database (Teklia/IAM-line)", "samples": int((hw_df["source_dataset"] == "Teklia/IAM-line").sum()), "domain": "Real English Multi-Line Handwriting"},
            {"name": "Devanagari Handwritten Dataset (Yash141414)", "samples": int((hw_df["source_dataset"] == "Yash141414/Devanagari-Characters-Image").sum()), "domain": "Real Hindi Devanagari Strokes"},
            {"name": "CEDAR + BHSig260 Offline Signatures (rakshitdabral)", "samples": int((sig_df["source_dataset"].str.contains("BHSig260")).sum()), "domain": "Real English, Hindi & Bengali Signatures"},
            {"name": "Document Signatures Corpus (Francesco/signatures-xc8up)", "samples": int((sig_df["source_dataset"] == "Francesco/signatures-xc8up").sum()), "domain": "Real Scanned Document Signatures"},
        ],
        "total_real_handwriting_samples": int(len(hw_df)),
        "total_real_signature_samples": int(len(sig_df)),
        "handwriting_distributions": _quantiles(hw_df, hw_num_cols),
        "signature_distributions": _quantiles(sig_df, sig_num_cols),
        "signature_style_counts": {k: int(v) for k, v in sig_df["signature_style"].value_counts().items()},
        "curated_samples": curated_samples,
    }
    (ROOT / "data" / "real_world_benchmarks.json").write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    print(f"Saved {len(hw_df)} real handwriting samples + {len(sig_df)} real signatures -> data/real_world_benchmarks.json")
    return benchmarks


if __name__ == "__main__":
    ingest_all()
