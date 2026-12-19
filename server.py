"""Starlette + Uvicorn backend for Shubh Lekhan web platform.

Implements SRS EI-01..EI-04, FR-01..FR-09, and NFR-01..NFR-06:
- Strictly in-memory image processing (0 MB persisted on disk)
- Strict PNG/JPEG/WEBP MIME check, single-file enforcement, and 5 MB cap
- Real PyTorch DL Vision + Scikit-Learn ML + Prompt Engineering + NLP + GenAI endpoints
- Expert Consultation (8-field) and Quick Contact (4-field, 10-digit phone) inquiry APIs
- Static serving for frontend assets and /resources/Guide.pdf, /resources/FAQ.pdf
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.dl_vision import (
    ALLOWED_MIME_TYPES,
    MAX_IMAGE_BYTES,
    extract_handwriting_features,
    extract_signature_features,
)
from src.generate_pdfs import (
    generate_all_pdfs,
    generate_handwriting_report_pdf_bytes,
    generate_signature_report_pdf_bytes,
)
from src.ml_pipeline import get_trained_bundle, predict_personality
from src.nlp_genai_engine import (
    SIGNATURE_PROFILES,
    synthesize_handwriting_report,
    synthesize_signature_report,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RESOURCES_DIR = STATIC_DIR / "resources"
INQUIRIES_LOG = BASE_DIR / "data" / "inquiries.jsonl"

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
INDIAN_10_DIGIT_RE = re.compile(r"^[6-9]\d{9}$|^\d{10}$")


@asynccontextmanager
async def lifespan(app: Starlette):
    if not (RESOURCES_DIR / "Guide.pdf").exists() or not (RESOURCES_DIR / "FAQ.pdf").exists():
        generate_all_pdfs(RESOURCES_DIR)
    asyncio.create_task(asyncio.to_thread(get_trained_bundle))
    yield


async def _extract_validated_upload(request: Request) -> tuple[dict[str, str], bytes]:
    """Parse multipart form strictly in memory, enforcing single file, MIME, and 5 MB cap."""
    form = await request.form()
    files = [val for key, val in form.multi_items() if isinstance(val, UploadFile)]
    if len(files) == 0:
        raise ValueError("Please upload a single PNG, JPEG, or WEBP image (max 5 MB).")
    if len(files) > 1:
        raise ValueError("Only a single image file may be uploaded at a time.")

    upload = files[0]
    content_type = (upload.content_type or "").lower().strip()
    if content_type not in ALLOWED_MIME_TYPES:
        raise ValueError("Unsupported file type. Allowed formats: PNG, JPG/JPEG, WEBP.")

    raw_bytes = await upload.read()
    await upload.close()
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("File exceeds the hard 5 MB upload limit.")
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")

    fields = {k: str(v).strip() for k, v in form.items() if not isinstance(v, UploadFile)}
    return fields, raw_bytes


async def health(request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "service": "Shubh Lekhan AI Web Platform",
            "image_storage_policy": "stateless_ram_only_0mb_persisted",
            "topics": [
                "Machine Learning",
                "Deep Learning",
                "Prompt Engineering & Vibe Coding",
                "Natural Language Processing",
                "Generative AI",
            ],
        }
    )


async def ml_metrics(request: Request) -> JSONResponse:
    bundle = get_trained_bundle()
    return JSONResponse(
        {
            "models": list(bundle.metrics.values()),
            "class_labels": bundle.class_labels,
            "confusion_matrix": bundle.confusion,
            "per_class_report": bundle.per_class_report,
            "feature_importance": bundle.feature_importance,
            "dataset_summary": bundle.dataset_summary,
        }
    )


async def real_benchmarks(request: Request) -> JSONResponse:
    bench_path = BASE_DIR / "data" / "real_world_benchmarks.json"
    if not bench_path.exists():
        return JSONResponse({"sources": [], "curated_samples": []})
    return JSONResponse(json.loads(bench_path.read_text(encoding="utf-8")))


async def analyze_handwriting(request: Request) -> JSONResponse:
    try:
        fields, image_bytes = await _extract_validated_upload(request)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    full_name = fields.get("full_name", "")
    if len(full_name) < 2:
        return JSONResponse({"error": "Your full name is required (minimum 2 characters)."}, status_code=400)

    script_type = fields.get("script_type", "English") or "English"
    user_category = fields.get("user_category", "Student (Class 10/12)") or "Student (Class 10/12)"
    model_name = fields.get("model_name", "Random Forest") or "Random Forest"

    try:
        vision_out = extract_handwriting_features(image_bytes, script_type=script_type)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    finally:
        # Explicit reference release so raw bytes remain strictly ephemeral in RAM
        del image_bytes

    ml_res = predict_personality(
        numeric_features=vision_out["features"],
        script_type=script_type if script_type in {"English", "Hindi (Devanagari)", "Gujarati", "Marathi"} else "English",
        user_category=user_category,
        model_name=model_name,
    )
    report = synthesize_handwriting_report(
        full_name=full_name,
        script_type=script_type,
        user_category=user_category,
        vision_output=vision_out,
        ml_result=ml_res,
    )
    return JSONResponse(report)


async def analyze_signature(request: Request) -> JSONResponse:
    try:
        fields, image_bytes = await _extract_validated_upload(request)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    full_name = fields.get("full_name", "")
    if len(full_name) < 2:
        return JSONResponse(
            {"error": "Your full name is required for first-letter disambiguation."},
            status_code=400,
        )

    try:
        vision_out = extract_signature_features(image_bytes)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    finally:
        del image_bytes

    report = synthesize_signature_report(full_name=full_name, vision_output=vision_out)
    return JSONResponse(report)


async def generate_signature_pdf_endpoint(request: Request) -> Response:
    """Generate a personalized Signature Analysis PDF in memory (0 MB persisted)."""
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    full_name = str(data.get("full_name", "")).strip()
    if len(full_name) < 2:
        return JSONResponse({"error": "Full name is required (minimum 2 characters) to generate the PDF."}, status_code=400)

    style = str(data.get("detected_style", "Simple & Clear")).strip()
    if style not in SIGNATURE_PROFILES:
        style = "Simple & Clear"

    pdf_bytes = generate_signature_report_pdf_bytes({**data, "full_name": full_name, "detected_style": style})
    safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", full_name).strip("_") or "Report"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="Shubh_Lekhan_Signature_{safe_slug}.pdf"'},
    )


async def generate_handwriting_pdf_endpoint(request: Request) -> Response:
    """Generate a personalized Handwriting Analysis Master Dossier PDF in memory."""
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    full_name = str(data.get("full_name", "")).strip()
    if len(full_name) < 2:
        return JSONResponse({"error": "Full name is required (minimum 2 characters) to generate the PDF."}, status_code=400)

    pdf_bytes = generate_handwriting_report_pdf_bytes({**data, "full_name": full_name})
    safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", full_name).strip("_") or "Report"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="Shubh_Lekhan_Handwriting_{safe_slug}.pdf"'},
    )


def _record_inquiry(kind: str, payload: dict[str, str]) -> str:
    ref_id = f"SL-{kind.upper()}-{uuid.uuid4().hex[:8].upper()}"
    entry = {
        "ref_id": ref_id,
        "kind": kind,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    INQUIRIES_LOG.parent.mkdir(parents=True, exist_ok=True)
    with INQUIRIES_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return ref_id


async def submit_expert_inquiry(request: Request) -> JSONResponse:
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    name = str(data.get("name", "")).strip()
    phone = str(data.get("phone", "")).strip()
    email = str(data.get("email", "")).strip()
    city = str(data.get("city", "")).strip()
    purpose = str(data.get("purpose", "Student Analysis")).strip()
    time_slot = str(data.get("time", "Morning (9 AM - 12 PM IST)")).strip()
    langpref = str(data.get("langpref", "Both (EN & Hindi)")).strip()
    session_mode = str(data.get("session_mode", "Online")).strip()
    message = str(data.get("message", "")).strip()

    if not name or not phone or not email or not city:
        return JSONResponse({"error": "Name, Phone, Email, and City are required fields."}, status_code=400)
    if not EMAIL_RE.match(email):
        return JSONResponse({"error": "Please enter a valid email address."}, status_code=400)

    digits = re.sub(r"\D", "", phone)
    if len(digits) < 10:
        return JSONResponse({"error": "Please provide a valid phone number (at least 10 digits)."}, status_code=400)

    ref_id = _record_inquiry(
        "expert",
        {
            "name": name,
            "phone": phone,
            "email": email,
            "city": city,
            "purpose": purpose,
            "time": time_slot,
            "langpref": langpref,
            "session_mode": session_mode,
            "message": message,
        },
    )
    return JSONResponse(
        {
            "status": "received",
            "ref_id": ref_id,
            "sla": "24-hr Expert Response (Mon-Sat 9 AM-7 PM IST)",
            "message": "Your consultation request has been routed to our Certified Graphology Desk. Zero-spam guarantee.",
        }
    )


async def submit_contact_inquiry(request: Request) -> JSONResponse:
    try:
        data = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON payload."}, status_code=400)

    name = str(data.get("name", "")).strip()
    email = str(data.get("email", "")).strip()
    phone = re.sub(r"\s+", "", str(data.get("phone", "")).strip())
    msg = str(data.get("msg", "")).strip()

    if not name or not email or not phone or not msg:
        return JSONResponse({"error": "All 4 inquiry fields are required."}, status_code=400)
    if not EMAIL_RE.match(email):
        return JSONResponse({"error": "Please enter a valid email address."}, status_code=400)
    if not INDIAN_10_DIGIT_RE.match(phone):
        return JSONResponse({"error": "Please enter a valid 10-digit Indian mobile number."}, status_code=400)

    ref_id = _record_inquiry("contact", {"name": name, "email": email, "phone": phone, "msg": msg})
    return JSONResponse(
        {
            "status": "received",
            "ref_id": ref_id,
            "sla": "24-hr Support SLA",
            "message": "Thank you! Your quick inquiry has been logged for response within 24 hours.",
        }
    )


STATIC_DIR.mkdir(parents=True, exist_ok=True)
RESOURCES_DIR.mkdir(parents=True, exist_ok=True)

app = Starlette(
    lifespan=lifespan,
    middleware=[Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])],
    routes=[
        Route("/api/health", health, methods=["GET"]),
        Route("/api/ml-metrics", ml_metrics, methods=["GET"]),
        Route("/api/real-benchmarks", real_benchmarks, methods=["GET"]),
        Route("/api/analyze/handwriting", analyze_handwriting, methods=["POST"]),
        Route("/api/analyze/signature", analyze_signature, methods=["POST"]),
        Route("/api/report/handwriting-pdf", generate_handwriting_pdf_endpoint, methods=["POST"]),
        Route("/api/report/signature-pdf", generate_signature_pdf_endpoint, methods=["POST"]),
        Route("/api/inquiries/expert", submit_expert_inquiry, methods=["POST"]),
        Route("/api/inquiries/contact", submit_contact_inquiry, methods=["POST"]),
        Mount("/", app=StaticFiles(directory=str(STATIC_DIR), html=True), name="static"),
    ],
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
