"""End-to-end pytest verification suite for Shubh Lekhan."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw
import pytest
from starlette.testclient import TestClient

import server
from src.dataset_generator import PERSONALITY_COUNTS, SIGNATURE_STYLE_COUNTS, generate_dataset
from src.dl_vision import MAX_IMAGE_BYTES
from src.ml_pipeline import get_trained_bundle


def _make_handwriting_png() -> bytes:
    img = Image.new("RGB", (480, 260), "white")
    draw = ImageDraw.Draw(img)
    for y in (50, 110, 170):
        draw.line([(45, y), (420, y - 4)], fill=(20, 24, 40), width=3)
        for x in range(55, 400, 24):
            draw.arc([x, y - 14, x + 16, y + 10], 0, 280, fill=(15, 20, 35), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_underlined_signature_png() -> bytes:
    img = Image.new("RGB", (420, 180), "white")
    draw = ImageDraw.Draw(img)
    draw.arc([40, 40, 110, 115], 120, 360, fill="black", width=4)
    draw.line([(95, 95), (160, 70), (210, 96), (275, 76), (340, 94)], fill="black", width=3)
    draw.line([(36, 130), (355, 126)], fill="black", width=5)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_dataset_matches_srs_counts():
    df = generate_dataset(None)
    assert len(df) == 1200
    assert len(df.columns) == 18
    assert df["personality_class"].value_counts().to_dict() == PERSONALITY_COUNTS
    assert df["signature_style"].value_counts().to_dict() == SIGNATURE_STYLE_COUNTS


def test_ml_pipeline_benchmarks():
    bundle = get_trained_bundle()
    assert set(bundle.metrics.keys()) == {"Random Forest", "Logistic Regression", "Gradient Boosting"}
    for m in bundle.metrics.values():
        assert m["accuracy_pct"] >= 85.0
        assert m["macro_f1_pct"] >= 85.0
    assert len(bundle.feature_importance) == 10
    assert bundle.dataset_summary["total_records"] == 1200


def test_web_ui_pdfs_and_no_ibm_bob(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "INQUIRIES_LOG", tmp_path / "inquiries.jsonl")

    with TestClient(server.app) as client:
        # Homepage & static checks
        home = client.get("/")
        assert home.status_code == 200
        html = home.text
        for anchor in ("#home", "#about", "#guide", "#features", "#signature", "#expert", "#faq", "#contact"):
            assert anchor in html
        assert "ibm bob" not in html.lower()
        assert "Machine Learning" in html
        assert "Deep Learning" in html
        assert "Prompt Engineering" in html
        assert "Natural Language Processing" in html
        assert "Generative AI" in html

        # PDF resources
        guide = client.get("/resources/Guide.pdf")
        assert guide.status_code == 200
        assert guide.content.startswith(b"%PDF")

        faq = client.get("/resources/FAQ.pdf")
        assert faq.status_code == 200
        assert faq.content.startswith(b"%PDF")

        # ML metrics endpoint
        metrics = client.get("/api/ml-metrics")
        assert metrics.status_code == 200
        assert len(metrics.json()["models"]) == 3


def test_handwriting_and_signature_analysis_validation_and_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server, "INQUIRIES_LOG", tmp_path / "inquiries.jsonl")
    hw_png = _make_handwriting_png()
    sig_png = _make_underlined_signature_png()

    with TestClient(server.app) as client:
        # Valid handwriting upload
        res = client.post(
            "/api/analyze/handwriting",
            data={"full_name": "Rohan Gadher", "script_type": "English", "user_category": "Student (Class 10/12)"},
            files={"image": ("sample.png", hw_png, "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["analysis_type"] == "HW"
        assert len(body["traits"]) >= 15
        assert abs(sum(body["class_probabilities"].values()) - 100.0) < 0.2
        assert "0 MB persisted" in body["storage_notice"]
        assert "Prompt Engineering" in " ".join(body["ai_pipeline_trace"]["topics_applied"])
        assert "confidence_score" in body["confidence_assessment"]
        assert "fearless_status" in body["confidence_assessment"]
        assert len(body["master_decoder_sections"]) == 3
        assert len(body["detected_mistakes"]) >= 1
        assert len(body["correction_roadmap"]) == 3
        assert len(body["dos_and_donts"]) >= 2

        # Handwriting Analysis PDF generation from full analyzed report + custom payload
        hw_pdf = client.post("/api/report/handwriting-pdf", json=body)
        assert hw_pdf.status_code == 200
        assert hw_pdf.headers["content-type"].startswith("application/pdf")
        assert hw_pdf.content.startswith(b"%PDF")

        quick_hw_pdf = client.post(
            "/api/report/handwriting-pdf",
            json={"full_name": "Meera Nair", "script_type": "Hindi (Devanagari)", "archetype": "Optimistic & Ambitious"},
        )
        assert quick_hw_pdf.status_code == 200
        assert quick_hw_pdf.content.startswith(b"%PDF")
        assert client.post("/api/report/handwriting-pdf", json={"full_name": "A"}).status_code == 400

        # Reject invalid MIME
        bad_mime = client.post(
            "/api/analyze/handwriting",
            data={"full_name": "Rohan Gadher"},
            files={"image": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_mime.status_code == 400

        # Reject > 5 MB upload
        oversize = client.post(
            "/api/analyze/handwriting",
            data={"full_name": "Rohan Gadher"},
            files={"image": ("huge.png", b"0" * (MAX_IMAGE_BYTES + 10), "image/png")},
        )
        assert oversize.status_code == 400

        # Valid signature upload
        sig_res = client.post(
            "/api/analyze/signature",
            data={"full_name": "Rohan Mahesh Gadher"},
            files={"image": ("sig.png", sig_png, "image/png")},
        )
        assert sig_res.status_code == 200
        sig_body = sig_res.json()
        assert sig_body["analysis_type"] == "SIG"
        assert sig_body["detected_style"] in SIGNATURE_STYLE_COUNTS
        assert "R vs P" in sig_body["first_letter_disambiguation"]
        assert "fearless_status" in sig_body["confidence_assessment"]
        assert len(sig_body["correction_roadmap"]) == 3

        # Signature Analysis PDF generation from full analyzed report
        pdf_res = client.post("/api/report/signature-pdf", json=sig_body)
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"].startswith("application/pdf")
        assert "attachment;" in pdf_res.headers.get("content-disposition", "")
        assert pdf_res.content.startswith(b"%PDF")

        # Quick custom Signature PDF generation & validation
        quick_pdf = client.post(
            "/api/report/signature-pdf",
            json={"full_name": "Aarav Patel", "detected_style": "Underlined"},
        )
        assert quick_pdf.status_code == 200
        assert quick_pdf.content.startswith(b"%PDF")

        bad_pdf = client.post("/api/report/signature-pdf", json={"full_name": "A"})
        assert bad_pdf.status_code == 400


def test_ui_includes_animations_and_signature_pdf_generator():
    with TestClient(server.app) as client:
        html = client.get("/").text
        assert "scroll-progress" in html
        assert "hw-pdf-gen-form" in html
        assert "sig-pdf-gen-form" in html
        assert "hw-real-samples" not in html
        assert "sig-real-samples" not in html
        assert "calligraphy-path" in html

        js = client.get("/app.js").text
        assert "shubh-lekhan-starlette.onrender.com" in js
        assert "fetchJsonSafe" in js


def test_real_world_datasets_and_samples():
    iam_sample = Path("static/samples/real_iam_handwriting_1.png")
    sig_sample = Path("static/samples/real_signature_1.png")
    assert iam_sample.exists()
    assert sig_sample.exists()

    with TestClient(server.app) as client:
        bench = client.get("/api/real-benchmarks")
        assert bench.status_code == 200
        bdata = bench.json()
        assert bdata["total_real_handwriting_samples"] >= 150
        assert bdata["total_real_signature_samples"] >= 120
        assert len(bdata["curated_samples"]) >= 6

        hw_res = client.post(
            "/api/analyze/handwriting",
            data={"full_name": "IAM Writer 1", "script_type": "English"},
            files={"image": ("real_iam_handwriting_1.png", iam_sample.read_bytes(), "image/png")},
        )
        assert hw_res.status_code == 200
        hw_json = hw_res.json()
        assert len(hw_json["real_world_calibration"]["comparisons"]) >= 5

        sig_res = client.post(
            "/api/analyze/signature",
            data={"full_name": "Aarav Signer 1"},
            files={"image": ("real_signature_1.png", sig_sample.read_bytes(), "image/png")},
        )
        assert sig_res.status_code == 200
        sig_json = sig_res.json()
        assert len(sig_json["real_world_calibration"]["comparisons"]) >= 4


def test_streamlit_all_python_app():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30).run(timeout=30)
    assert not at.exception
    assert len(at.title) >= 1
    assert "Shubh Lekhan" in at.title[0].value
    assert len(at.tabs) >= 8


def test_inquiry_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    log_file = tmp_path / "inquiries.jsonl"
    monkeypatch.setattr(server, "INQUIRIES_LOG", log_file)

    with TestClient(server.app) as client:
        exp = client.post(
            "/api/inquiries/expert",
            json={
                "name": "Priya Sharma",
                "phone": "+91 9876543210",
                "email": "priya@example.com",
                "city": "Ahmedabad",
                "purpose": "Career Guidance",
                "time": "Morning (9 AM - 12 PM IST)",
                "langpref": "Both",
                "session_mode": "Online",
                "message": "Looking for career guidance.",
            },
        )
        assert exp.status_code == 200
        assert exp.json()["status"] == "received"

        # Invalid 10-digit phone check on quick contact
        bad_con = client.post(
            "/api/inquiries/contact",
            json={"name": "Aman", "email": "aman@example.com", "phone": "12345", "msg": "Hi"},
        )
        assert bad_con.status_code == 400

        ok_con = client.post(
            "/api/inquiries/contact",
            json={"name": "Aman", "email": "aman@example.com", "phone": "7621068606", "msg": "Workshop info"},
        )
        assert ok_con.status_code == 200
        assert log_file.exists()
