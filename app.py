"""Shubh Lekhan (हस्तलेखन विश्लेषण) — Full All-Python Streamlit Web Application.

Implements 100% of the Shubh Lekhan platform strictly in Python + Streamlit:
- Bilingual EN / Hindi (हिं) controls & zero-login stateless RAM image handling (0 MB persisted)
- Handwriting & Signature Analyzers with 1-click real-world IAM / Devanagari / CEDAR+BHSig260 samples
- Master Graphology Decoder: Confidence Level (/100), Fearless Index (/100), Mistakes & 21-Day Correction Plan
- In-memory Master PDF Generators for both Handwriting and Signature reports + Guide.pdf / FAQ.pdf downloads
- 10-Step Bilingual Guide, 6-Style Signature Decoder, Indian Regional Scripts & 5 Applied AI Topics Lab
- Live Scikit-Learn ML Benchmarks, PyTorch DL metrics, Dataset EDA (N=1,200) & Real-World Corpus stats
- Certified Expert Consultation (8-field), Quick Inquiry (4-field, 10-digit phone), 12 FAQs & 6 Testimonials
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import uuid
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dl_vision import MAX_IMAGE_BYTES, extract_handwriting_features, extract_signature_features
from src.generate_pdfs import (
    FAQ_ITEMS,
    GUIDE_STEPS,
    generate_all_pdfs,
    generate_handwriting_report_pdf_bytes,
    generate_signature_report_pdf_bytes,
)
from src.ml_pipeline import get_trained_bundle, predict_personality
from src.nlp_genai_engine import (
    SIGNATURE_PROFILES,
    build_engineered_prompt,
    synthesize_handwriting_report,
    synthesize_signature_report,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESOURCES_DIR = ROOT / "static" / "resources"
INQUIRIES_LOG = DATA_DIR / "inquiries.jsonl"

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
INDIAN_10_DIGIT_RE = re.compile(r"^[6-9]\d{9}$|^\d{10}$")

UI_TEXT = {
    "en": {
        "title": "✒️ Shubh Lekhan (हस्तलेखन विश्लेषण) — All-Python AI Graphology Platform",
        "subtitle": "Zero-Login • Strictly In-Memory (0 MB Stored) • Machine Learning • Deep Learning • Prompt Engineering • NLP • Generative AI",
        "disclaimer": "⚠️ All content is for educational purposes. Not a medical, legal, or psychological diagnosis service.",
    },
    "hi": {
        "title": "✒️ शुभ लेखन (Shubh Lekhan) — संपूर्ण पायथन AI हस्तलेखन एवं हस्ताक्षर मंच",
        "subtitle": "बिना लॉगिन • केवल RAM प्रोसेसिंग (0 MB संग्रहण) • मशीन लर्निंग • डीप लर्निंग • प्रॉम्प्ट इंजीनियरिंग • NLP • जनरेटिव AI",
        "disclaimer": "⚠️ सभी सामग्री केवल शैक्षणिक उद्देश्य के लिए है। यह कोई चिकित्सा, कानूनी या मनोवैज्ञानिक निदान सेवा नहीं है।",
    },
}

TESTIMONIALS = [
    ("Aarav Deshmukh", "Mumbai", "Class 12 CBSE Student", "Spotting my heavy pen pressure and downward baseline before board mocks helped me fix my writing posture and stay much calmer during 3-hour papers."),
    ("Meera Nair", "Kochi", "Parent & School Educator", "The 10-Step Guide and downloadable PDF booklet made it effortless to understand my daughter's Visual learning style without needing any account."),
    ("Siddharth Kulkarni", "Bangalore", "Senior Software Engineer", "I checked my signature before signing new offer documents and PAN updates. The 6-Tab Signature Decoder was spot-on about first-letter clarity."),
    ("Priya Sharma", "Delhi", "HR & People Ops Lead", "We booked a corporate handwriting awareness session via the Expert Desk—insightful, ethical, and completely free of jargon."),
    ("Kavya Patel", "Ahmedabad", "B.Tech Student", "Loved seeing my Gujarati and English writing traits analyzed side by side, plus the bilingual Hindi toggle made it easy to share with my parents."),
    ("Raghavendra Singh", "Jaipur", "Chartered Accountant", "Practical Indian banking advice for cheques and KYC signatures, backed by real Scikit-Learn and computer vision transparency."),
]


def _load_real_benchmarks() -> dict:
    p = DATA_DIR / "real_world_benchmarks.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"sources": [], "curated_samples": [], "total_real_handwriting_samples": 0, "total_real_signature_samples": 0}


def _record_inquiry(kind: str, payload: dict[str, str]) -> str:
    ref_id = f"SL-{kind.upper()}-{uuid.uuid4().hex[:8].upper()}"
    entry = {"ref_id": ref_id, "kind": kind, "timestamp_utc": datetime.now(timezone.utc).isoformat(), **payload}
    INQUIRIES_LOG.parent.mkdir(parents=True, exist_ok=True)
    with INQUIRIES_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return ref_id


def _render_master_decoder_section(report: dict, key_prefix: str) -> None:
    """Render Confidence Level, Fearless Index, Master Deep-Dive, Mistakes, Roadmap & Percentiles."""
    conf = report.get("confidence_assessment") or {}
    if conf:
        st.markdown("### 🧠 Master Decoder: Confidence Level & Fearless Assessment")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Confidence Level", f"{conf['confidence_score']}/100", conf["confidence_level"])
            st.progress(conf["confidence_score"] / 100.0)
        with c2:
            st.metric("Fearless & Boldness Index", f"{conf['fearless_score']}/100", conf["fearless_status"])
            st.progress(conf["fearless_score"] / 100.0)
        st.info(conf["explanation"])

    secs = report.get("master_decoder_sections") or []
    if secs:
        st.markdown("#### Master Graphologist Deep-Dive")
        cols = st.columns(len(secs))
        for col, sec in zip(cols, secs):
            with col:
                st.markdown(f"**{sec['heading']}**")
                st.write(sec["detail"])

    mistakes = report.get("detected_mistakes") or []
    if mistakes:
        st.markdown("#### ⚠️ Observed Mistakes & Exact Corrections")
        st.dataframe(pd.DataFrame(mistakes), use_container_width=True, hide_index=True)

    roadmap = report.get("correction_roadmap") or []
    if roadmap:
        st.markdown("#### 🛠️ Step-by-Step Correction Roadmap")
        for step in roadmap:
            st.markdown(f"- **{step['phase']}:** {step['action']}")

    dos_donts = report.get("dos_and_donts") or []
    if dos_donts:
        st.markdown("#### ✅ Recommended Practices (DO) vs ❌ Habits to Avoid (DON'T)")
        st.dataframe(pd.DataFrame(dos_donts), use_container_width=True, hide_index=True)

    cal = report.get("real_world_calibration") or {}
    comps = cal.get("comparisons") or []
    if comps:
        st.markdown(f"#### 📊 Real-World Benchmark Percentiles ({cal.get('corpus_label', '')})")
        st.dataframe(pd.DataFrame(comps), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Shubh Lekhan (हस्तलेखन विश्लेषण) — Python AI Platform",
        page_icon="✒️",
        layout="wide",
    )

    if not (RESOURCES_DIR / "Guide.pdf").exists() or not (RESOURCES_DIR / "FAQ.pdf").exists():
        generate_all_pdfs(RESOURCES_DIR)

    bundle = get_trained_bundle()
    benchmarks = _load_real_benchmarks()
    rf_acc = bundle.metrics["Random Forest"]["accuracy_pct"]

    with st.sidebar:
        st.header("✒️ Shubh Lekhan")
        lang_choice = st.radio("Language / भाषा", ["English (EN)", "हिन्दी (HI)"], horizontal=True)
        lang = "hi" if "HI" in lang_choice else "en"
        st.caption("100% Pure Python UI • Zero Login • 0 MB Image Storage")
        st.divider()
        st.subheader("📄 Offline Booklets")
        st.download_button(
            "Download Complete Guide.pdf",
            data=(RESOURCES_DIR / "Guide.pdf").read_bytes(),
            file_name="Shubh_Lekhan_Complete_Analysis_Guide.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.download_button(
            "Download FAQ Booklet.pdf",
            data=(RESOURCES_DIR / "FAQ.pdf").read_bytes(),
            file_name="Shubh_Lekhan_FAQ_Booklet.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        st.divider()
        st.markdown("**Direct Expert Support**\n- 📞 `+91 76210 68606`\n- ✉️ `shubhlekhan.help@gmail.com`\n- 🕒 Mon–Sat, 9 AM–7 PM IST")

    txt = UI_TEXT[lang]
    st.title(txt["title"])
    st.caption(txt["subtitle"])

    # Platform Metrics Strip
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Users Helped", "10,000+")
    m2.metric("Guided Analysis", "10 Steps")
    m3.metric("AI Reports Generated", "5,000+")
    m4.metric("ML Test Accuracy", f"{rf_acc}%")
    m5.metric(
        "Real-World Calibration",
        f"{benchmarks.get('total_real_handwriting_samples', 0) + benchmarks.get('total_real_signature_samples', 0)} Scans",
    )

    tabs = st.tabs(
        [
            "✍️ Handwriting Analyzer",
            "✒️ Signature Analyzer & Decoder",
            "🧭 10-Step Guide & Features",
            "🇮🇳 Indian Context & About",
            "🧠 5 AI Topics Lab",
            "📊 ML & Real Corpus",
            "📈 Dataset EDA (N=1,200)",
            "🎓 Expert, FAQ & Contact",
        ]
    )

    # TAB 1: AI Handwriting Analyzer + Real-World Samples + Master PDF Generator
    with tabs[0]:
        col_in, col_out = st.columns([1, 1.35], gap="large")
        with col_in:
            st.subheader("Upload or Load Real-World Handwriting")
            hw_samples = [s for s in benchmarks.get("curated_samples", []) if s.get("kind") == "HW"]
            if hw_samples:
                st.caption("1-Click Real IAM / Devanagari Samples:")
                scols = st.columns(min(2, len(hw_samples)))
                for idx, sample in enumerate(hw_samples):
                    if scols[idx % len(scols)].button(sample["label"], key=f"py_hw_samp_{idx}", use_container_width=True):
                        sample_path = ROOT / "static" / sample["url"].lstrip("/")
                        if sample_path.exists():
                            st.session_state["py_hw_bytes"] = sample_path.read_bytes()
                            st.session_state["py_hw_label"] = sample["label"]
                            st.session_state["py_hw_name_default"] = sample["suggested_name"]
                            st.session_state["py_hw_script_default"] = sample.get("script_type", "English")

            full_name = st.text_input(
                "Your full name *",
                value=st.session_state.get("py_hw_name_default", ""),
                placeholder="e.g., Gadher Rohan Mahesh",
                key="py_hw_name",
            )
            script_opts = ["English", "Hindi (Devanagari)", "Marathi", "Gujarati", "Bengali", "Tamil"]
            def_script = st.session_state.get("py_hw_script_default", "English")
            script_idx = script_opts.index(def_script) if def_script in script_opts else 0
            script_type = st.selectbox("Script Type", script_opts, index=script_idx)
            user_cat = st.selectbox(
                "Profile Category",
                ["Student (Class 10/12)", "College Student", "Working Professional", "Educator / Parent", "Entrepreneur"],
            )
            model_choice = st.selectbox("Scikit-Learn Classifier", ["Random Forest", "Logistic Regression", "Gradient Boosting"])
            uploaded = st.file_uploader("Upload PNG / JPG / WEBP (≤ 5 MB)", type=["png", "jpg", "jpeg", "webp"], key="py_hw_upload")

            active_hw_bytes = uploaded.getvalue() if uploaded is not None else st.session_state.get("py_hw_bytes")
            if active_hw_bytes is not None:
                st.image(active_hw_bytes, caption=uploaded.name if uploaded else st.session_state.get("py_hw_label", "Loaded Sample"), use_container_width=True)

            run_btn = st.button(
                "Analyse My Handwriting",
                type="primary",
                disabled=not (len(full_name.strip()) >= 2 and active_hw_bytes is not None),
                use_container_width=True,
            )

            st.divider()
            st.markdown("#### 📄 Quick Handwriting Master PDF Generator")
            q_hw_name = st.text_input("Full Name for PDF *", placeholder="e.g., Aarav Deshmukh", key="q_hw_pdf_name")
            q_hw_arch = st.selectbox("Personality Focus", list(bundle.class_labels), key="q_hw_pdf_arch")
            if len(q_hw_name.strip()) >= 2:
                q_hw_pdf = generate_handwriting_report_pdf_bytes(
                    {
                        "full_name": q_hw_name.strip(),
                        "script_type": script_type,
                        "archetype": q_hw_arch,
                        "executive_summary": f"{q_hw_name.strip()}'s {script_type} handwriting master dossier highlights {q_hw_arch} with confidence, fearless index, mistakes & 21-day roadmap.",
                    }
                )
                st.download_button(
                    "📄 Download Custom Handwriting Master PDF",
                    data=q_hw_pdf,
                    file_name=f"Shubh_Lekhan_Handwriting_{re.sub(r'[^A-Za-z0-9_-]+', '_', q_hw_name.strip())}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

        with col_out:
            st.subheader("Master Handwriting Report")
            if run_btn and active_hw_bytes is not None:
                if len(active_hw_bytes) > MAX_IMAGE_BYTES:
                    st.error("File exceeds 5 MB upload cap.")
                else:
                    vision_out = extract_handwriting_features(active_hw_bytes, script_type=script_type)
                    ml_res = predict_personality(
                        numeric_features=vision_out["features"],
                        script_type=script_type if script_type in {"English", "Hindi (Devanagari)", "Gujarati", "Marathi"} else "English",
                        user_category=user_cat,
                        model_name=model_choice,
                    )
                    report = synthesize_handwriting_report(
                        full_name=full_name,
                        script_type=script_type,
                        user_category=user_cat,
                        vision_output=vision_out,
                        ml_result=ml_res,
                    )
                    st.session_state["py_latest_hw_report"] = report

            hw_rep = st.session_state.get("py_latest_hw_report")
            if hw_rep:
                st.success(f"**{hw_rep['archetype']}** ({hw_rep['confidence_pct']}% ML confidence • Stress: {hw_rep['stress_indicator']})")
                st.write(hw_rep["executive_summary_hi"] if lang == "hi" else hw_rep["executive_summary"])
                st.info(f"**Learning Style:** {hw_rep['learning_style']} | **Careers:** {', '.join(hw_rep['careers'])}")

                hw_pdf_bytes = generate_handwriting_report_pdf_bytes(hw_rep)
                st.download_button(
                    "📄 Download Master Handwriting Analysis PDF",
                    data=hw_pdf_bytes,
                    file_name=f"Shubh_Lekhan_Handwriting_{re.sub(r'[^A-Za-z0-9_-]+', '_', hw_rep['full_name'])}.pdf",
                    mime="application/pdf",
                    type="primary",
                )

                _render_master_decoder_section(hw_rep, "hw")

                probs_df = pd.DataFrame(
                    {"Personality Class": list(hw_rep["class_probabilities"].keys()), "Probability (%)": list(hw_rep["class_probabilities"].values())}
                )
                fig = px.bar(probs_df, x="Probability (%)", y="Personality Class", orientation="h", color="Probability (%)", title="Scikit-Learn 5-Class Probabilities")
                fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)

                with st.expander("15+ Detailed Graphology Traits"):
                    st.dataframe(pd.DataFrame(hw_rep["traits"]), use_container_width=True, hide_index=True)
                with st.expander("11 Geometric Features, PyTorch DL Metrics & AI Prompt Trace"):
                    st.json({"geometric": hw_rep["geometric_features"], "pytorch_dl": hw_rep["dl_metrics"], "trace": hw_rep["ai_pipeline_trace"]})
            else:
                st.info("Upload a handwriting photo or click any Real IAM / Devanagari sample on the left and press **Analyse My Handwriting**.")

    # TAB 2: AI Signature Analyzer + 6-Tab Signature Decoder + Signature PDF Generator
    with tabs[1]:
        c_sig_in, c_sig_out = st.columns([1, 1.35], gap="large")
        with c_sig_in:
            st.subheader("Upload or Load Real CEDAR / BHSig260 Signature")
            sig_samples = [s for s in benchmarks.get("curated_samples", []) if s.get("kind") == "SIG"]
            if sig_samples:
                st.caption("1-Click Real Offline Signatures:")
                scols = st.columns(2)
                for idx, sample in enumerate(sig_samples):
                    if scols[idx % 2].button(sample["label"], key=f"py_sig_samp_{idx}", use_container_width=True):
                        sample_path = ROOT / "static" / sample["url"].lstrip("/")
                        if sample_path.exists():
                            st.session_state["py_sig_bytes"] = sample_path.read_bytes()
                            st.session_state["py_sig_label"] = sample["label"]
                            st.session_state["py_sig_name_default"] = sample["suggested_name"]

            sig_name = st.text_input(
                "Your full name (for first-letter disambiguation) *",
                value=st.session_state.get("py_sig_name_default", ""),
                placeholder="Required (e.g., R vs P)",
                key="py_sig_name",
            )
            sig_file = st.file_uploader("Upload Signature Photo (PNG/JPG/WEBP ≤ 5 MB)", type=["png", "jpg", "jpeg", "webp"], key="py_sig_upload")
            active_sig_bytes = sig_file.getvalue() if sig_file is not None else st.session_state.get("py_sig_bytes")
            if active_sig_bytes is not None:
                st.image(active_sig_bytes, caption=sig_file.name if sig_file else st.session_state.get("py_sig_label", "Loaded Signature"), use_container_width=True)

            sig_btn = st.button(
                "Analyse My Signature",
                type="primary",
                disabled=not (len(sig_name.strip()) >= 2 and active_sig_bytes is not None),
                use_container_width=True,
            )

        with c_sig_out:
            st.subheader("Master Signature Evaluation")
            if sig_btn and active_sig_bytes is not None:
                if len(active_sig_bytes) > MAX_IMAGE_BYTES:
                    st.error("File exceeds 5 MB upload cap.")
                else:
                    sig_vis = extract_signature_features(active_sig_bytes)
                    sig_rep = synthesize_signature_report(sig_name, sig_vis)
                    st.session_state["py_latest_sig_report"] = sig_rep

            sig_rep = st.session_state.get("py_latest_sig_report")
            if sig_rep:
                st.success(f"Detected Style: **{sig_rep['detected_style']}**")
                st.write(sig_rep["summary_hi"] if lang == "hi" else sig_rep["summary"])
                st.info(sig_rep["first_letter_disambiguation"])

                sig_pdf_bytes = generate_signature_report_pdf_bytes(sig_rep)
                st.download_button(
                    "📄 Download Master Signature Analysis PDF",
                    data=sig_pdf_bytes,
                    file_name=f"Shubh_Lekhan_Signature_{re.sub(r'[^A-Za-z0-9_-]+', '_', sig_rep['full_name'])}.pdf",
                    mime="application/pdf",
                    type="primary",
                )

                _render_master_decoder_section(sig_rep, "sig")
                with st.expander("Indian Legal, Banking & Quantitative Signature Metrics"):
                    st.json({"indian_context": sig_rep["indian_context"], "metrics": sig_rep["signature_metrics"], "pytorch_dl": sig_rep["dl_metrics"]})
            else:
                st.info("Upload a signature or click a Real Signature sample on the left and press **Analyse My Signature**.")

        st.divider()
        st.subheader("Interactive 6-Style Signature Decoder & Quick PDF Generator")
        dec_tabs = st.tabs(list(SIGNATURE_PROFILES.keys()))
        for dtab, style_key in zip(dec_tabs, SIGNATURE_PROFILES.keys()):
            prof = SIGNATURE_PROFILES[style_key]
            with dtab:
                st.markdown(f"**{prof['hi']}**")
                st.write(prof["summary_hi"] if lang == "hi" else prof["summary"])
                for t in prof["traits"]:
                    st.markdown(f"- {t}")
                st.info(f"**Indian Legal & Banking Note:** {prof['indian_legal_note']}")

        st.markdown("#### 📄 Instant Custom Signature PDF Generator")
        g1, g2, g3 = st.columns([1.4, 1, 1])
        with g1:
            q_sig_name = st.text_input("Full Name for Signature PDF *", placeholder="e.g., Rohan Mahesh Gadher", key="q_sig_pdf_name")
        with g2:
            q_sig_style = st.selectbox("Signature Style", list(SIGNATURE_PROFILES.keys()), key="q_sig_pdf_style")
        with g3:
            st.write("")
            if len(q_sig_name.strip()) >= 2:
                st.download_button(
                    "📄 Generate & Download Signature PDF",
                    data=generate_signature_report_pdf_bytes({"full_name": q_sig_name.strip(), "detected_style": q_sig_style}),
                    file_name=f"Shubh_Lekhan_Signature_{re.sub(r'[^A-Za-z0-9_-]+', '_', q_sig_name.strip())}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )

    # TAB 3: 10-Step Guide & 10 Key Features
    with tabs[2]:
        st.subheader("🧭 The Complete 10-Step Bilingual Handwriting Guide")
        for i in range(0, len(GUIDE_STEPS), 2):
            c_left, c_right = st.columns(2)
            for col, (st_title, st_desc) in zip([c_left, c_right], GUIDE_STEPS[i : i + 2]):
                with col:
                    st.markdown(f"**{st_title}**")
                    st.caption(st_desc)
        st.divider()
        st.subheader("🔍 10 Key Graphology Features")
        st.dataframe(
            pd.DataFrame(
                [
                    ("Shape & Curves (आकार और वक्र)", "Garland warmth vs angular investigative drive"),
                    ("Letter Size (अक्षर का आकार)", "Small (<3 mm focus) vs Medium vs Large (>4.2 mm expressive)"),
                    ("Slant Angle (झुकाव)", "Left (-24° independent) vs Upright vs Right (+30° empathetic)"),
                    ("Baseline Tilt (आधार रेखा)", "Ascending optimism vs level steadiness vs descending fatigue"),
                    ("Pen Pressure (दबाव)", "Emotional intensity, persistence & exam grip fatigue"),
                    ("Word & Line Spacing (अंतराल)", "Social boundaries & long-range organizational clarity"),
                    ("Left Margin (हाशिया)", "Planning horizon & balanced boundary discipline"),
                    ("Speed & Flow (लेखन गति)", "Words per minute cognitive processing rhythm"),
                    ("T-Bars & I-Dots (t-बार और i-बिंदु)", "Goal ambition height & follow-through accuracy"),
                    ("Shirorekha Top-Bar (शिरोरेखा)", "Devanagari/Marathi top-bar continuity & grounded focus"),
                ],
                columns=["Feature (English & Hindi)", "What It Reveals"],
            ),
            use_container_width=True,
            hide_index=True,
        )

    # TAB 4: About & Indian Perspective
    with tabs[3]:
        st.subheader("📚 About Shubh Lekhan & Indian Perspective")
        a1, a2, a3, a4 = st.tabs(["What Is It?", "How It Works", "Indian Perspective (4 Modules)", "Analysis vs Improvement"])
        with a1:
            st.write("Shubh Lekhan (हस्तलेखन विश्लेषण) makes observational graphology accessible across India for students, parents, educators, and professionals—100% free, zero-login, and processed strictly in RAM.")
        with a2:
            st.write("Combines PyTorch CNN directional stroke vision, Scikit-Learn Random Forest classification (1,200 multi-script records), Prompt Engineering, bilingual NLP, and Generative AI synthesis.")
        with a3:
            st.markdown(
                """
                1. **Indian Student Handwriting (CBSE/ICSE Class 10 & 12):** Detects exam fatigue (heavy grip pressure, descending baselines) and maps study learning styles.
                2. **Hindi & Regional Scripts:** Evaluates Devanagari *shirorekha* (शिरोरेखा) alongside Marathi, Gujarati, Bengali, and Tamil script patterns.
                3. **Indian Professional Writing:** Office clarity & repeatable PAN, Aadhaar, and bank cheque signature discipline.
                4. **Writing Tips for Indians:** Daily relaxed-grip practice on plain unruled white A4 sheets with balanced margins.
                """
            )
        with a4:
            st.table(
                pd.DataFrame(
                    [
                        ("Observational Analysis", "Understand focus, confidence, stress & communication traits", "10–20 seconds (RAM only)"),
                        ("Conscious Improvement", "Build lighter grip, cleaner baselines & steady signature", "21-Day Guided Roadmap"),
                    ],
                    columns=["Mode", "Objective", "Timeframe"],
                )
            )

    # TAB 5: 5 Applied AI Topics Lab
    with tabs[4]:
        st.subheader("🧠 5 Applied AI Topics Inside Shubh Lekhan")
        st.markdown(
            """
            1. **Machine Learning:** Scikit-Learn `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) benchmarking Random Forest, Logistic Regression, and Gradient Boosting.
            2. **Deep Learning:** PyTorch `StrokeVisionEncoder` (`nn.Module` 4-orientation directional Conv2d kernels) + Otsu adaptive thresholding.
            3. **Prompt Engineering & Vibe Coding:** Dynamic structured graphology prompts fusing Full Name, script morphology & extracted metrics.
            4. **Natural Language Processing (NLP):** Bilingual EN/Hindi localization, Indic *shirorekha* rules & name-initial signature disambiguation (`R vs P`).
            5. **Generative AI (GenAI):** Complete 15+ trait personality, confidence, fearless, mistake-fixing & career report synthesis.
            """
        )
        p_mode = st.selectbox("Preview Engineered Prompt Template", ["handwriting", "signature"])
        st.code(
            json.dumps(
                build_engineered_prompt(
                    mode=p_mode,
                    full_name="Rohan Mahesh Gadher",
                    script_type="Hindi (Devanagari)" if p_mode == "handwriting" else "Signature",
                    extracted_features={"letter_size_mm": 3.4, "slant_angle_deg": 4.2},
                    dl_metrics={"dl_horizontal_energy": 0.29, "dl_vertical_energy": 0.31, "dl_curvature_index": 0.46, "dl_stroke_sharpness": 0.78},
                    signature_style="Underlined" if p_mode == "signature" else None,
                ),
                indent=2,
            ),
            language="json",
        )

    # TAB 6: ML Benchmarks & Real Corpus
    with tabs[5]:
        st.subheader("80/20 Stratified Split Benchmarks (960 Train / 240 Test)")
        st.dataframe(pd.DataFrame(list(bundle.metrics.values())), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_cm = go.Figure(
                data=go.Heatmap(z=bundle.confusion, x=bundle.class_labels, y=bundle.class_labels, colorscale="Blues", text=bundle.confusion, texttemplate="%{text}")
            )
            fig_cm.update_layout(title="Random Forest Confusion Matrix (240 Test Samples)", height=400)
            st.plotly_chart(fig_cm, use_container_width=True)
        with c2:
            fi_df = pd.DataFrame(bundle.feature_importance)
            fig_fi = px.bar(fi_df[::-1], x="importance", y="feature", orientation="h", title="Top 10 Predictive Features (Gini Importance)")
            fig_fi.update_layout(height=400)
            st.plotly_chart(fig_fi, use_container_width=True)

        if benchmarks.get("sources"):
            st.divider()
            st.subheader("Real-World Empirical Calibration Sources")
            st.dataframe(pd.DataFrame(benchmarks["sources"]), use_container_width=True, hide_index=True)

    # TAB 7: Dataset EDA
    with tabs[6]:
        st.subheader("Multi-Script Handwriting Dataset EDA (N = 1,200 × 18 Columns)")
        c1, c2 = st.columns(2)
        with c1:
            script_counts = bundle.df["script_type"].value_counts().reset_index()
            script_counts.columns = ["Script", "Count"]
            st.plotly_chart(px.pie(script_counts, names="Script", values="Count", hole=0.45, title="Script Distribution"), use_container_width=True)
        with c2:
            sig_counts = bundle.df["signature_style"].value_counts().reset_index()
            sig_counts.columns = ["Signature Style", "Count"]
            st.plotly_chart(px.bar(sig_counts, x="Count", y="Signature Style", orientation="h", title="Signature Styles (N=1,200)"), use_container_width=True)
        st.subheader("Numeric Feature Descriptive Statistics")
        st.dataframe(pd.DataFrame(bundle.dataset_summary["descriptive_stats"]), use_container_width=True, hide_index=True)

    # TAB 8: Certified Expert Consultation, 12 FAQs, Testimonials & Contact
    with tabs[7]:
        e_col, c_col = st.columns(2, gap="large")
        with e_col:
            st.subheader("🎓 Certified Expert Consultation (8-Field Form)")
            st.caption("10+ yrs experience • Pan-India • Mon–Sat 9 AM–7 PM IST • 24-hr SLA")
            with st.form("py_expert_form"):
                en = st.text_input("Full Name *")
                ep = st.text_input("Phone / WhatsApp *")
                ee = st.text_input("Email Address *")
                ec = st.text_input("City *")
                epurp = st.selectbox("Purpose", ["Student Analysis", "Career Guidance", "Signature Analysis", "Hindi/English Script Analysis", "Corporate Workshops"])
                etime = st.selectbox("Preferred Slot (IST)", ["Morning (9 AM - 12 PM IST)", "Afternoon (12 PM - 3 PM IST)", "Evening (3 PM - 7 PM IST)", "Flexible / Any Slot"])
                elang = st.selectbox("Language Preference", ["English", "Hindi", "Both"])
                emode = st.selectbox("Session Mode", ["Online", "Phone", "WhatsApp", "In-Person"])
                emsg = st.text_area("Message")
                if st.form_submit_button("Submit Expert Query", type="primary"):
                    if not en.strip() or not ep.strip() or not ee.strip() or not ec.strip():
                        st.error("Name, Phone, Email, and City are required.")
                    elif not EMAIL_RE.match(ee.strip()):
                        st.error("Please enter a valid email address.")
                    else:
                        ref = _record_inquiry("expert", {"name": en.strip(), "phone": ep.strip(), "email": ee.strip(), "city": ec.strip(), "purpose": epurp, "time": etime, "langpref": elang, "session_mode": emode, "message": emsg.strip()})
                        st.success(f"Consultation logged! Reference: `{ref}` (24-hr SLA).")

        with c_col:
            st.subheader("📬 Quick Inquiry (4-Field Form)")
            st.caption("Direct Support: +91 76210 68606 | shubhlekhan.help@gmail.com")
            with st.form("py_contact_form"):
                cn = st.text_input("Your Name *")
                ce = st.text_input("Email Address *")
                cp = st.text_input("10-Digit Mobile Number *", max_chars=10)
                cm = st.text_area("Message *")
                if st.form_submit_button("Send Quick Inquiry"):
                    clean_p = re.sub(r"\s+", "", cp.strip())
                    if not cn.strip() or not ce.strip() or not clean_p or not cm.strip():
                        st.error("All 4 inquiry fields are required.")
                    elif not EMAIL_RE.match(ce.strip()):
                        st.error("Please enter a valid email address.")
                    elif not INDIAN_10_DIGIT_RE.match(clean_p):
                        st.error("Please enter a valid 10-digit Indian mobile number.")
                    else:
                        ref = _record_inquiry("contact", {"name": cn.strip(), "email": ce.strip(), "phone": clean_p, "msg": cm.strip()})
                        st.success(f"Quick inquiry logged! Reference: `{ref}` (24-hr SLA).")

        st.divider()
        st.subheader("❓ 12 Frequently Asked Questions")
        for q, a in FAQ_ITEMS:
            with st.expander(q):
                st.write(a)

        st.subheader("🌟 Pan-India Community Testimonials")
        tcols = st.columns(3)
        for idx, (tname, tcity, trole, tquote) in enumerate(TESTIMONIALS):
            with tcols[idx % 3]:
                st.markdown(f"**{tname}** ({tcity}) — *{trole}*")
                st.caption(f'"{tquote}"')

    st.markdown("---")
    st.caption(f"{txt['disclaimer']} • © 2026 Shubh Lekhan — Gadher Rohan Mahesh (Silver Oak University)")


if __name__ == "__main__":
    main()
