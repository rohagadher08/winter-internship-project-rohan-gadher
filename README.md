# Shubh Lekhan (हस्तलेखन विश्लेषण) — AI Handwriting & Signature Analysis Platform

An India-focused, zero-login, privacy-first AI Handwriting & Signature Analysis platform and 100% Python Streamlit application aligned with the **Shubh Lekhan Software Requirements Specification (SRS v2.2)** and built by **Gadher Rohan Mahesh** (Silver Oak University — SOCET, CSRBOX Winter Internship).

## Live Links
- **All-Python Streamlit App:** https://rohagadher08-winter-internship-project-rohan-gadher-app-jqsfy7.streamlit.app/
- **GitHub Pages UI:** https://rohagadher08.github.io/winter-internship-project-rohan-gadher/
- **GitHub Repository:** https://github.com/rohagadher08/winter-internship-project-rohan-gadher

## Applied AI & Curriculum Topics
All five core curriculum topics are implemented end-to-end:
1. **Machine Learning (ML)**: Scikit-Learn `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) benchmarking **Random Forest** (`n_estimators=200, max_depth=12`), **Logistic Regression**, and **Gradient Boosting** on an 80/20 stratified split of 1,200 multi-script handwriting records.
2. **Deep Learning (DL)**: In-memory **PyTorch** `StrokeVisionEncoder` (`nn.Module` 4-orientation directional stroke convolutions) + Otsu adaptive thresholding and quality diagnostics.
3. **Prompt Engineering & Vibe Coding**: Dynamic structured graphology prompts combining user full name, script rules, CV/DL metrics, and Indian educational/legal context inside a responsive Light/Dark bilingual UI.
4. **Natural Language Processing (NLP)**: Bilingual English / Hindi (`हिं`) interface translation, Indic script morphology (Devanagari *shirorekha*, Marathi, Gujarati, Bengali, Tamil), and name-initial signature disambiguation (`R vs P`).
5. **Generative AI (GenAI)**: Master Graphology Decoder producing **Confidence Level (`/100`)**, **Fearless Index (`/100`)**, 15+ trait evaluations, observed mistakes, a **21-day step-by-step correction roadmap**, Do's & Don'ts, and **structured multi-page Master PDF reports** for both handwriting and signatures (`0 MB` image storage).

## Real-World Benchmark Calibration
Empirical baselines (`data/real_world_benchmarks.json`) extracted via Pillow + PyTorch across **273 real human scans**:
- **IAM Handwritten Forms Database** (`Teklia/IAM-line`) — 150 real multi-line English sheets
- **Devanagari Handwritten Character Dataset** (`Yash141414/Devanagari-Characters-Image`) — real Devanagari glyphs
- **CEDAR + BHSig260 Offline Signatures** (`rakshitdabral/Signature-Verification-Dataset`) — 80 real English, Hindi & Bengali signers
- **Document Signatures Corpus** (`Francesco/signatures-xc8up`) — 40 real scanned document signatures

## Project Structure
- `app.py` — Complete 100% Python **Streamlit** application (all 8 interactive modules + PDF downloads + EDA)
- `server.py` — Starlette + Uvicorn REST API and web server
- `static/` — Responsive HTML5/CSS3/JS bilingual (`EN / हिं`) web UI, `/resources/Guide.pdf`, `/resources/FAQ.pdf`, and curated real-world PNG samples (`static/samples/`)
- `src/dl_vision.py` — In-memory Pillow/NumPy + PyTorch CNN feature extractor
- `src/ml_pipeline.py` — Scikit-Learn training, evaluation & prediction pipeline
- `src/nlp_genai_engine.py` — Prompt Engineering, NLP, GenAI Master Decoder, Confidence/Fearless scoring & real-world percentiles
- `src/generate_pdfs.py` — ReportLab generator for `Guide.pdf`, `FAQ.pdf`, Handwriting Master PDFs & Signature Master PDFs
- `src/dataset_generator.py` — Generates `data/shubh_lekhan_handwriting_dataset.csv` (`1,200 rows × 18 columns`)
- `scripts/ingest_real_datasets.py` — Ingests real-world IAM, Devanagari & CEDAR/BHSig260 benchmark samples
- `tests/` — Automated pytest verification suite

GitHub Pages UI ( Verified ): https://rohagadher08.github.io/winter-internship-project-rohan-gadher/

Streamlit Community Cloud App ( Updated & Live ): https://rohagadher08-winter-internship-project-rohan-gadher-app-jqsfy7.streamlit.app/


## Running Locally

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Start the 100% Python Streamlit App
```powershell
streamlit run app.py
```

### 3. Start the Starlette Web Platform
```powershell
python -m uvicorn server:app --host 127.0.0.1 --port 8005
```

### 4. Run Automated Tests
```powershell
python -m pytest -v
```

> **Educational Notice:** All content is for educational purposes. Not a medical, legal, or psychological diagnosis service.
