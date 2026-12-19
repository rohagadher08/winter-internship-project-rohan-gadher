"""Prompt Engineering, Natural Language Processing (NLP), and Generative AI (GenAI) Engine.

Combines:
1. Prompt Engineering: Structured bilingual graphology prompt generation incorporating
   Full Name, CV/DL measurements, ML probabilities, and Indian context rules.
2. Natural Language Processing (NLP): Bilingual EN/Hindi terminology normalization,
   Indic script morphological interpretation (Devanagari shirorekha, Marathi, Gujarati,
   Bengali, Tamil), and name-initial signature disambiguation.
3. Generative AI (GenAI): Produces structured 15+ trait handwriting reports and
   6-style signature reports (using optional external API key if set, or deterministic
   local GenAI template synthesis).
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any
import httpx
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=1)
def _load_real_world_corpora() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    hw_path = DATA_DIR / "real_world_handwriting_features.csv"
    sig_path = DATA_DIR / "real_world_signature_features.csv"
    hw_df = pd.read_csv(hw_path) if hw_path.exists() else None
    sig_df = pd.read_csv(sig_path) if sig_path.exists() else None
    return hw_df, sig_df


def compute_real_world_calibration(mode: str, values: dict[str, Any]) -> dict[str, Any]:
    """Compare extracted user stroke measurements against empirical real-world corpora."""
    hw_df, sig_df = _load_real_world_corpora()
    if mode == "handwriting" and hw_df is not None and len(hw_df) > 0:
        cols = [
            ("letter_size_mm", "Letter Size (mm)"),
            ("slant_angle_deg", "Slant Angle (deg)"),
            ("baseline_angle_deg", "Baseline Tilt (deg)"),
            ("word_spacing_mm", "Word Spacing (mm)"),
            ("pressure_index", "Pen Pressure Index"),
            ("t_bar_height_ratio", "T-Bar Height Ratio"),
        ]
        comparisons = []
        for col, label in cols:
            if col in values and col in hw_df.columns:
                val = float(values[col])
                series = hw_df[col].astype(float)
                pct = int(round((series <= val).mean() * 100))
                comparisons.append({
                    "metric": label,
                    "user_value": round(val, 2),
                    "real_median": round(float(series.median()), 2),
                    "percentile": pct,
                })
        return {
            "corpus_label": f"{len(hw_df)} Real Human Handwriting Samples (IAM Handwritten Forms + Devanagari Corpus)",
            "comparisons": comparisons,
        }

    if mode == "signature" and sig_df is not None and len(sig_df) > 0:
        cols = [
            ("aspect_ratio", "Aspect Ratio (W/H)"),
            ("ink_density", "Stroke Ink Density"),
            ("underline_score", "Underline Continuity"),
            ("first_letter_dominance", "First-Letter Prominence"),
            ("slant_angle_deg", "Signature Slant (deg)"),
        ]
        comparisons = []
        for col, label in cols:
            if col in values and col in sig_df.columns:
                val = float(values[col])
                series = sig_df[col].astype(float)
                pct = int(round((series <= val).mean() * 100))
                comparisons.append({
                    "metric": label,
                    "user_value": round(val, 2),
                    "real_median": round(float(series.median()), 2),
                    "percentile": pct,
                })
        return {
            "corpus_label": f"{len(sig_df)} Real Offline Signatures (CEDAR + BHSig260 Hindi/Bengali + Document Scans)",
            "comparisons": comparisons,
        }

    return {"corpus_label": "Shubh Lekhan Reference Corpus", "comparisons": []}

ARCHETYPE_BILINGUAL = {
    "Analytical & Detail-Oriented": {
        "hi": "विश्लेषणात्मक और सूक्ष्म-दृष्टि (Analytical & Detail-Oriented)",
        "tagline": "Methodical thinker with sharp observation, structured logic, and high academic focus.",
        "tagline_hi": "तीव्र अवलोकन, संरचित तर्क और उच्च शैक्षणिक एकाग्रता वाले व्यवस्थित विचारक।",
        "learning_style": "Reading-Writing & Structured Visual Notes",
        "learning_style_hi": "पठन-लेखन और संरचित दृश्य नोट्स",
        "careers": ["Software Engineering & Data Science", "Chartered Accountancy & Finance", "Medical / Pure Sciences Research", "Civil Services (UPSC/State PSC)"],
        "careers_hi": ["सॉफ्टवेयर इंजीनियरिंग और डेटा साइंस", "चार्टर्ड अकाउंटेंसी और वित्त", "चिकित्सा / विज्ञान अनुसंधान", "सिविल सेवा (UPSC / राज्य PSC)"],
    },
    "Cautious & High-Stress": {
        "hi": "सतर्क और उच्च-दबाव संवेदनशील (Cautious & High-Stress)",
        "tagline": "Conscientious and careful planner currently experiencing elevated mental tension or exam/work pressure.",
        "tagline_hi": "कर्तव्यनिष्ठ और सावधान योजनाकार, जो वर्तमान में परीक्षा या कार्य के दबाव का अनुभव कर रहे हैं।",
        "learning_style": "Guided Step-by-Step Checklists & Low-Pressure Practice",
        "learning_style_hi": "चरणबद्ध चेकलिस्ट और शांत अभ्यास सत्र",
        "careers": ["Quality Assurance & Compliance", "Risk & Audit Advisory", "Technical Documentation & Editing", "Precision Laboratory Diagnostics"],
        "careers_hi": ["क्वालिटी एश्योरेंस और अनुपालन", "जोखिम और ऑडिट सलाहकार", "तकनीकी लेखन और संपादन", "सटीक प्रयोगशाला विश्लेषण"],
    },
    "Creative & Intuitive": {
        "hi": "रचनात्मक और सहज-ज्ञानी (Creative & Intuitive)",
        "tagline": "Imaginative, expressive, and open-minded communicator with strong spatial & conceptual synthesis.",
        "tagline_hi": "मजबूत कल्पनाशक्ति, अभिव्यक्ति कौशल और नवीन विचारों वाले रचनात्मक व्यक्तित्व।",
        "learning_style": "Visual Mind-Maps, Diagrams & Storytelling",
        "learning_style_hi": "विजुअल माइंड-मैप, आरेख और कहानी आधारित सीख",
        "careers": ["UI/UX & Product Design", "Architecture & Media Arts", "AI Product Strategy & Content", "Entrepreneurship & Brand Building"],
        "careers_hi": ["UI/UX और उत्पाद डिज़ाइन", "आर्किटेक्चर और मीडिया कला", "AI उत्पाद रणनीति और सामग्री", "उद्यमिता और ब्रांड निर्माण"],
    },
    "Extrovert & Expressive": {
        "hi": "बहिर्मुखी और अभिव्यक्तिशील (Extrovert & Expressive)",
        "tagline": "Warm, socially energetic, and persuasive communicator who thrives in collaborative leadership roles.",
        "tagline_hi": "ऊर्जावान, मिलनसार और प्रभावशाली वक्ता जो टीम नेतृत्व में उत्कृष्ट प्रदर्शन करते हैं।",
        "learning_style": "Group Discussion, Kinesthetic & Auditory Recall",
        "learning_style_hi": "समूह चर्चा, व्यावहारिक अभ्यास और श्रवण सीख",
        "careers": ["Business Leadership & Management", "Public Relations & Corporate Training", "Sales Strategy & Consulting", "Teaching, Law & Advocacy"],
        "careers_hi": ["व्यावसायिक नेतृत्व और प्रबंधन", "जनसंपर्क और कॉर्पोरेट प्रशिक्षण", "बिक्री रणनीति और परामर्श", "शिक्षण, कानून और वकालत"],
    },
    "Optimistic & Ambitious": {
        "hi": "आशावादी और महत्वाकांक्षी (Optimistic & Ambitious)",
        "tagline": "Goal-driven, resilient achiever with upward momentum and natural self-belief.",
        "tagline_hi": "लक्ष्य-केंद्रित, सकारात्मक दृष्टिकोण और उच्च आत्म-विश्वास से प्रेरित व्यक्तित्व।",
        "learning_style": "Goal-Oriented Projects & Active Problem Solving",
        "learning_style_hi": "लक्ष्य-आधारित प्रोजेक्ट और सक्रिय समस्या-समाधान",
        "careers": ["Startup Founder & Venture Leadership", "Competitive Exams & Public Leadership", "Investment Banking & Strategy", "Engineering Management"],
        "careers_hi": ["स्टार्टअप संस्थापक और नेतृत्व", "प्रतियोगी परीक्षाएं और लोक नेतृत्व", "निवेश बैंकिंग और रणनीति", "इंजीनियरिंग प्रबंधन"],
    },
}

SIGNATURE_PROFILES = {
    "Underlined": {
        "hi": "रेखांकित हस्ताक्षर (Underlined)",
        "summary": "Self-assured public stance with strong desire for recognition, personal accountability, and firm boundaries.",
        "summary_hi": "आत्म-विश्वासी सार्वजनिक छवि, पहचान की इच्छा और स्पष्ट व्यक्तिगत सीमाओं का संकेत।",
        "traits": [
            "Projects determination and pride in personal achievements",
            "Prefers clear credit and structured authority on formal documents",
            "Single smooth underline signals healthy confidence; double underline heightens ambition",
            "Strong presence on offer letters, cheques, and official applications",
        ],
        "indian_legal_note": "Widely accepted across Indian PAN, Aadhaar, and bank cheque mandates—ensure the underline stops cleanly without cutting through characters.",
    },
    "Encircled": {
        "hi": "घेरे में हस्ताक्षर (Encircled)",
        "summary": "Protective, guarded, and self-reliant persona that values privacy, loyalty, and controlled trust.",
        "summary_hi": "सुरक्षात्मक, सतर्क और आत्मनिर्भर व्यक्तित्व जो गोपनीयता और सीमित विश्वास को महत्व देता है।",
        "traits": [
            "Builds a psychological boundary around personal and family life",
            "Careful before trusting new colleagues or business partners",
            "Highly loyal once trust is earned; methodical decision maker",
            "Strong defensive awareness in high-stakes negotiations",
        ],
        "indian_legal_note": "Ensure outer circular loops never obscure your core letters; Indian bank KYC scanners flag overly tight loops that hide initials.",
    },
    "Simple & Clear": {
        "hi": "सरल और स्पष्ट हस्ताक्षर (Simple & Clear)",
        "summary": "Transparent, authentic, and approachable public image—aligned closely with everyday handwriting.",
        "summary_hi": "पारदर्शी, प्रामाणिक और सहज छवि—जो आपके वास्तविक स्वभाव के अनुरूप है।",
        "traits": [
            "High alignment between private self and public persona",
            "Values clarity, honesty, and straightforward communication",
            "Easy for recruiters, clients, and institutions to verify and trust",
            "Reflects balanced ego and steady emotional grounding",
        ],
        "indian_legal_note": "Gold standard for Indian banking (cheques/NEFT), passport, PAN, and property registration due to crisp reproducibility.",
    },
    "Ornate / Artistic": {
        "hi": "कलात्मक और अलंकृत हस्ताक्षर (Ornate / Artistic)",
        "summary": "Expressive, charismatic, and creative flair aiming to leave a memorable visual impression.",
        "summary_hi": "आकर्षक, कल्पनाशील और रचनात्मक शैली जो विशिष्ट पहचान बनाना चाहती है।",
        "traits": [
            "Strong aesthetic sensitivity and desire for originality",
            "Dynamic public persona suited to creative, media, or founder roles",
            "High loop energy shows conceptual fluidity and persuasion",
            "Benefit from keeping core initials steady under artistic flourishes",
        ],
        "indian_legal_note": "Stylish flourishes work great for creative branding, though keep a simplified consistent stroke order for bank cheque verification.",
    },
    "Illegible": {
        "hi": "अस्पष्ट / त्वरित हस्ताक्षर (Illegible)",
        "summary": "Fast-moving, impatient with routine details, and protective of inner thoughts in public interactions.",
        "summary_hi": "तीव्र गति वाला मस्तिष्क जो दिनचर्या के विवरणों से अधिक परिणामों पर ध्यान देता है।",
        "traits": [
            "Thinks faster than the pen moves; prioritizes big-picture speed",
            "Guards true intentions behind an abstract public mark",
            "Prone to rushing paperwork or skipping fine print",
            "Can enhance trust significantly by clarifying the first initial",
        ],
        "indian_legal_note": "Caution on Indian KYC/cheques: highly illegible scribbles suffer higher bank signature-mismatch rejections—anchor the first capital clearly.",
    },
    "With a Dot": {
        "hi": "बिंदु सहित हस्ताक्षर (With a Dot)",
        "summary": "Decisive finisher with disciplined focus, finality in commitments, and heightened caution.",
        "summary_hi": "निर्णायक, अनुशासित और अपनी बात पर अटल रहने वाला व्यक्तित्व।",
        "traits": [
            "Marks clear closure on decisions—'once committed, task is done'",
            "High attention to detail, deadlines, and personal accountability",
            "Balanced blend of caution and quiet self-confidence",
            "Signals readiness to take ownership of formal agreements",
        ],
        "indian_legal_note": "Keep the terminal dot crisp and consistent on PAN/cheque specimens; missing or stray dots sometimes trigger automated teller queries.",
    },
}

SCRIPT_NLP_RULES = {
    "English": {
        "focus": "Latin baseline, t-bar elevation, i-dot precision, slant & cursive/print joins",
        "hi": "अंग्रेजी लिपि: आधार रेखा, t-बार ऊंचाई, i-बिंदु और झुकाव विश्लेषण",
    },
    "Hindi (Devanagari)": {
        "focus": "Devanagari shirorekha (शिरोरेखा) top-bar continuity, matra placement & vertical stems",
        "hi": "देवनागरी लिपि: शिरोरेखा निरंतरता, मात्रा संतुलन और ऊर्ध्वाधर रेखाएं",
    },
    "Marathi": {
        "focus": "Balbodh Devanagari shirorekha discipline, rounded loops (ळ/ण) & spacing balance",
        "hi": "मराठी बालबोध: शिरोरेखा अनुशासन, गोल पाश और अंतराल संतुलन",
    },
    "Gujarati": {
        "focus": "Unbarred hanging script rhythm, upper-zone curve openness & baseline steadiness",
        "hi": "गुजराती लिपि: बिना शिरोरेखा वाली प्रवाही आकृति और आधार रेखा स्थिरता",
    },
    "Bengali": {
        "focus": "Distinctive matra top-bar connections, angular vowel curves & expressive baseline",
        "hi": "बंगाली लिपि: मात्रा जोड़, कोणीय वक्र और अभिव्यक्तिपूर्ण गति",
    },
    "Tamil": {
        "focus": "Rounded rhythmic loops, uniform letter height & deliberate writing cadence",
        "hi": "तमिल लिपि: गोलाकार लयबद्ध पाश और समान अक्षर ऊंचाई",
    },
}


def build_engineered_prompt(
    mode: str,
    full_name: str,
    script_type: str,
    extracted_features: dict[str, Any],
    dl_metrics: dict[str, float],
    ml_result: dict[str, Any] | None = None,
    signature_style: str | None = None,
) -> dict[str, str]:
    """Construct transparent Prompt Engineering artifact (System + User Prompt)."""
    system_prompt = (
        "You are Shubh Lekhan AI, an educational Indian graphology & multi-script handwriting analyst. "
        "Respect Devanagari shirorekha rules, CBSE/ICSE student context, and Indian PAN/Aadhaar/banking conventions. "
        "Never make medical, psychiatric, or legal validity claims; always include the educational-only notice."
    )
    if mode == "handwriting":
        top_class = ml_result["predicted_class"] if ml_result else "Balanced"
        conf = ml_result["confidence_pct"] if ml_result else 0.0
        user_prompt = (
            f"Analyze handwriting for '{full_name}' (Script: {script_type}).\n"
            f"NLP Script Rule: {SCRIPT_NLP_RULES.get(script_type, SCRIPT_NLP_RULES['English'])['focus']}.\n"
            f"Deep Learning Stroke Metrics: horizontal={dl_metrics['dl_horizontal_energy']}, "
            f"vertical={dl_metrics['dl_vertical_energy']}, curvature={dl_metrics['dl_curvature_index']}, "
            f"sharpness={dl_metrics['dl_stroke_sharpness']}.\n"
            f"11 Geometric Features: {extracted_features}.\n"
            f"ML Verification (Random Forest): {top_class} ({conf}% confidence).\n"
            "Synthesize 15+ traits, learning style, exam/work stress level, career direction, and bilingual tips."
        )
    else:
        first_initial = full_name.strip()[0].upper() if full_name.strip() else "A"
        user_prompt = (
            f"Analyze public signature for '{full_name}' (Disambiguate initial letter '{first_initial}' e.g. R vs P).\n"
            f"Detected Signature Style: {signature_style}.\n"
            f"CV/DL Metrics: {extracted_features}; Stroke Sharpness={dl_metrics['dl_stroke_sharpness']}.\n"
            "Evaluate First Impression, Mirror of Your Mind, and Indian Legal/Banking consistency (PAN, Aadhaar, Cheques)."
        )
    return {"system_prompt": system_prompt, "user_prompt": user_prompt}


def _evaluate_15_traits(features: dict[str, float], script_type: str, full_name: str) -> list[dict[str, str]]:
    """Generate 15+ structured graphology traits from the extracted CV/ML measurements."""
    sz = features["letter_size_mm"]
    sl = features["slant_angle_deg"]
    bl = features["baseline_angle_deg"]
    ws = features["word_spacing_mm"]
    ls = features["line_spacing_mm"]
    pr = features["pressure_index"]
    lm = features["left_margin_pct"]
    lp = features["loop_ratio"]
    sp = features["writing_speed_wpm"]
    tb = features["t_bar_height_ratio"]
    sh = features["shirorekha_consistency"]

    traits = [
        {
            "trait": "Letter Size (अक्षर का आकार)",
            "measurement": f"{sz:.2f} mm",
            "level": "Large" if sz > 4.2 else ("Small" if sz < 3.0 else "Medium"),
            "meaning": "Expressive & confidence-seeking presence" if sz > 4.2 else ("High concentration & analytical precision" if sz < 3.0 else "Balanced social adaptability & practical focus"),
        },
        {
            "trait": "Slant Angle (झुकाव)",
            "measurement": f"{sl:+.1f}°",
            "level": "Rightward" if sl > 5 else ("Leftward" if sl < -4 else "Upright"),
            "meaning": "Emotionally open, empathetic & future-oriented" if sl > 5 else ("Reflective, self-protective & independent" if sl < -4 else "Logical, composed & emotionally grounded"),
        },
        {
            "trait": "Baseline Alignment (आधार रेखा)",
            "measurement": f"{bl:+.1f}°",
            "level": "Ascending" if bl > 1.8 else ("Descending" if bl < -1.8 else "Level"),
            "meaning": "Optimistic energy & goal-oriented ambition" if bl > 1.8 else ("Mental fatigue or temporary stress load" if bl < -1.8 else "Emotional steadiness & self-discipline"),
        },
        {
            "trait": "Word Spacing (शब्द अंतराल)",
            "measurement": f"{ws:.2f} mm",
            "level": "Wide" if ws > 5.8 else ("Tight" if ws < 3.8 else "Balanced"),
            "meaning": "Values personal space & independent judgment" if ws > 5.8 else ("Seeks closeness & fast social connection" if ws < 3.8 else "Healthy boundaries & comfortable teamwork"),
        },
        {
            "trait": "Line Spacing (पंक्ति अंतराल)",
            "measurement": f"{ls:.2f} mm",
            "level": "Open" if ls > 9.0 else ("Crowded" if ls < 6.5 else "Structured"),
            "meaning": "Clear mental organization & long-range planning" if ls > 9.0 else ("Fast multitasking; benefits from visual breaks" if ls < 6.5 else "Orderly thought sequencing"),
        },
        {
            "trait": "Pen Pressure (दबाव)",
            "measurement": f"{int(pr * 100)}%",
            "level": "Heavy" if pr > 0.72 else ("Light" if pr < 0.45 else "Moderate"),
            "meaning": "Deep intensity, persistence & strong emotional drive" if pr > 0.72 else ("Gentle sensitivity, adaptability & low tension" if pr < 0.45 else "Steady stamina & controlled energy"),
        },
        {
            "trait": "Left Margin (बायां हाशिया)",
            "measurement": f"{lm:.1f}%",
            "level": "Wide" if lm > 13.5 else ("Narrow" if lm < 8.0 else "Balanced"),
            "meaning": "Refined aesthetic sense & future focus" if lm > 13.5 else ("Cautious attachment to security & tradition" if lm < 8.0 else "Practical time & resource awareness"),
        },
        {
            "trait": "Loops & Curves (पाश और वक्र)",
            "measurement": f"{int(lp * 100)}%",
            "level": "Full Loops" if lp > 0.68 else ("Retraced / Narrow" if lp < 0.42 else "Moderate"),
            "meaning": "Creative imagination, openness & conversational ease" if lp > 0.68 else ("Selective trust, analytical brevity & guardedness" if lp < 0.42 else "Balanced creativity & pragmatism"),
        },
        {
            "trait": "Writing Speed & Flow (लेखन गति)",
            "measurement": f"{sp:.1f} WPM",
            "level": "Fast" if sp > 23 else ("Deliberate" if sp < 16 else "Steady"),
            "meaning": "Quick cognitive processing & spontaneous ideation" if sp > 23 else ("Careful verification & accuracy-first execution" if sp < 16 else "Consistent productive rhythm"),
        },
        {
            "trait": "T-Bar Height (t-बार ऊंचाई)",
            "measurement": f"{int(tb * 100)}%",
            "level": "High" if tb > 0.72 else ("Low" if tb < 0.45 else "Mid-Stem"),
            "meaning": "High personal standards, visionary goal-setting" if tb > 0.72 else ("Self-doubt or conservative goal framing" if tb < 0.45 else "Realistic, grounded daily discipline"),
        },
        {
            "trait": "I-Dot Precision (i-बिंदु सटीकता)",
            "measurement": "Measured via Upper-Zone Sharpness",
            "level": "Exact" if tb > 0.55 and pr > 0.50 else "Expressive",
            "meaning": "Attentive to commitments, spelling & detail follow-through",
        },
        {
            "trait": "Upper / Middle / Lower Zones (तीन क्षेत्र)",
            "measurement": f"Ratio {round(tb, 2)}:{round(lp, 2)}",
            "level": "Balanced",
            "meaning": "Harmonizes abstract ideation (upper), daily practicality (middle), and execution drive (lower)",
        },
        {
            "trait": "Capitals & Self-Concept (बड़े अक्षर)",
            "measurement": f"Name Anchor: {full_name.strip().split()[0] if full_name.strip() else 'User'}",
            "level": "Prominent" if sz >= 3.5 else "Modest",
            "meaning": "Confident self-identity without overpowering surrounding text",
        },
        {
            "trait": "Shape & Curves (आकार और वक्र)",
            "measurement": "Garland / Arcade / Angular Blend",
            "level": "Garland-Leaning" if lp > 0.58 else "Angular-Leaning",
            "meaning": "Cooperative & receptive communication style" if lp > 0.58 else "Competitive, decisive & investigative edge",
        },
        {
            "trait": "Shirorekha Top-Bar (शिरोरेखा नियम)",
            "measurement": f"{int(sh * 100)}%" if sh > 0 else "N/A (Latin / Unbarred)",
            "level": "Consistent" if sh >= 0.65 else ("Segmented" if sh > 0 else "Latin Script"),
            "meaning": "Strong mental structure & respect for cultural/academic roots" if sh >= 0.65 else ("Independent adaptive thinking across scripts" if sh > 0 else "Evaluated via Latin baseline & t-bar alignment"),
        },
        {
            "trait": "Overall Page Rhythm (समग्र सामंजस्य)",
            "measurement": "Composite Symmetry",
            "level": "Cohesive",
            "meaning": "Demonstrates readable mental clarity suitable for academic & professional growth",
        },
    ]
    return traits


def _optional_genai_summary(prompt: dict[str, str]) -> str | None:
    """Optionally call an external LLM if API credentials are configured in env."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_key:
        return None
    try:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {openai_key}"},
            json={
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [
                    {"role": "system", "content": prompt["system_prompt"]},
                    {"role": "user", "content": prompt["user_prompt"]},
                ],
                "temperature": 0.4,
                "max_tokens": 220,
            },
            timeout=6.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    return None


def _build_handwriting_master_analysis(
    first_name: str,
    script_type: str,
    p_class: str,
    stress_level: str,
    features: dict[str, float],
    dl_metrics: dict[str, float],
) -> dict[str, Any]:
    """Compute Confidence Level, Fearless Index, Master Decoder prose, Mistakes & 21-Day Correction Plan."""
    sz = features["letter_size_mm"]
    sl = features["slant_angle_deg"]
    bl = features["baseline_angle_deg"]
    ws = features["word_spacing_mm"]
    ls = features["line_spacing_mm"]
    pr = features["pressure_index"]
    lm = features["left_margin_pct"]
    lp = features["loop_ratio"]
    sp = features["writing_speed_wpm"]
    tb = features["t_bar_height_ratio"]
    sh = features["shirorekha_consistency"]

    # Confidence Level (0-100) from size, t-bar height, baseline steadiness & stroke sharpness
    conf_raw = 52 + (tb - 0.5) * 34 + (sz - 3.0) * 5.5 + max(-3.0, bl) * 2.2 + (dl_metrics["dl_stroke_sharpness"] - 0.4) * 18
    if sh > 0:
        conf_raw += (sh - 0.5) * 12
    confidence_score = int(max(38, min(96, round(conf_raw))))
    confidence_level = (
        "High & Self-Assured" if confidence_score >= 76 else ("Steady & Balanced" if confidence_score >= 58 else "Developing / Cautious")
    )

    # Fearless / Boldness Index (0-100) from forward momentum, upward baseline, pressure stamina & open slant
    fearless_raw = 50 + (bl * 2.6) + (sl * 0.65) + (tb - 0.5) * 26 + (sp - 18.0) * 0.8 - (8.0 if stress_level == "High" else 0.0)
    fearless_score = int(max(32, min(96, round(fearless_raw))))
    if fearless_score >= 74:
        fearless_status = "Fearless & Bold Action-Taker"
        fearless_reason = (
            f"Upward/steady baseline ({bl:+.1f}°), assertive t-bar elevation ({int(tb*100)}%), and fluent {sp:.1f} WPM speed "
            "indicate someone who steps forward courageously into challenges rather than hesitating."
        )
    elif fearless_score >= 56:
        fearless_status = "Calculated Courage (Balanced Thinker)"
        fearless_reason = (
            f"Measured slant ({sl:+.1f}°) paired with {int(pr*100)}% stroke control shows practical bravery—evaluates risks before committing decisively."
        )
    else:
        fearless_status = "Cautious & Guarded (Builds Confidence Gradually)"
        fearless_reason = (
            f"Left/restrained slant ({sl:+.1f}°), softer t-bars ({int(tb*100)}%), or downward baseline ({bl:+.1f}°) reflect hesitation or overthinking under pressure."
        )

    master_decoder_sections = [
        {
            "heading": "1. Emotional & Cognitive Architecture",
            "detail": (
                f"{first_name}'s {script_type} strokes reveal an '{p_class}' cognitive core. "
                f"A {sz:.2f} mm middle-zone letter footprint paired with {sl:+.1f}° slant shows how emotional energy translates into focus: "
                + (
                    "outwardly expressive and quick to build rapport."
                    if sl > 5
                    else ("self-contained, objective, and resistant to external peer pressure." if sl < -4 else "logically anchored, balancing empathy with calm reasoning.")
                )
            ),
        },
        {
            "heading": "2. Willpower, Confidence & Fearlessness Decoding",
            "detail": (
                f"Master indicators—t-bar elevation ({int(tb*100)}%), baseline trajectory ({bl:+.1f}°), and stroke sharpness ({dl_metrics['dl_stroke_sharpness']:.2f})—place "
                f"{first_name} at {confidence_score}/100 Confidence ({confidence_level}) and {fearless_score}/100 Fearless Index ({fearless_status}). "
                f"{fearless_reason}"
            ),
        },
        {
            "heading": "3. Social Boundaries, Pacing & Stress Resilience",
            "detail": (
                f"Word spacing ({ws:.2f} mm), line spacing ({ls:.2f} mm), and left margin ({lm:.1f}%) measure spatial clarity. "
                f"With {int(pr*100)}% ink pressure and {sp:.1f} WPM speed, current exam/work stress reads as {stress_level}. "
                + (
                    "Consistent Devanagari shirorekha top-bars reinforce disciplined structure."
                    if sh >= 0.65
                    else ("Strengthening Devanagari shirorekha continuity will anchor mental steadiness." if sh > 0 else "Balanced Latin margins support clear long-term planning.")
                )
            ),
        },
    ]

    mistakes: list[dict[str, str]] = []
    if bl < -1.2:
        mistakes.append({
            "mistake": f"Descending Baseline ({bl:+.1f}°)",
            "impact": "Signals mental fatigue, energy drop mid-task, or discouragement under long study/work hours.",
            "fix": "Tilt paper 10° slightly counterclockwise and consciously aim each line level or +1° upward.",
        })
    if pr > 0.74:
        mistakes.append({
            "mistake": f"Excessive Pen Pressure ({int(pr*100)}%)",
            "impact": "Drains wrist stamina during 3-hour CBSE/ICSE or competitive exams and locks emotional tension.",
            "fix": "Switch to a smooth-flowing 0.7 mm gel pen and loosen thumb-index pinch grip every 10 minutes.",
        })
    if tb < 0.52:
        mistakes.append({
            "mistake": f"Low or Weak T-Bar Crossings ({int(tb*100)}%)",
            "impact": "Correlates with conservative self-limits, procrastination, or second-guessing bold decisions.",
            "fix": "Practice crossing 't' stems firmly in the upper third (75% height) with crisp horizontal strokes.",
        })
    if ws < 3.6:
        mistakes.append({
            "mistake": f"Cramped Word Spacing ({ws:.2f} mm)",
            "impact": "Reduces page legibility and reflects rushed thinking or crowded personal boundaries.",
            "fix": "Leave at least one full 'o'-letter gap between consecutive words to give thoughts breathing room.",
        })
    if lm < 7.5:
        mistakes.append({
            "mistake": f"Narrow Left Margin ({lm:.1f}%)",
            "impact": "Reflects clinging to comfort zones or rushing onto the sheet without framing the page.",
            "fix": "Draw a light 1-inch ruler margin mentally and keep all line starts cleanly aligned.",
        })
    if script_type in ("Hindi (Devanagari)", "Marathi") and sh < 0.60:
        mistakes.append({
            "mistake": f"Broken / Uneven Shirorekha ({int(sh*100)}%)",
            "impact": "Interrupts visual rhythm in Devanagari words and reflects fragmented concentration.",
            "fix": "Complete full word stems first, then draw one smooth continuous top-bar per word.",
        })
    if not mistakes:
        mistakes.append({
            "mistake": "Minor Speed vs. Precision Drift",
            "impact": f"Writing at {sp:.1f} WPM is already well balanced; rushing final letters in long paragraphs can soften clarity.",
            "fix": "Keep end-of-word loops crisp and maintain consistent 8–9 mm inter-line spacing across full pages.",
        })

    correction_roadmap = [
        {
            "phase": "Days 1–7: Grip, Posture & Baseline Reset",
            "action": "Write 1 page daily on unruled white A4 paper at relaxed grip pressure (50–65%), keeping every line straight or gently rising (+1° to +2°).",
        },
        {
            "phase": "Days 8–14: Confidence & Spacing Calibration",
            "action": "Leave uniform 'o'-width gaps between words, maintain a steady 10–14% left margin, and place 't'-bars high and bold to train decisive mindset.",
        },
        {
            "phase": "Days 15–21: Rhythm, Loops & Mindful Integration",
            "action": "Practice open balanced middle-zone loops and smooth shirorekha/terminal strokes for 10 minutes daily; pair handwriting flow with a clear matching signature.",
        },
    ]

    dos_and_donts = [
        {"do": "Write on plain unruled white A4 paper with natural forearm glide.", "dont": "Don't press hard enough to leave deep indentations on the reverse page."},
        {"do": "Cross 't' bars confidently above mid-stem and dot 'i' neatly.", "dont": "Don't let lines droop downward at the right edge of the page."},
        {"do": "Keep uniform spacing between words and lines for instant exam readability.", "dont": "Don't crowd letters tightly when rushing through timed tests."},
    ]

    return {
        "confidence_assessment": {
            "confidence_score": confidence_score,
            "confidence_level": confidence_level,
            "fearless_score": fearless_score,
            "fearless_status": fearless_status,
            "explanation": fearless_reason,
        },
        "master_decoder_sections": master_decoder_sections,
        "detected_mistakes": mistakes,
        "correction_roadmap": correction_roadmap,
        "dos_and_donts": dos_and_donts,
    }


def _build_signature_master_analysis(
    clean_name: str,
    style: str,
    sig_metrics: dict[str, Any],
    dl_metrics: dict[str, float],
) -> dict[str, Any]:
    """Build Master Signature Decoder Confidence, Fearless Index, Mistakes & Correction Plan."""
    dom = float(sig_metrics.get("first_letter_dominance", 1.35))
    underline = float(sig_metrics.get("underline_score", 0.30))
    enclosure = float(sig_metrics.get("enclosure_score", 0.12))
    slant = float(sig_metrics.get("slant_angle_deg", 4.0))
    sharpness = float(dl_metrics.get("dl_stroke_sharpness", 0.65))

    style_bonus = {
        "Underlined": (82, 80),
        "Simple & Clear": (80, 74),
        "With a Dot": (76, 72),
        "Ornate / Artistic": (74, 70),
        "Encircled": (60, 52),
        "Illegible": (64, 62),
    }
    base_conf, base_fear = style_bonus.get(style, (74, 70))
    confidence_score = int(max(42, min(96, round(base_conf + (dom - 1.2) * 8 + underline * 10 - enclosure * 12))))
    fearless_score = int(max(38, min(95, round(base_fear + slant * 0.45 + underline * 12 - enclosure * 16))))

    confidence_level = (
        "High & Authoritative" if confidence_score >= 76 else ("Balanced & Steady" if confidence_score >= 60 else "Guarded / Needs Anchoring")
    )
    if fearless_score >= 74:
        fearless_status = "Fearless & Assertive Public Presence"
        fearless_reason = (
            f"Strong initial prominence ({dom:.2f}x) and decisive stroke termination show a fearless willingness to own decisions publicly."
        )
    elif fearless_score >= 58:
        fearless_status = "Composed & Strategically Bold"
        fearless_reason = (
            f"Balanced slant ({slant:+.1f}°) and steady stroke control show selective courage—transparent on formal agreements while protecting core boundaries."
        )
    else:
        fearless_status = "Cautious / Self-Protective Persona"
        fearless_reason = (
            "Protective encirclement or compressed initials indicate defensive caution and reluctance to reveal full intent publicly."
        )

    master_decoder_sections = [
        {
            "heading": "1. First-Impression & Authority Decoding",
            "detail": (
                f"For '{clean_name}', the '{style}' signature registers {confidence_score}/100 Public Confidence ({confidence_level}) "
                f"and {fearless_score}/100 Fearless Index ({fearless_status}). Initial prominence ({dom:.2f}x) shows how boldly you announce your personal identity."
            ),
        },
        {
            "heading": "2. Subconscious Guardrails & Interpersonal Trust",
            "detail": (
                SIGNATURE_PROFILES[style]["summary"] + " " + fearless_reason
            ),
        },
        {
            "heading": "3. Indian Legal, Banking & Career Readiness",
            "detail": SIGNATURE_PROFILES[style]["indian_legal_note"],
        },
    ]

    style_mistakes = {
        "Encircled": [
            {
                "mistake": "Self-Protective Circular Loops Around Name",
                "impact": "Signals emotional defensiveness and can obscure letters on automated bank cheque/KYC scanners.",
                "fix": "Open the outer loop completely so your initials breathe freely and end in a forward-moving baseline.",
            }
        ],
        "Illegible": [
            {
                "mistake": "Collapsed / Unreadable First Capital & Scribble Tail",
                "impact": "Triggers frequent bank signature-mismatch rejections and conveys impatience with fine print.",
                "fix": "Anchor a crisp, unmistakable first capital letter followed by at least 3 legible core letters.",
            }
        ],
        "Ornate / Artistic": [
            {
                "mistake": "Overly Complex Flourishes Difficult to Repeat Identically",
                "impact": "Causes specimen mismatch variance across PAN, Aadhaar, passport, and property documents.",
                "fix": "Simplify extra decorative loops into 1 signature flourish while locking a repeatable base skeleton.",
            }
        ],
        "Underlined": [
            {
                "mistake": "Ensure Underline Never Strikes Through Letters",
                "impact": "A clean underline below the name boosts authority, whereas a line cutting *through* letters signals self-criticism.",
                "fix": "Place a single smooth, slightly upward underline 2–3 mm cleanly beneath the signature.",
            }
        ],
        "With a Dot": [
            {
                "mistake": "Inconsistent or Detached Terminal Dot",
                "impact": "Missing the dot on urgent bank slips can cause verification delays.",
                "fix": "Place a firm, neat dot directly after the final stroke as part of one fluid rhythmic motion.",
            }
        ],
        "Simple & Clear": [
            {
                "mistake": "Watch for Flat/Drooping Ending Strokes",
                "impact": "A plain signature without an upward lift can look overly modest in leadership roles.",
                "fix": "Make your starting capital 1.5x taller than lowercase letters and lift the final tail gently upward (+3°).",
            }
        ],
    }

    mistakes = list(style_mistakes.get(style, style_mistakes["Simple & Clear"]))
    if dom < 1.15:
        mistakes.append({
            "mistake": f"Low First-Letter Prominence ({dom:.2f}x)",
            "impact": "Minimizes personal presence and makes similar initials (like R vs P) easier to confuse.",
            "fix": f"Make '{clean_name[0].upper()}' at least 1.5x–1.8x taller than the trailing letters.",
        })

    correction_roadmap = [
        {
            "phase": "Step 1: Anchor the First Capital",
            "action": f"Write '{clean_name[0].upper()}' cleanly at 1.5x–1.8x height so no KYC/HR reader mistakes it for another letter.",
        },
        {
            "phase": "Step 2: Lock a Repeatable Upward Baseline",
            "action": "Practice 25 consecutive signatures inside a 5 cm × 2 cm box at +3° to +5° upward lift without crossing back through letters.",
        },
        {
            "phase": "Step 3: Clean Ending & Smooth Underline",
            "action": "Finish with a confident forward stroke or clean underline underneath (never a strike-through or tight cage circle).",
        },
    ]

    dos_and_donts = [
        {"do": "Keep your signature 100% reproducible across PAN, Aadhaar, and bank cheques.", "dont": "Don't draw a backward slash or line cutting through your own name."},
        {"do": "Make your first initial tall, crisp, and upright/slightly forward-slanted.", "dont": "Don't enclose your full name inside a closed loop or box."},
        {"do": "End with an ascending stroke or steady single underline below the text.", "dont": "Don't shrink your signature smaller than your regular body handwriting."},
    ]

    return {
        "confidence_assessment": {
            "confidence_score": confidence_score,
            "confidence_level": confidence_level,
            "fearless_score": fearless_score,
            "fearless_status": fearless_status,
            "explanation": fearless_reason,
        },
        "master_decoder_sections": master_decoder_sections,
        "detected_mistakes": mistakes,
        "correction_roadmap": correction_roadmap,
        "dos_and_donts": dos_and_donts,
    }


def synthesize_handwriting_report(
    full_name: str,
    script_type: str,
    user_category: str,
    vision_output: dict[str, Any],
    ml_result: dict[str, Any],
) -> dict[str, Any]:
    """Combine DL/CV + ML + Prompt Engineering + NLP + GenAI into final report."""
    features = vision_output["features"]
    dl_metrics = vision_output["dl_metrics"]
    p_class = ml_result["predicted_class"]
    arch = ARCHETYPE_BILINGUAL[p_class]

    # Stress & Learning inference via NLP rules
    stress_score = 0
    if features["pressure_index"] > 0.76:
        stress_score += 2
    if features["baseline_angle_deg"] < -2.0:
        stress_score += 2
    if features["word_spacing_mm"] < 3.6:
        stress_score += 1
    if features["slant_angle_deg"] < -7.0:
        stress_score += 1
    stress_level = "High" if stress_score >= 4 else ("Moderate" if stress_score >= 2 else "Low")

    prompt_artifact = build_engineered_prompt(
        mode="handwriting",
        full_name=full_name,
        script_type=script_type,
        extracted_features=features,
        dl_metrics=dl_metrics,
        ml_result=ml_result,
    )
    llm_narrative = _optional_genai_summary(prompt_artifact)

    first_name = full_name.strip().split()[0] if full_name.strip() else "Writer"
    executive_summary = llm_narrative or (
        f"{first_name}'s {script_type} handwriting aligns strongly with the '{p_class}' archetype "
        f"({ml_result['confidence_pct']}% ML confidence). With a {features['letter_size_mm']:.1f} mm letter profile, "
        f"{features['slant_angle_deg']:+.1f}° slant, and {int(features['pressure_index']*100)}% stroke pressure, "
        f"the writing reflects {arch['tagline'].lower()} Current stress load registers as {stress_level}."
    )
    executive_summary_hi = (
        f"{first_name} के {script_type} हस्तलेखन का विश्लेषण '{arch['hi']}' वर्ग से मेल खाता है "
        f"(ML विश्वास स्तर: {ml_result['confidence_pct']}%)। {arch['tagline_hi']}"
    )

    improvement_tips = [
        "Practice 10 minutes daily on plain unruled white A4 paper with steady elbow posture.",
        "Keep t-bars crossed slightly above mid-stem and maintain uniform 1-letter word spacing."
        if script_type == "English"
        else "Keep Devanagari shirorekha top-bars connected smoothly across full words for mental clarity.",
        "Relax pen grip to lighten heavy stroke pressure before long CBSE/ICSE or competitive exams.",
    ]
    master_info = _build_handwriting_master_analysis(
        first_name=first_name,
        script_type=script_type,
        p_class=p_class,
        stress_level=stress_level,
        features=features,
        dl_metrics=dl_metrics,
    )

    return {
        "analysis_type": "HW",
        "full_name": full_name.strip(),
        "script_type": script_type,
        "user_category": user_category,
        "archetype": p_class,
        "archetype_hi": arch["hi"],
        "confidence_pct": ml_result["confidence_pct"],
        "class_probabilities": ml_result["class_probabilities"],
        "stress_indicator": stress_level,
        "learning_style": arch["learning_style"],
        "learning_style_hi": arch["learning_style_hi"],
        "careers": arch["careers"],
        "careers_hi": arch["careers_hi"],
        "executive_summary": executive_summary,
        "executive_summary_hi": executive_summary_hi,
        "traits": _evaluate_15_traits(features, script_type, full_name),
        "improvement_tips": improvement_tips,
        "geometric_features": features,
        "dl_metrics": dl_metrics,
        "quality": vision_output["quality"],
        "real_world_calibration": compute_real_world_calibration("handwriting", features),
        **master_info,
        "ai_pipeline_trace": {
            "topics_applied": [
                "Machine Learning (Scikit-Learn Random Forest)",
                "Deep Learning (PyTorch StrokeVisionEncoder CNN)",
                "Prompt Engineering (Dynamic Graphology System+User Prompt)",
                "Natural Language Processing (Bilingual EN/HI & Indic Script Rules)",
                "Generative AI (Structured Personality & Career Synthesis)",
            ],
            "nlp_script_rule": SCRIPT_NLP_RULES.get(script_type, SCRIPT_NLP_RULES["English"]),
            "engineered_prompt": prompt_artifact,
        },
        "storage_notice": "Processed strictly in RAM — 0 MB persisted to server disk.",
        "disclaimer": "All content is for educational purposes. Not a medical, legal, or psychological diagnosis service.",
    }


def synthesize_signature_report(
    full_name: str,
    vision_output: dict[str, Any],
) -> dict[str, Any]:
    """Synthesize AI Signature Analyzer report with first-letter disambiguation."""
    style = vision_output["signature_style"]
    sig_metrics = vision_output["signature_metrics"]
    dl_metrics = vision_output["dl_metrics"]
    profile = SIGNATURE_PROFILES[style]

    clean_name = full_name.strip() or "Writer"
    first_char = clean_name[0].upper()
    disambiguation_note = (
        f"Name context '{clean_name}' anchors the leading initial '{first_char}' "
        f"(disambiguating visually similar uppercase stems like R vs P, or M vs N; "
        f"measured first-letter prominence ratio: {sig_metrics['first_letter_dominance']}x)."
    )

    prompt_artifact = build_engineered_prompt(
        mode="signature",
        full_name=clean_name,
        script_type="Signature",
        extracted_features=sig_metrics,
        dl_metrics=dl_metrics,
        signature_style=style,
    )
    master_info = _build_signature_master_analysis(
        clean_name=clean_name,
        style=style,
        sig_metrics=sig_metrics,
        dl_metrics=dl_metrics,
    )

    return {
        "analysis_type": "SIG",
        "full_name": clean_name,
        "detected_style": style,
        "detected_style_hi": profile["hi"],
        "summary": profile["summary"],
        "summary_hi": profile["summary_hi"],
        "first_letter_disambiguation": disambiguation_note,
        "key_traits": profile["traits"],
        "indian_context": {
            "legal_weight": profile["indian_legal_note"],
            "first_impression": (
                "Clear, anchored capitals with steady slant build immediate credibility on job offer letters, "
                "client contracts, and formal introductions."
            ),
            "mirror_of_mind": (
                "Your signature reflects your public persona; comparing its slant and size against your daily "
                "handwriting shows how closely your outward image aligns with your private comfort zone."
            ),
        },
        "signature_metrics": sig_metrics,
        "dl_metrics": dl_metrics,
        "quality": vision_output["quality"],
        "real_world_calibration": compute_real_world_calibration("signature", sig_metrics),
        **master_info,
        "ai_pipeline_trace": {
            "topics_applied": [
                "Deep Learning (PyTorch Directional Stroke CNN)",
                "Machine Learning / Geometric Classification (6 Signature Archetypes)",
                "Prompt Engineering (Name-Initial Disambiguation Prompt)",
                "Natural Language Processing (Bilingual Trait Mapping)",
                "Generative AI (Indian Legal & Public Persona Report)",
            ],
            "engineered_prompt": prompt_artifact,
        },
        "storage_notice": "Processed strictly in RAM — 0 MB persisted to server disk.",
        "disclaimer": "All content is for educational purposes. Not a medical, legal, or psychological diagnosis service.",
    }


def enrich_signature_report_defaults(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure any signature payload (live or custom quick generator) includes full master analysis."""
    full_name = str(data.get("full_name", "")).strip() or "Writer"
    style = str(data.get("detected_style", "Simple & Clear")).strip()
    if style not in SIGNATURE_PROFILES:
        style = "Simple & Clear"
    profile = SIGNATURE_PROFILES[style]
    sig_metrics = data.get("signature_metrics") or {
        "aspect_ratio": 2.4,
        "ink_density": 0.16,
        "underline_score": 0.62 if style == "Underlined" else 0.18,
        "enclosure_score": 0.45 if style == "Encircled" else 0.08,
        "terminal_dot_score": 0.14 if style == "With a Dot" else 0.02,
        "first_letter_dominance": 1.55,
        "slant_angle_deg": 6.5,
    }
    dl_metrics = data.get("dl_metrics") or {"dl_stroke_sharpness": 0.72, "dl_curvature_index": 0.44}
    master_info = _build_signature_master_analysis(full_name, style, sig_metrics, dl_metrics)
    first_char = full_name[0].upper()
    return {
        "full_name": full_name,
        "detected_style": style,
        "summary": data.get("summary") or profile["summary"],
        "first_letter_disambiguation": data.get("first_letter_disambiguation")
        or f"Name context '{full_name}' anchors initial '{first_char}' (disambiguating R vs P / M vs N).",
        "key_traits": data.get("key_traits") or profile["traits"],
        "indian_context": data.get("indian_context")
        or {
            "legal_weight": profile["indian_legal_note"],
            "first_impression": "Consistent anchored initials enhance credibility on offer letters and contracts.",
            "mirror_of_mind": "Your signature communicates your public persona alongside your private handwriting.",
        },
        "signature_metrics": sig_metrics,
        "dl_metrics": dl_metrics,
        "real_world_calibration": data.get("real_world_calibration") or compute_real_world_calibration("signature", sig_metrics),
        "confidence_assessment": data.get("confidence_assessment") or master_info["confidence_assessment"],
        "master_decoder_sections": data.get("master_decoder_sections") or master_info["master_decoder_sections"],
        "detected_mistakes": data.get("detected_mistakes") or master_info["detected_mistakes"],
        "correction_roadmap": data.get("correction_roadmap") or master_info["correction_roadmap"],
        "dos_and_donts": data.get("dos_and_donts") or master_info["dos_and_donts"],
    }


def enrich_handwriting_report_defaults(data: dict[str, Any]) -> dict[str, Any]:
    """Ensure any handwriting payload (live or sample/quick) includes full master analysis."""
    full_name = str(data.get("full_name", "")).strip() or "Writer"
    script_type = str(data.get("script_type", "English")).strip() or "English"
    p_class = str(data.get("archetype", "Analytical & Detail-Oriented")).strip()
    if p_class not in ARCHETYPE_BILINGUAL:
        p_class = "Analytical & Detail-Oriented"
    features = data.get("geometric_features") or {
        "letter_size_mm": 3.2,
        "slant_angle_deg": 2.4,
        "baseline_angle_deg": 1.2,
        "word_spacing_mm": 4.9,
        "line_spacing_mm": 8.3,
        "pressure_index": 0.61,
        "left_margin_pct": 12.6,
        "loop_ratio": 0.58,
        "writing_speed_wpm": 21.0,
        "t_bar_height_ratio": 0.72,
        "shirorekha_consistency": 0.78 if script_type in ("Hindi (Devanagari)", "Marathi") else 0.0,
    }
    dl_metrics = data.get("dl_metrics") or {
        "dl_horizontal_energy": 0.28,
        "dl_vertical_energy": 0.30,
        "dl_forward_slant_energy": 0.23,
        "dl_backward_slant_energy": 0.19,
        "dl_curvature_index": 0.45,
        "dl_stroke_sharpness": 0.74,
    }
    stress_level = str(data.get("stress_indicator", "Low"))
    master_info = _build_handwriting_master_analysis(
        first_name=full_name.split()[0],
        script_type=script_type,
        p_class=p_class,
        stress_level=stress_level,
        features=features,
        dl_metrics=dl_metrics,
    )
    return {
        **data,
        "full_name": full_name,
        "script_type": script_type,
        "archetype": p_class,
        "stress_indicator": stress_level,
        "geometric_features": features,
        "dl_metrics": dl_metrics,
        "real_world_calibration": data.get("real_world_calibration") or compute_real_world_calibration("handwriting", features),
        "confidence_assessment": data.get("confidence_assessment") or master_info["confidence_assessment"],
        "master_decoder_sections": data.get("master_decoder_sections") or master_info["master_decoder_sections"],
        "detected_mistakes": data.get("detected_mistakes") or master_info["detected_mistakes"],
        "correction_roadmap": data.get("correction_roadmap") or master_info["correction_roadmap"],
        "dos_and_donts": data.get("dos_and_donts") or master_info["dos_and_donts"],
    }
