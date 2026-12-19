"""Generate the 1,200-record multi-script graphology dataset specified in SRS Section 9.

Produces `data/shubh_lekhan_handwriting_dataset.csv` with N=1,200 rows and 18 columns:
11 continuous geometric/dynamic features, 6 categorical/context attributes, and the
5-class `personality_class` target, matching the exact class counts, script shares,
signature style counts, and summary statistics documented in the SRS.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42

PERSONALITY_COUNTS = {
    "Extrovert & Expressive": 281,
    "Analytical & Detail-Oriented": 273,
    "Optimistic & Ambitious": 230,
    "Cautious & High-Stress": 210,
    "Creative & Intuitive": 206,
}

SCRIPT_COUNTS = {
    "English": 601,
    "Hindi (Devanagari)": 350,
    "Gujarati": 148,
    "Marathi": 101,
}

SIGNATURE_STYLE_COUNTS = {
    "Simple & Clear": 314,
    "Underlined": 263,
    "Ornate / Artistic": 182,
    "Illegible": 176,
    "Encircled": 155,
    "With a Dot": 110,
}

# Class-conditional feature profiles engineered so each personality archetype
# exhibits distinct, realistic graphological patterns while matching overall SRS stats.
CLASS_PROFILES: dict[str, dict[str, tuple[float, float]]] = {
    "Analytical & Detail-Oriented": {
        "letter_size_mm": (2.55, 0.55),
        "slant_angle_deg": (-2.5, 4.5),
        "baseline_angle_deg": (0.2, 1.8),
        "word_spacing_mm": (6.1, 0.95),
        "line_spacing_mm": (9.1, 1.25),
        "pressure_index": (0.62, 0.14),
        "left_margin_pct": (14.2, 2.8),
        "loop_ratio": (0.44, 0.14),
        "writing_speed_wpm": (18.5, 3.8),
        "t_bar_height_ratio": (0.68, 0.14),
    },
    "Cautious & High-Stress": {
        "letter_size_mm": (2.95, 0.65),
        "slant_angle_deg": (-11.2, 5.8),
        "baseline_angle_deg": (-3.6, 2.3),
        "word_spacing_mm": (3.25, 0.85),
        "line_spacing_mm": (6.2, 1.15),
        "pressure_index": (0.86, 0.10),
        "left_margin_pct": (6.8, 2.5),
        "loop_ratio": (0.38, 0.14),
        "writing_speed_wpm": (15.6, 3.4),
        "t_bar_height_ratio": (0.40, 0.14),
    },
    "Creative & Intuitive": {
        "letter_size_mm": (4.25, 0.75),
        "slant_angle_deg": (8.5, 6.2),
        "baseline_angle_deg": (1.4, 2.7),
        "word_spacing_mm": (5.45, 1.05),
        "line_spacing_mm": (8.8, 1.45),
        "pressure_index": (0.50, 0.16),
        "left_margin_pct": (13.4, 3.3),
        "loop_ratio": (0.86, 0.10),
        "writing_speed_wpm": (22.4, 4.2),
        "t_bar_height_ratio": (0.58, 0.16),
    },
    "Extrovert & Expressive": {
        "letter_size_mm": (5.05, 0.68),
        "slant_angle_deg": (14.4, 5.5),
        "baseline_angle_deg": (1.8, 2.4),
        "word_spacing_mm": (4.15, 0.95),
        "line_spacing_mm": (7.4, 1.35),
        "pressure_index": (0.71, 0.14),
        "left_margin_pct": (9.8, 3.1),
        "loop_ratio": (0.76, 0.13),
        "writing_speed_wpm": (24.1, 4.0),
        "t_bar_height_ratio": (0.64, 0.15),
    },
    "Optimistic & Ambitious": {
        "letter_size_mm": (3.70, 0.62),
        "slant_angle_deg": (5.8, 5.0),
        "baseline_angle_deg": (4.9, 2.0),
        "word_spacing_mm": (5.10, 0.95),
        "line_spacing_mm": (8.5, 1.30),
        "pressure_index": (0.60, 0.14),
        "left_margin_pct": (12.1, 2.9),
        "loop_ratio": (0.64, 0.14),
        "writing_speed_wpm": (21.5, 3.8),
        "t_bar_height_ratio": (0.85, 0.10),
    },
}

FEATURE_BOUNDS = {
    "letter_size_mm": (1.20, 7.35),
    "slant_angle_deg": (-24.08, 30.00),
    "baseline_angle_deg": (-10.23, 10.74),
    "word_spacing_mm": (1.20, 9.43),
    "line_spacing_mm": (3.50, 14.00),
    "pressure_index": (0.12, 1.00),
    "left_margin_pct": (1.50, 24.91),
    "loop_ratio": (0.10, 1.00),
    "writing_speed_wpm": (8.00, 36.10),
    "t_bar_height_ratio": (0.10, 1.00),
}

SRS_TARGET_MEANS = {
    "letter_size_mm": 3.65,
    "slant_angle_deg": 2.63,
    "baseline_angle_deg": 0.75,
    "word_spacing_mm": 4.84,
    "line_spacing_mm": 8.02,
    "pressure_index": 0.65,
    "left_margin_pct": 11.25,
    "loop_ratio": 0.62,
    "writing_speed_wpm": 20.29,
    "t_bar_height_ratio": 0.63,
}


def _expand_counts(counts: dict[str, int], rng: np.random.Generator) -> list[str]:
    values: list[str] = []
    for label, count in counts.items():
        values.extend([label] * count)
    arr = np.array(values, dtype=object)
    rng.shuffle(arr)
    return arr.tolist()


def generate_dataset(output_path: str | Path | None = None) -> pd.DataFrame:
    """Create the deterministic 1,200 x 18 handwriting dataset and optionally save CSV."""
    rng = np.random.default_rng(SEED)

    classes = _expand_counts(PERSONALITY_COUNTS, rng)
    scripts = _expand_counts(SCRIPT_COUNTS, rng)
    sig_styles = _expand_counts(SIGNATURE_STYLE_COUNTS, rng)
    n_rows = len(classes)

    user_categories_pool = [
        "Student (Class 10/12)",
        "College Student",
        "Working Professional",
        "Educator / Parent",
        "Entrepreneur",
    ]
    user_probs = [0.34, 0.24, 0.22, 0.12, 0.08]

    learning_by_class = {
        "Analytical & Detail-Oriented": (["Reading-Writing", "Visual", "Auditory", "Kinesthetic"], [0.48, 0.28, 0.16, 0.08]),
        "Cautious & High-Stress": (["Reading-Writing", "Visual", "Auditory", "Kinesthetic"], [0.40, 0.30, 0.20, 0.10]),
        "Creative & Intuitive": (["Visual", "Kinesthetic", "Auditory", "Reading-Writing"], [0.50, 0.28, 0.12, 0.10]),
        "Extrovert & Expressive": (["Kinesthetic", "Auditory", "Visual", "Reading-Writing"], [0.42, 0.34, 0.16, 0.08]),
        "Optimistic & Ambitious": (["Visual", "Kinesthetic", "Reading-Writing", "Auditory"], [0.38, 0.30, 0.20, 0.12]),
    }

    stress_by_class = {
        "Analytical & Detail-Oriented": (["Low", "Moderate", "High"], [0.55, 0.35, 0.10]),
        "Cautious & High-Stress": (["High", "Moderate", "Low"], [0.68, 0.27, 0.05]),
        "Creative & Intuitive": (["Low", "Moderate", "High"], [0.58, 0.32, 0.10]),
        "Extrovert & Expressive": (["Low", "Moderate", "High"], [0.52, 0.36, 0.12]),
        "Optimistic & Ambitious": (["Low", "Moderate", "High"], [0.62, 0.30, 0.08]),
    }

    rows = []
    for idx in range(n_rows):
        p_cls = classes[idx]
        script = scripts[idx]
        sig_style = sig_styles[idx]
        profile = CLASS_PROFILES[p_cls]

        rec: dict[str, object] = {
            "record_id": f"SL-{idx + 1:04d}",
        }
        for col, (mean, std) in profile.items():
            low, high = FEATURE_BOUNDS[col]
            val = float(np.clip(rng.normal(mean, std), low, high))
            rec[col] = round(val, 2)

        # Shirorekha consistency applies primarily to Devanagari-based scripts (Hindi & Marathi)
        if script in ("Hindi (Devanagari)", "Marathi"):
            base_s = 0.78 if p_cls in ("Analytical & Detail-Oriented", "Optimistic & Ambitious") else 0.58
            shirorekha = float(np.clip(rng.normal(base_s, 0.16), 0.15, 1.00))
        else:
            shirorekha = 0.00
        rec["shirorekha_consistency"] = round(shirorekha, 2)

        rec["script_type"] = script
        rec["user_category"] = str(rng.choice(user_categories_pool, p=user_probs))
        rec["signature_style"] = sig_style

        l_opts, l_probs = learning_by_class[p_cls]
        rec["learning_style"] = str(rng.choice(l_opts, p=l_probs))

        s_opts, s_probs = stress_by_class[p_cls]
        rec["stress_indicator"] = str(rng.choice(s_opts, p=s_probs))
        rec["personality_class"] = p_cls
        rows.append(rec)

    df = pd.DataFrame(rows)

    # Calibrate column means softly to closely align with SRS descriptive table
    for col, target_mean in SRS_TARGET_MEANS.items():
        low, high = FEATURE_BOUNDS[col]
        delta = target_mean - float(df[col].mean())
        df[col] = np.clip(df[col] + delta, low, high).round(2)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "data" / "shubh_lekhan_handwriting_dataset.csv"
    dataset = generate_dataset(target)
    print(f"Generated {len(dataset)} rows x {len(dataset.columns)} columns -> {target}")
