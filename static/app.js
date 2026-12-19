/* Shubh Lekhan — Interactive Bilingual AI Handwriting & Signature Web Application */

const _apiParam = new URLSearchParams(window.location.search).get("api");
if (_apiParam) localStorage.setItem("sl_api_base", _apiParam.replace(/\/+$/, ""));
const API_BASE = localStorage.getItem("sl_api_base") || "";
const apiUrl = (path) => `${API_BASE}${path}`;
const assetUrl = (path) => (path.startsWith("/") ? `.${path}` : path);

const STATIC_ML_FALLBACK = {
  models: [
    { model: "Random Forest", accuracy_pct: 95.0, macro_f1_pct: 94.83, role: "Default Production" },
    { model: "Logistic Regression", accuracy_pct: 92.5, macro_f1_pct: 92.24, role: "Linear Baseline" },
    { model: "Gradient Boosting", accuracy_pct: 92.08, macro_f1_pct: 91.98, role: "Ensemble Baseline" },
  ],
  feature_importance: [
    { feature: "slant_angle_deg", importance: 0.172 },
    { feature: "baseline_angle_deg", importance: 0.148 },
    { feature: "loop_ratio", importance: 0.136 },
    { feature: "pressure_index", importance: 0.125 },
    { feature: "letter_size_mm", importance: 0.118 },
    { feature: "word_spacing_mm", importance: 0.095 },
    { feature: "t_bar_height_ratio", importance: 0.082 },
    { feature: "left_margin_pct", importance: 0.068 },
  ],
  dataset_summary: {
    total_records: 1200,
    class_balance: {
      "Extrovert & Expressive": 281,
      "Analytical & Detail-Oriented": 273,
      "Optimistic & Ambitious": 230,
      "Cautious & High-Stress": 210,
      "Creative & Intuitive": 206,
    },
  },
};

const TRANSLATIONS = {
  en: {
    nav_home: "Home",
    nav_about: "About",
    nav_guide: "Guide",
    nav_features: "Features",
    nav_signature: "Signature",
    nav_expert: "Expert",
    nav_faq: "FAQ",
    nav_contact: "Contact",
    cta_talk_expert: "Talk to Expert",
    hero_badge: "🇮🇳 India's Zero-Login AI Graphology Platform • 0 MB Stored",
    hero_title: 'Decode Your <span class="gradient-text">Handwriting &amp; Signature</span> with India-Specific AI',
    hero_sub: "Discover 15+ personality traits, CBSE/ICSE exam stress insights, learning styles, and Devanagari <em>shirorekha</em> patterns in 10–20 seconds—100% free, zero registration, and processed strictly in RAM.",
    hero_cta_hw: "Analyse My Handwriting",
    hero_cta_sig: "Analyse Signature",
    hero_cta_sample: "See a Sample Report",
    stat_users: "Users Helped",
    stat_steps: "Guided Analysis",
    stat_reports: "AI Reports Generated",
    stat_ml: "ML Test Accuracy",
    hero_stack_badge: "⚡ 5 Applied AI Intelligence Pillars",
    hero_card_title: "Unified Multi-Script Analysis Engine",
    hero_card_desc: "Built for Indian English, Hindi (Devanagari), Marathi, Gujarati, Bengali & Tamil samples using five integrated AI disciplines:",
    hw_badge: "✍️ AI Handwriting Analyzer (10–20 Seconds)",
    hw_title: "Upload Your Handwriting for Instant 15+ Trait Evaluation",
    hw_sub: "Write 3–5 natural sentences with a dark pen on plain unruled white A4 paper. Processed strictly in RAM with 0 MB persisted.",
    flow_1: "Upload Photo (PNG/JPG/WEBP ≤ 5 MB)",
    flow_2: "DL + ML + NLP + GenAI Analyses",
    flow_3: "Personality, Learning & Career Report",
    lbl_full_name: "Your full name *",
    lbl_script: "Writing Script",
    lbl_category: "Profile Context",
    lbl_hw_upload: "Handwriting Photograph (Single file, max 5 MB) *",
    btn_analyze_hw: "Analyse My Handwriting",
    hw_placeholder_title: "Your AI Handwriting Report Will Appear Here",
    about_badge: "📚 Understanding Shubh Lekhan",
    about_title: "About Graphology & Our India-Focused Approach",
    about_sub: "Bridging traditional Indian observational insight with modern AI, Computer Vision, and reproducible Scikit-Learn verification.",
    guide_badge: "🧭 10-Step Bilingual Walkthrough",
    guide_title: "The Complete 10-Step Handwriting Guide",
    guide_sub: "Learn how graphologists and Shubh Lekhan AI read each trait from letter size to final interpretation.",
    features_badge: "🔍 Visual Stroke Indicators",
    features_title: "10 Key Graphology Features Decoded",
    features_sub: "Including Shape & Curves (आकार और वक्र), Zones, Slant, Baseline, Pressure, and T-Bars.",
    sig_badge: "✒️ AI Signature Analyzer & Decoder (5–15s)",
    sig_title: "Decode Your Public Persona & Signature Style",
    sig_sub: "Upload a dark-pen signature on plain white paper with your full name for first-letter disambiguation (e.g., R vs P).",
    btn_analyze_sig: "Analyse My Signature",
    exp_badge: "🎓 Certified Graphologist Desk",
    exp_title: "Talk to a Certified Handwriting & Signature Expert",
    exp_sub: "10+ Years Experience • Pan-India Consultations • Mon–Sat 9 AM–7 PM IST • Guaranteed 24-Hr SLA",
    faq_badge: "❓ Frequently Asked Questions",
    faq_title: "12 Essential Answers About Shubh Lekhan",
    contact_badge: "📬 Contact Support Desk",
    contact_title: "Quick Inquiry & Support",
    contact_sub: "Questions, school workshops, or technical feedback? Reach us anytime with a 24-hr support SLA.",
    disclaimer_text: "⚠️ All content is for educational purposes. Not a medical, legal, or psychological diagnosis service.",
  },
  hi: {
    nav_home: "होम",
    nav_about: "परिचय",
    nav_guide: "मार्गदर्शिका",
    nav_features: "विशेषताएं",
    nav_signature: "हस्ताक्षर",
    nav_expert: "विशेषज्ञ",
    nav_faq: "सामान्य प्रश्न",
    nav_contact: "संपर्क",
    cta_talk_expert: "विशेषज्ञ से बात करें",
    hero_badge: "🇮🇳 भारत का ज़ीरो-लॉगिन AI हस्तलेखन मंच • 0 MB डेटा संग्रहण",
    hero_title: 'भारतीय AI के साथ अपने <span class="gradient-text">हस्तलेखन और हस्ताक्षर</span> को समझें',
    hero_sub: "10–20 सेकंड में 15+ व्यक्तित्व गुण, CBSE/ICSE परीक्षा तनाव संकेत, सीखने की शैली और देवनागरी शिरोरेखा पैटर्न जानें—100% निःशुल्क, बिना लॉगिन और पूर्णतः सुरक्षित।",
    hero_cta_hw: "मेरा हस्तलेखन जांचें",
    hero_cta_sig: "हस्ताक्षर जांचें",
    hero_cta_sample: "नमूना रिपोर्ट देखें",
    stat_users: "उपयोगकर्ता लाभान्वित",
    stat_steps: "चरणबद्ध विश्लेषण",
    stat_reports: "AI रिपोर्ट तैयार",
    stat_ml: "ML मॉडल सटीकता",
    hero_stack_badge: "⚡ 5 उन्नत AI तकनीक स्तंभ",
    hero_card_title: "एकीकृत बहु-लिपि विश्लेषण इंजन",
    hero_card_desc: "अंग्रेजी, हिंदी (देवनागरी), मराठी, गुजराती, बंगाली और तमिल लेखन के लिए 5 AI तकनीकों का संगम:",
    hw_badge: "✍️ AI हस्तलेखन विश्लेषक (10–20 सेकंड)",
    hw_title: "त्वरित 15+ गुण मूल्यांकन के लिए हस्तलेखन अपलोड करें",
    hw_sub: "सादे बिना लाइन वाले सफेद A4 कागज पर गहरे पेन से 3–5 वाक्य लिखें। आपकी फोटो केवल RAM में प्रोसेस होती है।",
    flow_1: "फोटो अपलोड (PNG/JPG/WEBP ≤ 5 MB)",
    flow_2: "DL + ML + NLP + GenAI विश्लेषण",
    flow_3: "व्यक्तित्व, सीख और करियर रिपोर्ट",
    lbl_full_name: "आपका पूरा नाम *",
    lbl_script: "लेखन लिपि",
    lbl_category: "उपयोगकर्ता श्रेणी",
    lbl_hw_upload: "हस्तलेखन फोटो (केवल 1 फाइल, अधिकतम 5 MB) *",
    btn_analyze_hw: "मेरा हस्तलेखन विश्लेषित करें",
    hw_placeholder_title: "आपकी AI हस्तलेखन रिपोर्ट यहाँ दिखाई देगी",
    about_badge: "📚 शुभ लेखन परिचय",
    about_title: "हस्तलेखन विज्ञान और हमारा भारतीय दृष्टिकोण",
    about_sub: "पारंपरिक भारतीय अवलोकन को आधुनिक कंप्यूटर विज़न, डीप लर्निंग और मशीन लर्निंग के साथ जोड़ना।",
    guide_badge: "🧭 10-चरणीय द्विभाषी मार्गदर्शिका",
    guide_title: "संपूर्ण 10-चरणीय हस्तलेखन मार्गदर्शिका",
    guide_sub: "अक्षर के आकार से लेकर अंतिम व्याख्या तक प्रत्येक गुण को समझना सीखें।",
    features_badge: "🔍 मुख्य लेखन संकेत",
    features_title: "10 प्रमुख ग्राफोलॉजी विशेषताएं",
    features_sub: "आकार और वक्र, झुकाव, आधार रेखा, दबाव और अंतराल सहित विस्तृत व्याख्या।",
    sig_badge: "✒️ AI हस्ताक्षर विश्लेषक और डिकोडर (5–15s)",
    sig_title: "अपनी सार्वजनिक छवि और हस्ताक्षर शैली जानें",
    sig_sub: "प्रथम अक्षर स्पष्टता (जैसे R बनाम P) के लिए अपने पूरे नाम के साथ सफेद कागज पर हस्ताक्षर फोटो अपलोड करें।",
    btn_analyze_sig: "मेरा हस्ताक्षर जांचें",
    exp_badge: "🎓 प्रमाणित हस्तलेखन विशेषज्ञ डेस्क",
    exp_title: "प्रमाणित विशेषज्ञ से परामर्श लें",
    exp_sub: "10+ वर्षों का अनुभव • संपूर्ण भारत में सेवा • सोम–शनि सुबह 9 – शाम 7 IST • 24-घंटे उत्तर",
    faq_badge: "❓ सामान्य प्रश्न (FAQ)",
    faq_title: "शुभ लेखन से जुड़े 12 प्रमुख प्रश्न",
    contact_badge: "📬 त्वरित संपर्क डेस्क",
    contact_title: "त्वरित पूछताछ एवं सहायता",
    contact_sub: "प्रश्न, स्कूल कार्यशाला या तकनीकी सहायता के लिए संपर्क करें (24-घंटे SLA)।",
    disclaimer_text: "⚠️ सभी सामग्री केवल शैक्षणिक उद्देश्य के लिए है। यह कोई चिकित्सा, कानूनी या मनोवैज्ञानिक निदान सेवा नहीं है।",
  },
};

const TEN_STEPS = [
  { num: "01", en: "Letter Size", hi: "अक्षर का आकार", desc: "Large writing expresses outward confidence and broad vision; small writing indicates sharp focus, study stamina, and analytical depth." },
  { num: "02", en: "Slant", hi: "झुकाव", desc: "Right slant reflects emotional warmth and social openness; upright slant shows balanced logic; left slant signals reflective independence." },
  { num: "03", en: "Spacing", hi: "अंतराल", desc: "Wide word spacing shows love for personal autonomy; balanced spacing marks healthy social comfort; tight spacing reflects closeness." },
  { num: "04", en: "Pressure", hi: "दबाव", desc: "Heavy ink pressure captures passion and intensity (also exam fatigue); light pressure reveals sensitivity and adaptability." },
  { num: "05", en: "Baseline", hi: "आधार रेखा", desc: "Ascending lines indicate optimism and ambition; level lines show emotional steadiness; descending lines suggest temporary fatigue." },
  { num: "06", en: "Margins", hi: "हाशिया", desc: "Structured left margins reveal planning discipline; narrow margins suggest cautious attachment or rushed pacing." },
  { num: "07", en: "Speed & Flow", hi: "लेखन गति", desc: "Fast connected writing mirrors swift synthesis and creative momentum; deliberate strokes prioritize verification." },
  { num: "08", en: "Loops, Strokes & Joins", hi: "पाश और जोड़", desc: "Full loops indicate imagination and openness in conversation; narrow or retraced loops show selective trust." },
  { num: "09", en: "Capitals & Signature", hi: "बड़े अक्षर और हस्ताक्षर", desc: "Compares self-concept in capitals and public signature against private everyday handwriting." },
  { num: "10", en: "Final Interpretation", hi: "अंतिम व्याख्या", desc: "Combines all numeric traits, Devanagari shirorekha rules, and stress signals into actionable life & career guidance." },
];

const TEN_FEATURES = [
  { title: "Shape & Curves", hi: "आकार और वक्र", desc: "Garland curves signal warmth; angular strokes reflect drive & analytical sharpness.", svg: '<path d="M4 22 Q14 34 24 22 T44 22" stroke="currentColor" stroke-width="2.5" fill="none"/>' },
  { title: "Letter Size", hi: "अक्षर का आकार", desc: "Small (<3mm), Medium (3–4.2mm), or Large (>4.2mm) cognitive footprint.", svg: '<rect x="6" y="16" width="10" height="10" rx="2" stroke="currentColor" stroke-width="2" fill="none"/><rect x="24" y="10" width="18" height="18" rx="3" stroke="currentColor" stroke-width="2" fill="none"/>' },
  { title: "Slant Angle", hi: "झुकाव कोण", desc: "Measures emotional responsiveness from -24° left to +30° forward.", svg: '<line x1="12" y1="30" x2="20" y2="10" stroke="currentColor" stroke-width="2.5"/><line x1="28" y1="30" x2="36" y2="10" stroke="currentColor" stroke-width="2.5"/>' },
  { title: "Baseline Tilt", hi: "आधार रेखा", desc: "Tracks rising optimism vs level steadiness vs downward stress fatigue.", svg: '<line x1="4" y1="28" x2="44" y2="14" stroke="currentColor" stroke-width="2.5" stroke-dasharray="4 3"/>' },
  { title: "Pen Pressure", hi: "कलम दबाव", desc: "Stroke darkness intensity reveals emotional energy & tension.", svg: '<line x1="6" y1="20" x2="42" y2="20" stroke="currentColor" stroke-width="4.5" stroke-linecap="round"/>' },
  { title: "Word & Line Space", hi: "शब्द और पंक्ति अंतराल", desc: "Visual clarity, social boundaries & mental organization.", svg: '<line x1="4" y1="14" x2="18" y2="14" stroke="currentColor" stroke-width="2.5"/><line x1="28" y1="14" x2="44" y2="14" stroke="currentColor" stroke-width="2.5"/><line x1="4" y1="26" x2="44" y2="26" stroke="currentColor" stroke-width="2.5"/>' },
  { title: "Left Margin", hi: "बायां हाशिया", desc: "Planning horizon, aesthetic discipline & time orientation.", svg: '<line x1="12" y1="6" x2="12" y2="34" stroke="#d97706" stroke-width="2"/><line x1="18" y1="12" x2="42" y2="12" stroke="currentColor" stroke-width="2"/><line x1="18" y1="22" x2="38" y2="22" stroke="currentColor" stroke-width="2"/>' },
  { title: "Speed & Rhythm", hi: "लेखन गति", desc: "Words per minute fluidity capturing spontaneous thought speed.", svg: '<path d="M6 24 C14 10, 22 30, 30 14 C34 8, 40 20, 44 16" stroke="currentColor" stroke-width="2.3" fill="none"/>' },
  { title: "T-Bars & I-Dots", hi: "t-बार और i-बिंदु", desc: "Goal ambition height, willpower, and attention to small details.", svg: '<line x1="20" y1="8" x2="20" y2="32" stroke="currentColor" stroke-width="2.5"/><line x1="10" y1="14" x2="34" y2="14" stroke="currentColor" stroke-width="2.5"/><circle cx="38" cy="10" r="2.2" fill="#d97706"/>' },
  { title: "Shirorekha Bar", hi: "शिरोरेखा नियम", desc: "Devanagari/Marathi top-bar continuity showing grounded discipline.", svg: '<line x1="6" y1="11" x2="42" y2="11" stroke="#3730a3" stroke-width="3"/><path d="M12 11 V28 M24 11 V28 M36 11 V28" stroke="currentColor" stroke-width="2"/>' },
];

const SIGNATURE_DECODER_DATA = {
  "Underlined": {
    title: "Underlined Signature (रेखांकित हस्ताक्षर)",
    summary: "Signals strong self-confidence, personal accountability, and a clear desire for recognition on formal records.",
    traits: [
      "Strong pride in achievements and leadership presence",
      "Clear boundaries with colleagues and stakeholders",
      "Single clean underline conveys healthy ambition",
      "Well-suited to Indian PAN, Aadhaar, and bank cheques when letters remain clear",
    ],
    svg: `<svg width="240" height="72" viewBox="0 0 240 72"><path d="M24 44 C32 14, 46 18, 44 42 C52 28, 66 30, 72 42 C82 26, 98 30, 108 42 C118 32, 138 30, 165 40" stroke="#1e293b" stroke-width="2.6" fill="none" stroke-linecap="round"/><path d="M22 54 L182 51" stroke="#d97706" stroke-width="2.8" stroke-linecap="round"/></svg>`,
  },
  "Encircled": {
    title: "Encircled Signature (घेरे में हस्ताक्षर)",
    summary: "Reflects a protective, self-reliant boundary around personal life, prioritizing deep trust before opening up.",
    traits: [
      "Protective instinct toward family and core circle",
      "Methodical risk evaluation in business agreements",
      "Loyal and dependable once mutual trust is established",
      "Avoid letting circular loops obscure initials on bank KYC scans",
    ],
    svg: `<svg width="240" height="72" viewBox="0 0 240 72"><ellipse cx="118" cy="36" rx="84" ry="25" stroke="#3730a3" stroke-width="2.2" fill="none"/><path d="M62 42 C72 20, 82 24, 84 42 C94 30, 106 32, 114 42 C126 30, 142 32, 158 40" stroke="#1e293b" stroke-width="2.5" fill="none" stroke-linecap="round"/></svg>`,
  },
  "Simple & Clear": {
    title: "Simple & Clear Signature (सरल और स्पष्ट)",
    summary: "Authentic, transparent, and approachable—matching your private handwriting and earning effortless institutional trust.",
    traits: [
      "Strong alignment between inner self and public persona",
      "High clarity for offer letters, recruiters, and clients",
      "Balanced confidence without ego inflation",
      "Gold standard for Indian banking cheques and property registration",
    ],
    svg: `<svg width="240" height="72" viewBox="0 0 240 72"><text x="36" y="46" font-family="Georgia, serif" font-style="italic" font-size="30" fill="#1e293b">Rohan Gadher</text></svg>`,
  },
  "Ornate / Artistic": {
    title: "Ornate / Artistic Signature (कलात्मक हस्ताक्षर)",
    summary: "Expressive, creative, and charismatic style crafted to leave a memorable visual signature on audiences.",
    traits: [
      "Strong visual imagination and originality drive",
      "Persuasive communicator suited for design, media, or entrepreneurship",
      "Expressive loops show conceptual warmth and flair",
      "Maintain steady core initials for repeatable bank verification",
    ],
    svg: `<svg width="240" height="72" viewBox="0 0 240 72"><path d="M30 48 C14 14, 72 8, 56 44 C48 60, 82 18, 98 38 C112 52, 126 20, 146 38 C166 56, 198 16, 210 34" stroke="#1e293b" stroke-width="2.4" fill="none" stroke-linecap="round"/></svg>`,
  },
  "Illegible": {
    title: "Illegible / Speed Signature (त्वरित अस्पष्ट हस्ताक्षर)",
    summary: "Fast-moving strategic mind that prioritizes speed and results over routine paperwork, guarding inner intentions.",
    traits: [
      "Thinks faster than the pen moves during busy schedules",
      "Keeps private feelings guarded behind a swift mark",
      "May rush fine print or minor administrative details",
      "Clarifying just the first capital reduces bank rejection risk",
    ],
    svg: `<svg width="240" height="72" viewBox="0 0 240 72"><path d="M32 42 L54 24 L62 46 L78 28 L88 44 L106 32 L120 42 L154 36 L196 38" stroke="#1e293b" stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  },
  "With a Dot": {
    title: "Signature With a Dot (बिंदु सहित हस्ताक्षर)",
    summary: "Decisive finisher with disciplined attention to closure—signaling finality and strong accountability once committed.",
    traits: [
      "Marks firm closure on agreements and decisions",
      "High deadline reliability and detail awareness",
      "Grounded balance of caution and quiet resolve",
      "Keep the terminal dot crisp on PAN & bank specimens",
    ],
    svg: `<svg width="240" height="72" viewBox="0 0 240 72"><path d="M36 44 C48 16, 62 20, 62 42 C72 28, 92 28, 102 42 C116 30, 144 34, 166 42" stroke="#1e293b" stroke-width="2.5" fill="none" stroke-linecap="round"/><circle cx="182" cy="43" r="4" fill="#d97706"/></svg>`,
  },
};

const FAQ_DATA = [
  ["1. How accurate is Shubh Lekhan's AI handwriting and signature analysis?", "Our hybrid engine pairs PyTorch Deep Learning stroke feature extraction with a Scikit-Learn Random Forest pipeline trained on 1,200 multi-script records (verified at ~89%+ test benchmark accuracy in our SRS) and structured Generative AI synthesis."],
  ["2. Is Shubh Lekhan 100% free and does it require creating an account?", "Yes. All handwriting analysis, signature evaluation, 10-step educational guides, and offline PDF booklets are 100% free with zero login or registration walls."],
  ["3. What happens to the handwriting or signature photo I upload?", "All uploaded PNG/JPG/WEBP images (max 5 MB) are decoded strictly in server RAM and discarded immediately after inference. 0 MB of image data is ever stored on disk."],
  ["4. Does it support Hindi (Devanagari) and Indian regional scripts?", "Yes! It applies Devanagari shirorekha (शिरोरेखा) top-bar consistency rules along with script guidance for Marathi, Gujarati, Bengali, Tamil, and Indian English."],
  ["5. Why does the Signature Analyzer ask for 'Your full name'?", "Handwritten initials often share ambiguous shapes (e.g., cursive R vs P, or M vs N). Your full name anchors NLP first-letter disambiguation accurately."],
  ["6. How should I click the photo for best accuracy?", "Write 3–5 sentences using a dark blue or black pen on plain unruled white A4 paper, and take a sharp overhead photo in balanced natural daylight."],
  ["7. How long does an analysis take?", "Signature reports typically generate in 5–15 seconds, and full 15+ trait handwriting reports complete in 10–20 seconds."],
  ["8. How does this help Class 10 & 12 CBSE/ICSE students and parents?", "It flags exam stress indicators (heavy pressure, descending baselines, crowded spacing), reveals primary learning styles, and suggests gentle focus-building penmanship habits."],
  ["9. Can HR & corporate teams use Shubh Lekhan?", "HR teams use our Certified Expert Desk for supplementary personality awareness and corporate handwriting workshops, never as a sole discriminatory hiring filter."],
  ["10. What Indian banking or legal signature tips matter most?", "Keep your specimen signature consistent, reasonably legible, and anchored on a clear first initial across PAN, Aadhaar, cheques, and property papers."],
  ["11. Is Shubh Lekhan a medical, psychiatric, or forensic service?", "No. All content is strictly for educational and self-reflection purposes—not a medical, psychological, or legal forensic diagnosis."],
  ["12. How do I reach a certified graphologist for 1-on-1 guidance?", "Submit the Expert Consultation form above or contact us Mon–Sat 9 AM–7 PM IST at +91 76210 68606 (Call/WhatsApp) or shubhlekhan.help@gmail.com (24-hr SLA)."],
];

const TESTIMONIALS = [
  { name: "Aarav Deshmukh", city: "Mumbai", role: "Class 12 CBSE Student", quote: "Spotting my heavy pen pressure and downward baseline before board mocks helped me fix my writing posture and stay much calmer during 3-hour papers." },
  { name: "Meera Nair", city: "Kochi", role: "Parent & School Educator", quote: "The 10-Step Guide and downloadable PDF booklet made it effortless to understand my daughter's Visual learning style without needing any account." },
  { name: "Siddharth Kulkarni", city: "Bangalore", role: "Senior Software Engineer", quote: "I checked my signature before signing new offer documents and PAN updates. The 6-Tab Signature Decoder was spot-on about first-letter clarity." },
  { name: "Priya Sharma", city: "Delhi", role: "HR & People Ops Lead", quote: "We booked a corporate handwriting awareness session via the Expert Desk—insightful, ethical, and completely free of jargon." },
  { name: "Kavya Patel", city: "Ahmedabad", role: "B.Tech Student", quote: "Loved seeing my Gujarati and English writing traits analyzed side by side, plus the bilingual Hindi toggle made it easy to share with my parents." },
  { name: "Raghavendra Singh", city: "Jaipur", role: "Chartered Accountant", quote: "Practical Indian banking advice for cheques and KYC signatures, backed by real Scikit-Learn and computer vision transparency." },
];

const PROMPT_SAMPLES = {
  "English": `SYSTEM: You are Shubh Lekhan AI, an educational Indian graphology & multi-script analyst.\nRespect Devanagari shirorekha rules, CBSE/ICSE student context, and Indian PAN/banking conventions.\n\nUSER: Analyze handwriting for 'Aarav Deshmukh' (Script: English).\nNLP Script Rule: Latin baseline, t-bar elevation, i-dot precision, slant & cursive/print joins.\nDeep Learning Stroke Metrics: horizontal=0.29, vertical=0.31, curvature=0.46, sharpness=0.78.\nML Verification (Random Forest): Analytical & Detail-Oriented (84.5% confidence).\nSynthesize 15+ traits, learning style, exam stress load & career alignment.`,
  "Hindi (Devanagari)": `SYSTEM: You are Shubh Lekhan AI, an educational Indian graphology & multi-script analyst.\nEvaluate Devanagari shirorekha (शिरोरेखा) top-bar continuity without Western bias.\n\nUSER: Analyze handwriting for 'प्रिया शर्मा' (Script: Hindi (Devanagari)).\nNLP Script Rule: Devanagari shirorekha top-bar continuity, matra placement & vertical stems.\nExtracted Metrics: letter_size=3.45mm, slant=+2.1°, shirorekha_consistency=0.84, pressure=0.61.\nML Verification (Random Forest): Optimistic & Ambitious (81.2% confidence).\nGenerate bilingual EN/Hindi summary with calm writing habits.`,
  "Signature": `SYSTEM: You are Shubh Lekhan AI Signature Decoder.\nDisambiguate initial character strictly using user's provided Full Name.\n\nUSER: Analyze public signature for 'Rohan Mahesh Gadher' (Initial: 'R' vs 'P').\nDetected Style: Underlined (underline_score=0.62, first_letter_dominance=1.75x).\nEvaluate First Impression, Mirror of Your Mind, and Indian Legal/Banking consistency (PAN, Aadhaar, Cheques).`,
};

let currentLang = "en";
let hwSelectedFile = null;
let sigSelectedFile = null;

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("sl_theme", theme);
  const icon = document.getElementById("theme-icon");
  if (icon) icon.textContent = theme === "dark" ? "☀️" : "🌙";
}

function applyLanguage(lang) {
  currentLang = lang;
  localStorage.setItem("sl_lang", lang);
  const dict = TRANSLATIONS[lang] || TRANSLATIONS.en;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.innerHTML = dict[key];
  });
  const lbl = document.getElementById("lang-label");
  if (lbl) lbl.textContent = lang === "en" ? "EN / हिं" : "हिं / EN";
}

function initTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const group = btn.getAttribute("data-tab-group");
      const targetId = btn.getAttribute("data-tab");
      document.querySelectorAll(`.tab-btn[data-tab-group="${group}"]`).forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(`.tab-panel[data-tab-group="${group}"]`).forEach((p) => {
        p.classList.remove("active");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      const panel = document.getElementById(targetId);
      if (panel) panel.classList.add("active");
    });
  });
}

function renderGuidesAndFeatures() {
  const guideGrid = document.getElementById("guide-grid");
  guideGrid.innerHTML = TEN_STEPS.map(
    (s) => `
    <article class="card">
      <div style="display:flex; justify-content:space-between; align-items:center;">
        <span class="step-num">${s.num}</span>
        <span class="hindi-term">${s.hi}</span>
      </div>
      <h4>${s.en}</h4>
      <p class="small muted" style="margin-top:0.35rem;">${s.desc}</p>
    </article>`
  ).join("");

  const featGrid = document.getElementById("features-grid");
  featGrid.innerHTML = TEN_FEATURES.map(
    (f) => `
    <article class="card" style="padding:1.15rem;">
      <div style="color:var(--primary); margin-bottom:0.5rem;">
        <svg width="48" height="36" viewBox="0 0 48 36" aria-hidden="true">${f.svg}</svg>
      </div>
      <h4 style="font-size:0.95rem;">${f.title}</h4>
      <span class="hindi-term">${f.hi}</span>
      <p class="small muted">${f.desc}</p>
    </article>`
  ).join("");
}

function renderSignatureDecoder() {
  const tabContainer = document.getElementById("sig-decoder-tabs");
  const panelContainer = document.getElementById("sig-decoder-panel");
  const keys = Object.keys(SIGNATURE_DECODER_DATA);

  function showStyle(styleKey) {
    const item = SIGNATURE_DECODER_DATA[styleKey];
    tabContainer.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.dataset.style === styleKey);
    });
    const pdfStyleSelect = document.getElementById("sig-pdf-style");
    if (pdfStyleSelect) pdfStyleSelect.value = styleKey;
    panelContainer.innerHTML = `
      <div class="grid-2" style="align-items:center;">
        <div>
          <div class="sig-svg-box">${item.svg}</div>
          <p class="small muted">${item.summary}</p>
        </div>
        <div>
          <h4 style="margin-bottom:0.6rem;">${item.title}</h4>
          <ul style="margin-left:1.2rem; font-size:0.9rem; color:var(--text-muted);">
            ${item.traits.map((t) => `<li style="margin-bottom:0.35rem;">${t}</li>`).join("")}
          </ul>
        </div>
      </div>`;
  }

  tabContainer.innerHTML = keys
    .map((k, idx) => `<button type="button" class="tab-btn ${idx === 0 ? "active" : ""}" data-style="${k}">${k}</button>`)
    .join("");
  tabContainer.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => showStyle(btn.dataset.style));
  });
  showStyle(keys[0]);
}

function renderFAQAndTestimonials() {
  const faqList = document.getElementById("faq-list");
  faqList.innerHTML = FAQ_DATA.map(
    ([q, a], i) => `
    <div class="faq-item ${i === 0 ? "open" : ""}">
      <button type="button" class="faq-trigger" aria-expanded="${i === 0 ? "true" : "false"}">
        <span>${q}</span>
        <span>${i === 0 ? "−" : "+"}</span>
      </button>
      <div class="faq-answer">${a}</div>
    </div>`
  ).join("");

  faqList.querySelectorAll(".faq-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const parent = btn.closest(".faq-item");
      const willOpen = !parent.classList.contains("open");
      parent.classList.toggle("open", willOpen);
      btn.setAttribute("aria-expanded", String(willOpen));
      btn.lastElementChild.textContent = willOpen ? "−" : "+";
    });
  });

  const testGrid = document.getElementById("testimonials-grid");
  testGrid.innerHTML = TESTIMONIALS.map(
    (t) => `
    <article class="card">
      <div style="color:var(--accent); font-size:0.9rem; margin-bottom:0.45rem;">★★★★★</div>
      <p class="small" style="margin-bottom:0.9rem;">"${t.quote}"</p>
      <div style="font-weight:800; font-size:0.9rem;">${t.name}</div>
      <div class="small muted">${t.role} • ${t.city}</div>
    </article>`
  ).join("");
}

function validateFileInput(fileList) {
  if (!fileList || fileList.length === 0) return { ok: false, error: "Please choose a handwriting/signature image." };
  if (fileList.length > 1) return { ok: false, error: "Single-file limit: upload only one photo at a time." };
  const file = fileList[0];
  const allowed = ["image/png", "image/jpeg", "image/webp"];
  if (!allowed.includes(file.type)) {
    return { ok: false, error: "Unsupported format. Only PNG, JPG/JPEG, and WEBP are allowed." };
  }
  if (file.size > 5 * 1024 * 1024) {
    return { ok: false, error: `File is ${(file.size / (1024 * 1024)).toFixed(2)} MB. Hard limit is 5 MB.` };
  }
  return { ok: true, file };
}

function bindUploader({ nameId, fileId, dropzoneId, previewId, errorId, submitId, onValidFile }) {
  const nameInput = document.getElementById(nameId);
  const fileInput = document.getElementById(fileId);
  const dropzone = document.getElementById(dropzoneId);
  const previewBox = document.getElementById(previewId);
  const errorBox = document.getElementById(errorId);
  const submitBtn = document.getElementById(submitId);
  let validFile = null;

  function refreshSubmit() {
    const validName = nameInput.value.trim().length >= 2;
    submitBtn.disabled = !(validName && validFile);
  }

  function handleFiles(files) {
    const res = validateFileInput(files);
    if (!res.ok) {
      validFile = null;
      onValidFile(null);
      errorBox.textContent = res.error;
      errorBox.style.display = "block";
      previewBox.style.display = "none";
      refreshSubmit();
      return;
    }
    validFile = res.file;
    onValidFile(validFile);
    errorBox.style.display = "none";
    const reader = new FileReader();
    reader.onload = (e) => {
      previewBox.innerHTML = `
        <img src="${e.target.result}" alt="Uploaded sample preview" />
        <div>
          <strong class="small">${validFile.name}</strong>
          <div class="small muted">${validFile.type} • ${(validFile.size / 1024).toFixed(1)} KB • Ready in RAM</div>
        </div>`;
      previewBox.style.display = "flex";
    };
    reader.readAsDataURL(validFile);
    refreshSubmit();
  }

  nameInput.addEventListener("input", refreshSubmit);
  fileInput.addEventListener("change", (e) => handleFiles(e.target.files));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFiles(e.dataTransfer.files);
  });

  return {
    loadFile: (file) => handleFiles([file]),
  };
}

let latestHwReportPayload = null;
let latestSigReportPayload = null;

async function downloadReportPDF(endpoint, payload, buttonEl, statusEl, prefix) {
  const originalLabel = buttonEl ? buttonEl.textContent : "";
  if (buttonEl) {
    buttonEl.disabled = true;
    buttonEl.textContent = "Generating PDF...";
  }
  try {
    const resp = await fetch(apiUrl(endpoint), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || "Could not generate PDF report.");
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const safeName = (payload.full_name || "Report").replace(/[^A-Za-z0-9_-]+/g, "_");
    link.href = url;
    link.download = `Shubh_Lekhan_${prefix}_${safeName}.pdf`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    if (statusEl) {
      statusEl.className = "alert alert-success";
      statusEl.textContent = `✅ Master ${prefix} Analysis PDF downloaded for ${payload.full_name}.`;
      statusEl.style.display = "block";
    }
  } catch (err) {
    if (statusEl) {
      statusEl.className = "alert alert-error";
      statusEl.textContent = err.message;
      statusEl.style.display = "block";
    } else {
      alert(err.message);
    }
  } finally {
    if (buttonEl) {
      buttonEl.disabled = false;
      buttonEl.textContent = originalLabel;
    }
  }
}

function renderMasterDecoderBlocksHTML(data) {
  const conf = data.confidence_assessment;
  const masterSecs = data.master_decoder_sections || [];
  const mistakes = data.detected_mistakes || [];
  const roadmap = data.correction_roadmap || [];
  const dosDonts = data.dos_and_donts || [];

  const confHtml = conf
    ? `
    <div class="card" style="background:linear-gradient(135deg, var(--primary-soft), var(--accent-soft)); margin:1rem 0; padding:1rem;">
      <h4 style="margin-bottom:0.65rem;">🧠 Master Decoder: Confidence Level &amp; Fearless Assessment</h4>
      <div class="grid-2" style="gap:0.85rem; margin-bottom:0.65rem;">
        <div class="trait-card" style="background:var(--surface);">
          <div class="prob-head"><span>Confidence Level</span><span>${conf.confidence_score}/100</span></div>
          <div class="prob-track"><div class="prob-fill" style="width:${conf.confidence_score}%"></div></div>
          <div class="small" style="font-weight:700; color:var(--primary); margin-top:0.3rem;">${conf.confidence_level}</div>
        </div>
        <div class="trait-card" style="background:var(--surface);">
          <div class="prob-head"><span>Fearless &amp; Boldness Index</span><span>${conf.fearless_score}/100</span></div>
          <div class="prob-track"><div class="prob-fill" style="width:${conf.fearless_score}%"></div></div>
          <div class="small" style="font-weight:700; color:var(--accent); margin-top:0.3rem;">${conf.fearless_status}</div>
        </div>
      </div>
      <p class="small muted">${conf.explanation}</p>
    </div>`
    : "";

  const masterHtml = masterSecs.length
    ? `
    <h4 style="margin:1rem 0 0.5rem;">Master Graphologist Deep-Dive</h4>
    <div class="grid-3" style="gap:0.75rem;">
      ${masterSecs.map((s) => `<div class="trait-card"><strong>${s.heading}</strong><p class="small muted" style="margin-top:0.3rem;">${s.detail}</p></div>`).join("")}
    </div>`
    : "";

  const mistakesHtml = mistakes.length
    ? `
    <h4 style="margin:1.1rem 0 0.5rem;">⚠️ Observed Mistakes &amp; Exact Correction Steps</h4>
    <div style="display:grid; gap:0.65rem;">
      ${mistakes
        .map(
          (m) => `
        <div class="trait-card" style="border-left:4px solid var(--danger);">
          <strong class="small" style="color:var(--danger);">${m.mistake}</strong>
          <p class="small muted" style="margin:0.2rem 0;"><strong>Impact:</strong> ${m.impact}</p>
          <p class="small" style="color:var(--success);"><strong>How to Correct:</strong> ${m.fix}</p>
        </div>`
        )
        .join("")}
    </div>`
    : "";

  const roadmapHtml = roadmap.length
    ? `
    <h4 style="margin:1.1rem 0 0.5rem;">🛠️ Step-by-Step Correction Roadmap &amp; Do's / Don'ts</h4>
    <div style="display:grid; gap:0.55rem; margin-bottom:0.85rem;">
      ${roadmap.map((r) => `<div class="trait-card"><strong>${r.phase}</strong><p class="small muted" style="margin-top:0.2rem;">${r.action}</p></div>`).join("")}
    </div>`
    : "";

  const ddHtml = dosDonts.length
    ? `
    <div class="data-table-wrap">
      <table class="data-table">
        <thead><tr><th>✅ Recommended Practice (DO)</th><th>❌ Habit to Avoid (DON'T)</th></tr></thead>
        <tbody>
          ${dosDonts.map((p) => `<tr><td>${p.do}</td><td>${p.dont}</td></tr>`).join("")}
        </tbody>
      </table>
    </div>`
    : "";

  const cal = data.real_world_calibration;
  const calHtml =
    cal && cal.comparisons && cal.comparisons.length
      ? `
    <h4 style="margin:1.1rem 0 0.5rem;">📊 Real-World Dataset Benchmark Percentiles</h4>
    <p class="small muted" style="margin-bottom:0.5rem;">Calibrated against <strong>${cal.corpus_label}</strong></p>
    <div class="data-table-wrap" style="margin-bottom:0.85rem;">
      <table class="data-table">
        <thead><tr><th>Stroke Metric</th><th>Your Value</th><th>Real Corpus Median</th><th>Percentile</th></tr></thead>
        <tbody>
          ${cal.comparisons
            .map(
              (c) => `<tr><td>${c.metric}</td><td><strong>${c.user_value}</strong></td><td>${c.real_median}</td><td><span class="pill-badge" style="margin:0; font-size:0.72rem;">${c.percentile}th pct</span></td></tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`
      : "";

  return `${confHtml}${masterHtml}${mistakesHtml}${roadmapHtml}${ddHtml}${calHtml}`;
}

function renderHandwritingReportHTML(data) {
  latestHwReportPayload = data;
  const probs = Object.entries(data.class_probabilities || {})
    .map(
      ([cls, pct]) => `
      <div class="prob-row">
        <div class="prob-head"><span>${cls}</span><span>${pct}%</span></div>
        <div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div>
      </div>`
    )
    .join("");

  const traitsHtml = (data.traits || [])
    .slice(0, 16)
    .map(
      (t) => `
      <div class="trait-card">
        <div style="display:flex; justify-content:space-between; gap:0.5rem;">
          <strong class="small">${t.trait}</strong>
          <span class="pill-badge" style="margin:0; font-size:0.7rem; padding:0.15rem 0.5rem;">${t.level}</span>
        </div>
        <div class="small" style="color:var(--accent); font-weight:700; margin:0.2rem 0;">${t.measurement}</div>
        <p class="small muted">${t.meaning}</p>
      </div>`
    )
    .join("");

  const warningsHtml =
    data.quality && data.quality.warnings && data.quality.warnings.length
      ? `<div class="alert alert-warn"><strong>Capture Tips:</strong> ${data.quality.warnings.join(" ")}</div>`
      : "";

  const summaryText = currentLang === "hi" && data.executive_summary_hi ? data.executive_summary_hi : data.executive_summary;

  return `
    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.85rem;">
      <span class="pill-badge" style="margin:0;">${data.archetype} (${data.confidence_pct}%)</span>
      <span class="pill-badge pill-accent" style="margin:0;">Stress: ${data.stress_indicator}</span>
    </div>
    <h3>${data.full_name} — ${data.script_type} Master Report</h3>
    <p class="small muted" style="margin:0.45rem 0 0.85rem;">${summaryText}</p>
    ${warningsHtml}
    <div style="margin:0.85rem 0;">
      <button type="button" class="btn btn-primary btn-sm js-download-hw-pdf">📄 Download Master Handwriting PDF</button>
    </div>
    ${renderMasterDecoderBlocksHTML(data)}
    <div class="card" style="background:var(--surface-muted); padding:1rem; margin:0.9rem 0;">
      <strong class="small">Learning Style:</strong> <span class="small muted">${data.learning_style}</span><br/>
      <strong class="small">Recommended Career Paths:</strong> <span class="small muted">${(data.careers || []).join(" • ")}</span>
    </div>
    <h4 style="margin-bottom:0.55rem;">Scikit-Learn 5-Class Probabilities</h4>
    ${probs}
    <h4 style="margin:1.1rem 0 0.45rem;">15+ Trait Breakdown</h4>
    <div class="trait-grid">${traitsHtml}</div>
    <details style="margin-top:1rem;">
      <summary style="cursor:pointer; font-weight:700; font-size:0.88rem;">Inspect 5-Topic AI Engineering Trace (DL, ML, Prompt, NLP, GenAI)</summary>
      <div class="code-trace" style="margin-top:0.5rem;">${JSON.stringify(data.ai_pipeline_trace, null, 2)}</div>
    </details>
    <div class="alert alert-success" style="margin-top:1rem;">🔒 ${data.storage_notice}</div>
    <p class="small muted" style="margin-top:0.5rem;">${data.disclaimer}</p>`;
}

function renderSignatureReportHTML(data) {
  latestSigReportPayload = data;
  const warningsHtml =
    data.quality && data.quality.warnings && data.quality.warnings.length
      ? `<div class="alert alert-warn"><strong>Capture Tips:</strong> ${data.quality.warnings.join(" ")}</div>`
      : "";
  return `
    <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.75rem;">
      <span class="pill-badge" style="margin:0;">Style: ${data.detected_style}</span>
      <span class="pill-badge pill-accent" style="margin:0;">Stateless RAM</span>
    </div>
    <h3>${data.full_name} — Master Signature Evaluation</h3>
    <p class="small muted" style="margin:0.4rem 0 0.75rem;">${currentLang === "hi" && data.summary_hi ? data.summary_hi : data.summary}</p>
    <div class="alert alert-info">${data.first_letter_disambiguation}</div>
    ${warningsHtml}
    <div style="margin:0.9rem 0;">
      <button type="button" class="btn btn-primary btn-sm js-download-sig-pdf">📄 Download Master Signature Analysis PDF</button>
    </div>
    ${renderMasterDecoderBlocksHTML(data)}
    <h4 style="margin:1rem 0 0.4rem;">Key Signature Traits</h4>
    <ul style="margin-left:1.2rem; font-size:0.88rem; color:var(--text-muted);">
      ${(data.key_traits || []).map((t) => `<li style="margin-bottom:0.3rem;">${t}</li>`).join("")}
    </ul>
    <div class="grid-3" style="margin-top:1rem;">
      <div class="trait-card"><strong>Legal Weight (India)</strong><p class="small muted">${data.indian_context.legal_weight}</p></div>
      <div class="trait-card"><strong>First Impression</strong><p class="small muted">${data.indian_context.first_impression}</p></div>
      <div class="trait-card"><strong>Mirror of Your Mind</strong><p class="small muted">${data.indian_context.mirror_of_mind}</p></div>
    </div>
    <details style="margin-top:1rem;">
      <summary style="cursor:pointer; font-weight:700; font-size:0.88rem;">Inspect AI Pipeline &amp; Prompt Trace</summary>
      <div class="code-trace" style="margin-top:0.5rem;">${JSON.stringify(data.ai_pipeline_trace, null, 2)}</div>
    </details>
    <div class="alert alert-success" style="margin-top:0.9rem;">🔒 ${data.storage_notice}</div>`;
}

function openModal(title, htmlContent) {
  document.getElementById("modal-title").textContent = title;
  document.getElementById("modal-body").innerHTML = htmlContent;
  document.getElementById("modal-backdrop").classList.add("open");
}

function showSampleHandwritingReport() {
  const sample = {
    full_name: "Aarav Deshmukh (Sample)",
    script_type: "English",
    archetype: "Analytical & Detail-Oriented",
    confidence_pct: 84.5,
    stress_indicator: "Low",
    learning_style: "Reading-Writing & Structured Visual Notes",
    careers: ["Software Engineering & Data Science", "Chartered Accountancy", "Pure Sciences Research"],
    executive_summary: "Sample evaluation showing balanced 3.1 mm letter sizing, steady +1.2° baseline, structured left margins (13.8%), and upright logic-driven slant.",
    class_probabilities: {
      "Analytical & Detail-Oriented": 84.5,
      "Optimistic & Ambitious": 9.2,
      "Creative & Intuitive": 3.6,
      "Extrovert & Expressive": 1.8,
      "Cautious & High-Stress": 0.9,
    },
    traits: [
      { trait: "Letter Size (अक्षर का आकार)", level: "Medium", measurement: "3.10 mm", meaning: "Strong focus and academic precision." },
      { trait: "Slant Angle (झुकाव)", level: "Upright", measurement: "-1.5°", meaning: "Balanced emotional control and logical objectivity." },
      { trait: "Baseline (आधार रेखा)", level: "Level", measurement: "+1.2°", meaning: "Calm resilience and steady motivation." },
      { trait: "T-Bar Height (t-बार)", level: "High", measurement: "74%", meaning: "Ambitious academic & personal goals." },
      { trait: "Pen Pressure (दबाव)", level: "Moderate", measurement: "60%", meaning: "Healthy endurance without hand strain." },
      { trait: "Margins (हाशिया)", level: "Balanced", measurement: "13.8%", meaning: "Structured planning and respect for boundaries." },
    ],
    confidence_assessment: {
      confidence_score: 82,
      confidence_level: "High & Self-Assured",
      fearless_score: 76,
      fearless_status: "Fearless & Bold Action-Taker",
      explanation: "Steady upward baseline (+1.2°), elevated t-bar crossings (74%), and firm 60% stroke pressure demonstrate composed confidence and courage under pressure.",
    },
    master_decoder_sections: [
      { heading: "1. Emotional & Cognitive Architecture", detail: "3.10 mm letter footprint with upright -1.5° slant reflects analytical clarity and calm rational judgment." },
      { heading: "2. Confidence & Fearlessness Decoding", detail: "High t-bars (74%) and balanced margins show strong personal conviction without reckless impulsiveness." },
      { heading: "3. Pacing & Stress Resilience", detail: "Moderate 60% ink pressure preserves study stamina across long CBSE/ICSE and competitive exam sessions." },
    ],
    detected_mistakes: [
      { mistake: "Minor End-of-Line Baseline Drift Under Speed", impact: "Long paragraphs written rapidly can soften word-ending precision.", fix: "Pause briefly every 4 lines to re-align the paper margin and lift the baseline +1°." },
    ],
    correction_roadmap: [
      { phase: "Days 1–7: Posture & Pressure Calibration", action: "Write 10 minutes daily on plain white A4 paper at relaxed grip pressure." },
      { phase: "Days 8–14: T-Bar & Spacing Precision", action: "Keep uniform 'o'-width gaps between words and crisp upper-third t-bar crossings." },
      { phase: "Days 15–21: Signature Alignment", action: "Pair structured daily writing with a clear, anchored signature for cohesive persona." },
    ],
    dos_and_donts: [
      { do: "Keep margins steady and letter baselines rising slightly (+1°).", dont: "Don't press excessively hard into the page during timed exams." },
      { do: "Leave clear breathing room between consecutive words.", dont: "Don't rush final letters into flat unreadable tails." },
    ],
    ai_pipeline_trace: {
      topics_applied: ["Machine Learning", "Deep Learning", "Prompt Engineering & Vibe Coding", "NLP", "Generative AI"],
      note: "Live uploads compute full 16 traits and real PyTorch + Scikit-Learn outputs.",
    },
    storage_notice: "Sample preview only — uploaded images are always discarded from RAM (0 MB persisted).",
    disclaimer: "All content is for educational purposes. Not a medical, legal, or psychological diagnosis service.",
  };
  openModal("Sample AI Handwriting Report", renderHandwritingReportHTML(sample));
}

function showSampleSignatureReport() {
  const sample = {
    full_name: "Siddharth Kulkarni (Sample)",
    detected_style: "Underlined",
    summary: "Self-assured public stance with clear initial anchoring and steady confidence on formal documents.",
    first_letter_disambiguation: "Name context 'Siddharth Kulkarni' anchors initial 'S' cleanly with 1.65x first-letter prominence.",
    key_traits: SIGNATURE_DECODER_DATA["Underlined"].traits,
    indian_context: {
      legal_weight: "Well-suited across PAN, Aadhaar, and bank cheque specimens when underline stays below letters.",
      first_impression: "Projects reliability and pride in execution on job offer letters.",
      mirror_of_mind: "Close alignment with steady body handwriting indicates high authenticity.",
    },
    confidence_assessment: {
      confidence_score: 86,
      confidence_level: "High & Authoritative",
      fearless_score: 81,
      fearless_status: "Fearless & Assertive Public Presence",
      explanation: "Prominent 1.65x initial 'S' paired with a clean supportive underline signals decisive ownership and fearless accountability.",
    },
    master_decoder_sections: [
      { heading: "1. First-Impression & Authority", detail: "Clean underline amplifies public authority on offer letters, cheques, and executive correspondence." },
      { heading: "2. Subconscious Guardrails", detail: "Open strokes without encircling cages convey honest transparency and healthy ego boundaries." },
      { heading: "3. Indian Banking & Legal Fit", detail: "Highly repeatable specimen pattern suited for PAN, Aadhaar, and bank mandate checks." },
    ],
    detected_mistakes: [
      { mistake: "Ensure Underline Never Strikes Through Descenders", impact: "Cutting through 'g', 'y', or 'j' tails creates visual self-contradiction.", fix: "Drop the underline 2–3 mm cleanly beneath the lowest baseline stroke." },
    ],
    correction_roadmap: [
      { phase: "Step 1: Anchor First Initial", action: "Keep 'S' 1.6x taller than the trailing lowercase flow." },
      { phase: "Step 2: Lock +3° Upward Lift", action: "Practice 20 consistent signatures with smooth upward momentum." },
      { phase: "Step 3: Clean Underline", action: "End with one steady horizontal/rising line cleanly beneath the name." },
    ],
    dos_and_donts: [
      { do: "Keep your signature consistent across PAN, Aadhaar, and cheques.", dont: "Don't slash backward through your own letters." },
    ],
    ai_pipeline_trace: { topics_applied: ["Deep Learning", "Machine Learning", "Prompt Engineering", "NLP", "Generative AI"] },
    storage_notice: "Sample preview — uploaded images never touch disk (0 MB stored).",
  };
  openModal("Sample AI Signature Report", renderSignatureReportHTML(sample));
}

async function hydrateMLMetrics() {
  let data = STATIC_ML_FALLBACK;
  try {
    const resp = await fetch(apiUrl("/api/ml-metrics"));
    if (resp.ok) data = await resp.json();
  } catch (err) {
    console.warn("Using static ML metrics fallback:", err);
  }
  try {
    const rf = data.models.find((m) => m.model === "Random Forest") || data.models[0];
    if (rf) {
      document.getElementById("hero-ml-acc").textContent = `${rf.accuracy_pct}%`;
    }

    const tbody = document.querySelector("#ml-benchmark-table tbody");
    tbody.innerHTML = data.models
      .map(
        (m) => `
        <tr>
          <td><strong>${m.model}</strong></td>
          <td>${m.accuracy_pct}%</td>
          <td>${m.macro_f1_pct}%</td>
          <td><span class="pill-badge" style="margin:0; font-size:0.72rem;">${m.role}</span></td>
        </tr>`
      )
      .join("");

    const balEl = document.getElementById("ml-class-balance");
    const total = data.dataset_summary.total_records || 1200;
    balEl.innerHTML = Object.entries(data.dataset_summary.class_balance)
      .map(([cls, count]) => {
        const pct = ((count / total) * 100).toFixed(1);
        return `<div class="prob-row"><div class="prob-head"><span>${cls}</span><span>${count} (${pct}%)</span></div><div class="prob-track"><div class="prob-fill" style="width:${pct}%"></div></div></div>`;
      })
      .join("");

    const impEl = document.getElementById("ml-feature-importance");
    const maxImp = Math.max(...data.feature_importance.map((x) => x.importance), 0.15);
    impEl.innerHTML = data.feature_importance
      .map((item) => {
        const widthPct = ((item.importance / maxImp) * 100).toFixed(1);
        return `<div class="prob-row"><div class="prob-head"><span>${item.feature}</span><span>${item.importance.toFixed(3)}</span></div><div class="prob-track"><div class="prob-fill" style="width:${widthPct}%"></div></div></div>`;
      })
      .join("");
  } catch (err) {
    console.warn("Could not load live ML metrics:", err);
  }
}

function initScrollAnimationsAndNav() {
  const progressBar = document.getElementById("scroll-progress");
  const navLinks = Array.from(document.querySelectorAll(".nav-links a[href^='#']"));
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  function updateScrollUI() {
    const scrollTop = window.scrollY;
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    if (progressBar && docHeight > 0) {
      progressBar.style.width = `${Math.min(100, (scrollTop / docHeight) * 100).toFixed(1)}%`;
    }
    let currentId = "home";
    for (const sec of sections) {
      if (sec.offsetTop - 130 <= scrollTop) currentId = sec.id;
    }
    navLinks.forEach((a) => {
      a.classList.toggle("active", a.getAttribute("href") === `#${currentId}`);
    });
  }

  window.addEventListener("scroll", updateScrollUI, { passive: true });
  updateScrollUI();

  // Scroll-reveal observer for cards, steps, and section headers
  const revealTargets = document.querySelectorAll(".section-header, .card, .stat-card, .flow-step, .faq-item");
  revealTargets.forEach((el, idx) => {
    el.classList.add("reveal");
    el.style.setProperty("--stagger", String(idx % 6));
  });

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("in-view");
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );
    revealTargets.forEach((el) => observer.observe(el));
  } else {
    revealTargets.forEach((el) => el.classList.add("in-view"));
  }

  // Smooth metric count-up animation
  document.querySelectorAll("[data-count-target]").forEach((el) => {
    const target = Number(el.getAttribute("data-count-target"));
    const suffix = el.getAttribute("data-count-suffix") || "";
    const duration = 900;
    const start = performance.now();
    function tick(now) {
      const p = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - p, 3);
      const val = Math.round(target * eased).toLocaleString("en-IN");
      el.textContent = `${val}${suffix}`;
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  });
}

async function hydrateRealWorldBenchmarks(hwCtrl, sigCtrl) {
  try {
    let resp = await fetch(apiUrl("/api/real-benchmarks"));
    if (!resp.ok) resp = await fetch("./data/real_world_benchmarks.json");
    if (!resp.ok) return;
    const data = await resp.json();

    const panel = document.getElementById("real-corpus-panel");
    if (panel && data.sources && data.sources.length) {
      const styleChips = Object.entries(data.signature_style_counts || {})
        .map(([k, v]) => `<span class="topic-chip">${k}: ${v}</span>`)
        .join("");
      panel.innerHTML = `
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.75rem;">
          <div>
            <h4>Real-World Calibration Corpus (${data.total_real_handwriting_samples} Handwriting + ${data.total_real_signature_samples} Signatures)</h4>
            <p class="small muted">Empirical baselines extracted via Pillow + PyTorch StrokeVisionEncoder from real scanned human datasets.</p>
          </div>
          <span class="pill-badge pill-accent" style="margin:0;">Empirical Real-World Data</span>
        </div>
        <div class="grid-2" style="gap:1rem;">
          <div class="data-table-wrap">
            <table class="data-table">
              <thead><tr><th>Real Dataset Source</th><th>Samples</th><th>Domain</th></tr></thead>
              <tbody>
                ${data.sources.map((s) => `<tr><td><strong>${s.name}</strong></td><td>${s.samples}</td><td>${s.domain}</td></tr>`).join("")}
              </tbody>
            </table>
          </div>
          <div class="trait-card">
            <strong>Observed Real Signature Distribution (N=${data.total_real_signature_samples})</strong>
            <div class="pipeline-badge-grid" style="margin:0.65rem 0 0;">${styleChips}</div>
          </div>
        </div>`;
    }

    const hwBox = document.getElementById("hw-real-samples");
    const sigBox = document.getElementById("sig-real-samples");
    const samples = data.curated_samples || [];

    if (hwBox) {
      hwBox.innerHTML = samples
        .filter((s) => s.kind === "HW")
        .map(
          (s) =>
            `<button type="button" class="btn btn-sm btn-outline js-load-real-sample" data-kind="HW" data-url="${assetUrl(s.url)}" data-name="${s.suggested_name}" data-script="${s.script_type || "English"}">📄 ${s.label}</button>`
        )
        .join("");
    }
    if (sigBox) {
      sigBox.innerHTML = samples
        .filter((s) => s.kind === "SIG")
        .map(
          (s) =>
            `<button type="button" class="btn btn-sm btn-outline js-load-real-sample" data-kind="SIG" data-url="${assetUrl(s.url)}" data-name="${s.suggested_name}">✒️ ${s.label}</button>`
        )
        .join("");
    }

    document.body.addEventListener("click", async (e) => {
      const btn = e.target.closest(".js-load-real-sample");
      if (!btn) return;
      const orig = btn.textContent;
      btn.disabled = true;
      btn.textContent = "Loading real scan...";
      try {
        const imgResp = await fetch(btn.dataset.url);
        const blob = await imgResp.blob();
        const fileName = btn.dataset.url.split("/").pop() || "real_sample.png";
        const fileObj = new File([blob], fileName, { type: "image/png" });
        if (btn.dataset.kind === "HW") {
          document.getElementById("hw-name").value = btn.dataset.name;
          if (btn.dataset.script) document.getElementById("hw-script").value = btn.dataset.script;
          hwCtrl.loadFile(fileObj);
        } else {
          document.getElementById("sig-name").value = btn.dataset.name;
          sigCtrl.loadFile(fileObj);
        }
      } catch (err) {
        console.warn("Could not load real sample:", err);
      } finally {
        btn.disabled = false;
        btn.textContent = orig;
      }
    });
  } catch (err) {
    console.warn("Could not load real benchmarks:", err);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  applyTheme(localStorage.getItem("sl_theme") || "light");
  applyLanguage(localStorage.getItem("sl_lang") || "en");

  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  });

  document.getElementById("lang-toggle").addEventListener("click", () => {
    applyLanguage(currentLang === "en" ? "hi" : "en");
  });

  const menuBtn = document.getElementById("mobile-menu-btn");
  const drawer = document.getElementById("mobile-drawer");
  menuBtn.addEventListener("click", () => {
    const isOpen = drawer.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", String(isOpen));
  });
  drawer.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => drawer.classList.remove("open")));

  initTabs();
  renderGuidesAndFeatures();
  renderSignatureDecoder();
  renderFAQAndTestimonials();
  hydrateMLMetrics();
  initScrollAnimationsAndNav();

  // Delegate PDF download clicks on dynamic Handwriting & Signature reports and modals
  document.body.addEventListener("click", (e) => {
    const hwPdfBtn = e.target.closest(".js-download-hw-pdf");
    if (hwPdfBtn && latestHwReportPayload) {
      downloadReportPDF("/api/report/handwriting-pdf", latestHwReportPayload, hwPdfBtn, null, "Handwriting");
      return;
    }
    const sigPdfBtn = e.target.closest(".js-download-sig-pdf");
    if (sigPdfBtn && latestSigReportPayload) {
      downloadReportPDF("/api/report/signature-pdf", latestSigReportPayload, sigPdfBtn, null, "Signature");
    }
  });

  // Instant Handwriting Analysis Master PDF Generator form
  document.getElementById("hw-pdf-gen-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const nameVal = document.getElementById("hw-pdf-name").value.trim();
    const scriptVal = document.getElementById("hw-pdf-script").value;
    const archVal = document.getElementById("hw-pdf-archetype").value;
    const statusEl = document.getElementById("hw-pdf-status");
    const btnEl = document.getElementById("hw-pdf-btn");
    if (nameVal.length < 2) {
      statusEl.className = "alert alert-error";
      statusEl.textContent = "Please enter a Full Name (at least 2 characters) to generate the Handwriting PDF.";
      statusEl.style.display = "block";
      return;
    }
    downloadReportPDF(
      "/api/report/handwriting-pdf",
      {
        full_name: nameVal,
        script_type: scriptVal,
        archetype: archVal,
        executive_summary: `${nameVal}'s ${scriptVal} handwriting master dossier highlights the ${archVal} profile with confidence level, fearless index, observed mistakes, and a 21-day correction roadmap.`,
      },
      btnEl,
      statusEl,
      "Handwriting"
    );
  });

  // Instant Signature Analysis Master PDF Generator form
  document.getElementById("sig-pdf-gen-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const nameVal = document.getElementById("sig-pdf-name").value.trim();
    const styleVal = document.getElementById("sig-pdf-style").value;
    const statusEl = document.getElementById("sig-pdf-status");
    const btnEl = document.getElementById("sig-pdf-btn");
    if (nameVal.length < 2) {
      statusEl.className = "alert alert-error";
      statusEl.textContent = "Please enter a Full Name (at least 2 characters) to generate the Signature PDF.";
      statusEl.style.display = "block";
      return;
    }
    downloadReportPDF("/api/report/signature-pdf", { full_name: nameVal, detected_style: styleVal }, btnEl, statusEl, "Signature");
  });

  // Prompt preview switcher
  const promptBox = document.getElementById("prompt-preview-code");
  promptBox.textContent = PROMPT_SAMPLES["English"];
  document.querySelectorAll(".prompt-preview-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      promptBox.textContent = PROMPT_SAMPLES[btn.dataset.script] || PROMPT_SAMPLES["English"];
    });
  });

  // Uploaders
  const hwUploaderCtrl = bindUploader({
    nameId: "hw-name",
    fileId: "hw-file",
    dropzoneId: "hw-dropzone",
    previewId: "hw-preview",
    errorId: "hw-error",
    submitId: "hw-submit",
    onValidFile: (f) => { hwSelectedFile = f; },
  });

  const sigUploaderCtrl = bindUploader({
    nameId: "sig-name",
    fileId: "sig-file",
    dropzoneId: "sig-dropzone",
    previewId: "sig-preview",
    errorId: "sig-error",
    submitId: "sig-submit",
    onValidFile: (f) => { sigSelectedFile = f; },
  });

  hydrateRealWorldBenchmarks(hwUploaderCtrl, sigUploaderCtrl);

  // Handwriting form submission
  document.getElementById("hw-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("hw-submit");
    const errBox = document.getElementById("hw-error");
    const previewBox = document.getElementById("hw-preview");
    if (!hwSelectedFile) return;

    btn.disabled = true;
    btn.textContent = "Analysing in RAM...";
    previewBox.classList.add("scanning");
    errBox.style.display = "none";

    try {
      const fd = new FormData();
      fd.append("full_name", document.getElementById("hw-name").value.trim());
      fd.append("script_type", document.getElementById("hw-script").value);
      fd.append("user_category", document.getElementById("hw-category").value);
      fd.append("image", hwSelectedFile);

      const resp = await fetch(apiUrl("/api/analyze/handwriting"), { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Analysis failed.");

      document.getElementById("hw-result").innerHTML = renderHandwritingReportHTML(data);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.style.display = "block";
    } finally {
      previewBox.classList.remove("scanning");
      btn.disabled = false;
      btn.textContent = TRANSLATIONS[currentLang].btn_analyze_hw;
    }
  });

  // Signature form submission
  document.getElementById("sig-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("sig-submit");
    const errBox = document.getElementById("sig-error");
    const previewBox = document.getElementById("sig-preview");
    if (!sigSelectedFile) return;

    btn.disabled = true;
    btn.textContent = "Decoding Signature...";
    previewBox.classList.add("scanning");
    errBox.style.display = "none";

    try {
      const fd = new FormData();
      fd.append("full_name", document.getElementById("sig-name").value.trim());
      fd.append("image", sigSelectedFile);

      const resp = await fetch(apiUrl("/api/analyze/signature"), { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Signature analysis failed.");

      document.getElementById("sig-result").innerHTML = renderSignatureReportHTML(data);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.style.display = "block";
    } finally {
      previewBox.classList.remove("scanning");
      btn.disabled = false;
      btn.textContent = TRANSLATIONS[currentLang].btn_analyze_sig;
    }
  });

  // Sample modals & legal modals
  document.getElementById("hero-sample-btn").addEventListener("click", showSampleHandwritingReport);
  document.getElementById("hw-sample-btn").addEventListener("click", showSampleHandwritingReport);
  document.getElementById("sig-sample-btn").addEventListener("click", showSampleSignatureReport);

  document.getElementById("open-privacy-btn").addEventListener("click", () => {
    openModal(
      "Privacy Policy — Zero-Storage Guarantee",
      `<p class="small muted"><strong>1. In-Memory Image Handling:</strong> Uploaded handwriting and signature photographs are processed exclusively in transient server RAM (0 MB persisted on disk, databases, or third-party cloud buckets).</p>
       <p class="small muted" style="margin-top:0.65rem;"><strong>2. Zero Mandatory Accounts:</strong> No sign-up, login cookies, or tracking profiles are required to run analyses or download PDFs.</p>
       <p class="small muted" style="margin-top:0.65rem;"><strong>3. Consultation Forms:</strong> Only explicitly submitted Expert Consultation or Quick Inquiry text payloads are logged for 24-hr support follow-up under our zero-spam commitment.</p>`
    );
  });

  document.getElementById("open-disclaimer-btn").addEventListener("click", () => {
    openModal(
      "Educational & Ethical Disclaimer",
      `<div class="alert alert-warn">All content is for educational purposes. Not a medical, legal, or psychological diagnosis service.</div>
       <p class="small muted" style="margin-top:0.75rem;">Shubh Lekhan provides observational handwriting and signature insights alongside quantitative Scikit-Learn &amp; PyTorch research demonstrations. It must never be used as medical advice, psychiatric diagnosis, legal forensic verification, or sole hiring discrimination.</p>`
    );
  });

  document.getElementById("modal-close").addEventListener("click", () => document.getElementById("modal-backdrop").classList.remove("open"));
  document.getElementById("modal-backdrop").addEventListener("click", (e) => {
    if (e.target.id === "modal-backdrop") e.target.classList.remove("open");
  });

  // Expert Consultation 8-Field Form
  document.getElementById("expert-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("expert-feedback");
    const payload = {
      name: document.getElementById("exp-name").value.trim(),
      phone: document.getElementById("exp-phone").value.trim(),
      email: document.getElementById("exp-email").value.trim(),
      city: document.getElementById("exp-city").value.trim(),
      purpose: document.getElementById("exp-purpose").value,
      time: document.getElementById("exp-time").value,
      langpref: document.getElementById("exp-lang").value,
      session_mode: document.getElementById("exp-mode").value,
      message: document.getElementById("exp-message").value.trim(),
    };
    try {
      const resp = await fetch(apiUrl("/api/inquiries/expert"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const res = await resp.json();
      if (!resp.ok) throw new Error(res.error || "Could not submit consultation request.");
      fb.className = "alert alert-success";
      fb.textContent = `✅ ${res.message} Reference: ${res.ref_id} (${res.sla})`;
      fb.style.display = "block";
      e.target.reset();
    } catch (err) {
      fb.className = "alert alert-error";
      fb.textContent = err.message;
      fb.style.display = "block";
    }
  });

  // Contact 4-Field Quick Inquiry Form
  document.getElementById("contact-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("contact-feedback");
    const payload = {
      name: document.getElementById("con-name").value.trim(),
      email: document.getElementById("con-email").value.trim(),
      phone: document.getElementById("con-phone").value.trim(),
      msg: document.getElementById("con-msg").value.trim(),
    };
    try {
      const resp = await fetch(apiUrl("/api/inquiries/contact"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const res = await resp.json();
      if (!resp.ok) throw new Error(res.error || "Submission failed.");
      fb.className = "alert alert-success";
      fb.textContent = `✅ ${res.message} Ref: ${res.ref_id}`;
      fb.style.display = "block";
      e.target.reset();
    } catch (err) {
      fb.className = "alert alert-error";
      fb.textContent = err.message;
      fb.style.display = "block";
    }
  });
});
