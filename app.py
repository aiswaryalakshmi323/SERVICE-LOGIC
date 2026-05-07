import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
import os
import re
import plotly.express as px
from io import BytesIO
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics.pairwise import cosine_similarity

try:
    from deep_translator import GoogleTranslator
    TRANS_AVAILABLE = True
except ImportError:
    TRANS_AVAILABLE = False

# 1. PAGE CONFIG & THEME
st.set_page_config(
    page_title="Service Logic | Diagnostic Suite",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_URL = (
    "https://www.dropbox.com/scl/fi/dgcnt25m81sixhvvf1lpd/final-data.xlsx?rlkey=wdhskr3fq3wce24qxp4fi4r7w&st=yjiz4sqm&dl=1"
)
DB_FILE = "local_expert_logs.json"

st.markdown("""
<style>
  section[data-testid="stSidebar"] { display: none; }
  html, body, .stApp {
    background: linear-gradient(135deg,#09090b 0%,#18181b 40%,#27272a 100%) !important;
    color: #f4f4f5 !important;
  }
  .block-container { max-width: 1100px; margin: auto; padding-top: 2rem; }
  .card {
    background: rgba(24,24,27,0.85); padding: 28px; border-radius: 16px;
    border: 1px solid rgba(161,161,170,0.2);
    box-shadow: 0 8px 30px rgba(0,0,0,0.45);
    backdrop-filter: blur(12px); margin-bottom: 20px;
  }
  .price-display {
    font-size: 4.5rem; font-weight: 800; color: #fff; margin: 0; line-height: 1;
  }
  .badge {
    display: inline-block; padding: 3px 10px; border-radius: 6px;
    font-size: 0.7rem; font-weight: 700; letter-spacing: 1px;
  }
  .badge-ok   { background: rgba(34,197,94,0.15);  color: #4ade80; }
  .badge-warn { background: rgba(245,158,11,0.15); color: #fbbf24; }
  input, textarea, [data-baseweb="select"] {
    background: rgba(255,255,255,0.04) !important;
    color: #fff !important; border-radius: 8px !important;
    border: 1px solid rgba(161,161,170,0.25) !important;
  }
  .stButton > button {
    background: #fff !important; color: #000 !important;
    border-radius: 8px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 1px; height: 3.2rem; width: 100%; border: none;
    transition: 0.2s ease;
  }
  .stButton > button:hover { background: #e4e4e7 !important; transform: translateY(-1px); }
  .stTabs [data-baseweb="tab-list"] { gap: 20px; }
  .stTabs [data-baseweb="tab"] {
    color: #71717a; background: transparent;
    border-radius: 4px 4px 0 0; height: 48px;
  }
  .stTabs [aria-selected="true"] { color: white !important; border-bottom-color: white !important; }
  header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# 2. LANGUAGE SUPPORT
if "lang_iso" not in st.session_state:
    st.session_state.lang_iso = "en"

LANG_MAP = {
    "English": "en", "Hindi / हिंदी": "hi", "Malayalam / മലയാളം": "ml",
    "Tamil / தமிழ்": "ta", "Telugu / తెలుగు": "te", "Kannada / ಕನ್ನಡ": "kn",
    "Bengali / বাংলা": "bn", "Marathi / मराठी": "mr",
}

def tl(text: str) -> str:
    if st.session_state.lang_iso == "en" or not TRANS_AVAILABLE:
        return text
    try:
        return GoogleTranslator(source="auto", target=st.session_state.lang_iso).translate(text)
    except Exception:
        return text

# 3. FAULT NORMALISATION
FAULT_KEYWORDS: dict = {
    "powersupply": [
        "power", "dead", "supply", "invertor", "not turning", "no power",
        "current", "bijli", "short circuit", "on aagunilla", "बंद", "പവർ",
        "doesn't turn", "wont turn",
    ],
    "backlight": [
        "backlight", "dim", "bright", "dark", "full backlight", "no light",
        "black screen", "velicham", "roshni", "andhera", "प्रकाश",
    ],
    "panel": [
        "panel", "screen", "display", "lvds", "blue screen", "crack",
        "line", "vara", "rekha", "patti", "पट्टी", "vertical", "horizontal", "stripe",
    ],
    "motherboard": [
        "motherboard", "logic board", "restart", "logo", "stuck",
        "hanging", "software", "ram", "मदरबोर्ड", "rebooting",
    ],
    "sound": [
        "sound", "audio", "speaker", "voice", "volume", "no sound",
        "shabdam", "awaj", "ध्वनि",
    ],
    "eht": ["eht", "eht cap"],
}

# Fallback medians if a bucket has no training data
_FALLBACK_MEDIANS: dict = {
    ("powersupply","small"):850,  ("powersupply","large"):1700, ("powersupply","ultra"):1550,
    ("backlight",  "small"):2000, ("backlight",  "large"):3800, ("backlight",  "ultra"):4000,
    ("panel",      "small"):1500, ("panel",      "large"):2600, ("panel",      "ultra"):3750,
    ("motherboard","small"):2600, ("motherboard","large"):3500, ("motherboard","ultra"):4250,
    ("sound",      "small"):700,  ("sound",      "large"):1200, ("sound",      "ultra"):1800,
    ("eht",        "small"):900,  ("eht",        "large"):1000, ("eht",        "ultra"):1200,
}

def normalize_fault(raw) -> str:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "unknown"
    t = str(raw).strip().lower()
    for canon, kws in FAULT_KEYWORDS.items():
        if any(k in t for k in kws):
            return canon
    return "unknown"

def size_bracket(size: float) -> str:
    if size >= 46: return "ultra"
    if size >= 33: return "large"
    return "small"

def detect_from_complaint(text: str):
    t = text.lower()
    for canon, kws in FAULT_KEYWORDS.items():
        if any(k in t for k in kws):
            return canon
    return None

# 4. SYSTEM INIT (cached — retrained when records added)
@st.cache_resource(ttl=600)
def init_system():
    # Load remote data
    df_raw = pd.DataFrame()
    try:
        resp = requests.get(DATA_URL, timeout=12)
        if resp.status_code == 200:
            df_raw = pd.read_excel(BytesIO(resp.content), engine="openpyxl")
    except Exception:
        pass

    # Merge local logs safely (FIX #3)
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "r") as fh:
                local_data = json.load(fh)
            if isinstance(local_data, list) and len(local_data) > 0:
                local_df = pd.DataFrame(local_data)
                df_raw = pd.concat([df_raw, local_df], ignore_index=True)
        except Exception:
            pass  # corrupted file → skip silently, never crash

    if df_raw.empty:
        return None

    # Standardise columns
    df_raw.columns = (
        df_raw.columns.astype(str).str.strip().str.lower().str.replace(" ", "_")
    )
    df_raw = df_raw.rename(columns={
        "repair_cost":  "cost",
        "tv_model":     "size",
        "problem_type": "fault",
    })

    for col, default in [("cost",""), ("size",""), ("fault","unknown"),
                          ("brand","UNKNOWN"), ("complaint","")]:
        if col not in df_raw.columns:
            df_raw[col] = default

    # Type coercion  (FIX #1 — complaint NaN before TF-IDF)
    df_raw["cost"]       = pd.to_numeric(df_raw["cost"],  errors="coerce")
    df_raw["size"]       = pd.to_numeric(df_raw["size"],  errors="coerce")
    df_raw["complaint"]  = df_raw["complaint"].fillna("").astype(str)
    df_raw["brand"]      = df_raw["brand"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    # Fix known brand typos
    df_raw["brand"]      = df_raw["brand"].replace({"HISNES": "HISENSE", "VISS": "VISE"})
    # Drop exact duplicates
    df_raw = df_raw.drop_duplicates(subset=["brand", "size", "fault", "cost", "complaint"]).copy()
    df_raw["fault_norm"] = df_raw["fault"].apply(normalize_fault)

    # Training rows = have both cost and size — sort newest last so GB sees recent trend
    train = df_raw.dropna(subset=["cost", "size"]).copy()
    if "date" in train.columns:
        train["_sort_date"] = pd.to_datetime(train["date"], errors="coerce")
        train = train.sort_values("_sort_date", ascending=True).reset_index(drop=True)
    if train.empty:
        return None

    # Recency weights — newer jobs carry more weight (half-life = 1 year)
    if "date" in train.columns:
        train = train.copy()
        train["_date"] = pd.to_datetime(train["date"], errors="coerce")
        ref_date = train["_date"].max()
        days_ago = (ref_date - train["_date"]).dt.days.fillna(730).clip(lower=0)
        train["_w"] = np.exp(-0.693 * days_ago / 365.0)
    else:
        train["_w"] = 1.0

    # Live medians — recency-weighted (FIX #2 + recency pricing)
    medians: dict = {}
    for fault in train["fault_norm"].unique():
        for lo, hi, bkt in [(0, 33, "small"), (33, 46, "large"), (46, 999, "ultra")]:
            sub = train[
                (train["fault_norm"] == fault) &
                (train["size"] >= lo) &
                (train["size"] < hi)
            ].copy()
            if len(sub) > 0:
                w_sum  = sub["_w"].sum()
                w_mean = int((sub["cost"] * sub["_w"]).sum() / w_sum) if w_sum > 0 else int(sub["cost"].median())
                medians[(fault, bkt)] = {"median": w_mean, "n": len(sub)}

    # Fault classifier  (FIX #5 — now includes size as feature)
    tfidf_clf = TfidfVectorizer(ngram_range=(1,2), max_features=2000, stop_words=None)
    prep_clf  = ColumnTransformer([
        ("text", tfidf_clf,                               "complaint"),
        ("cat",  OneHotEncoder(handle_unknown="ignore"),  ["brand"]),
        ("num",  StandardScaler(),                        ["size"]),
    ])
    le_clf = LabelEncoder()
    y_clf  = le_clf.fit_transform(train["fault_norm"])
    clf    = Pipeline([
        ("p", prep_clf),
        ("m", RandomForestClassifier(n_estimators=150, class_weight="balanced", max_depth=10, random_state=42)),
    ])
    clf.fit(train, y_clf)

    # Separate TF-IDF for similarity search
    tfidf_sim = TfidfVectorizer(ngram_range=(1,2), max_features=2000, stop_words=None)
    X_sim     = tfidf_sim.fit_transform(train["complaint"])

    # Price regressor  (RandomForest on fault × brand × size)
    le_f = LabelEncoder().fit(train["fault_norm"])
    le_b = LabelEncoder().fit(train["brand"])
    X_rf = np.column_stack([
        le_f.transform(train["fault_norm"]),
        le_b.transform(train["brand"]),
        train["size"].values,
    ])
    price_rf = RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42,
    ).fit(X_rf, train["cost"].values, sample_weight=train["_w"].values)

    return {
        "clf":       clf,
        "le_clf":    le_clf,
        "tfidf_sim": tfidf_sim,
        "X_sim":     X_sim,
        "price_rf":  price_rf,
        "le_f":      le_f,
        "le_b":      le_b,
        "medians":   medians,
        "df":        train,
        "df_full":   df_raw,
        "n_records": len(train),
    }

system = init_system()

# 5. PREDICTIVE PRICING  (FIX #4 — clamp replaces broken 60/40 blend)
def predict_price(system, brand: str, size: float, fault: str):
    """
    Returns (final_price, low_confidence, historical_median).
    Uses RandomForest clamped to ±40% of the historical median.
    """
    fault_norm  = normalize_fault(fault)
    bkt         = size_bracket(size)

    fallback    = _FALLBACK_MEDIANS.get((fault_norm, bkt), 1500)
    bucket_info = system["medians"].get((fault_norm, bkt), {"median": fallback, "n": 0})
    median      = bucket_info["median"]
    low_conf    = bucket_info["n"] < 3

    le_b        = system["le_b"]
    brand_clean = brand.strip().upper()
    if brand_clean not in le_b.classes_:
        brand_clean = "UNKNOWN" if "UNKNOWN" in le_b.classes_ else le_b.classes_[0]

    try:
        fe     = system["le_f"].transform([fault_norm])[0]
        be     = le_b.transform([brand_clean])[0]
        ml_raw = float(system["price_rf"].predict([[fe, be, size]])[0])
    except Exception:
        ml_raw = float(median)

    price = int(max(median * 0.60, min(median * 1.40, ml_raw)))
    price = max(400, price)
    return price, low_conf, median

# 6. RECEIPT GENERATOR
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

def generate_receipt_pdf_bytes(brand, technology, size, complaint, fault, price, hist_median, sem_conf, n_records):
    now = datetime.now()
    receipt_id = f"SL-{now.strftime('%Y%m%d%H%M%S')}"

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 50

    lines = [
        "SERVICE LOGIC — DIAGNOSTIC RECEIPT",
        "",
        f"Receipt ID   : {receipt_id}",
        f"Date & Time  : {now.strftime('%d %B %Y, %I:%M %p')}",
        "",
        "DEVICE DETAILS",
        f"Brand        : {brand}",
        f"Technology   : {technology}",
        f"Panel Size   : {size}\"",
        "",
        "COMPLAINT",
        f"{complaint}",
        "",
        "DIAGNOSIS",
        f"Detected Fault     : {fault.upper()}",
        f"Semantic Match     : {sem_conf:.1f}%",
        f"Trained on         : {n_records} real cases",
        "",
        "PRICING ESTIMATE",
        f"Predicted Cost     : Rs. {price:,}",
        f"Market Median      : Rs. {hist_median:,}",
        "",
        "* This is a machine-generated estimate only.",
        "* Final cost may vary after physical inspection.",
        "* Powered by Service Logic ML v15.0 (RF Classifier + RF Regressor)",
        "",
        "Thank you for using Service Logic",
    ]

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, lines[0])

    c.setFont("Helvetica", 11)
    y -= 30
    for line in lines[1:]:
        if y < 50:
            c.showPage()
            c.setFont("Helvetica", 11)
            y = height - 50
        c.drawString(50, y, line)
        y -= 18

    c.save()
    buffer.seek(0)
    return buffer.read()

# 7. HEADER
col_title, col_lang = st.columns([3, 1])
with col_title:
    st.markdown("""
    <div style='padding-top:8px;'>
      <h1 style='color:white;font-weight:900;letter-spacing:-1px;
                 font-size:2.6rem;text-transform:uppercase;margin:0;'>
        SERVICE <span style='color:#71717a;'>LOGIC</span>
      </h1>
      <p style='color:#52525b;font-size:0.75rem;font-weight:600;
                letter-spacing:3px;margin:2px 0 0;'>
        TV REPAIR DIAGNOSTIC & PRICING INTELLIGENCE
      </p>
    </div>
    """, unsafe_allow_html=True)

with col_lang:
    lang_choice = st.selectbox("", list(LANG_MAP.keys()), label_visibility="collapsed")
    st.session_state.lang_iso = LANG_MAP[lang_choice]

st.markdown("<div style='margin-bottom:1.2rem;'></div>", unsafe_allow_html=True)

if not system:
    st.error(" Could not load training data. Check your internet connection and restart.")
    st.stop()

tab1, tab2, tab3 = st.tabs([
    tl("Diagnostic Engine"),
    tl("Analytics"),
    tl("Case Archive"),
])

# TAB 1 — DIAGNOSTIC ENGINE
with tab1:
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(
            f'<p style="color:#71717a;font-size:0.7rem;font-weight:700;'
            f'letter-spacing:1.5px;margin-bottom:16px;">{tl("INTAKE FORM")}</p>',
            unsafe_allow_html=True,
        )
        sel_brand = st.selectbox(tl("Brand"), options=sorted(system["df"]["brand"].unique()))
        sel_tech  = st.selectbox(tl("Technology"), ["LED", "LCD", "OLED", "Plasma", "CRT"])
        sel_size  = st.number_input(
            tl("Panel Size (inches)"), min_value=14, max_value=100, value=32, step=1
        )
        sel_comp  = st.text_area(
            tl("Symptom Description"), height=140,
            placeholder=tl("Describe the fault in any language..."),
        )
        run = st.button(tl("ANALYSE CASE"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        if run:
            if not sel_comp.strip():
                st.warning(tl("Please describe the symptom before analysing."))
            else:
                # Fault detection
                detected = detect_from_complaint(sel_comp)
                if not detected:
                    try:
                        pred_idx = system["clf"].predict(
                            pd.DataFrame({
                                "complaint": [sel_comp.lower()],
                                "brand":     [sel_brand],
                                "size":      [float(sel_size)],
                            })
                        )[0]
                        detected = system["le_clf"].inverse_transform([pred_idx])[0]
                    except Exception:
                        detected = "unknown"

                # Price prediction
                price, low_conf, hist_median = predict_price(
                    system, sel_brand, float(sel_size), detected
                )

                # Semantic similarity — fault-first, then size window, then cosine
                q_vec      = system["tfidf_sim"].transform([sel_comp.lower()])
                df_c       = system["df"]
                same_fault = df_c["fault_norm"] == detected
                near_size  = (df_c["size"] >= sel_size - 8) & (df_c["size"] <= sel_size + 8)
                ref_df     = df_c[same_fault & near_size]
                if len(ref_df) < 3:   ref_df = df_c[same_fault]   # relax size
                if len(ref_df) < 3:   ref_df = df_c               # last resort
                ref_X    = system["tfidf_sim"].transform(ref_df["complaint"])
                sims     = cosine_similarity(q_vec, ref_X).flatten()
                sem_conf = float(np.max(sims)) * 100 if sims.size > 0 else 0.0

                badge_html = (
                    '<span class="badge badge-warn"> Low data — estimate indicative</span>'
                    if low_conf else
                    '<span class="badge badge-ok"> Data-backed prediction</span>'
                )

                st.markdown(f"""
                <div class="card" style="text-align:center;">
                  <p style="color:#71717a;letter-spacing:2px;
                             font-size:0.65rem;margin-bottom:4px;">
                    {tl("DETECTED FAULT")}
                  </p>
                  <h2 style="font-weight:800;font-size:2.4rem;
                             color:#fff;margin:0 0 6px;">
                    {tl(detected.upper())}
                  </h2>
                  {badge_html}
                  <div style="margin:20px 0;padding:24px;
                              background:rgba(255,255,255,0.05);
                              border-radius:12px;">
                    <p style="color:#71717a;font-size:0.7rem;
                               letter-spacing:1px;margin-bottom:6px;">
                      {tl("PREDICTED REPAIR COST")}
                    </p>
                    <p class="price-display">₹{price:,}</p>
                    <p style="color:#52525b;font-size:0.65rem;margin-top:8px;">
                      {tl("Market median for this fault + size")}: ₹{hist_median:,}
                    </p>
                  </div>
                  <p style="color:#a1a1aa;font-size:0.8rem;margin:0;">
                    {tl("Semantic match")}: <b>{sem_conf:.1f}%</b>
                    &nbsp;|&nbsp;
                    {tl("Trained on")}: <b>{system['n_records']}</b> {tl("real cases")}
                  </p>
                </div>
                """, unsafe_allow_html=True)

                # Receipt Download
                # Receipt PDF Download
                pdf_bytes = generate_receipt_pdf_bytes(
                    brand=sel_brand,
                    technology=sel_tech,
                    size=sel_size,
                    complaint=sel_comp.strip(),
                    fault=detected,
                    price=price,
                    hist_median=hist_median,
                    sem_conf=sem_conf,
                    n_records=system["n_records"],
                )
                receipt_filename = f"ServiceLogic_Receipt_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"

                st.download_button(
                    label=tl("Download Receipt (PDF)"),
                    data=pdf_bytes,
                    file_name=receipt_filename,
                    mime="application/pdf",
                    use_container_width=True,
                )

                # Historical benchmarks
                if sims.size > 0:
                    top3 = np.argsort(sims)[-3:][::-1]
                    st.markdown(
                        f"<p style='color:#52525b;font-size:0.75rem;"
                        f"font-weight:700;letter-spacing:1px;margin-top:4px;'>"
                        f"{tl('SIMILAR HISTORICAL CASES')}</p>",
                        unsafe_allow_html=True,
                    )
                    for idx in top3:
                        row    = ref_df.iloc[idx]
                        cost_s = f"₹{int(row['cost']):,}" if pd.notna(row["cost"]) else "N/A"
                        st.markdown(
                            f'<div style="background:rgba(255,255,255,0.025);'
                            f'padding:10px 14px;border-radius:8px;margin-bottom:6px;'
                            f'border:1px solid rgba(255,255,255,0.06);font-size:0.85rem;">'
                            f'<b>{row["brand"]}</b> {int(row["size"])}" · '
                            f'{row["fault_norm"].upper()} · {cost_s}</div>',
                            unsafe_allow_html=True,
                        )
        else:
            st.markdown(
                f'<div class="card" style="text-align:center;padding:6rem 2rem;'
                f'border-style:dashed;opacity:0.25;">'
                f'<p style="color:#fff;font-size:1.1rem;font-weight:700;">'
                f'{tl("AWAITING CASE INPUT")}</p></div>',
                unsafe_allow_html=True,
            )

# TAB 2 — ANALYTICS DASHBOARD
with tab2:
    df_plot = system["df"][system["df"]["fault_norm"] != "unknown"].copy()
    n_nan   = system["df_full"]["cost"].isna().sum()

    # Stat cards
    c1, c2, c3, c4 = st.columns(4)
    mode_fault = df_plot["fault_norm"].mode()[0].upper() if not df_plot.empty else "N/A"
    for col, label, val, color in [
        (c1, tl("Total Cases"),        f"{len(df_plot):,}",                  "#a1a1aa"),
        (c2, tl("Avg Repair Cost"),    f"₹{int(df_plot['cost'].mean()):,}",  "#a1a1aa"),
        (c3, tl("Most Common Fault"),  mode_fault,                           "#a1a1aa"),
        (c4, tl("Success Rate"),
            f"{df_plot['repair_success'].mean():.1%}" if "repair_success" in df_plot.columns else "N/A",
            "#4ade80"),
    ]:
        with col:
            st.markdown(
                f'<div class="card" style="text-align:center;padding:18px;">'
                f'<p style="color:#71717a;font-size:0.7rem;font-weight:700;'
                f'letter-spacing:1px;margin-bottom:6px;">{label}</p>'
                f'<p style="color:{color};font-size:1.6rem;font-weight:800;margin:0;">'
                f'{val}</p></div>',
                unsafe_allow_html=True,
            )

    col_a, col_b = st.columns(2)

    with col_a:
        fig1 = px.box(
            df_plot, x="fault_norm", y="cost", color="fault_norm",
            template="plotly_dark",
            labels={"fault_norm": "Fault", "cost": "Repair Cost (₹)"},
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig1.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False, margin=dict(t=40, b=10),
            title=dict(text=tl("Cost Distribution by Fault"), font_color="#a1a1aa"),
        )
        st.plotly_chart(fig1, use_container_width=True)
        if n_nan:
            st.caption(f"ℹ  {n_nan} record(s) excluded — missing cost data")  # FIX #6

    with col_b:
        avg = (
            df_plot.groupby("brand")["cost"].mean()
            .reset_index().sort_values("cost", ascending=False).head(12)
        )
        fig2 = px.bar(
            avg, x="brand", y="cost", template="plotly_dark",
            labels={"brand": "Brand", "cost": "Avg Cost (₹)"},
            color="cost", color_continuous_scale="Greys",
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False, margin=dict(t=40, b=10),
            title=dict(text=tl("Avg Repair Cost by Brand"), font_color="#a1a1aa"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        fault_counts = df_plot["fault_norm"].value_counts().reset_index()
        fault_counts.columns = ["fault", "count"]
        fig3 = px.pie(
            fault_counts, names="fault", values="count", hole=0.55,
            template="plotly_dark",
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(font_color="#a1a1aa"),
            margin=dict(t=40, b=10),
            title=dict(text=tl("Fault Type Distribution"), font_color="#a1a1aa"),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        fig4 = px.scatter(
            df_plot, x="size", y="cost", color="fault_norm",
            template="plotly_dark", opacity=0.75,
            labels={"size": 'Panel Size (")', "cost": "Repair Cost (₹)"},
            color_discrete_sequence=px.colors.qualitative.Set3,
        )
        fig4.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=40, b=10),
            title=dict(text=tl("Cost vs Panel Size"), font_color="#a1a1aa"),
        )
        st.plotly_chart(fig4, use_container_width=True)

# TAB 3 — CASE ARCHIVE
with tab3:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    search  = st.text_input(tl("Search cases..."), placeholder=tl("Brand, fault, cost..."))
    df_show = system["df"][["brand", "size", "fault_norm", "cost", "complaint"]].copy()
    df_show.columns = ["Brand", 'Size"', "Fault", "Cost ₹", "Complaint"]

    if search.strip():
        mask    = df_show.apply(lambda r: search.lower() in str(r).lower(), axis=1)
        df_show = df_show[mask]

    st.dataframe(df_show.sort_index(ascending=False), use_container_width=True, height=340)
    st.caption(f"{len(df_show)} record(s) shown · {system['n_records']} total in training set")

    st.markdown("---")

    with st.expander(tl("Add New Repair Record")):
        with st.form("add_record", clear_on_submit=True):
            r1, r2, r3 = st.columns(3)
            with r1:
                f_brand = st.text_input(tl("Brand")).strip().upper()
            with r2:
                f_size  = st.number_input(tl("Size (inches)"), min_value=14, max_value=100, value=32)
            with r3:
                f_cost  = st.number_input(tl("Final Cost (₹)"), min_value=0, value=1000, step=50)

            f_fault = st.selectbox(
                tl("Fault Category"),
                ["powersupply", "backlight", "panel", "motherboard", "sound", "eht", "unknown"],
            )
            f_comp = st.text_area(tl("Complaint / Description"))

            if st.form_submit_button(tl("Save Record")):
                # FIX #7 — validate all fields before saving
                if not f_brand:
                    st.error(tl("Brand is required."))
                elif not f_comp.strip():
                    st.error(tl("Complaint description is required."))
                elif f_cost <= 0:
                    st.error(tl("Cost must be greater than zero."))
                else:
                    new_rec = {
                        "brand":     f_brand,
                        "size":      float(f_size),
                        "cost":      float(f_cost),
                        "fault":     f_fault,
                        "complaint": f_comp.strip().lower(),
                    }
                    history = []
                    if os.path.exists(DB_FILE):
                        try:
                            with open(DB_FILE, "r") as fh:
                                history = json.load(fh)
                        except Exception:
                            history = []
                    history.append(new_rec)
                    with open(DB_FILE, "w") as fh:
                        json.dump(history, fh, indent=2)
                    st.success(tl("Record saved. Model will retrain on next cache refresh."))
                    st.cache_resource.clear()
                    st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("<div style='margin-top:2rem;'></div>", unsafe_allow_html=True)
st.caption(
    f"Service Logic · Predictive ML v15.0 · RF Classifier + RF Regressor · "
    f"{system['n_records']} training records · {datetime.now().strftime('%Y')}"
)