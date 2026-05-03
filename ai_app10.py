import streamlit as st
st.set_page_config(
    page_title="Well Log Digitizer | Ministry of Oil",
    layout="wide",
    page_icon="🛢️",
    initial_sidebar_state="expanded",
)

import os, io, re, tempfile
from datetime import datetime
import numpy as np
import cv2
import joblib
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import lasio
import pytesseract
from scipy.interpolate import interp1d
from pdf2image import convert_from_bytes
from PIL import Image as PILImage
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, PageBreak, Table, TableStyle,
    Image as RLImage,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

# ─── UI & Styles ──────────────────────────────────────────────────────────────
from ui_styles import (
    apply_custom_styles, render_top_header, render_sidebar_header,
    sb_section, card_start, card_end, G, LG
)

apply_custom_styles()
render_top_header()
def clean_nan(x):
    return pd.Series(x).interpolate().bfill().ffill().values
# ─── curve configuration ─────────────────────────────────────────────────────
# HSV masks, physical value ranges (left-edge → right-edge of track),
# and display attributes for each curve.
CURVE_CONFIG = {
    "GR": {
        "hsv_lo": [30,  40, 40], "hsv_hi": [90,  255, 255],
        "hsv_lo2": None,          "hsv_hi2": None,
        "vrange": (0.0,  150.0),  "unit": "GAPI",  "desc": "Gamma Ray",
        "api_code": "45 310 01 00 00", "color": "#1a7a4a", "lw": 1.8, "scale": "linear"
    },
    "NPHI": {
        "hsv_lo": [115, 80, 50], "hsv_hi": [135, 255, 255],
        "hsv_lo2": None,          "hsv_hi2": None,
        "vrange": (0.45, -0.15),  "unit": "V/V",   "desc": "Neutron Porosity",
        "api_code": "42 890 00 00 00", "color": "#2196F3", "lw": 1.5, "scale": "linear"
    },
    "RHOB": {
        "hsv_lo": [0,   80, 50], "hsv_hi": [12,  255, 255],
        "hsv_lo2": [165, 80, 50], "hsv_hi2": [180, 255, 255],
        "vrange": (1.95, 2.95),   "unit": "G/C3",  "desc": "Bulk Density",
        "api_code": "42 356 01 00 00", "color": "#e74c3c", "lw": 1.5, "scale": "linear"
    },
    "DT": {
        "hsv_lo": [95,  80, 50], "hsv_hi": [112, 255, 255],
        "hsv_lo2": None,          "hsv_hi2": None,
        "vrange": (140.0, 40.0),  "unit": "US/FT", "desc": "Sonic Travel Time",
        "api_code": "60 520 01 00 00", "color": "#9C27B0", "lw": 1.5, "scale": "linear"
    },
    "LLD": {
        "hsv_lo": [0, 0, 0],     "hsv_hi": [180, 255, 30], # Black
        "hsv_lo2": None,          "hsv_hi2": None,
        "vrange": (0.2, 2000.0),  "unit": "OHMM",  "desc": "Deep Resistivity",
        "api_code": "07 100 01 00 00", "color": "#000000", "lw": 1.5, "scale": "log"
    },
}

CURVE_SYNONYMS = {
    "GR":   ["GR",   "GAM",  "SGR",  "GARI", "GR_COR",  "GR_EDTC"],
    "NPHI": ["NPHI", "NEU",  "NPOR", "CNC",  "TNPH"],
    "RHOB": ["RHOB", "DEN",  "ZDEN", "ROBB", "RHOZ"],
    "DT":   ["DT",   "AC",   "SONIC","DTL",  "DTCO"],
    "LLD":  ["LLD",  "RT",   "RESD","ILD",   "IDPH", "AT90"],
}

CURVES = ["GR", "LLD", "NPHI", "RHOB", "DT"]

# ─── session state defaults ───────────────────────────────────────────────────
_defaults = {
    "page": "home", "img": None, "depth": None,
    "processed": False, "depth_fallback": False,
    "upload_name": "well_log_ai", "metrics": {},
    "extract_debug": {},
}
for _c in CURVES:
    _defaults.update({
        f"raw_{_c}": None, f"ai_{_c}": None,
        f"final_{_c}": None, f"las_{_c}": None, f"has_{_c}": False,
    })
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── paths ────────────────────────────────────────────────────────────────────
MODEL_DIR    = r"D:\project_folder\new Ai\version of logs for sved\lasPrg\well_ai_factory_v5"
POPPLER_PATH = r"C:\poppler\Library\bin"

# ─── model loading ────────────────────────────────────────────────────────────
@st.cache_resource
def load_all_engines():
    engines = {}
    for c in CURVES:
        pm  = os.path.join(MODEL_DIR, f"{c}_model.h5")
        psx = os.path.join(MODEL_DIR, f"{c}_sc_x.pkl")
        psy = os.path.join(MODEL_DIR, f"{c}_sc_y.pkl")
        if all(os.path.exists(p) for p in [pm, psx, psy]):
            engines[c] = (
                tf.keras.models.load_model(pm, compile=False),
                joblib.load(psx),
                joblib.load(psy),
            )
    return engines

engines = load_all_engines()

# ─── depth helpers ────────────────────────────────────────────────────────────
def depth_calibration(ai_depth, las_depth):
    shift = np.mean(las_depth - ai_depth)
    return ai_depth + shift
def detect_grid(img):
    gray  = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=200, maxLineGap=10)
    ys = []
    if lines is not None:
        for l in lines:
            _, y1, _, y2 = l[0]
            if abs(y1 - y2) < 3:
                ys.append(y1)
    ys = sorted(ys)
    clean = []
    for y in ys:
        if not clean or abs(y - clean[-1]) > 10:
            clean.append(y)
    if len(clean) < 2:
        return None, None
    return clean, float(np.median(np.diff(clean)))

def build_depth(lines, spacing, n, d0=3800, step=25):
    y0 = lines[0]
    return np.array([d0 + ((i - y0) / spacing) * step for i in range(n)])

def refine_ocr(img, depth):
    try:
        text = pytesseract.image_to_string(img)
        nums = [int(n) for n in re.findall(r"\d{4}", text) if 3000 < int(n) < 5000]
        if nums:
            return depth + (np.mean(nums) - np.mean(depth))
    except Exception:
        pass
    return depth
def build_depth_v2(n, d0, m_px):
    """Builds depth array using detected scale (meters per pixel)."""
    return np.array([d0 + i * m_px for i in range(n)])

# ─── curve extraction ─────────────────────────────────────────────────────────
# Minimum fraction of rows that must contain colored pixels for curve to be valid
EXTRACT_THRESH = {
    "GR":   0.05,
    "NPHI": 0.05,
    "RHOB": 0.05,
    "DT":   0.10,
    "LLD":  0.25, # High threshold to avoid grid lines/text noise
}

def _build_mask(img_rgb, curve):
    cfg = CURVE_CONFIG[curve]
    hsv  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(cfg["hsv_lo"]), np.array(cfg["hsv_hi"]))
    if cfg["hsv_lo2"] is not None:
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(hsv, np.array(cfg["hsv_lo2"]), np.array(cfg["hsv_hi2"])),
        )
    return mask


def extract_curve_from_img(img_rgb, curve):
    """
    Restore stable percentile-based mapping for maximum accuracy.
    """
    mask = _build_mask(img_rgb, curve)

    raw   = []
    valid = 0
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    for r in range(mask.shape[0]):
        idx = np.where(mask[r] > 0)[0]
        if len(idx) > 0:
            weights = mask[r][idx].astype(float)
            x = np.sum(idx * weights) / (np.sum(weights) + 1e-6)
            raw.append(float(x))
            valid += 1
            
        else:
            raw.append(np.nan)

    pct = valid / max(len(raw), 1)
    if pct < EXTRACT_THRESH[curve]:
        return None, pct

    raw_s = pd.Series(raw)
    raw_filled = raw_s.interpolate(limit_direction="both").bfill().ffill().values
    
    # 🔥 clamp أولاً
    raw_filled = np.clip(raw_filled, np.percentile(raw_filled, 2), np.percentile(raw_filled, 98))

    # 🔥 scale مضبوط
    normalized = v_lo + (raw_filled - raw_filled.min()) / (raw_filled.max() - raw_filled.min() + 1e-6) * (v_hi - v_lo)
    if abs(p2 - p1) < 1.0:
        return None, pct

    v_lo, v_hi = CURVE_CONFIG[curve]["vrange"]
    scale_type = CURVE_CONFIG[curve].get("scale", "linear")
    
    if scale_type == "log":
        # Logarithmic mapping: val = 10^(log10(v_lo) + fraction * (log10(v_hi) - log10(v_lo)))
        l_lo = np.log10(v_lo)
        l_hi = np.log10(v_hi)
        normalized = 10**(l_lo + (raw_filled - p1) / (p2 - p1) * (l_hi - l_lo))
    else:
        # Linear mapping (Standard)
        normalized  = v_lo + (raw_filled - p1) / (p2 - p1) * (v_hi - v_lo)
        
    return savgol_filter(normalized, 11, 2) if len(normalized) >= 11 else normalized, pct

def smart_extract_all(img_rgb):
    """
    Independent multi-curve extraction for GR, NPHI, RHOB, and DT.
    No clipping or restrictive pairing - fully automatic.
    """
    results = {}
    THR = EXTRACT_THRESH

    for c in CURVES:
        val, pct = extract_curve_from_img(img_rgb, c)
        if val is not None and pct >= THR[c]:
            results[c] = (val, pct)
        else:
            results[c] = (None, 0.0)

    return results

# ─── AI model runner ──────────────────────────────────────────────────────────
def run_ai_model(raw, curve):
    """Run the AI model for a given curve. Falls back to raw values on error."""
    if curve not in engines:
        return raw.copy()
    try:
        m, sc_x, sc_y = engines[curve]
        x   = sc_x.transform(raw.reshape(-1, 1)).flatten()
        pad = np.pad(x, (24, 24), "symmetric")
        X   = np.array([pad[i:i+48] for i in range(len(raw))])[..., None]
        y   = sc_y.inverse_transform(m(X, training=False).numpy()).flatten()
        return savgol_filter(y, 11, 2)
    except Exception:
        return raw.copy()

# ─── calibration helpers ──────────────────────────────────────────────────────
def quantile_calibration(ai, ref):
    qa = np.percentile(ai,  [5, 50, 95])
    qr = np.percentile(ref, [5, 50, 95])
    scale  = (qr[2] - qr[0]) / (qa[2] - qa[0] + 1e-6)
    offset = qr[1] - scale * qa[1]
    return scale, offset

def local_refinement(ai, ref):
    n = len(ai)
    win = min(31, n if n % 2 == 1 else max(n - 1, 1))
    if win < 5:
        return ai
    return ai + savgol_filter(ref - ai, win, 3)

def find_las_key(las_obj, curve):
    for col in las_obj.keys():
        if any(s in col.upper() for s in CURVE_SYNONYMS[curve]):
            return col
    return None

# ─── export helpers ───────────────────────────────────────────────────────────
def make_csv(depth, ss):
    d = {"Depth_m": depth}
    for c in CURVES:
        if ss[f"has_{c}"]:
            d[f"{c}_AI"] = ss[f"final_{c}"]
            if ss[f"las_{c}"] is not None:
                d[f"{c}_LAS_Ref"] = ss[f"las_{c}"]
                d[f"{c}_Error"]   = ss[f"las_{c}"] - ss[f"final_{c}"]
    return pd.DataFrame(d).to_csv(index=False).encode("utf-8")


def make_las(depth, ss):
    curve_names = ["DEPT"]
    arrays      = [depth]
    units       = ["M"]
    codes       = [""]
    descs       = ["Depth"]

    for c in CURVES:
        if not ss[f"has_{c}"]:
            continue
        cfg = CURVE_CONFIG[c]
        curve_names.append(c)
        arrays.append(ss[f"final_{c}"])
        units.append(cfg["unit"])
        codes.append(cfg["api_code"])
        descs.append(f"{cfg['desc']} - AI Digitized")
        if ss[f"las_{c}"] is not None:
            curve_names.append(f"{c}_REF")
            arrays.append(ss[f"las_{c}"])
            units.append(cfg["unit"])
            codes.append(cfg["api_code"])
            descs.append(f"{cfg['desc']} - LAS Reference")

    strt = float(depth[0])
    stop = float(depth[-1])
    step = float(np.median(np.diff(depth))) if len(depth) > 1 else 0.1
    date = datetime.now().strftime("%Y-%m-%d")
    null = -999.25
    DEC  = 4
    W    = 14
    SEP  = "#" + "-" * 79

    lines = []
    lines += [
        "~VERSION INFORMATION",
        " VERS.                  2.0                    : CWLS Log ASCII Standard - VERSION 2.0",
        " WRAP.                   NO                    : ONE LINE PER DEPTH STEP",
        " DLM .                SPACE                    : DELIMITING CHARACTER",
        "",
    ]
    lines += [
        "~WELL INFORMATION",
        "#MNEM.UNIT              DATA                       DESCRIPTION",
        SEP,
        f" STRT.M    {strt:>20.4f}                    : START DEPTH",
        f" STOP.M    {stop:>20.4f}                    : STOP DEPTH",
        f" STEP.M    {step:>20.4f}                    : STEP",
        f" NULL.     {null:>20.5f}                    : NULL VALUE",
        f" COMP.     {'Ministry of Oil - Iraq':<20}                    : COMPANY",
        f" WELL.     {ss['upload_name'][:20]:<20}                    : WELL NAME",
        f" FLD .     {'':<20}                    : FIELD",
        f" LOC .     {'':<20}                    : LOCATION",
        f" CTRY.     {'Iraq':<20}                    : COUNTRY",
        f" SRVC.     {'Well Log Digitizer Pro v2':<20}                    : SERVICE COMPANY",
        f" DATE.     {date:<20}                    : LOG DATE",
        f" UWI .     {'':<20}                    : UNIQUE WELL ID",
        "",
    ]
    lines += ["~CURVE INFORMATION", "#MNEM.UNIT              API CODES                  DESCRIPTION", SEP]
    for i, (cn, u, code, desc) in enumerate(zip(curve_names, units, codes, descs), 1):
        lines.append(f" {cn:<8}.{u:<6}  {code:<24}   : {i}  {desc}")
    lines.append("")
    lines += [
        "~PARAMETER INFORMATION",
        "#MNEM.UNIT              VALUE                      DESCRIPTION",
        SEP,
        " RUN .                            1               : RUN NUMBER",
        " EKB .M                      0.0000               : ELEVATION KELLY BUSHING",
        " MUD .                      UNKNOWN               : MUD TYPE",
        "",
    ]
    lines += [
        "~OTHER",
        f"  Generated by Well Log Digitizer Pro v2 on {date}",
        "  Ministry of Oil - Reservoirs and Fields Development Directorate",
        "  Petroleum Information Department — Republic of Iraq",
        "  Curves: " + ", ".join(c for c in CURVES if ss[f"has_{c}"]),
        "",
    ]
    lines.append("~ASCII")
    lines.append("".join(f"{cn:>{W}}" for cn in curve_names))
    for i in range(len(depth)):
        lines.append("".join(f"{arr[i]:>{W}.{DEC}f}" for arr in arrays))

    return "\n".join(lines).encode("utf-8")


def make_pdf(ss, depth):
    buf    = io.BytesIO()
    doc    = SimpleDocTemplate(buf, rightMargin=40, leftMargin=40,
                               topMargin=50, bottomMargin=40)
    styles = getSampleStyleSheet()
    GRN    = colors.HexColor("#1a7a4a")
    LGC    = colors.HexColor("#e8f5ee")

    T = ParagraphStyle("T", parent=styles["Title"],
                       fontSize=22, textColor=GRN, spaceAfter=4)
    S = ParagraphStyle("S", parent=styles["Normal"],
                       fontSize=11, textColor=colors.grey, spaceAfter=18)
    H = ParagraphStyle("H", parent=styles["Heading2"],
                       textColor=GRN, spaceBefore=14, spaceAfter=8)

    elems = []
    elems.append(Paragraph("Well Log Digitizer", T))
    elems.append(Paragraph(
        "Ministry of Oil · Reservoirs and Fields Development Directorate", S))

    metrics = ss.get("metrics", {})
    if metrics:
        elems.append(Paragraph("Performance Metrics", H))
        data = [["Curve", "MSE", "MAE", "Correlation R"]]
        for c, m in metrics.items():
            data.append([c, f"{m['mse']:.4f}", f"{m['mae']:.4f}", f"{m['corr']:.4f}"])
        tbl = Table(data, colWidths=[100, 100, 100, 130])
        tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), GRN),
            ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
            ("FONTSIZE",      (0, 0), (-1, -1), 11),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, LGC]),
            ("GRID",          (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("TOPPADDING",    (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ]))
        elems.append(tbl)

    # multi-track figure
    avail = [c for c in CURVES if ss[f"has_{c}"]]
    fig = multi_track_figure(depth, ss, avail, h=10)
    elems.append(PageBreak())
    elems.append(Paragraph("Multi-Curve Depth Track", H))
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
    b.seek(0)
    elems.append(RLImage(b, width=480, height=340))
    plt.close(fig)

    doc.build(elems)
    buf.seek(0)
    return buf.read()

# ─── plot helpers ─────────────────────────────────────────────────────────────
def style_ax(ax):
    ax.set_facecolor("#f9fafb")
    ax.grid(alpha=0.28, lw=0.7)
    ax.tick_params(labelsize=8)


def multi_track_figure(depth, ss, available_curves, h=9):
    n = max(len(available_curves), 1)
    fig, axes = plt.subplots(1, n, figsize=(n * 3, h), sharey=True)
    if n == 1:
        axes = [axes]
    for i, c in enumerate(available_curves):
        ax  = axes[i]
        cfg = CURVE_CONFIG[c]
        ax.plot(ss[f"final_{c}"], depth, color=cfg["color"], lw=cfg["lw"], label="AI")
        if ss[f"las_{c}"] is not None:
            ax.plot(ss[f"las_{c}"], depth,
                    color="black", lw=1, ls="--", alpha=0.6, label="Ref")
        ax.invert_yaxis()
        ax.set_xlabel(f"{c} ({cfg['unit']})", fontsize=8)
        if i == 0:
            ax.set_ylabel("Depth (m)", fontsize=8)
        ax.legend(fontsize=7, loc="lower right")
        style_ax(ax)
        ax.set_title(c, fontsize=9, fontweight="bold", color=cfg["color"])
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig


def error_figure(depth, ref, ai, curve, h=5):
    cfg   = CURVE_CONFIG[curve]
    error = ref - ai
    fig, ax = plt.subplots(figsize=(4, h))
    ax.fill_betweenx(depth, error, 0, where=error >= 0,
                     color="#27ae60", alpha=0.45, label="Over")
    ax.fill_betweenx(depth, error, 0, where=error < 0,
                     color="#e74c3c", alpha=0.45, label="Under")
    ax.axvline(0, color="#333", lw=0.8)
    ax.invert_yaxis()
    ax.set_xlabel(f"Error ({cfg['unit']})", fontsize=9)
    ax.set_ylabel("Depth (m)", fontsize=9)
    ax.set_title(f"{curve} Error", fontsize=9)
    ax.legend(fontsize=8)
    style_ax(ax)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig


def scatter_figure(ref, ai, curve):
    cfg = CURVE_CONFIG[curve]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(ref, ai, s=3, color=cfg["color"], alpha=0.5)
    lim = [min(ref.min(), ai.min()), max(ref.max(), ai.max())]
    ax.plot(lim, lim, "r--", lw=1, label="1:1")
    ax.set_xlabel(f"LAS {curve}", fontsize=9)
    ax.set_ylabel(f"AI {curve}", fontsize=9)
    ax.set_title(curve, fontsize=9)
    ax.legend(fontsize=8)
    style_ax(ax)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig
def local_align(ai, ref, window=200):

    aligned = np.zeros_like(ai)

    for i in range(0, len(ai), window):
        j = min(i + window, len(ai))

        a = ai[i:j]
        r = ref[i:j]

        best_shift = 0
        best_corr = -1

        for s in range(-10, 11):
            shifted = np.roll(ai_gr, s)[:n]
            corr = np.corrcoef(ref_gr, shifted)[0,1]
            if np.isnan(corr):
                continue
            if corr > best_corr:
                best_corr = corr
                best_shift = s

        aligned[i:j] = np.roll(a, best_shift)

    return aligned
# ─── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    render_sidebar_header()

    sb_section("Navigation")
    for icon, label, key in [
        ("🏠", "Home",     "home"),
        ("⚙️", "Digitize", "digitize"),
        ("📊", "Results",  "results"),
        ("📤", "Export",   "export"),
    ]:
        if st.button(f"{icon}  {label}", key=f"nav_{key}", use_container_width=True):
            st.session_state.page = key
            st.rerun()

    st.divider()

    sb_section("📁 Load Files")
    pdf_file = st.file_uploader(
        "PDF or image",
        type=["pdf", "tif", "tiff", "jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
    las_file = st.file_uploader(
        "LAS reference (optional)",
        type=["las"],
        label_visibility="collapsed",
    )
    if pdf_file:
        is_pdf = pdf_file.name.lower().endswith(".pdf")
      
        pdf_page = 0
        st.markdown(
            f'<div style="font-size:12px;color:{G};font-weight:700;margin-top:4px;">✓ File ready</div>',
            unsafe_allow_html=True,
        )
    else:
        pdf_page = 7

    st.markdown("")
    if pdf_file and st.button("▶  Run Analysis", use_container_width=True):
        with st.spinner("Running AI analysis on all curves…"):

            # ✅ لا تعيد التحليل مرة ثانية
            # فقط تأكد أن depth محفوظ
            # --- MULTI-PAGE PROCESSING (FINAL FIX) ---

            if pdf_file.name.lower().endswith(".pdf"):

                pages = convert_from_bytes(pdf_file.read(), dpi=200, poppler_path=POPPLER_PATH)

                all_depth = []
                all_curves = {c: [] for c in CURVES}

                for page in pages:

                    img = np.array(page)

                    # --- DEPTH ---
                    grid_lines, spacing = detect_grid(img)
                    if grid_lines is None:
                        depth = np.linspace(3800, 4300, img.shape[0])
                    else:
                        depth = build_depth(grid_lines, spacing, img.shape[0])
                        depth = savgol_filter(depth, 51, 2)
                        depth = refine_ocr(img, depth)

                    # --- EXTRACTION ---
                    extractions = smart_extract_all(img)

                    page_depth_added = False

                    for c in CURVES:
                        raw_val, pct = extractions[c]

                        if raw_val is None:
                            continue

                        n = min(len(depth), len(raw_val))
                        ai_c = run_ai_model(raw_val[:n], c)

                        all_curves[c].append(ai_c[:n])

                        # ✅ أضف depth مرة واحدة فقط لكل صفحة
                        if not page_depth_added:
                            all_depth.append(depth[:n])
                            page_depth_added = True
                # --- MERGE ---
                depth = np.concatenate(all_depth)

                for c in CURVES:
                    if len(all_curves[c]) > 0:
                        merged = np.concatenate(all_curves[c])
                        st.session_state[f"ai_{c}"] = merged
                        st.session_state[f"final_{c}"] = merged.copy()
                        st.session_state[f"has_{c}"] = True
                    else:
                        st.session_state[f"has_{c}"] = False

              # --- FINAL CLEAN MERGE (CORRECT) ---

                # 1. sort
                idx = np.argsort(depth)
                depth = depth[idx]

                for c in CURVES:
                  if st.session_state[f"has_{c}"]:
                      arr = st.session_state[f"ai_{c}"]

                      valid_idx = idx[idx < len(arr)]  # 🔥 هذا هو الحل الحقيقي
                      st.session_state[f"ai_{c}"] = arr[valid_idx]

                # 2. remove duplicates
                _, unique_idx = np.unique(depth, return_index=True)

                depth = depth[unique_idx]

                for c in CURVES:
                    if st.session_state[f"has_{c}"]:
                        arr = st.session_state[f"ai_{c}"]
                        valid_idx = unique_idx[unique_idx < len(arr)]  # 🔥 الحل الصحيح
                        st.session_state[f"ai_{c}"] = arr[valid_idx]
                        st.session_state[f"final_{c}"] = st.session_state[f"ai_{c}"].copy()

                # 3. save
                st.session_state.depth = depth

            # LAS calibration (optional)
            if las_file:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".las") as tmp:
                    tmp.write(las_file.read())
                    las_path = tmp.name
                las_obj = lasio.read(las_path, ignore_header_errors=True)
                d_las   = np.array(las_obj.index)
                d_ai    = st.session_state.depth

                # --- build a single merged depth grid from all available LAS curves ---
                ai_base = {"depth": d_ai}
                las_base = {"depth": d_las}
                for c in CURVES:
                    if st.session_state[f"has_{c}"]:
                        lkey = find_las_key(las_obj, c)
                        if lkey:
                            ai_base[f"ai_{c}"]  = st.session_state[f"ai_{c}"]
                            las_base[f"las_{c}"] = np.array(las_obj[lkey])

                las_cols = [k for k in las_base if k != "depth"]
                if las_cols:
      # --- STEP 1: INITIAL INTERPOLATION ---
                    las_interp = {}

                    for c in CURVES:
                        if st.session_state[f"has_{c}"]:
                            lkey = find_las_key(las_obj, c)
                            if lkey:
                                f = interp1d(d_las, np.array(las_obj[lkey]),
                                            bounds_error=False, fill_value="extrapolate")
                                las_interp[c] = clean_nan(f(d_ai))


                    # --- STEP 2: ALIGNMENT (RUN ONCE ONLY) ---
                    if "GR" in las_interp and st.session_state["has_GR"]:

                        ai_gr  = clean_nan(st.session_state["ai_GR"])
                        ref_gr = clean_nan(las_interp["GR"])

                        # 🔥 الحل: توحيد الطول
                        n = min(len(ai_gr), len(ref_gr))
                        ai_gr  = ai_gr[:n]
                        ref_gr = ref_gr[:n]

                        best_shift = 0
                        best_corr  = -np.inf

                        for s in range(-100, 101):
                            shifted = np.roll(ai_gr, s)

                            if np.std(shifted) < 1e-6:
                                continue

                            corr = np.corrcoef(ref_gr, shifted)[0,1]

                            if np.isnan(corr):
                                continue

                            if corr > best_corr:
                                best_corr  = corr
                                best_shift = s

                        # APPLY SHIFT
                        d_ai = np.roll(d_ai, best_shift)
                        st.session_state.depth = d_ai

                        for c in CURVES:
                            if st.session_state[f"has_{c}"]:
                                st.session_state[f"ai_{c}"] = np.roll(
                                    st.session_state[f"ai_{c}"], best_shift
                                )


                    # --- STEP 3: RE-INTERPOLATE AFTER ALIGNMENT ---
                    las_interp = {}

                    for c in CURVES:
                        if st.session_state[f"has_{c}"]:
                            lkey = find_las_key(las_obj, c)
                            if lkey:
                                f = interp1d(
                                    d_las,
                                    np.array(las_obj[lkey]),
                                    bounds_error=False,
                                    fill_value="extrapolate"
                                )
                                las_interp[c] = clean_nan(f(d_ai))


                    # --- STEP 4: BUILD MERGE (FINAL FIX) ---

                    # 🔥 احسب أقل طول
                    lengths = [len(d_ai)]

                    for c in CURVES:
                        if st.session_state[f"has_{c}"]:
                            lengths.append(len(st.session_state[f"ai_{c}"]))
                        if c in las_interp:
                            lengths.append(len(las_interp[c]))

                    min_len = min(lengths)

                    # 🔥 قص كل شيء
                    d_ai = d_ai[:min_len]

                    for c in CURVES:
                        if st.session_state[f"has_{c}"]:
                            st.session_state[f"ai_{c}"] = st.session_state[f"ai_{c}"][:min_len]

                    for c in las_interp:
                        las_interp[c] = las_interp[c][:min_len]

                    # 🔥 الآن أنشئ df بعد التوحيد
                    df_merge = pd.DataFrame({"depth": d_ai})

                    for c in CURVES:
                        if st.session_state[f"has_{c}"]:
                            df_merge[f"ai_{c}"] = st.session_state[f"ai_{c}"]

                        if c in las_interp:
                            df_merge[f"las_{c}"] = las_interp[c]
                    

                    if len(df_merge) >= 10:
                        merged_depth = df_merge["depth"].values
                        merged_n     = len(merged_depth)
                        st.session_state.depth = merged_depth

                        # clip all AI curves to merged length
                        for c in CURVES:
                            if st.session_state[f"has_{c}"]:
                                for k in [f"raw_{c}", f"ai_{c}", f"final_{c}"]:
                                    if st.session_state[k] is not None:
                                        st.session_state[k] = st.session_state[k][:merged_n]

                        # calibrate each curve on the unified depth grid
                        for c in CURVES:
                            if not st.session_state[f"has_{c}"]:
                                continue
                            col = f"las_{c}"
                            if col not in df_merge.columns:
                                continue

                            ai_v   = clean_nan(df_merge[f"ai_{c}"].values)
                            las_v  = clean_nan(df_merge[col].values)              
                            ai_v  = clean_nan(ai_v)
                            las_v = clean_nan(las_v)
                            scale, offset = quantile_calibration(ai_v, las_v)
                            ai_cal   = scale * ai_v + offset
                            ai_shift = local_align(ai_cal, las_v)
                            ai_smooth = savgol_filter(ai_shift, 15, 2)
                            ai_final = local_refinement(ai_smooth, las_v)
                            st.session_state[f"ai_{c}"] = ai_final
                            st.session_state[f"final_{c}"] = ai_final
                            st.session_state[f"las_{c}"]   = las_v
                            mask = ~np.isnan(las_v) & ~np.isnan(ai_final)

                            if np.sum(mask) > 10:
                                mse  = float(mean_squared_error(las_v[mask], ai_final[mask]))
                                mae  = float(np.mean(np.abs(las_v[mask] - ai_final[mask])))
                                corr = float(np.corrcoef(las_v[mask], ai_final[mask])[0,1])
                            else:
                                mse, mae, corr = np.nan, np.nan, np.nan

                            st.session_state["metrics"][c] = {
                                "mse": mse,
                                "mae": mae,
                                "corr": corr,
                            }

            avail = [c for c in CURVES if st.session_state[f"has_{c}"]]
            st.session_state.processed   = True
            st.session_state.upload_name = os.path.splitext(pdf_file.name)[0]
            st.session_state.page        = "results"
            st.rerun()

    # show loaded engines
    st.divider()
    sb_section("AI Models Loaded")
    for c in CURVES:
        ok = c in engines
        st.markdown(
            f'<span style="font-size:12px;color:{"#1a7a4a" if ok else "#aaa"};">'
            f'{"✓" if ok else "✗"} {c} — {CURVE_CONFIG[c]["desc"]}</span><br>',
            unsafe_allow_html=True,
        )

# ─── pages ────────────────────────────────────────────────────────────────────
page = st.session_state.page

# ══ HOME ══════════════════════════════════════════════════════════════════════
if page == "home":
    _, mid, _ = st.columns([1, 2.6, 1])
    with mid:
        st.markdown(f"""
        <div class="card" style="text-align:center; padding:60px 44px;">
          <div class="wlc-badge">Professional Edition · v2</div>
          <div class="wlc-title">Well Log Digitizer</div>
          <div class="wlc-sub">High-Accuracy Multi-Curve Log Digitization System</div>
          <div class="wlc-divider"></div>
          <div style="margin-bottom:18px;">
            <span class="curve-badge" style="background:#e8f5ee;color:#1a7a4a;border:1px solid #1a7a4a;">GR</span>
            <span class="curve-badge" style="background:#e3f2fd;color:#2196F3;border:1px solid #2196F3;">NPHI</span>
            <span class="curve-badge" style="background:#fdecea;color:#e74c3c;border:1px solid #e74c3c;">RHOB</span>
            <span class="curve-badge" style="background:#f3e5f5;color:#9C27B0;border:1px solid #9C27B0;">DT</span>
          </div>
          <div class="upload-hint">
            ↑ Upload a PDF or image file from the sidebar to begin
            <div class="upload-hint-sub">Supported formats: PDF · TIF · TIFF · JPG · JPEG · PNG</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

# ══ DIGITIZE ══════════════════════════════════════════════════════════════════
elif page == "digitize":
    st.markdown('<div style="font-size:22px;font-weight:900;color:#1a1a2e;margin-bottom:20px;">Digitization Workspace</div>', unsafe_allow_html=True)

    if not st.session_state.processed:
        st.info("Upload a file from the sidebar and click **Run Analysis** to begin.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="card"><div class="card-title">Source Image</div>', unsafe_allow_html=True)
            st.image(st.session_state.img, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown('<div class="card"><div class="card-title">Extracted Curves Preview</div>', unsafe_allow_html=True)
            avail = [c for c in CURVES if st.session_state[f"has_{c}"]]
            depth = st.session_state.depth
            if avail:
                fig = multi_track_figure(depth, st.session_state, avail, h=9)
                st.pyplot(fig)
                plt.close(fig)
                if st.session_state.depth_fallback:
                    st.warning("Automated True Depth detection failed — using fallback range (3800–4300 m).")
                else:
                    d0 = depth[0]
                    dz = depth[-1] - d0
                    st.success(f"✓ True Depth synchronization successful: {d0:.1f} m to {depth[-1]:.1f} m")
                
                # --- Comparison Table (Professional Review) ---
                st.markdown('<div class="results-header">📊 Data Comparison Table</div>', unsafe_allow_html=True)
                comp_data = {"Depth (m)": depth}
                for c in CURVES:
                    if st.session_state[f"has_{c}"]:
                        comp_data[f"{c} (Raw)"]   = st.session_state[f"raw_{c}"]
                        comp_data[f"{c} (Final)"] = st.session_state[f"final_{c}"]
                
                comp_df = pd.DataFrame(comp_data)
                st.dataframe(comp_df.style.format(precision=3), use_container_width=True)
                
            else:
                st.warning("No curves extracted from this image.")
            st.markdown("</div>", unsafe_allow_html=True)

# ══ RESULTS ═══════════════════════════════════════════════════════════════════
elif page == "results":
    if not st.session_state.processed:
        st.info("No results yet. Upload a file and run analysis first.")
    else:
        ss    = st.session_state
        depth = ss.depth
        avail = [c for c in CURVES if ss[f"has_{c}"]]
        metrics = ss.metrics

        st.markdown('<div style="font-size:22px;font-weight:900;color:#1a1a2e;margin-bottom:20px;">Analysis Results</div>', unsafe_allow_html=True)

        # curve availability badges
        badge_html = "".join([
            f'<span class="curve-badge" style="background:{"#e8f5ee" if ss[f"has_{c}"] else "#f0f0f0"};'
            f'color:{CURVE_CONFIG[c]["color"] if ss[f"has_{c}"] else "#aaa"};'
            f'border:1px solid {CURVE_CONFIG[c]["color"] if ss[f"has_{c}"] else "#ccc"};">'
            f'{"✓" if ss[f"has_{c}"] else "✗"} {c}</span>'
            for c in CURVES
        ])
        st.markdown(
            f'<div style="margin-bottom:18px;">{badge_html}</div>',
            unsafe_allow_html=True,
        )

        # metrics row (only curves with LAS reference)
        if metrics:
            cols = list(metrics.keys())
            mcols = st.columns(len(cols) * 3)
            idx = 0
            for c, m in metrics.items():
                for label, val in [("MSE", f"{m['mse']:.3f}"),
                                    ("MAE", f"{m['mae']:.3f}"),
                                    ("R",   f"{m['corr']:.4f}")]:
                    with mcols[idx]:
                        st.markdown(f"""
                        <div class="metric-box">
                          <div class="metric-label">{c} · {label}</div>
                          <div class="metric-value" style="font-size:22px;">{val}</div>
                        </div>""", unsafe_allow_html=True)
                    idx += 1

        # multi-track plot
        if avail:
            st.markdown('<div class="card"><div class="card-title">Multi-Curve Depth Track</div>', unsafe_allow_html=True)
            fig = multi_track_figure(depth, ss, avail, h=9)
            st.pyplot(fig)
            plt.close(fig)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            dbg = ss.get("extract_debug", {})
            if dbg:
                rows = "".join(
                    f"<li><b>{c}</b>: {dbg.get(c, 0):.1%} valid rows "
                    f"(threshold: {EXTRACT_THRESH[c]:.0%})</li>"
                    for c in CURVES
                )
                st.warning(
                    "No curves were extracted from the image. "
                    "This usually means the log colors do not match the expected HSV ranges, "
                    "or the selected PDF page does not contain log data.\n\n"
                    f"**Color detection results:**\n{rows}"
                )
                st.info(
                    "**Tips:**\n"
                    "- GR should appear as **green** in the PDF image\n"
                    "- NPHI should appear as **blue**\n"
                    "- RHOB should appear as **red/magenta**\n"
                    "- DT (Sonic) should appear as **cyan/teal**\n\n"
                    "Try uploading a different page of the PDF or a direct image (PNG/JPG) of the log track."
                )

        # error + scatter for calibrated curves
        cal_curves = [c for c in avail if ss[f"las_{c}"] is not None]
        if cal_curves:
            err_cols = st.columns(len(cal_curves))
            for i, c in enumerate(cal_curves):
                with err_cols[i]:
                    st.markdown(f'<div class="card"><div class="card-title">{c} Error Track</div>', unsafe_allow_html=True)
                    fig_e = error_figure(depth, ss[f"las_{c}"], ss[f"final_{c}"], c, h=5)
                    st.pyplot(fig_e)
                    plt.close(fig_e)
                    st.markdown("</div>", unsafe_allow_html=True)

            scat_cols = st.columns(len(cal_curves))
            for i, c in enumerate(cal_curves):
                with scat_cols[i]:
                    st.markdown(f'<div class="card"><div class="card-title">{c} AI vs LAS</div>', unsafe_allow_html=True)
                    fig_s = scatter_figure(ss[f"las_{c}"], ss[f"final_{c}"], c)
                    st.pyplot(fig_s)
                    plt.close(fig_s)
                    st.markdown("</div>", unsafe_allow_html=True)

        # data table
        st.markdown('<div class="card"><div class="card-title">Data Table</div>', unsafe_allow_html=True)
        tbl = {"Depth (m)": np.round(depth, 2)}
        for c in avail:
            tbl[f"{c} AI ({CURVE_CONFIG[c]['unit']})"] = np.round(ss[f"final_{c}"], 4)
            if ss[f"las_{c}"] is not None:
                tbl[f"{c} LAS Ref"]   = np.round(ss[f"las_{c}"], 4)
                tbl[f"{c} Error"]     = np.round(ss[f"las_{c}"] - ss[f"final_{c}"], 4)
        st.dataframe(pd.DataFrame(tbl), use_container_width=True, height=300)
        st.markdown("</div>", unsafe_allow_html=True)

# ══ EXPORT ════════════════════════════════════════════════════════════════════
elif page == "export":
    st.markdown('<div style="font-size:22px;font-weight:900;color:#1a1a2e;margin-bottom:20px;">Export Results</div>', unsafe_allow_html=True)

    if not st.session_state.processed:
        st.markdown("""
        <div class="card" style="text-align:center;padding:56px;">
          <div style="font-size:48px;margin-bottom:14px;">📂</div>
          <div style="font-size:16px;color:#aaa;">No data to export. Run an analysis first.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        ss    = st.session_state
        depth = ss.depth
        avail = [c for c in CURVES if ss[f"has_{c}"]]
        metrics = ss.metrics

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("""
            <div class="exp-card">
              <div class="exp-icon">📊</div>
              <div class="exp-title">CSV Spreadsheet</div>
              <div class="exp-desc">Depth, AI-digitized curves, LAS references,
              and error columns — ready for Excel, Python, or Petrel.</div>
            </div>""", unsafe_allow_html=True)
            csv_data = make_csv(depth, ss)
            st.download_button(
                "⬇  Download CSV", csv_data,
                file_name=f"{ss.upload_name}_multi.csv", mime="text/csv",
                use_container_width=True,
            )

        with c2:
            st.markdown("""
            <div class="exp-card">
              <div class="exp-icon">🗃️</div>
              <div class="exp-title">LAS File</div>
              <div class="exp-desc">Industry-standard LAS 2.0 format with all
              digitized curves (GR, NPHI, RHOB, DT) — compatible with Petrel,
              Kingdom, and OpendTect.</div>
            </div>""", unsafe_allow_html=True)
            las_data = make_las(depth, ss)
            st.download_button(
                "⬇  Download LAS", las_data,
                file_name=f"{ss.upload_name}.las", mime="text/plain",
                use_container_width=True,
            )

        with c3:
            st.markdown("""
            <div class="exp-card">
              <div class="exp-icon">📄</div>
              <div class="exp-title">PDF Report</div>
              <div class="exp-desc">Formatted report with performance metrics
              and multi-curve depth track for documentation and archiving.</div>
            </div>""", unsafe_allow_html=True)
            pdf_data = make_pdf(ss, depth)
            st.download_button(
                "⬇  Download PDF Report", pdf_data,
                file_name=f"{ss.upload_name}_report.pdf", mime="application/pdf",
                use_container_width=True,
            )

        # summary strip
        gr_final = ss.final_GR if ss.has_GR else None
        st.markdown(f"""
        <div class="card" style="margin-top:24px;">
          <div class="card-title">Export Summary</div>
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:16px;font-size:14px;">
            <div><span style="color:#aaa;">Data points</span><br><b>{len(depth):,}</b></div>
            <div><span style="color:#aaa;">Depth range</span><br><b>{depth.min():.0f} – {depth.max():.0f} m</b></div>
            <div><span style="color:#aaa;">Curves digitized</span><br><b>{" · ".join(avail) if avail else "—"}</b></div>
            <div><span style="color:#aaa;">GR range (AI)</span><br>
              <b>{f"{gr_final.min():.1f} – {gr_final.max():.1f} API" if gr_final is not None else "—"}</b></div>
          </div>
        </div>
        """, unsafe_allow_html=True)
