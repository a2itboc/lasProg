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
import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image as PILImage
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ─── CUSTOM STYLES ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    * { margin: 0; padding: 0; }
    body { background: #f8f9fa; }
    .css-1d391kg { background: #ffffff; }
    
    .card {
        background: white;
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    .card-title {
        font-size: 16px;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 16px;
    }
    
    .wlc-badge {
        background: #e8f5ee;
        color: #1a7a4a;
        padding: 6px 14px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 12px;
        display: inline-block;
    }
    
    .wlc-title {
        font-size: 48px;
        font-weight: 900;
        color: #1a1a2e;
        margin: 16px 0;
    }
    
    .wlc-sub {
        font-size: 16px;
        color: #666;
        margin-bottom: 24px;
    }
    
    .wlc-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #1a7a4a, transparent);
        margin: 24px 0;
    }
    
    .curve-badge {
        display: inline-block;
        padding: 8px 12px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 12px;
        margin-right: 8px;
        margin-bottom: 8px;
    }
    
    .upload-hint {
        font-size: 18px;
        color: #1a7a4a;
        font-weight: 700;
        margin-top: 32px;
    }
    
    .upload-hint-sub {
        font-size: 12px;
        color: #999;
        margin-top: 8px;
    }
    
    .exp-card {
        background: #f8f9fa;
        padding: 16px;
        border-radius: 8px;
        text-align: center;
        margin-bottom: 12px;
    }
    
    .exp-icon {
        font-size: 32px;
        margin-bottom: 8px;
    }
    
    .exp-title {
        font-weight: 700;
        color: #1a1a2e;
        font-size: 14px;
        margin-bottom: 4px;
    }
    
    .exp-desc {
        font-size: 11px;
        color: #999;
    }
</style>
""", unsafe_allow_html=True)

# ─── CURVE CONFIGURATION ──────────────────────────────────────────────────────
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
        "hsv_lo": [0, 0, 0],     "hsv_hi": [180, 255, 30],
        "hsv_lo2": None,          "hsv_hi2": None,
        "vrange": (0.2, 2000.0),  "unit": "OHMM",  "desc": "Deep Resistivity",
        "api_code": "07 100 01 00 00", "color": "#000000", "lw": 1.5, "scale": "log"
    },
}

CURVES = ["GR", "LLD", "NPHI", "RHOB", "DT"]
EXTRACT_THRESH = {"GR": 0.05, "NPHI": 0.05, "RHOB": 0.05, "DT": 0.10, "LLD": 0.25}

# ─── SESSION STATE ────────────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "home"
if "processed" not in st.session_state:
    st.session_state.processed = False
if "combined_data" not in st.session_state:
    st.session_state.combined_data = None
if "depth_combined" not in st.session_state:
    st.session_state.depth_combined = None
if "upload_name" not in st.session_state:
    st.session_state.upload_name = "well_log_ai"
if "preview_ready" not in st.session_state:
    st.session_state.preview_ready = False

# ─── PATHS ────────────────────────────────────────────────────────────────────
MODEL_DIR    = r"D:\project_folder\new Ai\version of logs for sved\lasPrg\well_ai_factory_v5"
POPPLER_PATH = r"C:\poppler\Library\bin"

# ─── MODEL LOADING ────────────────────────────────────────────────────────────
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

# ─── DEPTH DETECTION ──────────────────────────────────────────────────────────
def extract_depth_values_from_image(img):
    try:
        text = pytesseract.image_to_string(img)
        depths = []
        for match in re.finditer(r'\b([0-9]{4})\b', text):
            num = int(match.group(1))
            if 2000 <= num <= 5000:
                depths.append(num)
        if len(depths) >= 2:
            return sorted(set(depths))
        return None
    except:
        return None

def detect_grid_lines(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=150, maxLineGap=10)
    
    y_coords = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(y1 - y2) < 5:
                y_coords.append((y1 + y2) // 2)
    
    if len(y_coords) < 2:
        return None, None
    
    y_coords = sorted(y_coords)
    cleaned = []
    for y in y_coords:
        if not cleaned or abs(y - cleaned[-1]) > 15:
            cleaned.append(y)
    
    if len(cleaned) < 2:
        return None, None
    
    spacing = np.median(np.diff(cleaned))
    return cleaned, spacing

def calculate_depth_range(img):
    height = img.shape[0]
    ocr_vals = extract_depth_values_from_image(img)
    grid_lines, spacing = detect_grid_lines(img)
    
    if ocr_vals and len(ocr_vals) >= 2:
        min_depth = min(ocr_vals)
        max_depth = max(ocr_vals)
        depth_array = np.linspace(min_depth, max_depth, height)
        return depth_array, {"min": min_depth, "max": max_depth, "method": "OCR"}
    
    if grid_lines and spacing:
        depth_start = 3800.0
        depth_array = np.array([depth_start + (i / spacing) * 25 for i in range(height)])
        return depth_array, {"start": depth_start, "spacing": spacing, "method": "GridLines"}
    
    depth_start = 3800.0
    depth_end = 4300.0
    depth_array = np.linspace(depth_start, depth_end, height)
    return depth_array, {"start": depth_start, "end": depth_end, "method": "Fallback"}

# ─── PAGE SCORING ─────────────────────────────────────────────────────────────
def _build_mask(img_rgb, curve):
    cfg = CURVE_CONFIG[curve]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(cfg["hsv_lo"]), np.array(cfg["hsv_hi"]))
    if cfg["hsv_lo2"] is not None:
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(hsv, np.array(cfg["hsv_lo2"]), np.array(cfg["hsv_hi2"])),
        )
    return mask

def score_page_for_log_content(img):
    score = 0
    details = {}
    
    grid_lines, spacing = detect_grid_lines(img)
    if grid_lines:
        grid_score = len(grid_lines) * 10
        score += grid_score
        details["grid"] = grid_score
    
    curve_score = 0
    for c in CURVES:
        mask = _build_mask(img, c)
        valid_pixels = np.sum(mask)
        if valid_pixels > 500:
            curve_score += valid_pixels / 1000
    
    score += curve_score
    details["curves"] = curve_score
    
    ocr_depths = extract_depth_values_from_image(img)
    if ocr_depths and len(ocr_depths) >= 2:
        score += 50
        details["ocr"] = len(ocr_depths)
    
    details["total"] = score
    return score, details

def find_all_log_pages(pdf_pages):
    log_pages = {}
    for page_idx, page_img in enumerate(pdf_pages):
        img = np.array(page_img)
        score, details = score_page_for_log_content(img)
        if score > 30:
            log_pages[page_idx] = {
                "score": score,
                "details": details,
                "image": img
            }
    return log_pages

def detect_log_breakpoints(pages_data_list):
    if len(pages_data_list) < 2:
        return []
    
    breakpoints = []
    
    for c in CURVES:
        for i in range(len(pages_data_list) - 1):
            page1 = pages_data_list[i]
            page2 = pages_data_list[i + 1]
            
            if page1["curves"][c]["extracted"] and page2["curves"][c]["extracted"]:
                curve1 = page1["curves"][c]["ai"]
                curve2 = page2["curves"][c]["ai"]
                
                last_val_page1 = curve1[-1]
                first_val_page2 = curve2[0]
                
                if last_val_page1 != 0:
                    pct_change = abs(first_val_page2 - last_val_page1) / abs(last_val_page1)
                else:
                    pct_change = abs(first_val_page2 - last_val_page1)
                
                if pct_change > 0.5:
                    breakpoints.append(i + 1)
    
    breakpoints = sorted(set(breakpoints))
    return breakpoints

def split_into_logs(pages_data_list):
    if not pages_data_list:
        return []
    
    breakpoints = detect_log_breakpoints(pages_data_list)
    
    if not breakpoints:
        return [pages_data_list]
    
    logs = []
    start = 0
    for bp in breakpoints:
        logs.append(pages_data_list[start:bp])
        start = bp
    logs.append(pages_data_list[start:])
    
    logs = [log for log in logs if log]
    return logs

# ─── METRICS CALCULATION ──────────────────────────────────────────────────────
def calculate_metrics(ref_data, ai_data):
    try:
        if ref_data is None or ai_data is None or len(ref_data) == 0 or len(ai_data) == 0:
            return None
        
        min_len = min(len(ref_data), len(ai_data))
        ref = np.array(ref_data[:min_len], dtype=float)
        ai = np.array(ai_data[:min_len], dtype=float)
        
        mask = ~(np.isnan(ref) | np.isnan(ai) | np.isinf(ref) | np.isinf(ai))
        ref = ref[mask]
        ai = ai[mask]
        
        if len(ref) < 10:
            return None
        
        mse = float(mean_squared_error(ref, ai))
        mae = float(mean_absolute_error(ref, ai))
        rmse = float(np.sqrt(mse))
        
        ss_res = np.sum((ref - ai) ** 2)
        ss_tot = np.sum((ref - np.mean(ref)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        try:
            corr = float(np.corrcoef(ref, ai)[0, 1])
            if np.isnan(corr):
                corr = 0.0
        except:
            corr = 0.0
        
        return {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2, "corr": corr}
    except:
        return None

# ─── CURVE EXTRACTION ─────────────────────────────────────────────────────────
def extract_curve_from_img(img_rgb, curve):
    mask = _build_mask(img_rgb, curve)
    
    raw = []
    valid = 0
    kernel = np.ones((3, 3), np.uint8)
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
    
    p1, p2 = np.percentile(raw_filled, [1, 99])
    if abs(p2 - p1) < 1.0:
        return None, pct
    
    v_lo, v_hi = CURVE_CONFIG[curve]["vrange"]
    scale_type = CURVE_CONFIG[curve].get("scale", "linear")
    
    if scale_type == "log":
        l_lo = np.log10(v_lo)
        l_hi = np.log10(v_hi)
        normalized = 10 ** (l_lo + (raw_filled - p1) / (p2 - p1) * (l_hi - l_lo))
    else:
        normalized = v_lo + (raw_filled - p1) / (p2 - p1) * (v_hi - v_lo)
    
    return savgol_filter(normalized, 11, 2) if len(normalized) >= 11 else normalized, pct

def smart_extract_all(img_rgb):
    results = {}
    for c in CURVES:
        val, pct = extract_curve_from_img(img_rgb, c)
        if val is not None and pct >= EXTRACT_THRESH[c]:
            results[c] = (val, pct)
        else:
            results[c] = (None, 0.0)
    return results

# ─── AI MODEL RUNNER ──────────────────────────────────────────────────────────
def run_ai_model(raw, curve):
    if curve not in engines:
        return raw.copy()
    try:
        m, sc_x, sc_y = engines[curve]
        x = sc_x.transform(raw.reshape(-1, 1)).flatten()
        pad = np.pad(x, (24, 24), "symmetric")
        X = np.array([pad[i:i+48] for i in range(len(raw))])[..., None]
        y = sc_y.inverse_transform(m(X, training=False).numpy()).flatten()
        return savgol_filter(y, 11, 2)
    except:
        return raw.copy()

# ─── PROCESS PAGE ─────────────────────────────────────────────────────────────
def process_page(img):
    depth, depth_info = calculate_depth_range(img)
    extractions = smart_extract_all(img)
    
    page_data = {
        "depth": depth,
        "depth_info": depth_info,
        "curves": {},
        "metrics": {},
    }
    
    n_depth = len(depth)
    
    for c in CURVES:
        raw_val, pct = extractions[c]
        
        if raw_val is None:
            page_data["curves"][c] = {
                "raw": None,
                "ai": None,
                "extracted": False
            }
            continue
        
        n = min(n_depth, len(raw_val))
        raw_c = raw_val[:n]
        ai_c = run_ai_model(raw_c, c)
        
        if len(ai_c) > n_depth:
            ai_c = ai_c[:n_depth]
        elif len(ai_c) < n_depth:
            ai_c = np.pad(ai_c, (0, n_depth - len(ai_c)), 'edge')
        
        page_data["curves"][c] = {
            "raw": raw_c,
            "ai": ai_c,
            "extracted": True
        }
        
        metrics = calculate_metrics(raw_c, ai_c)
        if metrics:
            page_data["metrics"][c] = metrics
    
    return page_data

# ─── COMBINE PAGES ────────────────────────────────────────────────────────────
def combine_pages_data_proper(pages_data_list):
    if not pages_data_list:
        return None
    
    all_depths = []
    all_curves = {c: [] for c in CURVES}
    
    for page_data in pages_data_list:
        page_depths = page_data["depth"]
        all_depths.append(page_depths)
        
        for c in CURVES:
            if page_data["curves"][c]["extracted"]:
                curve_data = page_data["curves"][c]["ai"]
                
                if len(curve_data) > len(page_depths):
                    curve_data = curve_data[:len(page_depths)]
                elif len(curve_data) < len(page_depths):
                    curve_data = np.pad(curve_data, (0, len(page_depths) - len(curve_data)), 'edge')
                
                all_curves[c].append(curve_data)
    
    combined_depth = np.concatenate(all_depths)
    
    combined_curves = {}
    for c in CURVES:
        if all_curves[c]:
            combined_curves[c] = np.concatenate(all_curves[c])
            
            if len(combined_curves[c]) > len(combined_depth):
                combined_curves[c] = combined_curves[c][:len(combined_depth)]
            elif len(combined_curves[c]) < len(combined_depth):
                combined_curves[c] = np.pad(
                    combined_curves[c], 
                    (0, len(combined_depth) - len(combined_curves[c])), 
                    'edge'
                )
        else:
            combined_curves[c] = None
    
    combined_metrics = {}
    for c in CURVES:
        metrics_list = []
        for page_data in pages_data_list:
            if c in page_data["metrics"]:
                metrics_list.append(page_data["metrics"][c])
        
        if metrics_list:
            combined_metrics[c] = {
                "mse": np.mean([m.get("mse", 0) for m in metrics_list]),
                "mae": np.mean([m.get("mae", 0) for m in metrics_list]),
                "rmse": np.mean([m.get("rmse", 0) for m in metrics_list]),
                "r2": np.mean([m.get("r2", 0) for m in metrics_list]),
                "corr": np.mean([m.get("corr", 0) for m in metrics_list]),
            }
    
    return {
        "depth": combined_depth,
        "curves": combined_curves,
        "metrics": combined_metrics,
        "num_pages": len(pages_data_list),
    }

# ─── EXPORT HELPERS ───────────────────────────────────────────────────────────
def make_csv(depth, combined_data):
    d = {"Depth_m": depth}
    for c in CURVES:
        if combined_data["curves"][c] is not None:
            d[f"{c}_AI"] = combined_data["curves"][c]
    return pd.DataFrame(d).to_csv(index=False).encode("utf-8")

def make_las(depth, combined_data):
    curve_names = ["DEPT"]
    arrays = [depth]
    units = ["M"]
    codes = [""]
    descs = ["Depth"]
    
    for c in CURVES:
        if combined_data["curves"][c] is not None:
            cfg = CURVE_CONFIG[c]
            curve_names.append(c)
            arrays.append(combined_data["curves"][c])
            units.append(cfg["unit"])
            codes.append(cfg["api_code"])
            descs.append(f"{cfg['desc']} - AI Digitized")
    
    strt = float(depth[0])
    stop = float(depth[-1])
    step = float(np.median(np.diff(depth))) if len(depth) > 1 else 0.1
    date = datetime.now().strftime("%Y-%m-%d")
    null = -999.25
    DEC = 4
    W = 14
    SEP = "#" + "-" * 79
    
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
        f" DATE.     {date:<20}                    : LOG DATE",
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
        "",
    ]
    lines += ["~OTHER", f"  Generated by Well Log Digitizer Pro v3 on {date}", ""]
    lines.append("~ASCII")
    lines.append("".join(f"{cn:>{W}}" for cn in curve_names))
    for i in range(len(depth)):
        lines.append("".join(f"{arr[i]:>{W}.{DEC}f}" for arr in arrays))
    
    return "\n".join(lines).encode("utf-8")

# ─── PLOT HELPERS ─────────────────────────────────────────────────────────────
def style_ax(ax):
    ax.set_facecolor("#f9fafb")
    ax.grid(alpha=0.28, lw=0.7)
    ax.tick_params(labelsize=8)

def multi_track_figure(depth, combined_data, h=14):
    avail = [c for c in CURVES if combined_data["curves"][c] is not None]
    
    if not avail:
        return None
    
    n = len(avail)
    fig, axes = plt.subplots(1, n, figsize=(n * 3.5, h), sharey=True)
    if n == 1:
        axes = [axes]
    
    for i, c in enumerate(avail):
        ax = axes[i]
        cfg = CURVE_CONFIG[c]
        
        final_data = combined_data["curves"][c]
        
        if len(final_data) > len(depth):
            final_data = final_data[:len(depth)]
        elif len(final_data) < len(depth):
            final_data = np.pad(final_data, (0, len(depth) - len(final_data)), 'edge')
        
        valid_mask = ~np.isnan(final_data) & ~np.isinf(final_data)
        
        if np.sum(valid_mask) == 0:
            continue
        
        ax.plot(final_data, depth, color=cfg["color"], lw=cfg["lw"], label="AI", zorder=3)
        
        ax.invert_yaxis()
        ax.set_xlabel(f"{c} ({cfg['unit']})", fontsize=10, fontweight='bold')
        if i == 0:
            ax.set_ylabel("Depth (m)", fontsize=10, fontweight='bold')
        
        ax.legend(fontsize=8, loc="lower right")
        style_ax(ax)
        ax.set_title(c, fontsize=11, fontweight="bold", color=cfg["color"])
        ax.grid(True, which='both', alpha=0.3, linestyle='--', linewidth=0.5)
    
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    return fig

# ─── HEADER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 20px 0; border-bottom: 2px solid #e8f5ee;">
    <div style="font-size: 28px; font-weight: 900; color: #1a7a4a; margin-bottom: 8px;">
        🛢️ Well Log Digitizer AI
    </div>
    <div style="font-size: 13px; color: #999;">
        Ministry of Oil - Intelligent Log Extraction System v3
    </div>
</div>
""", unsafe_allow_html=True)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 16px 0; border-bottom: 2px solid #e8f5ee; margin-bottom: 20px;">
        <div style="font-size: 20px; font-weight: 900; color: #1a7a4a;">📊 Digitizer</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### Navigation")
    for icon, label, key in [
        ("🏠", "Home", "home"),
        ("⚙️", "Digitize", "digitize"),
        ("📊", "Results", "results"),
        ("📤", "Export", "export"),
    ]:
        if st.button(f"{icon}  {label}", key=f"nav_{key}", use_container_width=True):
            st.session_state.page = key
            st.rerun()
    
    st.divider()
    
    st.markdown("### 📁 Load Files")
    pdf_file = st.file_uploader(
        "📄 Upload PDF or Image",
        type=["pdf", "tif", "tiff", "jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )
    
    if pdf_file:
        is_pdf = pdf_file.name.lower().endswith(".pdf")
        st.success(f"✓ File loaded: {pdf_file.name}")
    else:
        is_pdf = False
    
    st.markdown("")
    
    if pdf_file and is_pdf:
        try:
            pages = convert_from_bytes(pdf_file.read(), dpi=150, poppler_path=POPPLER_PATH)
            log_pages = find_all_log_pages(pages)
            
            if log_pages:
                st.session_state._pdf_pages = pages
                st.session_state._log_pages = log_pages
                st.session_state.preview_ready = True
                
                sorted_pages = sorted(log_pages.items(), key=lambda x: x[0])
                
                st.markdown(f"""
                <div style="background:#e8f5ee;border-left:4px solid #1a7a4a;padding:12px;border-radius:4px;margin-bottom:12px;">
                <div style="font-weight:700;color:#1a7a4a;font-size:12px;">✓ تم اكتشاف {len(log_pages)} صفحات لوك</div>
                </div>
                """, unsafe_allow_html=True)
                
                with st.expander("📄 View Log Pages", expanded=True):
                    for page_num, page_info in sorted_pages:
                        st.markdown(f"**Page {page_num + 1}** — Score: {page_info['score']:.0f}")
                
                first_page_idx = sorted_pages[0][0]
                st.image(pages[first_page_idx], use_container_width=True, caption=f"Preview: Page {first_page_idx + 1}")
                
            else:
                st.warning("⚠️ No log pages detected")
                st.session_state.preview_ready = False
                
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.session_state.preview_ready = False
    
    if pdf_file and st.button("▶  Run Analysis", use_container_width=True, key="run_btn"):
        
        if is_pdf and not st.session_state.get("preview_ready", False):
            st.error("⚠️ Please wait for preview to load")
        else:
            with st.spinner("⏳ Processing..."):
                
                if is_pdf:
                    pages = st.session_state._pdf_pages
                    log_pages = st.session_state._log_pages
                    sorted_page_indices = sorted(log_pages.keys())
                    
                    pages_data_list = []
                    for page_idx in sorted_page_indices:
                        img = log_pages[page_idx]["image"]
                        page_data = process_page(img)
                        pages_data_list.append(page_data)
                    
                    logs = split_into_logs(pages_data_list)
                    first_log = logs[0]
                    
                    combined_data = combine_pages_data_proper(first_log)
                    
                    st.session_state.combined_data = combined_data
                    st.session_state.depth_combined = combined_data["depth"]
                    st.session_state.processed = True
                    st.session_state.upload_name = os.path.splitext(pdf_file.name)[0]
                    st.session_state.page = "results"
                    
                    if len(logs) > 1:
                        st.success(f"✓ Found {len(logs)} logs - Processed first ({len(first_log)} pages)")
                    else:
                        st.success(f"✓ Processed {len(first_log)} pages")
                    st.rerun()
                else:
                    img = np.array(PILImage.open(pdf_file).convert("RGB"))
                    page_data = process_page(img)
                    combined_data = combine_pages_data_proper([page_data])
                    
                    st.session_state.combined_data = combined_data
                    st.session_state.depth_combined = combined_data["depth"]
                    st.session_state.processed = True
                    st.session_state.upload_name = os.path.splitext(pdf_file.name)[0]
                    st.session_state.page = "results"
                    st.success("✓ Image processed")
                    st.rerun()
    
    st.divider()
    st.markdown("### AI Models")
    for c in CURVES:
        ok = c in engines
        col1, col2 = st.columns([0.2, 0.8])
        with col1:
            st.markdown("✓" if ok else "✗", unsafe_allow_html=True)
        with col2:
            st.markdown(f"**{c}** {CURVE_CONFIG[c]['desc']}" if ok else f"~~{c}~~ {CURVE_CONFIG[c]['desc']}", unsafe_allow_html=True)

# ─── PAGES ────────────────────────────────────────────────────────────────────
page = st.session_state.page

if page == "home":
    _, mid, _ = st.columns([1, 2.6, 1])
    with mid:
        st.markdown(f"""
        <div class="card" style="text-align:center; padding:60px 44px;">
          <div class="wlc-badge">Professional Edition v3</div>
          <div class="wlc-title">Well Log Digitizer</div>
          <div class="wlc-sub">AI-Powered Multi-Curve Extraction</div>
          <div class="wlc-divider"></div>
          <div style="margin-bottom:18px;">
            <span class="curve-badge" style="background:#e8f5ee;color:#1a7a4a;border:1px solid #1a7a4a;">GR</span>
            <span class="curve-badge" style="background:#e3f2fd;color:#2196F3;border:1px solid #2196F3;">NPHI</span>
            <span class="curve-badge" style="background:#fdecea;color:#e74c3c;border:1px solid #e74c3c;">RHOB</span>
            <span class="curve-badge" style="background:#f3e5f5;color:#9C27B0;border:1px solid #9C27B0;">DT</span>
            <span class="curve-badge" style="background:#f5f5f5;color:#000;border:1px solid #000;">LLD</span>
          </div>
          <div class="upload-hint">
            ↑ Upload PDF from sidebar
            <div class="upload-hint-sub">Auto-detect • Digitize • Export</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

elif page == "digitize":
    st.markdown("# Digitization Status")
    if not st.session_state.processed:
        st.info("📋 Upload a file from the sidebar and click **Run Analysis**")
    else:
        st.success(f"✓ Well log successfully digitized")

elif page == "results":
    if not st.session_state.processed or st.session_state.combined_data is None:
        st.info("📋 No results yet. Upload and analyze first.")
    else:
        combined_data = st.session_state.combined_data
        depth = st.session_state.depth_combined
        
        st.markdown("# ✓ Complete Well Log")
        
        st.markdown(f"""
        <div style="background:#e8f5ee;border-left:4px solid #1a7a4a;padding:12px;border-radius:4px;margin-bottom:16px;font-size:12px;">
        <b>📊 Log Information:</b><br/>
        Total Data Points: <b>{len(depth):,}</b><br/>
        Depth Range: <b>{depth.min():.1f} - {depth.max():.1f} m</b>
        </div>
        """, unsafe_allow_html=True)
        
        avail = [c for c in CURVES if combined_data["curves"][c] is not None]
        badge_html = "".join([
            f'<span class="curve-badge" style="background:{"#e8f5ee" if combined_data["curves"][c] is not None else "#f0f0f0"};'
            f'color:{CURVE_CONFIG[c]["color"] if combined_data["curves"][c] is not None else "#aaa"};'
            f'border:1px solid {CURVE_CONFIG[c]["color"] if combined_data["curves"][c] is not None else "#ccc"};">'
            f'{"✓" if combined_data["curves"][c] is not None else "✗"} {c}</span>'
            for c in CURVES
        ])
        st.markdown(f'<div style="margin-bottom:18px;">{badge_html}</div>', unsafe_allow_html=True)
        
        metrics = combined_data.get("metrics", {})
        if metrics:
            st.markdown("## 📊 Performance Metrics")
            metric_cols = st.columns(len(metrics))
            for idx, (c, m) in enumerate(metrics.items()):
                with metric_cols[idx]:
                    st.markdown(f"""
                    <div style="background:#f8f9fa;border-left:4px solid {CURVE_CONFIG[c]['color']};padding:14px;border-radius:4px;">
                        <div style="font-weight:700;color:{CURVE_CONFIG[c]['color']};font-size:13px;margin-bottom:10px;">{c}</div>
                        <div style="font-size:10px;color:#666;">
                            <div>MSE: <b>{m.get('mse', 0):.4f}</b></div>
                            <div>MAE: <b>{m.get('mae', 0):.4f}</b></div>
                            <div>RMSE: <b>{m.get('rmse', 0):.4f}</b></div>
                            <div>R²: <b>{m.get('r2', 0):.4f}</b></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        if avail:
            st.markdown("## 📈 Multi-Curve Depth Track")
            fig = multi_track_figure(depth, combined_data, h=14)
            if fig:
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.error("❌ Failed to generate plot")
        
        st.markdown("## 📋 Well Log Data Table")
        
        display_rows = min(150, len(depth))
        tbl = {"Depth (m)": np.round(depth[:display_rows], 2)}
        for c in avail:
            curve_data = combined_data["curves"][c]
            if len(curve_data) > len(depth):
                curve_data = curve_data[:len(depth)]
            elif len(curve_data) < len(depth):
                curve_data = np.pad(curve_data, (0, len(depth) - len(curve_data)), 'edge')
            tbl[f"{c}"] = np.round(curve_data[:display_rows], 4)
        
        df_display = pd.DataFrame(tbl)
        st.dataframe(df_display, use_container_width=True, height=400)
        st.info(f"📊 Showing first {display_rows} rows of {len(depth):,} total")

elif page == "export":
    st.markdown("# Export Complete Well Log")
    
    if not st.session_state.processed or st.session_state.combined_data is None:
        st.markdown("""
        <div class="card" style="text-align:center;padding:56px;">
          <div style="font-size:48px;margin-bottom:14px;">📂</div>
          <div style="font-size:16px;color:#aaa;">No data to export.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        combined_data = st.session_state.combined_data
        depth = st.session_state.depth_combined
        
        c1, c2, c3 = st.columns(3)
        
        with c1:
            st.markdown("""
            <div class="exp-card">
              <div class="exp-icon">📊</div>
              <div class="exp-title">CSV</div>
              <div class="exp-desc">Excel format</div>
            </div>""", unsafe_allow_html=True)
            csv_data = make_csv(depth, combined_data)
            st.download_button(
                "⬇  Download CSV", csv_data,
                file_name=f"{st.session_state.upload_name}_log.csv", 
                mime="text/csv",
                use_container_width=True,
            )
        
        with c2:
            st.markdown("""
            <div class="exp-card">
              <div class="exp-icon">🗃️</div>
              <div class="exp-title">LAS</div>
              <div class="exp-desc">Industry standard</div>
            </div>""", unsafe_allow_html=True)
            las_data = make_las(depth, combined_data)
            st.download_button(
                "⬇  Download LAS", las_data,
                file_name=f"{st.session_state.upload_name}_log.las", 
                mime="text/plain",
                use_container_width=True,
            )
        
        with c3:
            st.markdown("""
            <div class="exp-card">
              <div class="exp-icon">📄</div>
              <div class="exp-title">Info</div>
              <div class="exp-desc">Log details</div>
            </div>""", unsafe_allow_html=True)
            
            avail = [c for c in CURVES if combined_data["curves"][c] is not None]
            st.markdown(f"""
            <div style="background:#f8f9fa;padding:12px;border-radius:4px;font-size:11px;">
            <b>Data Points:</b> {len(depth):,}<br/>
            <b>Depth Range:</b> {depth.min():.0f} – {depth.max():.0f} m<br/>
            <b>Curves:</b> {len(avail)}<br/>
            <b>Pages:</b> {combined_data['num_pages']}
            </div>
            """, unsafe_allow_html=True)
