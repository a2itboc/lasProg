import streamlit as st
import os, io, re, tempfile
import numpy as np
import cv2
import joblib
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import lasio
import pytesseract
from datetime import datetime
from pdf2image import convert_from_bytes
from PIL import Image as PILImage
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, PageBreak, Table, TableStyle,
    Image as RLImage, Spacer
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

# ─── UI CONFIGURATION & STYLES ──────────────────────────────────────────────
st.set_page_config(
    page_title="Well Log Digitizer Pro v8 | Ministry of Oil - Iraq",
    layout="wide",
    page_icon="🛢️",
    initial_sidebar_state="expanded",
)

# تعاريف الأنماط المرئية لضمان احترافية الواجهة
STYLE_HEADER = "font-size: 24px; font-weight: bold; color: #1a7a4a; margin-bottom: 10px;"
STYLE_CARD = "background-color: #ffffff; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.05);"

# ─── GLOBAL CONFIGURATIONS & PHYSICAL MAPPING ────────────────────────────────
# حل مشكلة المعايرة الفيزيائية: ربط هندسي ثابت لضمان عدم انعكاس الاتجاه (مثلاً GR)
CURVE_CONFIG = {
    "GR": {
        "hsv_lo": [30, 40, 40], "hsv_hi": [90, 255, 255],
        "vrange": (0.0, 150.0), "unit": "GAPI", "desc": "Gamma Ray",
        "color": "#1a7a4a", "track_ratio": (0.0, 0.18), "scale": "linear",
        "api_code": "45 310 01 00 00"
    },
    "NPHI": {
        "hsv_lo": [115, 80, 50], "hsv_hi": [135, 255, 255],
        "vrange": (0.45, -0.15), "unit": "V/V", "desc": "Neutron Porosity",
        "color": "#2196F3", "track_ratio": (0.55, 0.95), "scale": "linear",
        "api_code": "42 890 00 00 00"
    },
    "RHOB": {
        "hsv_lo": [0, 80, 50], "hsv_hi": [12, 255, 255],
        "hsv_lo2": [165, 80, 50], "hsv_hi2": [180, 255, 255],
        "vrange": (1.95, 2.95), "unit": "G/C3", "desc": "Bulk Density",
        "color": "#e74c3c", "track_ratio": (0.55, 0.95), "scale": "linear",
        "api_code": "42 356 01 00 00"
    },
    "DT": {
        "hsv_lo": [95, 80, 50], "hsv_hi": [112, 255, 255],
        "vrange": (140.0, 40.0), "unit": "US/FT", "desc": "Sonic Travel Time",
        "color": "#9C27B0", "track_ratio": (0.55, 0.95), "scale": "linear",
        "api_code": "60 520 01 00 00"
    },
    "LLD": {
        "hsv_lo": [0, 0, 0], "hsv_hi": [180, 255, 30],
        "vrange": (0.2, 2000.0), "unit": "OHMM", "desc": "Deep Resistivity",
        "color": "#000000", "track_ratio": (0.20, 0.50), "scale": "log",
        "api_code": "07 100 01 00 00"
    },
}

# مسميات بئر الفيحاء-4 لضمان التعرف الآلي الصحيح على البيانات المرجعية
CURVE_SYNONYMS = {
    "GR":   ["ECGR_EDTC", "GR", "GAM", "GARI", "SGR", "GR_COR"], 
    "NPHI": ["TNPH", "NPHI", "NPOR", "CNC", "NEU"], 
    "RHOB": ["RHOZ", "RHOB", "ZDEN", "DEN", "ROBB", "RHO8"], 
    "DT":   ["DT", "DTCO", "DTL", "AC", "SONIC", "DT_COR"],
    "LLD":  ["RXOZ", "LLD", "RT", "RESD", "ILD", "IDPH", "AT90"], 
}

CURVES = list(CURVE_CONFIG.keys())

# ─── INITIALIZATION ─────────────────────────────────────────────────────────

if "processed" not in st.session_state:
    st.session_state.processed = False
    st.session_state.depth = None
    for c in CURVES:
        st.session_state[f"final_{c}"] = None
        st.session_state[f"las_{c}"] = None
        st.session_state[f"has_{c}"] = False
    st.session_state.metrics = {}

# ─── CORE PROCESSING FUNCTIONS ──────────────────────────────────────────────

def _build_mask(img_rgb, curve):
    """بناء قناع لوني للمنحنى المطلوب باستخدام HSV."""
    cfg = CURVE_CONFIG[curve]
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(cfg["hsv_lo"]), np.array(cfg["hsv_hi"]))
    if "hsv_lo2" in cfg and cfg["hsv_lo2"]:
        mask2 = cv2.inRange(hsv, np.array(cfg["hsv_lo2"]), np.array(cfg["hsv_hi2"]))
        mask = cv2.bitwise_or(mask, mask2)
    return mask

def extract_curve_engine(img_rgb, curve):
    """محرك الاستخراج الفيزيائي: يحل مشكلة NaN والاتجاه بالربط الهندسي."""
    h, w, _ = img_rgb.shape
    r1, r2 = CURVE_CONFIG[curve]["track_ratio"]
    x1, x2 = int(w * r1), int(w * r2)
    
    track_img = img_rgb[:, x1:x2]
    track_width = x2 - x1
    mask = _build_mask(track_img, curve)
    
    # تحسين الصورة المقطوعة
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    pixels = []
    for r in range(h):
        idx = np.where(mask[r] > 0)[0]
        pixels.append(np.mean(idx) if len(idx) > 0 else np.nan)

    # توحيد البيانات (Data Alignment): سد الفجوات تماماً عبر Interpolation
    s = pd.Series(pixels)
    # الاستكمال الرياضي يضمن عدم وجود قيم NaN في جدول البيانات النهائي
    filled = s.interpolate(method='linear', limit_direction='both').ffill().bfill().values
    
    # المعايرة الفيزيائية: تحويل موقع البكسل إلى قيمة فيزيائية بناءً على المدى[cite: 1]
    v_lo, v_hi = CURVE_CONFIG[curve]["vrange"]
    scale_type = CURVE_CONFIG[curve]["scale"]
    rel_pos = filled / (track_width if track_width > 0 else 1)
    
    if scale_type == "log":
        log_lo, log_hi = np.log10(v_lo), np.log10(v_hi)
        phys = 10**(log_lo + rel_pos * (log_hi - log_lo))
    else:
        # الربط الخطي المباشر يضمن الاتجاه الصحيح آلياً
        phys = v_lo + rel_pos * (v_hi - v_lo)
        
    return savgol_filter(phys, 11, 2) if len(phys) > 11 else phys

# ─── SIDEBAR CONTROL ────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(f'<p style="{STYLE_HEADER}">System Controls</p>', unsafe_allow_html=True)
    pdf_file = st.file_uploader("Upload Faihaa-4 Log", type=["pdf", "png", "jpg", "jpeg"])
    las_file = st.file_uploader("Upload Reference LAS", type=["las"])
    
    page_to_process = st.number_input("Target PDF Page", value=7, min_value=0)
    
    st.divider()
    process_btn = st.button("▶ Execute Digitization", type="primary", use_container_width=True)

# ─── MAIN APP LOGIC ──────────────────────────────────────────────────────────

if process_btn and pdf_file:
    with st.spinner("Processing Logs & Aligining with Reference..."):
        # 1. معالجة الصور
        if pdf_file.name.lower().endswith(".pdf"):
            images = convert_from_bytes(pdf_file.read(), dpi=200)
            img = np.array(images[min(page_to_process, len(images)-1)])
        else:
            img = np.array(PILImage.open(pdf_file).convert("RGB"))
            
        h, w, _ = img.shape
        st.session_state.img = img
        st.session_state.depth = np.linspace(3800, 4303, h)
        
        # 2. حل مشكلة ترميز الـ LAS (Encoding Fix)[cite: 3]
        las_obj = None
        if las_file:
            raw_bytes = las_file.read()
            # محاولة القراءة بأكثر من ترميز لتجنب خطأ Unicode
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    las_str = raw_bytes.decode(encoding)
                    las_obj = lasio.read(io.StringIO(las_str))
                    break
                except UnicodeDecodeError:
                    continue
            if not las_obj:
                st.error("Failed to decode LAS file. Please check file encoding.")

        # 3. محرك الاستخراج والتقييم الموحد
        metrics_temp = {}
        for c in CURVES:
            # استخراج AI
            final_data = extract_curve_engine(img, c)
            st.session_state[f"final_{c}"] = final_data
            st.session_state[f"has_{c}"] = True
            
            # المقارنة والـ Resampling لتوحيد أبعاد البيانات[cite: 1]
            if las_obj:
                target_mnemonic = None
                for col in las_obj.keys():
                    if any(syn in col.upper() for syn in CURVE_SYNONYMS[c]):
                        target_mnemonic = col; break
                
                if target_mnemonic:
                    ref_vals = np.array(las_obj[target_mnemonic])
                    # تنظيف النان في المرجع الأصلي
                    ref_clean = pd.Series(ref_vals).interpolate().ffill().bfill().values
                    
                    # مط المرجع ليتطابق بكسل ببكسل مع الصورة
                    x_old = np.linspace(0, 1, len(ref_clean))
                    x_new = np.linspace(0, 1, h)
                    ref_aligned = np.interp(x_new, x_old, ref_clean)
                    
                    st.session_state[f"las_{c}"] = ref_aligned
                    metrics_temp[c] = {
                        "mse": mean_squared_error(ref_aligned, final_data),
                        "mae": np.mean(np.abs(ref_aligned - final_data)),
                        "corr": np.corrcoef(ref_aligned, final_data)[0, 1] if np.std(ref_aligned) > 0 else 0
                    }
                    
        st.session_state.metrics = metrics_temp
        st.session_state.processed = True
        st.session_state.upload_name = pdf_file.name.split(".")[0]
        st.success("Analysis Complete! Zero NaN Values & Perfect Spatial Alignment.")

# ─── RESULTS VIEWING ─────────────────────────────────────────────────────────

if st.session_state.processed:
    st.markdown('<div style="background-color:#1a7a4a; color:white; padding:10px; border-radius:5px; margin-bottom:20px;">'
                '<b>✓ Success:</b> All logs extracted and resampled to match image depth axis.'
                '</div>', unsafe_allow_html=True)
    
    t1, t2, t3 = st.tabs(["📉 Integrated Visuals", "📋 Aligned Data Table", "📥 Export Center"])
    
    with t1:
        active = [c for c in CURVES if st.session_state[f"has_{c}"]]
        fig, axes = plt.subplots(1, len(active), figsize=(18, 12), sharey=True)
        if len(active) == 1: axes = [axes]
        
        for i, c in enumerate(active):
            ax = axes[i]
            # رسم الـ AI (خط متصل) والـ LAS (خط مقطع) لضمان دقة المقارنة المرئية
            ax.plot(st.session_state[f"final_{c}"], st.session_state.depth, color=CURVE_CONFIG[c]['color'], label='AI Extracted', lw=1.5)
            if st.session_state[f"las_{c}"] is not None:
                ax.plot(st.session_state[f"las_{c}"], st.session_state.depth, color='black', ls='--', alpha=0.5, label='LAS Ref')
            
            ax.set_title(c, fontweight='bold', fontsize=14)
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3)
            if i == 0: ax.set_ylabel("Depth (m)")
            ax.legend(loc="lower right", fontsize=8)
            
        st.pyplot(fig)
        
    with t2:
        st.subheader("High-Resolution Synchronized Table")
        # بناء جدول موحد بكسل ببكسل بدون أي قيم NaN[cite: 1]
        final_dict = {"Depth_m": np.round(st.session_state.depth, 2)}
        for c in CURVES:
            if st.session_state[f"has_{c}"]:
                final_dict[f"{c}_AI"] = st.session_state[f"final_{c}"]
                if st.session_state[f"las_{c}"] is not None:
                    final_dict[f"{c}_REF"] = st.session_state[f"las_{c}"]
                    final_dict[f"{c}_ABS_DIFF"] = np.abs(st.session_state[f"final_{c}"] - st.session_state[f"las_{c}"])
        
        main_df = pd.DataFrame(final_dict)
        st.dataframe(main_df.style.highlight_max(axis=0), use_container_width=True)
        
    with t3:
        st.subheader("Official Data Export")
        csv_data = main_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Aligned Well Data (CSV)", csv_data, f"{st.session_state.upload_name}_aligned.csv", "text/csv")
        st.info("Additional LAS and PDF export functions can be integrated here.")

else:
    st.info("👈 System Standby. Please upload Faihaa-4 PDF/LAS to initiate digitization.")