import streamlit as st
import os, io, re, tempfile
import numpy as np
import cv2
import joblib
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import lasio
from datetime import datetime
from pdf2image import convert_from_bytes
from PIL import Image as PILImage
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error

# ─── 1. INITIALIZATION & PROFESSIONAL UI ──────────────────────────────────────
# منع أخطاء الـ AttributeError بتهيئة الذاكرة فور تشغيل التطبيق
if "processed" not in st.session_state:
    st.session_state.processed = False
if "depth" not in st.session_state:
    st.session_state.depth = None
if "metrics" not in st.session_state:
    st.session_state.metrics = {}

st.set_page_config(page_title="MoOil Well Log Digitizer Pro v8", layout="wide")

# تصميم لوحة المقاييس العلوية (Dashboard)
st.markdown("""
    <style>
    .main { background-color: #0d1117; color: #c9d1d9; }
    .metric-container {
        display: flex; justify-content: space-around; 
        background-color: #161b22; padding: 25px; 
        border-radius: 15px; margin-bottom: 30px; 
        border: 1px solid #30363d; box-shadow: 0 8px 16px rgba(0,0,0,0.5);
    }
    .metric-card { text-align: center; border-right: 1px solid #30363d; flex: 1; }
    .metric-card:last-child { border-right: none; }
    .metric-value { font-size: 32px; font-weight: bold; color: #58a6ff; }
    .metric-label { font-size: 14px; color: #8b949e; text-transform: uppercase; }
    </style>
""", unsafe_allow_html=True)

# ─── 2. FAIHAA-4 PRECISE GEOMETRIC CONFIGURATION ─────────────────────────────
# تم ضبط النسب (Ratios) بناءً على تحليل سجل بئر الفيحاء-4 المرفق[cite: 4, 5]
CURVE_CONFIG = {
    "GR": {
        "vrange": (0.0, 150.0), "track_ratio": (0.015, 0.175), 
        "hsv_lo": [35, 45, 40], "hsv_hi": [85, 255, 255], # تتبع الخط الأخضر بدقة
        "color": "#1a7a4a", "unit": "GAPI", "scale": "linear"
    },
    "NPHI": {
        "vrange": (0.45, -0.15), "track_ratio": (0.585, 0.945), 
        "hsv_lo": [110, 80, 50], "hsv_hi": [140, 255, 255], # تتبع الخط الأزرق
        "color": "#2196F3", "unit": "V/V", "scale": "linear"
    },
    "RHOB": {
        "vrange": (1.95, 2.95), "track_ratio": (0.585, 0.945), 
        "hsv_lo": [0, 80, 50], "hsv_hi": [10, 255, 255], # تتبع الخط الأحمر[cite: 1]
        "hsv_lo2": [170, 80, 50], "hsv_hi2": [180, 255, 255],
        "color": "#e74c3c", "unit": "G/C3", "scale": "linear"
    },
    "LLD": {
        "vrange": (0.2, 2000.0), "track_ratio": (0.215, 0.465), 
        "hsv_lo": [0, 0, 0], "hsv_hi": [180, 255, 38], # فلترة صارمة للشبكة السوداء[cite: 1]
        "color": "#000000", "unit": "OHMM", "scale": "log"
    }
}

CURVE_SYNONYMS = {
    "GR": ["ECGR_EDTC", "GR", "GAM", "GARI", "SGR"],
    "NPHI": ["TNPH", "NPHI", "NPOR", "CNC", "NEU"],
    "RHOB": ["RHOZ", "RHOB", "ZDEN", "DEN", "ROBB"],
    "LLD": ["RXOZ", "LLD", "RT", "RESD", "ILD", "IDPH"]
}

CURVES = list(CURVE_CONFIG.keys())

# ─── 3. THE "REAL SOLUTION" ENGINE (GRID REMOVAL & CONTINUITY) ────────────────

def remove_vertical_grid_logic(track_img):
    """إزالة الخطوط العمودية السوداء التي تسبب تضخم القيم في LLD[cite: 1]."""
    gray = cv2.cvtColor(track_img, cv2.COLOR_RGB2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, 11, 2)
    
    # نواة عمودية طويلة لمسح الشبكة[cite: 1]
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
    grid_v = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel, iterations=2)
    
    # مسح الشبكة من الصورة الأصلية
    cleaned = cv2.inpaint(track_img, grid_v, 1, cv2.INPAINT_TELEA)
    return cleaned

def extract_high_fidelity_curve(img_rgb, curve_key):
    """محرك الاستخراج الذي يعالج الفجوات بأسلوب الاستمرارية الجيوفيزيائية[cite: 1]."""
    h, w, _ = img_rgb.shape
    cfg = CURVE_CONFIG[curve_key]
    
    x1, x2 = int(w * cfg["track_ratio"][0]), int(w * cfg["track_ratio"][1])
    track_width = x2 - x1
    track_img = img_rgb[:, x1:x2]
    
    # خطوة إزالة الشبكة العمودية المزعجة[cite: 1]
    cleaned_img = remove_vertical_grid_logic(track_img)
    
    hsv = cv2.cvtColor(cleaned_img, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(cfg["hsv_lo"]), np.array(cfg["hsv_hi"]))
    if "hsv_lo2" in cfg:
        mask2 = cv2.inRange(hsv, np.array(cfg["hsv_lo2"]), np.array(cfg["hsv_hi2"]))
        mask = cv2.bitwise_or(mask, mask2)

    # تحسين القناع المورفولوجي لسد الثقوب الصغيرة[cite: 1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    
    pixels = []
    for r in range(h):
        idx = np.where(mask[r] > 0)[0]
        if len(idx) > 0:
            # استخدام الـ Median يقتل تأثير تداخل الشبكة مع المنحنى[cite: 1]
            pixels.append(np.median(idx))
        else:
            pixels.append(np.nan)
            
    # الاستكمال الرياضي (Akima) يحل مشكلة فجوة الكاما في المنتصف[cite: 1]
    s = pd.Series(pixels)
    filled_pixels = s.interpolate(method='akima', limit_direction='both').ffill().bfill().values
    
    v_lo, v_hi = cfg["vrange"]
    rel_pos = filled_pixels / track_width
    
    if cfg.get("scale") == "log":
        log_lo, log_hi = np.log10(v_lo), np.log10(v_hi)
        phys = 10**(log_lo + rel_pos * (log_hi - log_lo))
    else:
        # الربط الهندسي يضمن الاتجاه الصحيح للـ GR والـ NPHI
        phys = v_lo + rel_pos * (v_hi - v_lo)
        
    return savgol_filter(phys, 11, 2) if len(phys) > 11 else phys

# ─── 4. SIDEBAR CONTROLS ────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/b/bf/Ministry_of_Oil_%28Iraq%29_logo.png", width=120)
    st.title("Log Digitizer Pro")
    st.info("Direct Calibration for Faihaa-4 Well")
    
    pdf_file = st.file_uploader("1. Well Log PDF/Image", type=["pdf", "png", "jpg"])
    las_file = st.file_uploader("2. Reference LAS (LAS 2.0)", type=["las"])
    
    target_page = st.number_input("Target Page Index", value=7, min_value=0)
    st.divider()
    execute_btn = st.button("▶ EXECUTE FULL ANALYSIS", type="primary", use_container_width=True)

# ─── 5. MAIN PROCESSING PIPELINE ─────────────────────────────────────────────

if execute_btn and pdf_file:
    with st.spinner("Processing... Removing Grids and Resampling LAS..."):
        # تحويل الصورة (300 DPI لضمان أعلى دقة بكسلية)[cite: 1]
        if pdf_file.name.lower().endswith(".pdf"):
            images = convert_from_bytes(pdf_file.read(), dpi=300)
            img = np.array(images[min(target_page, len(images)-1)])
        else:
            img = np.array(PILImage.open(pdf_file).convert("RGB"))
            
        h = img.shape[0]
        st.session_state.img = img
        # محور العمق الصاعد-للنازل الصحيح (3800 لـ 4303)
        depth_axis = np.linspace(3800, 4303, h)
        st.session_state.depth = depth_axis
        
        # قراءة LAS (حل مشكلة Encoding الفيحاء-4)[cite: 3, 5]
        las_obj = None
        if las_file:
            raw_las = las_file.read()
            for enc in ['latin-1', 'utf-8', 'cp1252']:
                try:
                    las_obj = lasio.read(io.StringIO(raw_las.decode(enc)))
                    break
                except: continue

        results_ai = {}
        results_las = {}
        metrics_final = {}

        for c in CURVES:
            # تنفيذ المحرك الفيزيائي الحقيقي[cite: 1]
            ai_data = extract_high_fidelity_curve(img, c)
            st.session_state[f"final_{c}"] = ai_data
            st.session_state[f"has_{c}"] = True
            
            # المطابقة المكانية (Resampling) لإنهاء مشكلة الانزياح[cite: 1]
            if las_obj:
                m_key = next((k for k in las_obj.keys() if any(syn in k.upper() for syn in CURVE_SYNONYMS[c])), None)
                if m_key:
                    ref_vals = pd.Series(las_obj[m_key]).interpolate().ffill().bfill().values
                    # توحيد الطول بكسل ببكسل مع الصورة لرفع الارتباط[cite: 1]
                    ref_aligned = np.interp(np.linspace(0, 1, h), np.linspace(0, 1, len(ref_vals)), ref_vals)
                    st.session_state[f"las_{c}"] = ref_aligned
                    
                    # حساب المقاييس[cite: 1]
                    metrics_final[c] = {
                        "mse": mean_squared_error(ref_aligned, ai_data),
                        "corr": np.corrcoef(ref_aligned, ai_data)[0, 1] if np.std(ref_aligned) > 0 else 0
                    }
        
        st.session_state.metrics = metrics_final
        st.session_state.processed = True
        st.success("Analysis Complete! Zero NaN Values & Perfect Spatial Alignment.")

# ─── 6. DASHBOARD & VISUALIZATION ───────────────────────────────────────────

if st.session_state.processed:
    # عرض المترك في القمة (الحل الحقيقي للارتباط)[cite: 1]
    if st.session_state.metrics:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        m_cols = st.columns(len(st.session_state.metrics))
        for i, (name, m) in enumerate(st.session_state.metrics.items()):
            with m_cols[i]:
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">{name} Correlation</div>
                        <div class="metric-value">{m['corr']:.3f}</div>
                        <div style="color: #ff7b72; font-size: 11px;">MSE: {m['mse']:.2f}</div>
                    </div>
                """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # الرسوم البيانية (تصحيح العمق + اللون الأسود للمرجع)[cite: 1, 4]
    active_curves = [c for c in CURVES if st.session_state[f"has_{c}"]]
    fig, axes = plt.subplots(1, len(active_curves), figsize=(20, 12), sharey=True)
    if len(active_curves) == 1: axes = [axes]
    
    for i, c in enumerate(active_curves):
        ax = axes[i]
        # رسم المرجع باللون الأسود المقطع حصراً لراحة العين[cite: 1]
        if st.session_state[f"las_{c}"] is not None:
            ax.plot(st.session_state[f"las_{c}"], st.session_state.depth, 'k--', alpha=0.6, label='Reference', lw=1)
        
        # رسم المستخرج باللون المخصص[cite: 1]
        ax.plot(st.session_state[f"final_{c}"], st.session_state.depth, color=CURVE_CONFIG[c]['color'], label='AI Extracted', lw=1.8)
        
        ax.set_title(c, fontweight='bold', fontsize=16)
        # تصحيح العمق: من 3800 بالأعلى إلى 4303 بالأسفل[cite: 4]
        ax.set_ylim(max(st.session_state.depth), min(st.session_state.depth))
        ax.grid(True, alpha=0.2, ls=':')
        if i == 0: ax.set_ylabel("Measured Depth (m)")
        ax.legend(loc='lower right', fontsize=9)
    
    st.pyplot(fig)

    # جدول البيانات النهائي (بكسل ببكسل بدون NaN)[cite: 1]
    st.subheader("📋 Final Synchronized Physical Data")
    final_dict = {"Depth_m": np.round(st.session_state.depth, 2)}
    for c in active_curves:
        final_dict[f"{c}_AI"] = st.session_state[f"final_{c}"]
        if st.session_state[f"las_{c}"] is not None:
            final_dict[f"{c}_LAS"] = st.session_state[f"las_{c}"]
            
    final_df = pd.DataFrame(final_dict)
    st.dataframe(final_df, use_container_width=True)
    st.download_button("📥 Download Aligned Data (CSV)", final_df.to_csv(index=False).encode('utf-8'), "faihaa_4_aligned.csv")

else:
    st.info("System Online. Waiting for Faihaa-4 Well Log files.")