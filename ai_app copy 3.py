import streamlit as st
st.set_page_config(layout="wide")

import os
import numpy as np
import cv2
import joblib
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
import lasio
import pytesseract

from pdf2image import convert_from_bytes
from scipy.signal import savgol_filter
from sklearn.metrics import mean_squared_error

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet

# =============================
# PATHS
# =============================
MODEL_DIR = r"C:\Users\Envy\lasPrg\well_ai_factory_v5"
POPPLER_PATH = r"C:\poppler\Library\bin"

# =============================
# LOAD MODEL
# =============================
@st.cache_resource
def load_engine():
    model = tf.keras.models.load_model(os.path.join(MODEL_DIR,"GR_model.h5"), compile=False)
    sc_x = joblib.load(os.path.join(MODEL_DIR,"GR_sc_x.pkl"))
    sc_y = joblib.load(os.path.join(MODEL_DIR,"GR_sc_y.pkl"))
    return model, sc_x, sc_y

model, sc_x, sc_y = load_engine()

# =============================
# GRID DEPTH
# =============================
def detect_grid(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray,50,150)

    lines = cv2.HoughLinesP(edges,1,np.pi/180,100,
                            minLineLength=200,maxLineGap=10)

    ys=[]
    if lines is not None:
        for l in lines:
            x1,y1,x2,y2 = l[0]
            if abs(y1-y2)<3:
                ys.append(y1)

    ys=sorted(ys)

    clean=[]
    for y in ys:
        if not clean or abs(y-clean[-1])>10:
            clean.append(y)

    if len(clean)<2:
        return None,None

    spacing = np.median(np.diff(clean))
    return clean, spacing

def build_depth(lines, spacing, n):
    DEPTH_STEP = 25
    y0 = lines[0]
    d0 = 3800

    depth = np.zeros(n)
    for i in range(n):
        depth[i] = d0 + ((i-y0)/spacing)*DEPTH_STEP

    return depth

def refine_ocr(img, depth):
    text = pytesseract.image_to_string(img)

    import re
    nums = re.findall(r"\d{4}", text)
    nums = [int(n) for n in nums if 3000 < int(n) < 5000]

    if len(nums)==0:
        return depth

    shift = np.mean(nums) - np.mean(depth)
    return depth + shift

# =============================
# GR EXTRACTION
# =============================
def extract_gr(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv,np.array([30,40,40]),np.array([90,255,255]))

    raw=[]
    for r in range(mask.shape[0]):
        idx=np.where(mask[r]>0)[0]
        raw.append(np.mean(idx) if len(idx)>0 else np.nan)

    raw = pd.Series(raw).interpolate().bfill().ffill().values

    p1,p2 = np.percentile(raw,[1,99])
    raw = (raw-p1)/(p2-p1+1e-6)*150

    return savgol_filter(raw,11,2)

# =============================
# MODEL
# =============================
def run_model(raw):
    x = sc_x.transform(raw.reshape(-1,1)).flatten()
    pad = np.pad(x,(24,24),'symmetric')

    X = np.array([pad[i:i+48] for i in range(len(raw))])[...,None]
    pred = model(X, training=False).numpy()

    y = sc_y.inverse_transform(pred).flatten()
    return savgol_filter(y,11,2)

# =============================
# CALIBRATION
# =============================
def quantile_calibration(ai, las):
    q_ai = np.percentile(ai,[5,50,95])
    q_las = np.percentile(las,[5,50,95])

    scale = (q_las[2]-q_las[0])/(q_ai[2]-q_ai[0]+1e-6)
    offset = q_las[1]-scale*q_ai[1]

    return scale, offset

def local_refinement(ai, las):
    error = las - ai
    correction = savgol_filter(error,31,3)
    return ai + correction

# =============================
# UI
# =============================
pdf = st.file_uploader("PDF", type=["pdf"])
las_file = st.file_uploader("LAS", type=["las"])

if pdf:

    pages = convert_from_bytes(pdf.read(), dpi=200, poppler_path=POPPLER_PATH)
    img = np.array(pages[7])

    st.image(img)

    # ===== DEPTH =====
    lines, spacing = detect_grid(img)

    if lines is None:
        depth = np.linspace(3800,4300,img.shape[0])
        st.warning("Fallback depth")
    else:
        depth = build_depth(lines, spacing, img.shape[0])
        depth = refine_ocr(img, depth)

    # ===== GR =====
    raw = extract_gr(img)

    # ===== AI =====
    ai = run_model(raw)

    # ===== PLOT =====
    fig, ax = plt.subplots(figsize=(4,10))
    ax.plot(raw, depth, label="PDF")
    ax.plot(ai, depth, label="AI")
    ax.invert_yaxis()
    ax.legend()
    ax.grid()
    st.pyplot(fig)

    # ===== LAS =====
    if las_file:

        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(las_file.read())
            path = tmp.name

        las = lasio.read(path)

        key = [k for k in las.keys() if "GR" in k.upper()][0]

        d_las = np.array(las.index)
        g_las = np.array(las[key])

        df_ai = pd.DataFrame({"depth":depth[:len(ai)],"AI":ai})
        df_las = pd.DataFrame({"depth":d_las,"LAS":g_las})

        df = pd.merge_asof(df_ai.sort_values("depth"),
                           df_las.sort_values("depth"),
                           on="depth").dropna()

        ai_v = df["AI"].values
        las_v = df["LAS"].values
        depth_v = df["depth"].values

        # calibration
        scale, offset = quantile_calibration(ai_v, las_v)
        ai_cal = scale*ai_v + offset
        ai_final = local_refinement(ai_cal, las_v)

        # metrics
        mse = mean_squared_error(las_v, ai_final)
        mae = np.mean(np.abs(las_v-ai_final))
        corr = np.corrcoef(las_v, ai_final)[0,1]

        st.write("MSE:", mse)
        st.write("MAE:", mae)
        st.write("Correlation:", corr)

        # ===== PLOTS =====
        fig1, ax1 = plt.subplots(figsize=(5,10))
        ax1.plot(las_v, depth_v, label="LAS")
        ax1.plot(ai_final, depth_v, label="AI")
        ax1.plot(ai_v, depth_v, label="Raw", alpha=0.4)
        ax1.invert_yaxis()
        ax1.legend()
        ax1.grid()
        st.pyplot(fig1)

        # error
        error = las_v - ai_final

        fig2, ax2 = plt.subplots(figsize=(5,10))
        ax2.plot(error, depth_v, color='red')
        ax2.invert_yaxis()
        ax2.set_title("Error")
        st.pyplot(fig2)

        # scatter
        fig3, ax3 = plt.subplots()
        ax3.scatter(las_v, ai_final, s=5)
        ax3.plot([0,150],[0,150],'r--')
        st.pyplot(fig3)

        # histogram
        fig4, ax4 = plt.subplots()
        ax4.hist(error, bins=50)
        st.pyplot(fig4)

        # ===== TABLE =====
        table = pd.DataFrame({
            "Depth": depth_v,
            "LAS": las_v,
            "AI": ai_final,
            "Error": error
        })
        st.dataframe(table.head(100))

        # =============================
        # PDF REPORT
        # =============================
        os.makedirs("results", exist_ok=True)

        fig1.savefig("results/plot1.png")
        fig2.savefig("results/plot2.png")
        fig3.savefig("results/plot3.png")

        def build_report():
            doc = SimpleDocTemplate("results/report.pdf")
            styles = getSampleStyleSheet()

            content=[]
            content.append(Paragraph("Well Log Digitization Report", styles['Title']))
            content.append(Spacer(1,20))

            content.append(Paragraph(f"MSE: {mse:.3f}", styles['Normal']))
            content.append(Paragraph(f"MAE: {mae:.3f}", styles['Normal']))
            content.append(Paragraph(f"Correlation: {corr:.4f}", styles['Normal']))

            content.append(PageBreak())
            content.append(Image("results/plot1.png", width=400, height=600))
            content.append(PageBreak())
            content.append(Image("results/plot2.png", width=400, height=600))
            content.append(PageBreak())
            content.append(Image("results/plot3.png", width=400, height=400))

            doc.build(content)

        build_report()

        with open("results/report.pdf","rb") as f:
            st.download_button("Download Report", f, file_name="AI_Report.pdf")