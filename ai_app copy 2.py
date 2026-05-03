import streamlit as st
st.set_page_config(layout="wide")

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import cv2
import joblib
import tensorflow as tf
from pdf2image import convert_from_bytes
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import pandas as pd
import lasio
from sklearn.metrics import mean_squared_error, mean_absolute_error

# DTW
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean

# PDF
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet

# =============================
# ⚙️ إعدادات
# =============================
MODEL_DIR = r"C:\Users\Envy\lasPrg\well_ai_factory_v5"
POPPLER_PATH = r"C:\poppler\Library\bin"

TOP_DEPTH = 3800
BOTTOM_DEPTH = 4303

# =============================
# 🧠 MODEL (الأصلي)
# =============================
def build_model():
    inputs = tf.keras.layers.Input(shape=(48,1))

    x = tf.keras.layers.BatchNormalization()(inputs)
    x = tf.keras.layers.Conv1D(128,7,padding='same',activation='gelu')(x)

    for d in [1,2,4,8]:
        res = tf.keras.layers.Conv1D(128,1,padding='same')(x)

        x = tf.keras.layers.Conv1D(128,3,padding='same',dilation_rate=d)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation('gelu')(x)

        x = tf.keras.layers.Conv1D(128,3,padding='same',dilation_rate=d)(x)
        x = tf.keras.layers.Add()([x,res])

    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dense(256, activation='gelu')(x)

    outputs = tf.keras.layers.Dense(1, dtype='float32')(x)
    return tf.keras.Model(inputs, outputs)

# =============================
# 🔥 SAFE LOADER
# =============================
@st.cache_resource
def load_engine():
    path = os.path.join(MODEL_DIR, "GR_model.h5")

    try:
        model = tf.keras.models.load_model(path, compile=False)
        st.success("✔ Full model loaded")
    except:
        try:
            model = build_model()
            model.load_weights(path)
            st.success("✔ Weights loaded")
        except Exception as e:
            st.error("❌ Model load failed")
            st.code(str(e))
            st.stop()

    return {
        "model": model,
        "sc_x": joblib.load(os.path.join(MODEL_DIR, "GR_sc_x.pkl")),
        "sc_y": joblib.load(os.path.join(MODEL_DIR, "GR_sc_y.pkl"))
    }

engine = load_engine()

# =============================
# 🔥 SAFE DTW
# =============================
def safe_dtw(ai, las):

    try:
        # تنظيف وتحويل
        ai = np.asarray(ai, dtype=np.float32).reshape(-1)
        las = np.asarray(las, dtype=np.float32).reshape(-1)

        ai = np.nan_to_num(ai)
        las = np.nan_to_num(las)

        # fastdtw يفضل list
        ai_list = ai.tolist()
        las_list = las.tolist()

        _, path = fastdtw(ai_list, las_list, dist=euclidean)

        ai_new = np.array([ai[i] for i,j in path])
        las_new = np.array([las[j] for i,j in path])

        return ai_new, las_new, "DTW"

    except Exception as e:
        # fallback: shift alignment
        best_shift = 0
        best_err = 1e9

        for s in range(-30, 30):
            shifted = np.roll(ai, s)
            err = np.mean((las - shifted)**2)

            if err < best_err:
                best_err = err
                best_shift = s

        return np.roll(ai, best_shift), las, f"SHIFT fallback (shift={best_shift})"

# =============================
# 📥 Upload
# =============================
pdf_file = st.file_uploader("Upload PDF", type=["pdf"])
las_file = st.file_uploader("Upload LAS", type=["las"])

# =============================
# 🚀 Run
# =============================
if pdf_file:

    pages = convert_from_bytes(pdf_file.read(), dpi=200, poppler_path=POPPLER_PATH)

    if len(pages) < 8:
        st.error("PDF غير كافي")
        st.stop()

    img = np.array(pages[7])
    st.image(img)

    # =============================
    # Mask
    # =============================
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([30,40,40]), np.array([90,255,255]))

    raw = []
    for r in range(mask.shape[0]):
        idx = np.where(mask[r] > 0)[0]
        raw.append(np.mean(idx) if len(idx)>0 else np.nan)

    raw = pd.Series(raw).interpolate().bfill().ffill().values

    # scaling
    p1, p2 = np.percentile(raw, [2,98])
    raw_gr = (raw - p1)/(p2-p1+1e-6)*150
    raw_gr = np.clip(raw_gr,0,150)

    raw_smooth = savgol_filter(raw_gr, 21, 3)

    # =============================
    # MODEL
    # =============================
    x_s = engine['sc_x'].transform(raw_smooth.reshape(-1,1)).flatten()
    padded = np.pad(x_s,(24,24),'symmetric')

    X = np.array([padded[i:i+48] for i in range(len(raw))])[...,np.newaxis]
    preds = engine['model'](X, training=False).numpy()

    values = engine['sc_y'].inverse_transform(preds).flatten()
    values = savgol_filter(values,31,3)

    depth = np.linspace(TOP_DEPTH,BOTTOM_DEPTH,len(values))

    # =============================
    # LAS
    # =============================
    if las_file:

        import tempfile

        with tempfile.NamedTemporaryFile(delete=False, suffix=".las") as tmp:
            tmp.write(las_file.read())
            temp_path = tmp.name

        las = lasio.read(temp_path, encoding="latin-1", ignore_header_errors=True)

        gr_key = [k for k in las.keys() if "GR" in k.upper()][0]

        las_depth = np.array(las.index)
        las_gr = np.array(las[gr_key])

        df_ai = pd.DataFrame({"depth":depth,"AI":values})
        df_las = pd.DataFrame({"depth":las_depth,"LAS":las_gr})

        df = pd.merge_asof(
            df_ai.sort_values("depth"),
            df_las.sort_values("depth"),
            on="depth"
        ).dropna()

        # =============================
        # 🔥 DTW SAFE
        # =============================
        ai_aligned, las_aligned, method = safe_dtw(df["AI"], df["LAS"])

        st.write("Alignment method:", method)

        # =============================
        # Calibration
        # =============================
        a, b = 1, 0
        best_mse = 1e9

        for aa in np.linspace(0.8,1.2,10):
            for bb in np.linspace(-20,20,20):
                pred = aa*ai_aligned + bb
                mse = np.mean((las_aligned - pred)**2)

                if mse < best_mse:
                    best_mse = mse
                    a, b = aa, bb

        ai_final = a*ai_aligned + b

        # =============================
        # Metrics
        # =============================
        mse = mean_squared_error(las_aligned, ai_final)
        mae = mean_absolute_error(las_aligned, ai_final)
        corr = np.corrcoef(las_aligned, ai_final)[0,1]

        st.write(f"MSE: {mse:.3f}")
        st.write(f"MAE: {mae:.3f}")
        st.write(f"Correlation: {corr:.4f}")

        # =============================
        # Plot
        # =============================
        fig, ax = plt.subplots(figsize=(5,10))
        ax.plot(las_aligned, range(len(las_aligned)), label="LAS")
        ax.plot(ai_final, range(len(ai_final)), label="AI")
        ax.invert_yaxis()
        ax.legend()
        ax.grid()
        st.pyplot(fig)

        # =============================
        # PDF REPORT
        # =============================
        os.makedirs("results", exist_ok=True)

        plot_path = "results/plot.png"
        fig.savefig(plot_path)

        pdf_path = "results/report.pdf"

        doc = SimpleDocTemplate(pdf_path)
        styles = getSampleStyleSheet()

        content = []
        content.append(Paragraph("GR AI QC Report", styles['Title']))
        content.append(Spacer(1,20))

        content.append(Paragraph(f"MSE: {mse:.3f}", styles['Normal']))
        content.append(Paragraph(f"MAE: {mae:.3f}", styles['Normal']))
        content.append(Paragraph(f"Correlation: {corr:.4f}", styles['Normal']))
        content.append(Paragraph(f"Alignment: {method}", styles['Normal']))

        content.append(Spacer(1,20))
        content.append(Image(plot_path, width=400, height=600))

        doc.build(content)

        with open(pdf_path, "rb") as f:
            st.download_button("Download PDF", f, file_name="QC_Report.pdf")