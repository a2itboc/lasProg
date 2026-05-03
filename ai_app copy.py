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

# =============================
# ⚙️ إعدادات
# =============================
MODEL_DIR = r"C:\Users\Envy\lasPrg\well_ai_factory_v5"
POPPLER_PATH = r"C:\poppler\Library\bin"

TOP_DEPTH = 3800
BOTTOM_DEPTH = 4303

tf.keras.mixed_precision.set_global_policy('float32')

# =============================
# 🧠 الموديل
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

@st.cache_resource
def load_engine():
    model = build_model()
    model.load_weights(os.path.join(MODEL_DIR, "GR_model.h5"))

    return {
        "model": model,
        "sc_x": joblib.load(os.path.join(MODEL_DIR, "GR_sc_x.pkl")),
        "sc_y": joblib.load(os.path.join(MODEL_DIR, "GR_sc_y.pkl"))
    }

engine = load_engine()

# =============================
# 📥 تحميل الملفات
# =============================
pdf_file = st.file_uploader("Upload PDF", type=["pdf"])
las_file = st.file_uploader("Upload LAS", type=["las"])

# =============================
# 🚀 التشغيل
# =============================
if pdf_file:

    pages = convert_from_bytes(pdf_file.read(), dpi=200, poppler_path=POPPLER_PATH)

    if len(pages) < 8:
        st.error("PDF لا يحتوي صفحات لوق كافية")
        st.stop()

    img = np.array(pages[7])
    st.image(img, caption="PDF Page")

    # =============================
    # 🎯 GR detection
    # =============================
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

    lower = np.array([30,40,40])
    upper = np.array([90,255,255])

    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((3,3),np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    st.image(mask, caption="GR mask")

    # =============================
    # 📊 track detection (SAFE)
    # =============================
    col_sum = np.sum(mask, axis=0)
    valid_cols = np.where(col_sum > np.percentile(col_sum, 60))[0]

    if len(valid_cols) < 10:
        st.error("لم يتم العثور على GR track")
        st.stop()

    track_left = int(valid_cols[0])
    track_right = int(valid_cols[-1])
    width = track_right - track_left

    # =============================
    # استخراج الإشارة
    # =============================
    raw = []

    for r in range(mask.shape[0]):
        idxs = np.where(mask[r] > 0)[0]

        if len(idxs) > 0:
            raw.append(np.median(idxs))
        else:
            raw.append(np.nan)

    raw = np.array(raw, dtype=np.float32)

    # interpolation
    raw = pd.Series(raw).interpolate().bfill().ffill().values

    # تحويل إلى GR
    raw_gr = (raw / width) * 150.0
    raw_gr = np.clip(raw_gr, 0, 150)

    raw_smooth = savgol_filter(raw_gr, 21, 3)

    # =============================
    # 🧠 موديل
    # =============================
    x_s = engine['sc_x'].transform(raw_smooth.reshape(-1,1)).flatten()

    padded = np.pad(x_s, (24,24), mode='symmetric')

    X = np.array([
        padded[i:i+48] for i in range(len(raw))
    ], dtype=np.float32)[..., np.newaxis]

    preds = engine['model'](X, training=False).numpy()
    values = engine['sc_y'].inverse_transform(preds).flatten()

    values = savgol_filter(values, 31, 3)
    values = np.clip(values, 0, 150)

    depth = np.linspace(TOP_DEPTH, BOTTOM_DEPTH, len(values))

    # =============================
    # 📈 AI plot
    # =============================
    fig, ax = plt.subplots(figsize=(5,10))
    ax.plot(values, depth, color='red', label='AI')
    ax.invert_yaxis()
    ax.grid()
    ax.legend()
    st.pyplot(fig)

    # =============================
    # 📊 LAS comparison (SAFE)
    # =============================
    if las_file:

        try:
            las = lasio.read(las_file)
        except:
            st.error("فشل قراءة LAS")
            st.stop()

        # البحث عن GR
        gr_key = None
        for key in las.keys():
            if "GR" in key.upper():
                gr_key = key
                break

        if gr_key is None:
            st.error("GR غير موجود في LAS")
            st.stop()

        las_depth = las.index.values
        las_gr = las[gr_key]

        df_ai = pd.DataFrame({"depth": depth, "AI": values})
        df_las = pd.DataFrame({"depth": las_depth, "LAS": las_gr})

        df = pd.merge_asof(
            df_ai.sort_values("depth"),
            df_las.sort_values("depth"),
            on="depth"
        )

        df = df.dropna()

        if len(df) < 50:
            st.error("البيانات المشتركة قليلة")
            st.stop()

        # =============================
        # 🔥 calibration (SAFE)
        # =============================
        best_mse = 1e9
        best_a, best_b = 1.0, 0.0

        for a in np.linspace(0.8, 1.2, 10):
            for b in np.linspace(-20, 20, 20):

                pred = a * df["AI"] + b
                mse = np.mean((df["LAS"] - pred)**2)

                if mse < best_mse:
                    best_mse = mse
                    best_a = a
                    best_b = b

        df["AI_cal"] = best_a * df["AI"] + best_b

        # =============================
        # metrics
        # =============================
        mse = mean_squared_error(df["LAS"], df["AI_cal"])
        mae = mean_absolute_error(df["LAS"], df["AI_cal"])

        st.subheader("Metrics")
        st.write(f"MSE: {mse:.3f}")
        st.write(f"MAE: {mae:.3f}")

        # =============================
        # plot comparison
        # =============================
        fig2, ax2 = plt.subplots(figsize=(5,10))

        ax2.plot(df["LAS"], df["depth"], label="LAS", color='green')
        ax2.plot(df["AI"], df["depth"], label="AI raw", color='red', alpha=0.4)
        ax2.plot(df["AI_cal"], df["depth"], label="AI calibrated", color='blue')

        ax2.invert_yaxis()
        ax2.grid()
        ax2.legend()

        st.pyplot(fig2)

        st.dataframe(df.head(300))