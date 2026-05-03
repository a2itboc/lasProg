import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.signal import savgol_filter

# =============================
# 📥 ضع بياناتك هنا
# =============================
data = [
[3800,39.5572,37.3449],
[3800.2287,38.1725,34.6852],
[3800.4575,36.9001,34.528],
[3800.6862,35.7402,31.9935],
[3800.915,34.6926,34.5545],
[3801.1437,33.7575,37.3109],
[3801.3724,32.9347,37.1788],
[3801.6012,32.2243,37.5118],
[3801.8299,31.6263,41.7395],
[3802.0587,31.1407,39.7298],
]

df = pd.DataFrame(data, columns=["Depth","LAS","AI"])

# =============================
# 📊 Metrics
# =============================
mse = mean_squared_error(df["LAS"], df["AI"])
mae = mean_absolute_error(df["LAS"], df["AI"])
rmse = np.sqrt(mse)

# =============================
# 📈 Correlation
# =============================
corr = np.corrcoef(df["LAS"], df["AI"])[0,1]

# =============================
# 🔊 Noise
# =============================
las_s = savgol_filter(df["LAS"], 5, 2)
ai_s  = savgol_filter(df["AI"], 5, 2)

noise_las = np.var(df["LAS"] - las_s)
noise_ai  = np.var(df["AI"] - ai_s)

# =============================
# 📉 Smoothness
# =============================
smooth_las = np.std(np.diff(df["LAS"]))
smooth_ai  = np.std(np.diff(df["AI"]))

# =============================
# 📊 النتائج
# =============================
print("=== QC REPORT ===")
print(f"MSE: {mse:.3f}")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"Correlation: {corr:.4f}")

print("\n--- Noise ---")
print(f"LAS: {noise_las:.3f}")
print(f"AI : {noise_ai:.3f}")

print("\n--- Smoothness ---")
print(f"LAS: {smooth_las:.3f}")
print(f"AI : {smooth_ai:.3f}")

# =============================
# 🧠 حكم نهائي
# =============================
if noise_ai < noise_las and corr > 0.95:
    print("\n🔥 AI أفضل (أنظف وأكثر استقرار)")
else:
    print("\n⚠️ LAS مازال المرجع الأفضل")