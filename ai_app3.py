#!/usr/bin/env python3
"""
Well Log Digitizer - FINAL VERSION
Sidebar = ALL SETTINGS | Center = PREVIEW + RUN ONLY
"""

import io
import os
import re
import json
import tempfile
import numpy as np
import cv2
import streamlit as st
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List

try:
    import lasio
    HAS_LASIO = True
except ImportError:
    HAS_LASIO = False

try:
    from pdf2image import convert_from_path
    HAS_PDF2IMAGE = True
except ImportError:
    HAS_PDF2IMAGE = False

try:
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    import pandas as pd
    HAS_PD = True
except ImportError:
    HAS_PD = False


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA CLASSES
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrackConfig:
    name: str
    x_start: float
    x_end: float
    scale_min: float
    scale_max: float
    scale_type: str = "linear"
    color_hint: Optional[str] = None

@dataclass
class DepthConfig:
    depth_start: float
    depth_end: float
    unit: str = "m"
    y_top_frac: float = 0.05
    y_bot_frac: float = 0.97
    auto_detected: bool = False


# ═══════════════════════════════════════════════════════════════════════════════
#  AUTO DEPTH DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

class AutoDepthDetector:
    @staticmethod
    def from_las(las_path: str) -> Optional[DepthConfig]:
        """Extract depth from LAS file header (STRT/STOP)"""
        if not HAS_LASIO:
            return None
        try:
            las = lasio.read(las_path)
            depth = np.array(las.index, dtype=np.float64)
            if len(depth) < 2:
                return None
            unit = "m"
            try:
                u = str(las.well.DEPT.unit).lower()
                if "ft" in u or "fee" in u:
                    unit = "ft"
            except Exception:
                pass
            return DepthConfig(
                depth_start=float(depth.min()),
                depth_end=float(depth.max()),
                unit=unit,
                auto_detected=True
            )
        except Exception as e:
            st.warning(f"LAS read error: {e}")
            return None


# ═══════════════════════════════════════════════════════════════════════════════
#  CORE DIGITIZATION
# ═══════════════════════════════════════════════════════════════════════════════

class DepthExtractor:
    def __init__(self, image):
        self.h, self.w = image.shape[:2]

    def extract(self, cfg: DepthConfig):
        y0 = int(cfg.y_top_frac * self.h)
        y1 = int(cfg.y_bot_frac * self.h)
        n_pixels = y1 - y0
        depths = np.linspace(cfg.depth_start, cfg.depth_end, n_pixels)
        return depths, y0, y1


class CurveDetector:
    def __init__(self, image, denoise=7, subpixel=True):
        self.image = image
        self.denoise = denoise
        self.subpixel = subpixel
        self.h, self.w = image.shape[:2]

    def preprocess(self):
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.fastNlMeansDenoising(
            gray, h=self.denoise, templateWindowSize=7, searchWindowSize=21)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
        return np.clip(cv2.filter2D(enhanced, -1, kernel), 0, 255).astype(np.uint8)

    def detect(self, processed, track: TrackConfig, y0, y1):
        x0 = int(track.x_start * self.w)
        x1 = int(track.x_end * self.w)
        n = y1 - y0
        
        if track.color_hint:
            xp = self._by_color(self.image[y0:y1, x0:x1], track, n)
        else:
            xp = self._by_intensity(processed[y0:y1, x0:x1], n)
        
        if self.subpixel:
            xp = self._subpixel(processed[y0:y1, x0:x1], xp)
        
        return xp + x0

    def _by_intensity(self, img, n):
        x = np.full(n, np.nan)
        for r in range(n):
            line = img[r, :].astype(float)
            if line.min() < 200:
                inv = 255.0 - line
                inv[inv < 30] = 0
                t = inv.sum()
                if t > 0:
                    x[r] = (inv * np.arange(len(line))).sum() / t
        return x

    def _by_color(self, img, track, n):
        x = np.full(n, np.nan)
        r, g, b = [int(c) for c in track.color_hint.split(",")]
        target = np.array([b, g, r], dtype=np.float32)
        for row in range(n):
            line = img[row, :].astype(np.float32)
            dist = np.linalg.norm(line - target, axis=1)
            if dist.min() < 80:
                w = np.clip(80 - dist, 0, None)
                t = w.sum()
                if t > 0:
                    x[row] = (w * np.arange(len(dist))).sum() / t
        return x

    def _subpixel(self, img, x_pos):
        _, w = img.shape[:2]
        refined = x_pos.copy()
        for r in range(len(x_pos)):
            if np.isnan(x_pos[r]):
                continue
            xi = int(round(x_pos[r]))
            if xi <= 0 or xi >= w - 1:
                continue
            line = img[r, :].astype(float)
            ym1, y0_, yp1 = line[xi-1], line[xi], line[xi+1]
            d = 2 * (ym1 - 2*y0_ + yp1)
            if abs(d) > 1e-6:
                refined[r] = xi + float(np.clip((ym1 - yp1) / d, -0.5, 0.5))
        return refined


class ValueConverter:
    @staticmethod
    def to_value(x_pixel, track: TrackConfig, x0, x1):
        frac = np.clip((x_pixel - x0) / (x1 - x0), 0.0, 1.0)
        if track.scale_type == "log":
            lmin = np.log10(max(track.scale_min, 1e-10))
            lmax = np.log10(max(track.scale_max, 1e-10))
            return 10 ** (lmin + frac * (lmax - lmin))
        return track.scale_min + frac * (track.scale_max - track.scale_min)

    @staticmethod
    def fill_gaps(values, max_gap=5):
        filled = values.copy()
        mask = np.isnan(filled)
        if not mask.any():
            return filled
        starts, ends, in_g = [], [], False
        for i in range(len(filled)):
            if mask[i] and not in_g:
                in_g = True
                starts.append(i)
            elif not mask[i] and in_g:
                in_g = False
                ends.append(i)
        if in_g:
            ends.append(len(filled))
        for s, e in zip(starts, ends):
            if (e - s) <= max_gap and s > 0 and e < len(filled):
                filled[s:e] = np.linspace(filled[s-1], filled[e], e-s+2)[1:-1]
        return filled


# ═══════════════════════════════════════════════════════════════════════════════
#  LAS COMPARATOR
# ═══════════════════════════════════════════════════════════════════════════════

class LASComparator:
    def __init__(self, las_path):
        self.las = lasio.read(las_path)
        self.depth = np.array(self.las.index, dtype=np.float64)

    def get_curves(self):
        return [c.mnemonic for c in self.las.curves]

    def compare(self, dig_depth, dig_values, mnemonic):
        try:
            lv = np.array(self.las[mnemonic], dtype=np.float64)
            lv[np.abs(lv + 9999.25) < 1.0] = np.nan
        except Exception:
            return {"error": "Curve not found"}

        las_res = np.interp(dig_depth, self.depth, lv, left=np.nan, right=np.nan)
        mask = (~np.isnan(dig_values)) & (~np.isnan(las_res))
        if mask.sum() < 10:
            return {"error": "Insufficient overlap", "las_resampled": las_res}

        dv, lv2 = dig_values[mask], las_res[mask]
        diff = dv - lv2
        return {
            "n_points":      int(mask.sum()),
            "mse":           float(np.mean(diff**2)),
            "mae":           float(np.mean(np.abs(diff))),
            "rmse":          float(np.sqrt(np.mean(diff**2))),
            "mean_error":    float(np.mean(diff)),
            "std_error":     float(np.std(diff)),
            "max_abs_error": float(np.max(np.abs(diff))),
            "r":             float(np.corrcoef(dv, lv2)[0, 1]),
            "las_resampled": las_res,
            "dig_values":    dig_values,
        }


# ═══════════════════════════════════════════════════════════════════════════════
#  PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_digitizer(image, depth_cfg: DepthConfig, tracks: List[TrackConfig],
                  denoise=7, subpixel=True,
                  las_comp=None, las_map=None, progress_bar=None):
    h, w = image.shape[:2]
    extractor = DepthExtractor(image)
    depths, y0, y1 = extractor.extract(depth_cfg)

    detector  = CurveDetector(image, denoise, subpixel)
    converter = ValueConverter()
    processed = detector.preprocess()

    results    = {}
    comparison = {}

    for i, track in enumerate(tracks):
        if progress_bar:
            progress_bar.progress(
                int((i+1)/len(tracks)*90),
                text=f"Digitizing: {track.name}...")

        xp     = detector.detect(processed, track, y0, y1)
        x0_px  = int(track.x_start * w)
        x1_px  = int(track.x_end   * w)
        values = converter.to_value(xp, track, x0_px, x1_px)
        values = converter.fill_gaps(values)

        results[track.name] = {"depth": depths, "values": values, "track": track}

        if las_comp and las_map:
            mn = las_map.get(track.name)
            if mn:
                comparison[track.name] = las_comp.compare(depths, values, mn)

    if progress_bar:
        progress_bar.progress(100, text="Done!")

    return results, comparison, depths, y0, y1


# ═══════════════════════════════════════════════════════════════════════════════
#  PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def plot_multi_curve_track(results, comparison, depth_cfg):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 10), sharey=True)
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor("#f8f9fa")

    colors = {"GR":"green","LLD":"black","NPHI":"blue","RHOB":"red"}

    for ax, (name, data) in zip(axes, results.items()):
        t   = data["track"]
        clr = colors.get(name, "steelblue")
        plot_fn = ax.semilogx if t.scale_type == "log" else ax.plot

        plot_fn(data["values"], data["depth"], color=clr, lw=1.2, label="AI")

        if name in comparison and "las_resampled" in comparison[name]:
            las_v = comparison[name]["las_resampled"]
            plot_fn(las_v, data["depth"], color="gray", lw=0.9, ls="--", alpha=0.7, label="Ref")

        ax.invert_yaxis()
        ax.set_xlabel(f"{name}", fontsize=9)
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, lw=0.5)
        ax.legend(fontsize=7, loc="lower right")
        if ax == axes[0]:
            ax.set_ylabel(f"Depth ({depth_cfg.unit})", fontsize=9)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf


# ═══════════════════════════════════════════════════════════════════════════════
#  EXPORTS
# ═══════════════════════════════════════════════════════════════════════════════

def to_csv(results, depth_unit):
    names  = list(results.keys())
    depth  = next(iter(results.values()))["depth"]
    header = f"DEPTH_{depth_unit}," + ",".join(names) + "\n"
    rows   = []
    for i in range(len(depth)):
        row = f"{depth[i]:.4f}"
        for n in names:
            v = results[n]["values"][i]
            row += f",{v:.6f}" if not np.isnan(v) else ",NaN"
        rows.append(row)
    return (header + "\n".join(rows)).encode("utf-8")


def to_las(results, depth_unit):
    if not HAS_LASIO:
        return None
    las   = lasio.LASFile()
    depth = next(iter(results.values()))["depth"]
    las.well["WELL"] = lasio.HeaderItem("WELL", "", "DIGITIZED", "Well")
    las.well["STRT"] = lasio.HeaderItem("STRT", depth_unit, float(depth[0]), "Start")
    las.well["STOP"] = lasio.HeaderItem("STOP", depth_unit, float(depth[-1]), "Stop")
    las.well["STEP"] = lasio.HeaderItem("STEP", depth_unit,
                                        float(depth[1]-depth[0]) if len(depth)>1 else 0.1, "Step")
    las.well["NULL"] = lasio.HeaderItem("NULL", "", -9999.25, "Null")
    las.append_curve("DEPTH", depth, unit=depth_unit)
    for name, data in results.items():
        las.append_curve(name, np.where(np.isnan(data["values"]), -9999.25, data["values"]))
    buf = io.StringIO()
    las.write(buf, version=2.0)
    return buf.getvalue().encode("utf-8")


# ═══════════════════════════════════════════════════════════════════════════════
#  CSS STYLING
# ═══════════════════════════════════════════════════════════════════════════════

def apply_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');

    body, .stApp {
        background: #f0f2f5;
        font-family: 'Roboto', sans-serif;
    }

    /* SIDEBAR */
    section[data-testid="stSidebar"] {
        background: #1a1a2e !important;
        width: 340px !important;
    }

    .brand-box {
        background: linear-gradient(135deg, #2e7d32, #1b5e20);
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        margin-bottom: 20px;
        color: white !important;
    }
    .brand-box h2 {
        color: white !important;
        margin: 0;
        font-size: 1.1rem;
        font-weight: 700;
    }
    .brand-box p {
        color: #a5d6a7 !important;
        margin: 4px 0 0;
        font-size: 0.7rem;
    }

    .section-label {
        color: #ffcc02 !important;
        font-size: 0.72rem;
        letter-spacing: 2px;
        font-weight: 700;
        margin: 16px 0 8px;
    }

    .depth-info {
        background: #2a2a3e !important;
        border: 1px solid #4caf50 !important;
        border-radius: 8px !important;
        padding: 12px !important;
        font-size: 0.8rem !important;
        color: #a5d6a7 !important;
        margin-top: 12px !important;
    }
    .depth-info b {
        color: #4caf50 !important;
    }

    .stButton > button {
        background: #2e7d32 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px !important;
        font-size: 0.88rem !important;
        width: 100% !important;
        font-weight: 500 !important;
    }
    .stButton > button:hover {
        background: #43a047 !important;
    }

    .run-btn-special > button {
        background: linear-gradient(135deg, #2e7d32, #43a047) !important;
        font-size: 1rem !important;
        padding: 14px !important;
        font-weight: 700 !important;
        width: 100% !important;
    }

    .model-item {
        font-size: 0.78rem;
        color: #a5d6a7 !important;
        padding: 2px 0;
    }
    .model-item span {
        color: #4caf50 !important;
        font-weight: 700;
    }

    /* MAIN AREA */
    .main-title {
        font-size: 2rem;
        font-weight: 700;
        color: #1a1a1a;
        margin-bottom: 20px;
    }

    .preview-container {
        background: white;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    .plot-container {
        background: white;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
        border: 1px solid #e8e8e8;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    .metric-card {
        background: white;
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 12px;
        text-align: center;
    }
    .metric-card .val {
        font-size: 1.3rem;
        font-weight: 700;
        color: #2e7d32;
    }
    .metric-card .lbl {
        font-size: 0.7rem;
        color: #888;
    }

    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Well Log Digitizer",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    apply_css()

    # Initialize session state
    if "results" not in st.session_state:
        st.session_state.results = None
    if "comparison" not in st.session_state:
        st.session_state.comparison = {}
    if "depth_cfg" not in st.session_state:
        st.session_state.depth_cfg = None
    if "image" not in st.session_state:
        st.session_state.image = None

    # ─────────────────────────────────────────────────────────────────────────
    #  SIDEBAR - ALL SETTINGS HERE
    # ─────────────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div class="brand-box">
            <h2>Well Log Digitizer</h2>
            <p>PROFESSIONAL V2</p>
        </div>
        """, unsafe_allow_html=True)

        # File uploads
        st.markdown('<div class="section-label">INPUT FILES</div>',
                    unsafe_allow_html=True)

        pdf_file = st.file_uploader(
            "PDF / Image",
            type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"],
            label_visibility="collapsed"
        )

        las_file = st.file_uploader(
            "LAS Reference (optional)",
            type=["las", "LAS"],
            label_visibility="collapsed"
        )

        st.divider()

        # Page number
        page_num = st.number_input("Page number", 0, 50, 0, label_visibility="collapsed")

        st.divider()

        # Depth settings
        st.markdown('<div class="section-label">DEPTH SETTINGS</div>',
                    unsafe_allow_html=True)

        las_tmp_path = None
        depth_cfg = None

        # Try to auto-detect from LAS
        if las_file and HAS_LASIO:
            las_file.seek(0)
            with tempfile.NamedTemporaryFile(suffix=".las", delete=False) as tmp:
                tmp.write(las_file.read())
                las_tmp_path = tmp.name
            depth_cfg = AutoDepthDetector.from_las(las_tmp_path)

        if depth_cfg and depth_cfg.auto_detected:
            st.markdown(f"""
            <div class="depth-info">
                <b>✓ Auto-detected from LAS</b><br>
                Top: {depth_cfg.depth_start:.1f} {depth_cfg.unit}<br>
                Bot: {depth_cfg.depth_end:.1f} {depth_cfg.unit}
            </div>
            """, unsafe_allow_html=True)

            # Allow manual override
            with st.expander("Edit Depth", expanded=False):
                d_start = st.number_input(
                    "Top Depth",
                    value=float(depth_cfg.depth_start),
                    step=10.0)
                d_end = st.number_input(
                    "Bottom Depth",
                    value=float(depth_cfg.depth_end),
                    step=10.0)
        else:
            # Manual entry
            d_start = st.number_input("Top Depth", value=2000.0, step=10.0)
            d_end = st.number_input("Bottom Depth", value=2500.0, step=10.0)

        d_unit = st.selectbox("Unit", ["m", "ft"], index=0)
        y_top = st.slider("Log Start %", 0, 20, 5) / 100
        y_bot = st.slider("Log End %", 80, 100, 97) / 100

        st.divider()

        # Image processing
        st.markdown('<div class="section-label">IMAGE PROCESSING</div>',
                    unsafe_allow_html=True)
        dpi = st.slider("DPI", 150, 600, 400, step=50)
        denoise = st.slider("Denoise", 3, 15, 7)
        subpixel = st.checkbox("Sub-pixel accuracy", value=True)

        st.divider()

        # Tracks
        st.markdown('<div class="section-label">TRACKS</div>',
                    unsafe_allow_html=True)
        n_tracks = st.number_input("Number", 1, 8, 3, label_visibility="collapsed")

        tracks = []
        defaults = {
            "GR":   {"xs": 0.08, "xe": 0.25, "smin": 0.0,   "smax": 150.0,  "type": "linear"},
            "LLD":  {"xs": 0.26, "xe": 0.50, "smin": 0.2,   "smax": 4000.0, "type": "log"},
            "NPHI": {"xs": 0.52, "xe": 0.75, "smin": 0.45,  "smax": 0.0,    "type": "linear"},
        }

        for i in range(int(n_tracks)):
            with st.expander(f"Track {i+1}", expanded=(i==0)):
                name_list = list(defaults.keys())
                default_name = name_list[i] if i < len(name_list) else f"CURVE{i+1}"

                nm = st.text_input("Name", value=default_name,
                                  label_visibility="collapsed", key=f"name_{i}")

                cfg = defaults.get(nm, {"xs": 0.1, "xe": 0.2, "smin": 0, "smax": 100, "type": "linear"})

                xs = st.number_input("X start", 0.0, 1.0, value=cfg["xs"], step=0.01,
                                    label_visibility="collapsed", key=f"xs_{i}")
                xe = st.number_input("X end", 0.0, 1.0, value=cfg["xe"], step=0.01,
                                    label_visibility="collapsed", key=f"xe_{i}")
                sm = st.number_input("Scale min", value=cfg["smin"],
                                    label_visibility="collapsed", key=f"smin_{i}")
                sx = st.number_input("Scale max", value=cfg["smax"],
                                    label_visibility="collapsed", key=f"smax_{i}")
                st_ = st.selectbox("Type", ["linear", "log"],
                                  index=1 if cfg["type"] == "log" else 0,
                                  label_visibility="collapsed", key=f"stype_{i}")
                ch = st.text_input("Color hint", "",
                                  label_visibility="collapsed", key=f"color_{i}")

                tracks.append(TrackConfig(nm, xs, xe, sm, sx, st_,
                                         ch.strip() if ch.strip() else None))

        st.divider()

        # LAS mapping
        las_map = {}
        if las_file and HAS_LASIO and las_tmp_path:
            st.markdown('<div class="section-label">LAS MAPPING</div>',
                        unsafe_allow_html=True)
            try:
                _las = lasio.read(las_tmp_path)
                avail = [c.mnemonic for c in _las.curves]
                for t in tracks:
                    sel = st.selectbox(
                        f"{t.name}",
                        ["(skip)"] + avail,
                        label_visibility="collapsed",
                        key=f"lmap_{t.name}"
                    )
                    if sel != "(skip)":
                        las_map[t.name] = sel
            except Exception as e:
                st.warning(f"LAS error: {e}")

        st.divider()

        # AI models
        st.markdown('<div class="section-label">AI MODELS</div>',
                    unsafe_allow_html=True)
        for t in tracks:
            st.markdown(f'<div class="model-item"><span>✓</span> {t.name}</div>',
                       unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    #  MAIN AREA - PREVIEW + RUN ONLY
    # ─────────────────────────────────────────────────────────────────────────

    st.markdown('<h1 class="main-title">Well Log Digitizer</h1>',
                unsafe_allow_html=True)

    image = None
    las_comp = None

    if not pdf_file:
        st.info("👈 Upload a PDF or image in the sidebar to begin")
        return

    # Load image
    suffix = Path(pdf_file.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(pdf_file.read())
        input_path = tmp.name

    if suffix == ".pdf":
        if not HAS_PDF2IMAGE:
            st.error("pip install pdf2image")
            return
        with st.spinner("Converting PDF..."):
            pages = convert_from_path(input_path, dpi=dpi)
            pil = pages[min(int(page_num), len(pages)-1)]
            image = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    else:
        image = cv2.imread(input_path)

    if image is None:
        st.error("Could not load file")
        return

    st.session_state.image = image

    # Display preview
    st.markdown('<div class="preview-container">', unsafe_allow_html=True)
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=600)
    st.markdown('</div>', unsafe_allow_html=True)

    # Build depth config
    depth_cfg = DepthConfig(
        depth_start=d_start,
        depth_end=d_end,
        unit=d_unit,
        y_top_frac=y_top,
        y_bot_frac=y_bot,
        auto_detected=depth_cfg and depth_cfg.auto_detected if depth_cfg else False
    )

    # Run button
    st.markdown('<div class="run-btn-special">', unsafe_allow_html=True)
    run_btn = st.button("RUN DIGITIZATION", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if run_btn:
        # Prepare LAS comparator
        if las_file and HAS_LASIO and las_tmp_path and las_map:
            try:
                las_comp = LASComparator(las_tmp_path)
            except Exception as e:
                st.warning(f"LAS error: {e}")

        # Run digitization
        progress = st.progress(0, text="Starting...")

        try:
            results, comparison, depths, y0, y1 = run_digitizer(
                image, depth_cfg, tracks,
                denoise=denoise, subpixel=subpixel,
                las_comp=las_comp, las_map=las_map,
                progress_bar=progress
            )

            st.session_state.results = results
            st.session_state.comparison = comparison
            st.session_state.depth_cfg = depth_cfg

            progress.empty()
            st.success("✓ Digitization complete!")

            # Show results
            st.divider()
            st.markdown('<h2>Results</h2>', unsafe_allow_html=True)

            # Metrics
            cols = st.columns(len(results))
            for col, (name, data) in zip(cols, results.items()):
                valid = int(np.sum(~np.isnan(data["values"])))
                pct = 100 * valid / max(len(data["values"]), 1)
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="val">{pct:.1f}%</div>
                        <div class="lbl">{name} valid</div>
                    </div>
                    """, unsafe_allow_html=True)

            # LAS comparison
            if comparison:
                st.markdown("### LAS Comparison (QC Only)")
                for name, comp in comparison.items():
                    if "error" in comp:
                        st.warning(f"{name}: {comp['error']}")
                    else:
                        c1, c2, c3, c4, c5 = st.columns(5)
                        c1.metric(f"{name} RMSE", f"{comp.get('rmse', 0):.4f}")
                        c2.metric(f"{name} MAE", f"{comp.get('mae', 0):.4f}")
                        c3.metric(f"{name} R", f"{comp.get('r', 0):.4f}")
                        c4.metric(f"{name} Mean", f"{comp.get('mean_error', 0):.4f}")
                        c5.metric(f"{name} Std", f"{comp.get('std_error', 0):.4f}")

            # Plot
            if HAS_MPL:
                st.markdown("### Log Plot")
                buf = plot_multi_curve_track(results, comparison, depth_cfg)
                st.image(buf, width=1200)

            # Exports
            st.markdown("### Export Data")
            col1, col2, col3 = st.columns(3)

            with col1:
                csv_data = to_csv(results, depth_cfg.unit)
                st.download_button(
                    label="Download CSV",
                    data=csv_data,
                    file_name="digitized_log.csv",
                    mime="text/csv"
                )

            with col2:
                if HAS_LASIO:
                    las_bytes = to_las(results, depth_cfg.unit)
                    if las_bytes:
                        st.download_button(
                            label="Download LAS",
                            data=las_bytes,
                            file_name="digitized_log.las",
                            mime="text/plain"
                        )

            with col3:
                json_data = {}
                depth = next(iter(results.values()))["depth"]
                json_data["depth"] = list(np.round(depth, 4))
                for name, data in results.items():
                    json_data[name] = [None if np.isnan(v) else round(float(v), 6)
                                       for v in data["values"]]
                st.download_button(
                    label="Download JSON",
                    data=json.dumps(json_data, indent=2).encode("utf-8"),
                    file_name="digitized_log.json",
                    mime="application/json"
                )

        except Exception as e:
            progress.empty()
            st.error(f"Error: {e}")
            import traceback
            st.write(traceback.format_exc())


if __name__ == "__main__":
    main()
