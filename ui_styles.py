import streamlit as st

G  = "#1a7a4a"  # Green
LG = "#e8f5ee"  # Light Green

def apply_custom_styles():
    """Injects CSS into the Streamlit app for custom styling."""
    st.markdown(f"""
    <style>
    [data-testid="stAppViewContainer"] {{ background: #f0f4f8; }}
    [data-testid="stSidebar"] {{ background: white; border-right: 1px solid #e0e0e0; }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 0 !important; }}
    #MainMenu, footer {{ visibility: hidden; }}
    header {{ visibility: hidden; }}

    .top-header {{
        background: white; padding: 10px 28px;
        display: flex; align-items: center; gap: 14px;
        border-bottom: 3px solid {G}; border-radius: 0 0 14px 14px;
        margin-bottom: 24px; box-shadow: 0 2px 10px rgba(0,0,0,0.07);
    }}
    .flag {{ display:flex; flex-direction:column; width:38px; height:25px;
             border-radius:3px; overflow:hidden; box-shadow:0 1px 4px rgba(0,0,0,0.25); flex-shrink:0; }}
    .flag-red   {{ background:#CE1126; flex:1; }}
    .flag-white {{ background:white;   flex:1; }}
    .flag-black {{ background:#000;    flex:1; }}
    .hdr-sep  {{ width:2px; height:42px; background:{G}; border-radius:2px; flex-shrink:0; }}
    .hdr-ministry {{ font-size:12px; color:#666; font-weight:500; line-height:1.35; }}
    .hdr-main     {{ font-size:15px; color:{G}; font-weight:800; line-height:1.35; }}
    .hdr-dept     {{ font-size:11px; color:#aaa; line-height:1.35; }}

    .sb-brand {{ background:linear-gradient(135deg,{G},#27ae60); color:white;
                 padding:26px 20px 22px; margin:-1rem -1rem 1.2rem; text-align:center; }}
    .sb-brand h2 {{ margin:0; font-size:17px; font-weight:900; letter-spacing:.3px; color:white; }}
    .sb-edition  {{ font-size:10px; letter-spacing:2.5px; opacity:.8; margin-top:5px; text-transform:uppercase; }}
    .sb-section  {{ font-size:10px; font-weight:700; color:#aaa; letter-spacing:1.8px;
                    text-transform:uppercase; margin:12px 0 6px; }}

    .card {{ background:white; border-radius:16px; padding:28px 30px;
             box-shadow:0 2px 12px rgba(0,0,0,0.06); margin-bottom:20px; }}
    .card-title {{ font-size:12px; font-weight:800; letter-spacing:1.8px; color:{G};
                   text-transform:uppercase; margin-bottom:16px; padding-bottom:10px;
                   border-bottom:2px solid {LG}; }}

    .wlc-badge  {{ display:inline-block; border:1.5px solid {G}; color:{G};
                   padding:4px 18px; border-radius:100px; font-size:10px;
                   letter-spacing:2.5px; font-weight:700; text-transform:uppercase; margin-bottom:22px; }}
    .wlc-title  {{ font-size:44px; font-weight:900; color:#1a1a2e; margin:0 0 10px; line-height:1.1; }}
    .wlc-sub    {{ font-size:16px; color:#999; margin-bottom:28px; }}
    .wlc-divider{{ height:3px; width:64px; background:linear-gradient(90deg,{G},#2ecc71);
                   border-radius:2px; margin:0 auto 30px; }}
    .upload-hint {{ border:2px dashed {G}; background:{LG}; border-radius:12px;
                    padding:30px 20px; text-align:center; color:{G};
                    font-weight:700; font-size:15px; }}
    .upload-hint-sub {{ font-size:12px; color:#888; margin-top:6px; font-weight:400; }}

    .metric-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:22px; }}
    .metric-box  {{ background:white; border-radius:14px; padding:18px 12px; text-align:center;
                    border-left:4px solid {G}; box-shadow:0 2px 8px rgba(0,0,0,0.05); }}
    .metric-label{{ font-size:10px; color:#aaa; text-transform:uppercase; letter-spacing:1.8px;
                    font-weight:700; margin-bottom:8px; }}
    .metric-value{{ font-size:26px; font-weight:900; color:{G}; }}

    .curve-badge {{ display:inline-block; padding:4px 12px; border-radius:20px;
                    font-size:11px; font-weight:700; margin:2px 4px; }}

    .exp-card  {{ background:white; border-radius:14px; padding:26px 20px; text-align:center;
                  box-shadow:0 2px 10px rgba(0,0,0,0.06); border-top:4px solid {G}; margin-bottom:12px; }}
    .exp-icon  {{ font-size:40px; margin-bottom:12px; }}
    .exp-title {{ font-size:16px; font-weight:800; color:#1a1a2e; margin-bottom:6px; }}
    .exp-desc  {{ font-size:12px; color:#999; margin-bottom:18px; line-height:1.5; }}

    div[data-testid="stDownloadButton"] button,
    div[data-testid="stButton"] > button {{
        background:{G} !important; color:white !important; border:none !important;
        border-radius:10px !important; font-weight:700 !important; font-size:14px !important;
        padding:10px 20px !important; width:100% !important; transition:opacity .2s !important;
    }}
    div[data-testid="stDownloadButton"] button:hover,
    div[data-testid="stButton"] > button:hover {{ opacity:0.82 !important; color:white !important; }}
    div[data-testid="stFileUploader"] {{
        border:2px dashed {G} !important; border-radius:10px !important;
        background:{LG} !important; padding:10px !important;
    }}
    div[data-testid="stAlert"] {{ border-radius:10px !important; }}
    </style>
    """, unsafe_allow_html=True)

def render_top_header():
    """Renders the Ministry of Oil top header."""
    st.markdown(f"""
    <div class="top-header">
      <div class="flag">
        <div class="flag-red"></div><div class="flag-white"></div><div class="flag-black"></div>
      </div>
      <div class="hdr-sep"></div>
      <div>
        <div class="hdr-ministry">Ministry of Oil</div>
        <div class="hdr-main">Reservoirs and Fields Development Directorate</div>
        <div class="hdr-dept">Petroleum Information Department</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def render_sidebar_header():
    """Renders the sidebar brand header."""
    st.markdown("""
    <div class="sb-brand">
      <h2>Well Log Digitizer</h2>
      <div class="sb-edition">Professional Edition · V2</div>
    </div>
    """, unsafe_allow_html=True)

def sb_section(label):
    """Utility to render a sidebar section header."""
    st.markdown(f'<div class="sb-section">{label}</div>', unsafe_allow_html=True)

def card_start(title):
    """Starts a custom UI card."""
    st.markdown(f'<div class="card"><div class="card-title">{title}</div>', unsafe_allow_html=True)

def card_end():
    """Ends a custom UI card."""
    st.markdown('</div>', unsafe_allow_html=True)
