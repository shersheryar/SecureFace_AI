"""
SecureFace AI - Multi-Modal Biometric Access Control System
============================================================
Main Dashboard & System Overview

A final-year research project focusing on anti-spoofing biometric verification
using InsightFace (ArcFace + RetinaFace) and multi-modal liveness detection.

Author: SecureFace AI Research Team
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import time

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="SecureFace AI | Command Center",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# Custom CSS - Dark Security Command Center Theme
# ============================================

CUSTOM_CSS = """
<style>
    /* Import custom fonts */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Orbitron:wght@400;600;700;900&display=swap');
    
    /* Root variables */
    :root {
        --bg-primary: #0a0e17;
        --bg-secondary: #111827;
        --bg-card: #1a1f2e;
        --bg-hover: #252b3d;
        --accent-cyan: #00f5ff;
        --accent-green: #00ff88;
        --accent-red: #ff3366;
        --accent-orange: #ff8800;
        --accent-purple: #9945ff;
        --text-primary: #e4e6eb;
        --text-secondary: #8b949e;
        --border-color: #2d3748;
        --glow-cyan: 0 0 20px rgba(0, 245, 255, 0.3);
        --glow-green: 0 0 20px rgba(0, 255, 136, 0.3);
    }
    
    /* Main app container */
    .stApp {
        background: linear-gradient(135deg, var(--bg-primary) 0%, #0d1321 50%, var(--bg-primary) 100%);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--bg-secondary) 0%, var(--bg-primary) 100%);
        border-right: 1px solid var(--border-color);
    }
    
    [data-testid="stSidebar"] .stMarkdown h1, 
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 {
        color: var(--accent-cyan);
        font-family: 'Orbitron', sans-serif;
    }
    
    /* Headers */
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        font-family: 'Orbitron', sans-serif;
        color: var(--text-primary);
    }
    
    h1 {
        color: var(--accent-cyan) !important;
        text-shadow: var(--glow-cyan);
        letter-spacing: 2px;
    }
    
    /* Regular text */
    p, span, div, label {
        font-family: 'JetBrains Mono', monospace;
        color: var(--text-primary);
    }
    
    /* Metric cards styling */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, var(--bg-card) 0%, var(--bg-secondary) 100%);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        transition: all 0.3s ease;
    }
    
    [data-testid="stMetric"]:hover {
        border-color: var(--accent-cyan);
        box-shadow: var(--glow-cyan);
        transform: translateY(-2px);
    }
    
    [data-testid="stMetric"] label {
        color: var(--text-secondary) !important;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif;
        font-size: 2.5rem;
        color: var(--accent-cyan) !important;
        font-weight: 700;
    }
    
    /* Custom metric colors */
    .metric-success [data-testid="stMetricValue"] {
        color: var(--accent-green) !important;
    }
    
    .metric-danger [data-testid="stMetricValue"] {
        color: var(--accent-red) !important;
    }
    
    /* Card container */
    .css-card {
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 24px;
        margin: 10px 0;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    
    .css-card:hover {
        border-color: var(--accent-cyan);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(145deg, #0d7377, #14919b) !important;
        color: #ffffff !important;
        border: 1px solid #00f5ff !important;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        padding: 12px 24px;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .stButton > button:hover {
        background: linear-gradient(145deg, #14919b, #1a9fa9) !important;
        box-shadow: var(--glow-cyan);
        transform: translateY(-2px);
        color: #ffffff !important;
    }
    
    .stButton > button:active, .stButton > button:focus {
        color: #ffffff !important;
        background: linear-gradient(145deg, #0d7377, #14919b) !important;
    }
    
    .stButton > button p, .stButton > button span {
        color: #ffffff !important;
    }
    
    /* Secondary buttons */
    .stButton > button[kind="secondary"] {
        background: transparent;
        border: 2px solid var(--accent-cyan);
        color: var(--accent-cyan);
    }
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stSelectbox > div > div,
    .stNumberInput > div > div > input {
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        color: var(--text-primary);
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: var(--accent-cyan);
        box-shadow: var(--glow-cyan);
    }
    
    /* Tables */
    .stDataFrame {
        background: var(--bg-card);
        border-radius: 12px;
        overflow: hidden;
    }
    
    .stDataFrame [data-testid="stDataFrameResizable"] {
        border: 1px solid var(--border-color);
    }
    
    /* Progress bars */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, var(--accent-cyan), var(--accent-green));
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        color: var(--text-primary);
    }
    
    /* Status indicators */
    .status-online {
        color: var(--accent-green);
        text-shadow: var(--glow-green);
    }
    
    .status-offline {
        color: var(--accent-red);
    }
    
    /* Scan line animation */
    @keyframes scanline {
        0% { transform: translateY(-100%); }
        100% { transform: translateY(100vh); }
    }
    
    .scanline-effect::before {
        content: '';
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 4px;
        background: linear-gradient(90deg, transparent, var(--accent-cyan), transparent);
        animation: scanline 8s linear infinite;
        opacity: 0.5;
        pointer-events: none;
        z-index: 1000;
    }
    
    /* Glowing border effect */
    .glow-border {
        border: 2px solid var(--accent-cyan);
        box-shadow: inset 0 0 20px rgba(0, 245, 255, 0.1), var(--glow-cyan);
        border-radius: 12px;
        padding: 20px;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--bg-primary);
    }
    
    ::-webkit-scrollbar-thumb {
        background: var(--border-color);
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: var(--accent-cyan);
    }
    
    /* Pulse animation for active status */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    .pulse {
        animation: pulse 2s ease-in-out infinite;
    }
    
    /* Grid pattern background */
    .grid-bg {
        background-image: 
            linear-gradient(rgba(0, 245, 255, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 245, 255, 0.03) 1px, transparent 1px);
        background-size: 50px 50px;
    }
</style>
"""

# Inject custom CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================
# Initialize Session State
# ============================================

if 'system_initialized' not in st.session_state:
    st.session_state.system_initialized = False
    st.session_state.last_activity = datetime.now()


# ============================================
# Helper Functions
# ============================================

def get_system_status():
    """Get current system status and statistics."""
    try:
        from utils.database import get_metadata_database, get_vector_database
        
        metadata_db = get_metadata_database()
        vector_db = get_vector_database()
        
        return {
            'total_users': metadata_db.get_total_users(),
            'total_embeddings': vector_db.count(),
            'today_entries': metadata_db.get_today_entries(),
            'spoof_attempts': metadata_db.get_spoof_attempts(),
            'stats': metadata_db.get_access_stats(days=7),
            'status': 'online'
        }
    except Exception as e:
        return {
            'total_users': 0,
            'total_embeddings': 0,
            'today_entries': 0,
            'spoof_attempts': 0,
            'stats': {},
            'status': 'initializing',
            'error': str(e)
        }


def get_recent_activity():
    """Get recent access activity."""
    try:
        from utils.database import get_metadata_database
        
        metadata_db = get_metadata_database()
        logs = metadata_db.get_access_logs(limit=10)
        
        return [log.to_dict() for log in logs]
    except Exception:
        return []


# ============================================
# Sidebar
# ============================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h1 style="font-size: 1.5rem; margin: 0;">🔐 SECUREFACE</h1>
        <p style="color: #00f5ff; font-size: 0.75rem; margin: 5px 0;">BIOMETRIC COMMAND CENTER</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # System Status
    status = get_system_status()
    status_color = "#00ff88" if status['status'] == 'online' else "#ff8800"
    status_text = "ONLINE" if status['status'] == 'online' else "INITIALIZING"
    
    st.markdown(f"""
    <div style="display: flex; align-items: center; gap: 10px; padding: 10px; 
                background: rgba(0,0,0,0.3); border-radius: 8px; margin-bottom: 20px;">
        <div style="width: 12px; height: 12px; border-radius: 50%; 
                    background: {status_color}; box-shadow: 0 0 10px {status_color};"></div>
        <span style="color: {status_color}; font-size: 0.9rem;">System {status_text}</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Current Time
    st.markdown(f"""
    <div style="text-align: center; padding: 15px; background: rgba(0,0,0,0.3); 
                border-radius: 8px; border: 1px solid #2d3748;">
        <p style="color: #8b949e; margin: 0; font-size: 0.75rem;">SYSTEM TIME</p>
        <p style="color: #00f5ff; font-size: 1.2rem; margin: 5px 0; font-family: 'Orbitron', sans-serif;">
            {datetime.now().strftime('%H:%M:%S')}
        </p>
        <p style="color: #8b949e; margin: 0; font-size: 0.7rem;">
            {datetime.now().strftime('%Y-%m-%d')}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Quick Stats
    st.markdown("### 📊 Quick Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Users", status['total_users'])
    with col2:
        st.metric("Embeddings", status['total_embeddings'])
    
    st.divider()
    
    # Navigation hint
    st.markdown("""
    <div style="padding: 15px; background: rgba(0, 245, 255, 0.05); 
                border-radius: 8px; border: 1px solid rgba(0, 245, 255, 0.2);">
        <p style="color: #00f5ff; font-size: 0.8rem; margin: 0;">💡 Navigation</p>
        <p style="color: #8b949e; font-size: 0.75rem; margin: 5px 0 0 0;">
            Use the sidebar pages to access Enrollment, Live Scanner, and Analytics.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================
# Main Dashboard Content
# ============================================

# Header
st.markdown("""
<div style="text-align: center; padding: 30px 0;">
    <h1 style="font-size: 2.5rem; letter-spacing: 4px; margin-bottom: 10px;">
        🔐 SECUREFACE AI
    </h1>
    <p style="color: #8b949e; font-size: 1rem; letter-spacing: 2px;">
        MULTI-MODAL BIOMETRIC ACCESS CONTROL SYSTEM
    </p>
    <p style="color: #00f5ff; font-size: 0.8rem; margin-top: 5px;">
        Anti-Spoofing • Face Recognition • Liveness Detection • rPPG Analysis
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# Main Metrics Row
st.markdown("### 📈 System Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown('<div class="metric-success">', unsafe_allow_html=True)
    st.metric(
        label="Total Enrolled Users",
        value=status['total_users'],
        delta="Active" if status['total_users'] > 0 else None
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="metric-success">', unsafe_allow_html=True)
    st.metric(
        label="Successful Entries Today",
        value=status['today_entries'],
        delta=f"+{status['today_entries']}" if status['today_entries'] > 0 else None
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col3:
    st.markdown('<div class="metric-danger">', unsafe_allow_html=True)
    st.metric(
        label="Spoof Attempts Blocked",
        value=status['spoof_attempts'],
        delta="7-day period"
    )
    st.markdown('</div>', unsafe_allow_html=True)

with col4:
    st.metric(
        label="Face Embeddings Stored",
        value=status['total_embeddings'],
        delta="512-D Vectors"
    )

st.divider()

# Feature Cards
st.markdown("### 🛡️ System Capabilities")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="css-card">
        <h3 style="color: #00f5ff; margin-bottom: 15px;">👁️ Face Recognition</h3>
        <p style="color: #8b949e; font-size: 0.85rem; line-height: 1.6;">
            Powered by <strong style="color: #00ff88;">InsightFace Buffalo_L</strong> model 
            with ArcFace embeddings for 99.8%+ accuracy on LFW benchmark.
        </p>
        <ul style="color: #8b949e; font-size: 0.8rem; margin-top: 15px;">
            <li>RetinaFace Detection</li>
            <li>512-D ArcFace Embeddings</li>
            <li>Cosine Similarity Matching</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="css-card">
        <h3 style="color: #00ff88; margin-bottom: 15px;">🔄 Active Liveness</h3>
        <p style="color: #8b949e; font-size: 0.85rem; line-height: 1.6;">
            <strong style="color: #00f5ff;">Pose Challenge State Machine</strong> ensures 
            real-time human presence with head movement verification.
        </p>
        <ul style="color: #8b949e; font-size: 0.8rem; margin-top: 15px;">
            <li>CENTER → LEFT → RIGHT → SUCCESS</li>
            <li>Yaw Angle Threshold Detection</li>
            <li>Anti-Replay Protection</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="css-card">
        <h3 style="color: #9945ff; margin-bottom: 15px;">💓 rPPG Pulse Analysis</h3>
        <p style="color: #8b949e; font-size: 0.85rem; line-height: 1.6;">
            <strong style="color: #ff8800;">Remote Photoplethysmography</strong> extracts 
            pulse signals from facial skin for passive liveness verification.
        </p>
        <ul style="color: #8b949e; font-size: 0.8rem; margin-top: 15px;">
            <li>Green Channel Extraction</li>
            <li>FFT Frequency Analysis</li>
            <li>Heart Rate Estimation</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# Recent Activity & Quick Actions
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📋 Recent Access Activity")
    
    activity = get_recent_activity()
    
    if activity:
        # Convert to DataFrame for display
        df = pd.DataFrame(activity)
        
        # Format columns
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        # Select display columns
        display_cols = ['timestamp', 'user_name', 'event_type', 'confidence', 'liveness_passed']
        display_cols = [c for c in display_cols if c in df.columns]
        
        if display_cols:
            st.dataframe(
                df[display_cols].head(5),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No activity data columns available")
    else:
        st.markdown("""
        <div style="padding: 40px; text-align: center; background: rgba(0,0,0,0.2); 
                    border-radius: 12px; border: 1px dashed #2d3748;">
            <p style="color: #8b949e; font-size: 1rem;">No recent activity</p>
            <p style="color: #00f5ff; font-size: 0.85rem;">
                Start by enrolling users and running the Live Scanner
            </p>
        </div>
        """, unsafe_allow_html=True)

with col2:
    st.markdown("### ⚡ Quick Actions")
    
    st.markdown("""
    <div style="display: flex; flex-direction: column; gap: 10px;">
    """, unsafe_allow_html=True)
    
    if st.button("👤 Enroll New User", use_container_width=True):
        st.switch_page("pages/1_👤_Enrollment.py")
    
    if st.button("📹 Open Live Scanner", use_container_width=True):
        st.switch_page("pages/2_📹_Live_Scanner.py")
    
    if st.button("📊 View Analytics", use_container_width=True):
        st.switch_page("pages/3_📊_Analytics.py")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # System info
    st.markdown("""
    <div style="margin-top: 20px; padding: 15px; background: rgba(0,0,0,0.3); 
                border-radius: 8px; border: 1px solid #2d3748;">
        <p style="color: #8b949e; font-size: 0.75rem; margin: 0;">SYSTEM INFO</p>
        <p style="color: #00f5ff; font-size: 0.8rem; margin: 5px 0;">
            Version: 1.0.0
        </p>
        <p style="color: #8b949e; font-size: 0.7rem; margin: 0;">
            InsightFace • ChromaDB • SQLite
        </p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# Technology Stack
st.markdown("### 🔧 Technology Stack")

tech_cols = st.columns(6)

tech_items = [
    ("🧠", "InsightFace", "Face Recognition"),
    ("🎯", "RetinaFace", "Detection"),
    ("📊", "ArcFace", "Embeddings"),
    ("🗄️", "ChromaDB", "Vector Store"),
    ("💾", "SQLite", "Metadata"),
    ("🌊", "Streamlit", "Frontend")
]

for col, (icon, name, desc) in zip(tech_cols, tech_items):
    with col:
        st.markdown(f"""
        <div style="text-align: center; padding: 15px; background: rgba(0,0,0,0.2); 
                    border-radius: 8px; border: 1px solid #2d3748;">
            <p style="font-size: 1.5rem; margin: 0;">{icon}</p>
            <p style="color: #00f5ff; font-size: 0.85rem; margin: 5px 0;">{name}</p>
            <p style="color: #8b949e; font-size: 0.7rem; margin: 0;">{desc}</p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align: center; padding: 40px 0 20px 0; margin-top: 40px; 
            border-top: 1px solid #2d3748;">
    <p style="color: #8b949e; font-size: 0.8rem;">
        SecureFace AI - Multi-Modal Biometric Access Control System
    </p>
    <p style="color: #00f5ff; font-size: 0.7rem;">
        Final Year Research Project • Anti-Spoofing Focus
    </p>
</div>
""", unsafe_allow_html=True)


