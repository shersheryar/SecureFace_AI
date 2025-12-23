"""
SecureFace AI - Analytics Page
===============================
Attendance logs, access statistics, and pulse data visualization.

Author: SecureFace AI Research Team
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from typing import List, Dict, Any

# Page configuration
st.set_page_config(
    page_title="Analytics | SecureFace AI",
    page_icon="",
    layout="wide"
)

# ============================================
# Custom CSS
# ============================================

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Orbitron:wght@400;600;700;900&display=swap');
    
    :root {
        --bg-primary: #0a0e17;
        --bg-secondary: #111827;
        --bg-card: #1a1f2e;
        --accent-cyan: #00f5ff;
        --accent-green: #00ff88;
        --accent-red: #ff3366;
        --accent-purple: #9945ff;
        --accent-orange: #ff8800;
        --text-primary: #e4e6eb;
        --text-secondary: #8b949e;
        --border-color: #2d3748;
    }
    
    .stApp {
        background: linear-gradient(135deg, var(--bg-primary) 0%, #0d1321 50%, var(--bg-primary) 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--bg-secondary) 0%, var(--bg-primary) 100%);
        border-right: 1px solid var(--border-color);
    }
    
    h1, h2, h3 {
        font-family: 'Orbitron', sans-serif;
        color: var(--text-primary);
    }
    
    h1 { color: var(--accent-cyan) !important; }
    
    p, span, div, label {
        font-family: 'JetBrains Mono', monospace;
        color: var(--text-primary);
    }
    
    .stButton > button {
        background: linear-gradient(145deg, #0d7377, #14919b) !important;
        color: #ffffff !important;
        border: 1px solid #00f5ff !important;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
    }
    
    .stButton > button:hover, .stButton > button:active, .stButton > button:focus {
        background: linear-gradient(145deg, #14919b, #1a9fa9) !important;
        color: #ffffff !important;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.4);
    }
    
    .stButton > button p, .stButton > button span {
        color: #ffffff !important;
    }
    
    .metric-card {
        background: linear-gradient(145deg, var(--bg-card) 0%, var(--bg-secondary) 100%);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: var(--accent-cyan);
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.2);
    }
    
    .event-entry { color: #00ff88; }
    .event-exit { color: #00f5ff; }
    .event-denied { color: #ff8800; }
    .event-spoof { color: #ff3366; }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom chart styling */
    .stPlotlyChart {
        background: var(--bg-card);
        border-radius: 12px;
        padding: 10px;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================
# Helper Functions
# ============================================

@st.cache_data(ttl=60)
def get_access_logs(days: int = 7, limit: int = 100) -> pd.DataFrame:
    """Get access logs as DataFrame."""
    try:
        from utils.database import get_metadata_database
        
        db = get_metadata_database()
        start_date = datetime.utcnow() - timedelta(days=days)
        logs = db.get_access_logs(start_date=start_date, limit=limit)
        
        if not logs:
            return pd.DataFrame()
        
        data = [log.to_dict() for log in logs]
        df = pd.DataFrame(data)
        
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['date'] = df['timestamp'].dt.date
            df['hour'] = df['timestamp'].dt.hour
        
        return df
        
    except Exception as e:
        st.error(f"Error loading logs: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=60)
def get_user_list() -> List[Dict]:
    """Get list of registered users."""
    try:
        from utils.database import get_metadata_database
        
        db = get_metadata_database()
        users = db.get_all_users()
        
        return [user.to_dict() for user in users]
        
    except Exception as e:
        return []


def get_stats_summary(days: int = 7) -> Dict[str, Any]:
    """Get summary statistics."""
    try:
        from utils.database import get_metadata_database
        
        db = get_metadata_database()
        stats = db.get_access_stats(days=days)
        stats['total_users'] = db.get_total_users()
        
        return stats
        
    except Exception:
        return {
            'total_entries': 0,
            'spoof_attempts': 0,
            'denied': 0,
            'unique_users': 0,
            'total_users': 0,
            'period_days': days
        }


# ============================================
# Page Header
# ============================================

st.markdown("""
<div style="text-align: center; padding: 20px 0;">
    <h1 style="font-size: 2rem; letter-spacing: 3px;"> ANALYTICS DASHBOARD</h1>
    <p style="color: #8b949e; font-size: 0.9rem;">
        Access logs, statistics, and system insights
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ============================================
# Date Range Selector
# ============================================

col1, col2, col3 = st.columns([1, 1, 2])

with col1:
    date_range = st.selectbox(
        "Time Period",
        ["Today", "Last 7 Days", "Last 30 Days", "Custom"],
        index=1
    )

with col2:
    if date_range == "Custom":
        start_date = st.date_input("Start Date", datetime.now() - timedelta(days=7))
        days = (datetime.now().date() - start_date).days
    else:
        days = {"Today": 1, "Last 7 Days": 7, "Last 30 Days": 30}.get(date_range, 7)

with col3:
    st.markdown(f"""
    <div style="padding: 10px; background: rgba(0,0,0,0.2); border-radius: 8px; margin-top: 25px;">
        <span style="color: #8b949e;">Showing data for: </span>
        <span style="color: #00f5ff; font-weight: bold;">{days} day(s)</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ============================================
# Key Metrics
# ============================================

st.markdown("###  Key Metrics")

stats = get_stats_summary(days)

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">TOTAL USERS</p>
        <p style="color: #00f5ff; font-size: 2.5rem; margin: 10px 0; font-family: 'Orbitron', sans-serif;">
            {stats['total_users']}
        </p>
        <p style="color: #00ff88; font-size: 0.75rem; margin: 0;">Enrolled</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">SUCCESSFUL ENTRIES</p>
        <p style="color: #00ff88; font-size: 2.5rem; margin: 10px 0; font-family: 'Orbitron', sans-serif;">
            {stats['total_entries']}
        </p>
        <p style="color: #8b949e; font-size: 0.75rem; margin: 0;">Last {days} days</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">UNIQUE VISITORS</p>
        <p style="color: #00f5ff; font-size: 2.5rem; margin: 10px 0; font-family: 'Orbitron', sans-serif;">
            {stats['unique_users']}
        </p>
        <p style="color: #8b949e; font-size: 0.75rem; margin: 0;">Individuals</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">ACCESS DENIED</p>
        <p style="color: #ff8800; font-size: 2.5rem; margin: 10px 0; font-family: 'Orbitron', sans-serif;">
            {stats['denied']}
        </p>
        <p style="color: #8b949e; font-size: 0.75rem; margin: 0;">Unrecognized</p>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown(f"""
    <div class="metric-card">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">SPOOF ATTEMPTS</p>
        <p style="color: #ff3366; font-size: 2.5rem; margin: 10px 0; font-family: 'Orbitron', sans-serif;">
            {stats['spoof_attempts']}
        </p>
        <p style="color: #ff3366; font-size: 0.75rem; margin: 0;">Blocked</p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ============================================
# Charts Section
# ============================================

st.markdown("###  Access Trends")

# Load data
df = get_access_logs(days=days, limit=500)

if not df.empty:
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Hourly Distribution")
        
        if 'hour' in df.columns:
            hourly_data = df.groupby('hour').size().reset_index(name='count')
            hourly_data = hourly_data.set_index('hour').reindex(range(24), fill_value=0).reset_index()
            hourly_data.columns = ['Hour', 'Access Count']
            
            st.bar_chart(hourly_data.set_index('Hour'), use_container_width=True, height=300)
        else:
            st.info("Not enough data for hourly distribution")
    
    with col2:
        st.markdown("#### Event Type Breakdown")
        
        if 'event_type' in df.columns:
            event_counts = df['event_type'].value_counts()
            
            # Create a simple visualization
            for event, count in event_counts.items():
                color_class = {
                    'entry': 'event-entry',
                    'exit': 'event-exit',
                    'denied': 'event-denied',
                    'spoof_attempt': 'event-spoof'
                }.get(event, '')
                
                percentage = count / len(df) * 100
                
                st.markdown(f"""
                <div style="margin: 10px 0;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                        <span class="{color_class}" style="text-transform: uppercase;">{event}</span>
                        <span style="color: #8b949e;">{count} ({percentage:.1f}%)</span>
                    </div>
                    <div style="background: #2d3748; border-radius: 4px; height: 8px;">
                        <div style="background: linear-gradient(90deg, #00f5ff, #00ff88); 
                                    width: {percentage}%; height: 100%; border-radius: 4px;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No event type data available")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Daily trend
    st.markdown("#### Daily Access Trend")
    
    if 'date' in df.columns:
        daily_data = df.groupby('date').size().reset_index(name='count')
        daily_data.columns = ['Date', 'Access Count']
        daily_data['Date'] = pd.to_datetime(daily_data['Date'])
        
        st.line_chart(daily_data.set_index('Date'), use_container_width=True, height=250)

else:
    st.markdown("""
    <div style="padding: 60px; text-align: center; background: rgba(0,0,0,0.2); 
                border-radius: 12px; border: 1px dashed #2d3748;">
        <p style="color: #8b949e; font-size: 1.2rem;">No access data available</p>
        <p style="color: #00f5ff; font-size: 0.9rem;">
            Access logs will appear here once users start scanning
        </p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ============================================
# Access Logs Table
# ============================================

st.markdown("###  Recent Access Logs")

if not df.empty:
    # Display options
    col1, col2 = st.columns([1, 3])
    
    with col1:
        event_filter = st.multiselect(
            "Filter by Event",
            options=['entry', 'exit', 'denied', 'spoof_attempt'],
            default=['entry', 'denied', 'spoof_attempt']
        )
    
    # Filter data
    if event_filter:
        filtered_df = df[df['event_type'].isin(event_filter)]
    else:
        filtered_df = df
    
    # Display table
    if not filtered_df.empty:
        display_cols = ['timestamp', 'user_name', 'event_type', 'confidence', 'liveness_passed', 'location']
        display_cols = [c for c in display_cols if c in filtered_df.columns]
        
        # Format confidence
        if 'confidence' in filtered_df.columns:
            filtered_df['confidence'] = filtered_df['confidence'].apply(
                lambda x: f"{x:.1%}" if pd.notna(x) else "N/A"
            )
        
        # Format timestamp
        if 'timestamp' in filtered_df.columns:
            filtered_df['timestamp'] = filtered_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
        
        st.dataframe(
            filtered_df[display_cols].head(50),
            use_container_width=True,
            hide_index=True
        )
        
        # Export button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label=" Export to CSV",
            data=csv,
            file_name=f"access_logs_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No logs match the selected filters")

else:
    st.info("No access logs recorded yet")

st.divider()

# ============================================
# User Analytics
# ============================================

st.markdown("###  Registered Users")

users = get_user_list()

if users:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Users table
        users_df = pd.DataFrame(users)
        
        display_cols = ['user_id', 'name', 'department', 'role', 'created_at', 'is_active']
        display_cols = [c for c in display_cols if c in users_df.columns]
        
        if 'created_at' in users_df.columns:
            users_df['created_at'] = pd.to_datetime(users_df['created_at']).dt.strftime('%Y-%m-%d')
        
        st.dataframe(
            users_df[display_cols],
            use_container_width=True,
            hide_index=True
        )
    
    with col2:
        st.markdown("""
        <div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 12px; 
                    border: 1px solid #2d3748;">
            <h4 style="color: #00f5ff; margin-bottom: 15px;"> User Stats</h4>
        """, unsafe_allow_html=True)
        
        st.metric("Total Registered", len(users))
        
        if 'department' in users_df.columns:
            dept_counts = users_df['department'].value_counts()
            st.markdown("**By Department:**")
            for dept, count in dept_counts.items():
                st.markdown(f"- {dept}: **{count}**")
        
        if 'role' in users_df.columns:
            role_counts = users_df['role'].value_counts()
            st.markdown("**By Role:**")
            for role, count in role_counts.items():
                st.markdown(f"- {role}: **{count}**")
        
        st.markdown("</div>", unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="padding: 40px; text-align: center; background: rgba(0,0,0,0.2); 
                border-radius: 12px; border: 1px dashed #2d3748;">
        <p style="color: #8b949e;">No users enrolled yet</p>
        <p style="color: #00f5ff; font-size: 0.85rem;">
            Go to Enrollment to add users
        </p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ============================================
# Pulse Data Visualization
# ============================================

st.markdown("###  rPPG Pulse Analytics")

st.markdown("""
<div style="background: rgba(153, 69, 255, 0.1); padding: 20px; border-radius: 12px; 
            border: 1px solid rgba(153, 69, 255, 0.3); margin-bottom: 20px;">
    <h4 style="color: #9945ff; margin-bottom: 10px;">Research Feature: Remote Photoplethysmography</h4>
    <p style="color: #8b949e; font-size: 0.9rem; line-height: 1.6;">
        rPPG extracts pulse signals from subtle color changes in facial skin caused by blood flow.
        This passive liveness detection method can distinguish between a live person and a photo/video spoof.
    </p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Pulse Signal Characteristics")
    
    st.markdown("""
    <div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 12px; 
                border: 1px solid #2d3748;">
        <table style="width: 100%; color: #e4e6eb;">
            <tr>
                <td style="color: #8b949e; padding: 8px 0;">Frequency Range:</td>
                <td style="color: #00f5ff;">0.7 - 4.0 Hz</td>
            </tr>
            <tr>
                <td style="color: #8b949e; padding: 8px 0;">Heart Rate Range:</td>
                <td style="color: #00ff88;">42 - 240 BPM</td>
            </tr>
            <tr>
                <td style="color: #8b949e; padding: 8px 0;">Buffer Size:</td>
                <td>100 frames</td>
            </tr>
            <tr>
                <td style="color: #8b949e; padding: 8px 0;">Extraction Region:</td>
                <td>Forehead (top 30%)</td>
            </tr>
            <tr>
                <td style="color: #8b949e; padding: 8px 0;">Channel Used:</td>
                <td style="color: #00ff88;">Green (G)</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("#### Sample Pulse Wave")
    
    # Generate sample data for visualization
    np.random.seed(42)
    sample_size = 100
    t = np.linspace(0, 3, sample_size)
    
    # Simulate pulse signal (approx 72 BPM = 1.2 Hz)
    heart_freq = 1.2
    pulse_signal = (
        np.sin(2 * np.pi * heart_freq * t) +  # Main pulse
        0.3 * np.sin(2 * np.pi * heart_freq * 2 * t) +  # Harmonic
        0.1 * np.random.randn(sample_size)  # Noise
    )
    
    sample_df = pd.DataFrame({
        'Time (s)': t,
        'Amplitude': pulse_signal
    })
    
    st.line_chart(sample_df.set_index('Time (s)'), use_container_width=True, height=200)
    
    st.markdown("""
    <p style="color: #8b949e; font-size: 0.75rem; text-align: center;">
        ↑ Sample pulse waveform (simulated ~72 BPM)
    </p>
    """, unsafe_allow_html=True)

# ============================================
# System Performance
# ============================================

st.divider()

st.markdown("### ⚡ System Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 12px; 
                border: 1px solid #2d3748; text-align: center;">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">RECOGNITION MODEL</p>
        <p style="color: #00f5ff; font-size: 1.2rem; margin: 10px 0;">Buffalo_L</p>
        <p style="color: #00ff88; font-size: 0.8rem; margin: 0;">99.8% LFW Accuracy</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 12px; 
                border: 1px solid #2d3748; text-align: center;">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">EMBEDDING DIMENSION</p>
        <p style="color: #00f5ff; font-size: 1.2rem; margin: 10px 0;">512-D</p>
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">ArcFace Vectors</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div style="background: rgba(0,0,0,0.2); padding: 20px; border-radius: 12px; 
                border: 1px solid #2d3748; text-align: center;">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">VECTOR DATABASE</p>
        <p style="color: #00f5ff; font-size: 1.2rem; margin: 10px 0;">ChromaDB</p>
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">Cosine Similarity</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# User Management
# ============================================

st.divider()

st.markdown("### User Management")

# Initialize delete confirmation state
if 'delete_user_id' not in st.session_state:
    st.session_state.delete_user_id = None

def delete_user_completely(user_id: str, user_name: str) -> bool:
    """Delete user from both metadata and vector databases."""
    try:
        from utils.database import get_metadata_database, get_vector_database
        
        # Delete embeddings from vector DB
        vector_db = get_vector_database()
        deleted_count = vector_db.delete_user_embeddings(user_id)
        
        # Soft delete from metadata DB
        metadata_db = get_metadata_database()
        metadata_db.delete_user(user_id)
        
        # Clear cache to refresh user list
        st.cache_data.clear()
        
        return True
    except Exception as e:
        st.error(f"Error deleting user: {e}")
        return False

# Get all users
all_users = get_user_list()

if all_users:
    st.markdown(f"""
    <div style="background: rgba(0,0,0,0.2); padding: 15px; border-radius: 12px; 
                border: 1px solid #2d3748; margin-bottom: 15px;">
        <p style="color: #8b949e; margin: 0;">Total Enrolled Users: <span style="color: #00f5ff; font-weight: bold;">{len(all_users)}</span></p>
    </div>
    """, unsafe_allow_html=True)
    
    # Create a table with delete buttons
    for user in all_users:
        user_id = user.get('user_id', 'N/A')
        name = user.get('name', 'Unknown')
        email = user.get('email', '-')
        department = user.get('department', '-')
        created = user.get('created_at', 'N/A')
        if created and created != 'N/A':
            created = created[:10]  # Just date
        
        col_info, col_action = st.columns([4, 1])
        
        with col_info:
            st.markdown(f"""
            <div style="background: rgba(0,0,0,0.2); padding: 12px 15px; border-radius: 8px; 
                        border: 1px solid #2d3748; margin: 5px 0;">
                <p style="color: #00f5ff; font-size: 1rem; margin: 0; font-weight: bold;">{name}</p>
                <p style="color: #8b949e; font-size: 0.75rem; margin: 3px 0 0 0;">
                    ID: {user_id} | Email: {email or '-'} | Dept: {department or '-'} | Added: {created}
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        with col_action:
            # Check if this user is pending deletion confirmation
            if st.session_state.delete_user_id == user_id:
                col_yes, col_no = st.columns(2)
                with col_yes:
                    if st.button("Yes", key=f"confirm_{user_id}", type="primary"):
                        if delete_user_completely(user_id, name):
                            st.success(f"Deleted {name}")
                            st.session_state.delete_user_id = None
                            st.rerun()
                with col_no:
                    if st.button("No", key=f"cancel_{user_id}"):
                        st.session_state.delete_user_id = None
                        st.rerun()
            else:
                if st.button("Delete", key=f"del_{user_id}", type="secondary"):
                    st.session_state.delete_user_id = user_id
                    st.rerun()
    
    # Show confirmation message if delete is pending
    if st.session_state.delete_user_id:
        user_to_delete = next((u for u in all_users if u.get('user_id') == st.session_state.delete_user_id), None)
        if user_to_delete:
            st.warning(f"Are you sure you want to delete **{user_to_delete.get('name')}**? Click Yes to confirm.")

else:
    st.info("No users enrolled yet. Go to Enrollment to add users.")

# ============================================
# Sidebar
# ============================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h2 style="color: #00f5ff; font-size: 1.2rem;"> ANALYTICS</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### Quick Actions")
    
    if st.button(" Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    
    # Export all logs - get data first then show download button
    all_logs_df = get_access_logs(days=365, limit=10000)
    if not all_logs_df.empty:
        csv_data = all_logs_df.to_csv(index=False)
        st.download_button(
            label=" Export All Logs",
            data=csv_data,
            file_name=f"all_access_logs_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    else:
        st.button(" Export All Logs", use_container_width=True, disabled=True, help="No logs to export")
    
    st.divider()
    
    st.markdown("### Summary")
    
    st.metric("Period", f"{days} days")
    st.metric("Total Events", len(df) if not df.empty else 0)
    st.metric("Users", len(users))
    
    st.divider()
    
    st.markdown("### Legend")
    
    st.markdown("""
    <div style="background: rgba(0,0,0,0.3); padding: 15px; border-radius: 8px;">
        <p style="margin: 5px 0;"><span style="color: #00ff88;">●</span> Entry (Success)</p>
        <p style="margin: 5px 0;"><span style="color: #00f5ff;">●</span> Exit</p>
        <p style="margin: 5px 0;"><span style="color: #ff8800;">●</span> Denied</p>
        <p style="margin: 5px 0;"><span style="color: #ff3366;">●</span> Spoof Attempt</p>
    </div>
    """, unsafe_allow_html=True)


