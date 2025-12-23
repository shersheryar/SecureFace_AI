"""
SecureFace AI - User Enrollment Page
=====================================
User registration and face embedding storage interface.

Author: SecureFace AI Research Team
"""

import streamlit as st
import cv2
import numpy as np
from datetime import datetime
import time
import uuid
from typing import List, Optional
import logging

# Page configuration
st.set_page_config(
    page_title="Enrollment | SecureFace AI",
    page_icon="",
    layout="wide"
)

# ============================================
# Custom CSS (Inherit from main theme)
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
    
    h1, h2, h3, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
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
        padding: 12px 24px;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(145deg, #14919b, #1a9fa9) !important;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.4);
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
    
    .capture-frame {
        border: 3px solid var(--accent-cyan);
        border-radius: 12px;
        padding: 10px;
        background: rgba(0, 0, 0, 0.3);
    }
    
    .success-message {
        background: rgba(0, 255, 136, 0.1);
        border: 1px solid var(--accent-green);
        border-radius: 8px;
        padding: 15px;
        color: var(--accent-green);
    }
    
    .warning-message {
        background: rgba(255, 136, 0, 0.1);
        border: 1px solid #ff8800;
        border-radius: 8px;
        padding: 15px;
        color: #ff8800;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================
# Session State Initialization
# ============================================

if 'enrollment_step' not in st.session_state:
    st.session_state.enrollment_step = 1  # 1: Info, 2: Capture, 3: Confirm

if 'captured_images' not in st.session_state:
    st.session_state.captured_images = []

if 'captured_embeddings' not in st.session_state:
    st.session_state.captured_embeddings = []

if 'user_info' not in st.session_state:
    st.session_state.user_info = {}

if 'enrollment_complete' not in st.session_state:
    st.session_state.enrollment_complete = False

if 'capture_key' not in st.session_state:
    st.session_state.capture_key = 0

if 'last_capture_added' not in st.session_state:
    st.session_state.last_capture_added = False

# ============================================
# Helper Functions
# ============================================

@st.cache_resource
def get_face_engine():
    """Get SHARED face recognition engine (singleton across app)."""
    try:
        from utils.ai_engine import get_shared_face_engine
        return get_shared_face_engine()
    except Exception as e:
        st.error(f"Failed to get face engine: {e}")
        return None


def capture_and_process_frame(frame: np.ndarray) -> tuple:
    """Process a captured frame and extract face embedding."""
    engine = get_face_engine()
    if engine is None:
        return None, None, "Face engine not initialized"
    
    try:
        detections = engine.detect_faces(frame)
        
        if len(detections) == 0:
            return None, frame, "No face detected. Please position your face in the frame."
        
        if len(detections) > 1:
            return None, frame, "Multiple faces detected. Please ensure only one person is in frame."
        
        detection = detections[0]
        
        # Draw bounding box
        x1, y1, x2, y2 = detection.bbox
        annotated = frame.copy()
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(annotated, "Face Detected", (x1, y1-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return detection.embedding, annotated, None
        
    except Exception as e:
        return None, frame, f"Error processing frame: {str(e)}"


def reset_enrollment():
    """Reset enrollment session state."""
    st.session_state.enrollment_step = 1
    st.session_state.captured_images = []
    st.session_state.captured_embeddings = []
    st.session_state.user_info = {}
    st.session_state.enrollment_complete = False
    st.session_state.capture_key = 0
    st.session_state.last_capture_added = False


# ============================================
# Page Header
# ============================================

st.markdown("""
<div style="text-align: center; padding: 20px 0;">
    <h1 style="font-size: 2rem; letter-spacing: 3px;"> USER ENROLLMENT</h1>
    <p style="color: #8b949e; font-size: 0.9rem;">
        Register new users with multi-angle face capture
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# Progress indicator
step_labels = [" User Info", " Face Capture", "✓ Confirmation"]
cols = st.columns(3)
for i, (col, label) in enumerate(zip(cols, step_labels)):
    with col:
        if i + 1 < st.session_state.enrollment_step:
            st.markdown(f"""
            <div style="text-align: center; padding: 10px; background: rgba(0, 255, 136, 0.1); 
                        border-radius: 8px; border: 1px solid #00ff88;">
                <span style="color: #00ff88;">✓ {label}</span>
            </div>
            """, unsafe_allow_html=True)
        elif i + 1 == st.session_state.enrollment_step:
            st.markdown(f"""
            <div style="text-align: center; padding: 10px; background: rgba(0, 245, 255, 0.1); 
                        border-radius: 8px; border: 2px solid #00f5ff;">
                <span style="color: #00f5ff; font-weight: bold;">{label}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="text-align: center; padding: 10px; background: rgba(0, 0, 0, 0.2); 
                        border-radius: 8px; border: 1px solid #2d3748;">
                <span style="color: #8b949e;">{label}</span>
            </div>
            """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ============================================
# Step 1: User Information
# ============================================

if st.session_state.enrollment_step == 1:
    st.markdown("###  Step 1: Enter User Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div style="background: rgba(0, 0, 0, 0.2); padding: 20px; border-radius: 12px; 
                    border: 1px solid #2d3748;">
        """, unsafe_allow_html=True)
        
        user_name = st.text_input(
            "Full Name *",
            placeholder="Enter full name",
            key="user_name_input"
        )
        
        user_email = st.text_input(
            "Email Address",
            placeholder="user@example.com",
            key="user_email_input"
        )
        
        department = st.selectbox(
            "Department",
            ["Engineering", "Research", "Administration", "Security", "Other"],
            key="department_input"
        )
        
        role = st.selectbox(
            "Access Role",
            ["User", "Admin", "Visitor", "VIP"],
            key="role_input"
        )
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style="background: rgba(0, 245, 255, 0.05); padding: 20px; border-radius: 12px; 
                    border: 1px solid rgba(0, 245, 255, 0.2);">
            <h4 style="color: #00f5ff; margin-bottom: 15px;"> Enrollment Guidelines</h4>
            <ul style="color: #8b949e; font-size: 0.85rem; line-height: 1.8;">
                <li>Ensure good lighting conditions</li>
                <li>Remove glasses if possible for better recognition</li>
                <li>Face should be clearly visible without obstructions</li>
                <li>Multiple captures will be taken for accuracy</li>
                <li>Turn your head slightly left/right for different angles</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="background: rgba(0, 0, 0, 0.2); padding: 20px; border-radius: 12px; 
                    border: 1px solid #2d3748; margin-top: 20px;">
            <h4 style="color: #00ff88; margin-bottom: 10px;"> System Status</h4>
        """, unsafe_allow_html=True)
        
        try:
            from utils.database import get_metadata_database
            db = get_metadata_database()
            total_users = db.get_total_users()
            st.metric("Registered Users", total_users)
        except Exception:
            st.metric("Registered Users", "N/A")
        
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("Continue to Face Capture →", use_container_width=True):
            if not user_name:
                st.error("Please enter the user's full name")
            else:
                st.session_state.user_info = {
                    'name': user_name,
                    'email': user_email,
                    'department': department,
                    'role': role.lower(),
                    'user_id': f"USR_{uuid.uuid4().hex[:8].upper()}"
                }
                st.session_state.enrollment_step = 2
                st.rerun()

# ============================================
# Step 2: Face Capture
# ============================================

elif st.session_state.enrollment_step == 2:
    st.markdown(f"###  Step 2: Capture Face Images for **{st.session_state.user_info.get('name', 'User')}**")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div style="background: rgba(0, 0, 0, 0.2); padding: 20px; border-radius: 12px; 
                    border: 1px solid #2d3748;">
        """, unsafe_allow_html=True)
        
        # Show success message if capture was just added
        if st.session_state.last_capture_added:
            st.success(f"✓ Capture {len(st.session_state.captured_embeddings)} added successfully!")
            st.session_state.last_capture_added = False
        
        # Camera capture with dynamic key to reset after each capture
        camera_image = st.camera_input(
            "Position your face in the frame and click to capture",
            key=f"enrollment_camera_{st.session_state.capture_key}"
        )
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        if camera_image is not None:
            # Process captured image
            file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            with st.spinner("Processing face..."):
                embedding, annotated_frame, error = capture_and_process_frame(frame)
            
            if error:
                st.error(f"❌ {error}")
                # Button to retry
                if st.button(" Try Again", use_container_width=True):
                    st.session_state.capture_key += 1
                    st.rerun()
            else:
                # Check if face is already enrolled (duplicate check)
                duplicate_user = None
                if len(st.session_state.captured_embeddings) == 0:  # Only check on first capture
                    try:
                        from utils.database import verify_user
                        existing_user_id, confidence, existing_name = verify_user(embedding, threshold=0.6)
                        if existing_name and confidence > 0.6:
                            duplicate_user = existing_name
                    except Exception:
                        pass
                
                # Show processed frame
                st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), 
                        caption="Face Detected", use_container_width=True)
                
                # Show duplicate warning if face already exists
                if duplicate_user:
                    st.error(f"Account creation failed: This face is already registered as **{duplicate_user}**")
                    
                    if st.button("Try Different Face", use_container_width=True):
                        st.session_state.capture_key += 1
                        st.rerun()
                else:
                    # Two buttons side by side
                    btn_col1, btn_col2 = st.columns(2)
                    
                    with btn_col1:
                        if st.button("Add & Take Next", use_container_width=True, type="primary"):
                            st.session_state.captured_images.append(
                                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            )
                            st.session_state.captured_embeddings.append(embedding)
                            st.session_state.capture_key += 1  # Reset camera
                            st.session_state.last_capture_added = True
                            st.rerun()
                    
                    with btn_col2:
                        if st.button("Retake Photo", use_container_width=True):
                            st.session_state.capture_key += 1
                            st.rerun()
    
    with col2:
        st.markdown("""
        <div style="background: rgba(0, 0, 0, 0.2); padding: 20px; border-radius: 12px; 
                    border: 1px solid #2d3748;">
            <h4 style="color: #00f5ff; margin-bottom: 15px;"> Captured Images</h4>
        """, unsafe_allow_html=True)
        
        # Show captured images count
        num_captures = len(st.session_state.captured_images)
        required_captures = 3
        
        st.markdown(f"""
        <div style="text-align: center; margin-bottom: 15px;">
            <span style="font-size: 2.5rem; color: {'#00ff88' if num_captures >= required_captures else '#00f5ff'};">
                {num_captures}
            </span>
            <span style="color: #8b949e;"> / {required_captures} minimum</span>
        </div>
        """, unsafe_allow_html=True)
        
        # Progress bar
        progress = min(1.0, num_captures / required_captures)
        st.progress(progress)
        
        # Show thumbnails
        if st.session_state.captured_images:
            st.markdown("<p style='color: #8b949e; font-size: 0.8rem;'>Thumbnails:</p>", unsafe_allow_html=True)
            thumb_cols = st.columns(3)
            for i, img in enumerate(st.session_state.captured_images[-6:]):
                with thumb_cols[i % 3]:
                    st.image(img, width=80)
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Capture tips
        st.markdown("""
        <div style="background: rgba(0, 245, 255, 0.05); padding: 15px; border-radius: 8px; 
                    border: 1px solid rgba(0, 245, 255, 0.2); margin-top: 15px;">
            <p style="color: #00f5ff; font-size: 0.8rem; margin-bottom: 10px;"> Tips:</p>
            <ul style="color: #8b949e; font-size: 0.75rem; line-height: 1.6;">
                <li>Capture front-facing image</li>
                <li>Capture slight left angle</li>
                <li>Capture slight right angle</li>
                <li>More captures = better accuracy</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Clear captures button
        if num_captures > 0:
            if st.button(" Clear All Captures", use_container_width=True):
                st.session_state.captured_images = []
                st.session_state.captured_embeddings = []
                st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Navigation buttons
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("← Back to User Info", use_container_width=True):
            st.session_state.enrollment_step = 1
            st.rerun()
    
    with col3:
        if num_captures >= required_captures:
            if st.button("Continue to Confirmation →", use_container_width=True):
                st.session_state.enrollment_step = 3
                st.rerun()
        else:
            st.markdown(f"""
            <div style="text-align: center; padding: 10px; color: #8b949e; font-size: 0.85rem;">
                Need {required_captures - num_captures} more capture(s)
            </div>
            """, unsafe_allow_html=True)

# ============================================
# Step 3: Confirmation & Enrollment
# ============================================

elif st.session_state.enrollment_step == 3:
    st.markdown("### ✓ Step 3: Confirm Enrollment")
    
    if st.session_state.enrollment_complete:
        # Show success message
        st.markdown("""
        <div style="background: rgba(0, 255, 136, 0.1); padding: 40px; border-radius: 12px; 
                    border: 2px solid #00ff88; text-align: center; margin: 20px 0;">
            <h2 style="color: #00ff88; margin-bottom: 15px;">✓ Enrollment Successful!</h2>
            <p style="color: #e4e6eb; font-size: 1rem;">
                User has been successfully registered in the system.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button(" Enroll Another User", use_container_width=True):
                reset_enrollment()
                st.rerun()
        with col2:
            if st.button(" Go to Live Scanner", use_container_width=True):
                st.switch_page("pages/Live_Scanner.py")
    
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div style="background: rgba(0, 0, 0, 0.2); padding: 20px; border-radius: 12px; 
                        border: 1px solid #2d3748;">
                <h4 style="color: #00f5ff; margin-bottom: 15px;"> User Details</h4>
            """, unsafe_allow_html=True)
            
            user_info = st.session_state.user_info
            st.markdown(f"""
            <table style="width: 100%; color: #e4e6eb;">
                <tr><td style="color: #8b949e;">User ID:</td><td><code>{user_info.get('user_id', 'N/A')}</code></td></tr>
                <tr><td style="color: #8b949e;">Name:</td><td>{user_info.get('name', 'N/A')}</td></tr>
                <tr><td style="color: #8b949e;">Email:</td><td>{user_info.get('email', 'N/A')}</td></tr>
                <tr><td style="color: #8b949e;">Department:</td><td>{user_info.get('department', 'N/A')}</td></tr>
                <tr><td style="color: #8b949e;">Role:</td><td>{user_info.get('role', 'N/A').upper()}</td></tr>
            </table>
            """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Captured images preview
            st.markdown("""
            <div style="background: rgba(0, 0, 0, 0.2); padding: 20px; border-radius: 12px; 
                        border: 1px solid #2d3748; margin-top: 15px;">
                <h4 style="color: #00ff88; margin-bottom: 15px;"> Captured Images</h4>
            """, unsafe_allow_html=True)
            
            if st.session_state.captured_images:
                cols = st.columns(min(4, len(st.session_state.captured_images)))
                for i, (col, img) in enumerate(zip(cols, st.session_state.captured_images[:4])):
                    with col:
                        st.image(img, caption=f"#{i+1}", use_container_width=True)
                
                st.markdown(f"""
                <p style="color: #8b949e; font-size: 0.85rem; text-align: center; margin-top: 10px;">
                    Total: {len(st.session_state.captured_images)} face embeddings
                </p>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style="background: rgba(0, 245, 255, 0.05); padding: 20px; border-radius: 12px; 
                        border: 1px solid rgba(0, 245, 255, 0.2);">
                <h4 style="color: #00f5ff; margin-bottom: 15px;"> Enrollment Summary</h4>
                <ul style="color: #8b949e; font-size: 0.9rem; line-height: 1.8;">
                    <li>Face embeddings will be stored in ChromaDB vector database</li>
                    <li>User metadata will be stored in SQLite database</li>
                    <li>512-dimensional ArcFace embeddings for each capture</li>
                    <li>Cosine similarity will be used for recognition</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div style="background: rgba(255, 136, 0, 0.1); padding: 15px; border-radius: 8px; 
                        border: 1px solid #ff8800; margin-top: 15px;">
                <p style="color: #ff8800; font-size: 0.85rem; margin: 0;">
                     Please verify all information before confirming enrollment.
                    This action cannot be easily undone.
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Action buttons
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            if st.button("← Back to Capture", use_container_width=True):
                st.session_state.enrollment_step = 2
                st.rerun()
        
        with col2:
            if st.button(" Cancel Enrollment", use_container_width=True):
                reset_enrollment()
                st.rerun()
        
        with col3:
            if st.button("✓ Confirm Enrollment", type="primary", use_container_width=True):
                with st.spinner("Enrolling user..."):
                    try:
                        from utils.database import enroll_user
                        
                        success = enroll_user(
                            user_id=st.session_state.user_info['user_id'],
                            name=st.session_state.user_info['name'],
                            embeddings=st.session_state.captured_embeddings,
                            email=st.session_state.user_info.get('email'),
                            department=st.session_state.user_info.get('department')
                        )
                        
                        if success:
                            st.session_state.enrollment_complete = True
                            st.rerun()
                        else:
                            st.error("Enrollment failed. Please try again.")
                            
                    except Exception as e:
                        st.error(f"Enrollment error: {str(e)}")

# ============================================
# Sidebar Info
# ============================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h2 style="color: #00f5ff; font-size: 1.2rem;"> ENROLLMENT</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### Current Session")
    
    if st.session_state.user_info:
        st.markdown(f"""
        <div style="background: rgba(0,0,0,0.3); padding: 10px; border-radius: 8px;">
            <p style="color: #00f5ff; margin: 0;">
                {st.session_state.user_info.get('name', 'N/A')}
            </p>
            <p style="color: #8b949e; font-size: 0.75rem; margin: 5px 0 0 0;">
                ID: {st.session_state.user_info.get('user_id', 'N/A')}
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background: rgba(0,0,0,0.3); padding: 10px; border-radius: 8px;">
            <p style="color: #8b949e; margin: 0; font-size: 0.85rem;">
                No user in session
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### Captures")
    st.metric("Images Captured", len(st.session_state.captured_images))
    st.metric("Embeddings Ready", len(st.session_state.captured_embeddings))
    
    st.divider()
    
    if st.button(" Reset Session", use_container_width=True):
        reset_enrollment()
        st.rerun()


