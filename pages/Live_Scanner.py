"""
SecureFace AI - Live Scanner Page
==================================
Real-time face recognition with liveness detection challenges.
Uses streamlit-webrtc for video processing.

Author: SecureFace AI Research Team
"""

import streamlit as st
import cv2
import numpy as np
import av
from datetime import datetime
import time
from typing import Optional, List, Tuple
import threading
import logging
from collections import deque

# Suppress noisy WebRTC/aioice cleanup errors
logging.getLogger('aioice').setLevel(logging.WARNING)
logging.getLogger('aiortc').setLevel(logging.WARNING)
logging.getLogger('asyncio').setLevel(logging.WARNING)

# Page configuration
st.set_page_config(
    page_title="Live Scanner | SecureFace AI",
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
    
    .status-scanning {
        color: #00f5ff;
        animation: pulse 2s ease-in-out infinite;
    }
    
    .status-success {
        color: #00ff88;
        text-shadow: 0 0 10px rgba(0, 255, 136, 0.5);
    }
    
    .status-denied {
        color: #ff3366;
        text-shadow: 0 0 10px rgba(255, 51, 102, 0.5);
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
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

if 'scanner_active' not in st.session_state:
    st.session_state.scanner_active = False

if 'liveness_started' not in st.session_state:
    st.session_state.liveness_started = False

if 'recognized_user' not in st.session_state:
    st.session_state.recognized_user = None

if 'recognition_confidence' not in st.session_state:
    st.session_state.recognition_confidence = 0.0

if 'liveness_state' not in st.session_state:
    st.session_state.liveness_state = 'IDLE'

if 'pulse_data' not in st.session_state:
    st.session_state.pulse_data = deque(maxlen=100)

if 'pulse_bpm' not in st.session_state:
    st.session_state.pulse_bpm = None

if 'access_granted' not in st.session_state:
    st.session_state.access_granted = False

if 'frame_count' not in st.session_state:
    st.session_state.frame_count = 0

# Thread-safe storage for video processor data
if 'video_data' not in st.session_state:
    st.session_state.video_data = {
        'pulse_signal': [],
        'current_state': 'IDLE',
        'instruction': 'Press Start to begin',
        'user_name': None,
        'confidence': 0.0,
        'bpm': None,
        'is_live': False,
        'liveness_complete': False
    }

# Shared control flags for WebRTC processor
if 'webrtc_liveness_trigger' not in st.session_state:
    st.session_state.webrtc_liveness_trigger = False

# Step-by-step liveness for Camera Capture mode
if 'liveness_step' not in st.session_state:
    st.session_state.liveness_step = 0  # 0=not started, 1=center, 2=left, 3=right, 4=complete

if 'liveness_captures' not in st.session_state:
    st.session_state.liveness_captures = {'center': False, 'left': False, 'right': False}

# ============================================
# Cached Resources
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


@st.cache_resource
def get_liveness_detector():
    """Get cached liveness detector."""
    try:
        from utils.liveness import LivenessDetector, LivenessConfig
        config = LivenessConfig(
            yaw_threshold_left=25.0,
            yaw_threshold_right=-25.0,
            yaw_center_threshold=10.0,
            state_hold_time=0.5,
            challenge_timeout=15.0
        )
        return LivenessDetector(config)
    except Exception as e:
        st.error(f"Failed to initialize liveness detector: {e}")
        return None


# ============================================
# Video Processor Class
# ============================================

class SecureFaceVideoProcessor:
    """
    Video processor for real-time face recognition and liveness detection.
    Designed to work with streamlit-webrtc.
    Uses cached/shared AI models to save memory.
    """
    
    # Class-level shared resources (singleton pattern)
    _shared_face_engine = None
    _shared_liveness_detector = None
    _shared_rppg_extractor = None
    _class_lock = threading.Lock()
    
    def __init__(self):
        self._lock = threading.Lock()
        self._initialized = False
        
        # State
        self.is_scanning = True
        self.liveness_active = False
        
        # Results
        self.last_detection = None
        self.recognized_user = None
        self.confidence = 0.0
        self.pulse_signal = deque(maxlen=100)
        self.pulse_bpm = None
        
        # Use shared resources
        self.face_engine = None
        self.liveness_detector = None
        self.rppg_extractor = None
    
    def _initialize_components(self):
        """Initialize using GLOBAL SHARED AI components to save memory."""
        if self._initialized:
            return
        
        with SecureFaceVideoProcessor._class_lock:
            try:
                # Use GLOBAL shared face engine (singleton across entire app)
                if SecureFaceVideoProcessor._shared_face_engine is None:
                    from utils.ai_engine import get_shared_face_engine
                    SecureFaceVideoProcessor._shared_face_engine = get_shared_face_engine()
                
                # Use cached liveness detector
                if SecureFaceVideoProcessor._shared_liveness_detector is None:
                    from utils.liveness import LivenessDetector, LivenessConfig
                    config = LivenessConfig()
                    SecureFaceVideoProcessor._shared_liveness_detector = LivenessDetector(config)
                
                # Use cached rPPG extractor
                if SecureFaceVideoProcessor._shared_rppg_extractor is None:
                    from utils.liveness import rPPGExtractor
                    SecureFaceVideoProcessor._shared_rppg_extractor = rPPGExtractor(buffer_size=100, fps=30)
                
                # Reference shared instances
                self.face_engine = SecureFaceVideoProcessor._shared_face_engine
                self.liveness_detector = SecureFaceVideoProcessor._shared_liveness_detector
                self.rppg_extractor = SecureFaceVideoProcessor._shared_rppg_extractor
                self._initialized = True
                
            except Exception as e:
                logging.error(f"Component initialization error: {e}")
    
    def start_liveness(self):
        """Start liveness challenge."""
        with self._lock:
            self.liveness_active = True
            if self.liveness_detector:
                self.liveness_detector.start_challenge()
    
    def reset(self):
        """Reset processor state."""
        with self._lock:
            self.liveness_active = False
            self.recognized_user = None
            self.confidence = 0.0
            if self.liveness_detector:
                self.liveness_detector.reset()
            if self.rppg_extractor:
                self.rppg_extractor.reset()
            self.pulse_signal.clear()
    
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process video frame - called by streamlit-webrtc."""
        img = frame.to_ndarray(format="bgr24")
        
        # Process frame
        processed = self._process_frame(img)
        
        return av.VideoFrame.from_ndarray(processed, format="bgr24")
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Main frame processing logic."""
        # Lazy initialization on first frame
        if not self._initialized:
            self._initialize_components()
        
        if self.face_engine is None:
            return self._draw_error(frame, "Face engine not initialized")
        
        # Check if liveness should be triggered from session state
        try:
            if getattr(st.session_state, 'webrtc_liveness_trigger', False) and not self.liveness_active:
                self.start_liveness()
                st.session_state.webrtc_liveness_trigger = False
        except Exception:
            pass  # Session state may not be accessible in worker thread
        
        try:
            # Detect faces
            detections = self.face_engine.detect_faces(frame)
            
            if len(detections) == 0:
                return self._draw_no_face(frame)
            
            # Get primary face
            detection = detections[0]
            self.last_detection = detection
            
            # Draw face box
            frame = self._draw_face_box(frame, detection)
            
            # Face recognition
            if not self.liveness_active:
                frame = self._do_recognition(frame, detection)
            else:
                # Liveness challenge
                frame = self._do_liveness(frame, detection)
            
            # rPPG extraction
            self._extract_rppg(frame, detection.bbox)
            
            # Draw rPPG indicator
            frame = self._draw_rppg_indicator(frame)
            
        except Exception as e:
            logging.error(f"Frame processing error: {e}")
            frame = self._draw_error(frame, str(e))
        
        return frame
    
    def _do_recognition(self, frame: np.ndarray, detection) -> np.ndarray:
        """Perform face recognition."""
        try:
            from utils.database import verify_user
            
            user_id, confidence, name = verify_user(
                detection.embedding,
                threshold=0.5
            )
            
            self.recognized_user = name
            self.confidence = confidence
            
            if name and confidence > 0.5:
                # Draw recognition result
                x1, y1, x2, y2 = detection.bbox
                cv2.putText(
                    frame, f"{name} ({confidence:.1%})",
                    (x1, y2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 136), 2
                )
                
                # Update session state
                st.session_state.video_data['user_name'] = name
                st.session_state.video_data['confidence'] = confidence
            else:
                cv2.putText(
                    frame, "Unknown Face",
                    (detection.bbox[0], detection.bbox[3] + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2
                )
                st.session_state.video_data['user_name'] = None
                st.session_state.video_data['confidence'] = 0.0
                
        except Exception as e:
            logging.debug(f"Recognition error: {e}")
        
        # Draw instruction
        cv2.putText(
            frame, "Press 'Start Liveness Check' to verify",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 245, 255), 2
        )
        
        return frame
    
    def _do_liveness(self, frame: np.ndarray, detection) -> np.ndarray:
        """Process liveness challenge."""
        if self.liveness_detector is None:
            return frame
        
        # Get pose
        pose = detection.pose
        
        # Process through liveness detector
        result = self.liveness_detector.process_frame(
            frame, pose, detection.bbox
        )
        
        # Update shared state
        try:
            st.session_state.video_data['current_state'] = result.state.name
            st.session_state.video_data['instruction'] = result.message
            st.session_state.video_data['is_live'] = result.is_live
            
            if result.pulse_bpm:
                st.session_state.video_data['bpm'] = result.pulse_bpm
            
            # Mark liveness complete on SUCCESS
            if result.state.name == 'SUCCESS':
                st.session_state.video_data['liveness_complete'] = True
                st.session_state.liveness_state = 'SUCCESS'
                # Also do recognition to get user for logging
                self._do_recognition_for_log(detection)
        except Exception:
            pass  # Session state may not be accessible
        
        # Draw liveness overlay
        frame = self._draw_liveness_overlay(frame, result)
        
        return frame
    
    def _do_recognition_for_log(self, detection):
        """Run recognition to get user name for logging after liveness success."""
        try:
            from utils.database import verify_user
            user_id, confidence, name = verify_user(detection.embedding, threshold=0.5)
            if name and confidence > 0.5:
                st.session_state.video_data['user_name'] = name
                st.session_state.video_data['confidence'] = confidence
                st.session_state.recognized_user = name
                st.session_state.recognition_confidence = confidence
        except Exception as e:
            logging.debug(f"Recognition for log error: {e}")
    
    def _extract_rppg(self, frame: np.ndarray, bbox: np.ndarray):
        """Extract rPPG signal from forehead."""
        if self.rppg_extractor is None:
            return
        
        try:
            green_mean = self.rppg_extractor.add_frame(frame, bbox)
            self.pulse_signal.append(green_mean)
            
            # Update pulse data in session state
            st.session_state.video_data['pulse_signal'] = list(self.pulse_signal)
            
            bpm, quality = self.rppg_extractor.get_heart_rate()
            if bpm:
                self.pulse_bpm = bpm
                st.session_state.video_data['bpm'] = bpm
                
        except Exception as e:
            logging.debug(f"rPPG extraction error: {e}")
    
    def _draw_face_box(self, frame: np.ndarray, detection) -> np.ndarray:
        """Draw stylized face bounding box."""
        x1, y1, x2, y2 = detection.bbox
        
        # Determine color based on recognition
        if self.recognized_user and self.confidence > 0.6:
            color = (0, 255, 136)  # Green
        elif self.recognized_user:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 245, 255)  # Cyan
        
        # Draw corner brackets
        corner_length = min(30, (x2 - x1) // 4)
        thickness = 2
        
        # Top-left
        cv2.line(frame, (x1, y1), (x1 + corner_length, y1), color, thickness)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_length), color, thickness)
        
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - corner_length, y1), color, thickness)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_length), color, thickness)
        
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + corner_length, y2), color, thickness)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_length), color, thickness)
        
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - corner_length, y2), color, thickness)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_length), color, thickness)
        
        # Draw pose info
        pitch, yaw, roll = detection.pose
        cv2.putText(
            frame, f"Yaw: {yaw:.1f}",
            (x2 + 10, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1
        )
        
        return frame
    
    def _draw_liveness_overlay(self, frame: np.ndarray, result) -> np.ndarray:
        """Draw liveness challenge overlay."""
        h, w = frame.shape[:2]
        
        # State colors
        from utils.liveness import PoseState
        state_colors = {
            PoseState.IDLE: (128, 128, 128),
            PoseState.CENTER: (0, 255, 255),
            PoseState.LOOK_LEFT: (0, 165, 255),
            PoseState.LOOK_RIGHT: (0, 165, 255),
            PoseState.SUCCESS: (0, 255, 136),
            PoseState.FAILED: (0, 0, 255),
            PoseState.TIMEOUT: (0, 0, 255)
        }
        
        color = state_colors.get(result.state, (255, 255, 255))
        
        # Draw banner
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Instruction text
        cv2.putText(
            frame, result.message,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2
        )
        
        # Progress bar
        if result.state.name in ['CENTER', 'LOOK_LEFT', 'LOOK_RIGHT']:
            bar_width = int((w - 40) * result.confidence)
            cv2.rectangle(frame, (20, h - 30), (w - 20, h - 10), (50, 50, 50), -1)
            cv2.rectangle(frame, (20, h - 30), (20 + bar_width, h - 10), color, -1)
        
        # Direction arrows
        if result.state.name == 'LOOK_LEFT':
            pts = np.array([[w//2 - 100, h//2], [w//2 - 50, h//2 - 30], [w//2 - 50, h//2 + 30]], np.int32)
            cv2.fillPoly(frame, [pts], color)
        elif result.state.name == 'LOOK_RIGHT':
            pts = np.array([[w//2 + 100, h//2], [w//2 + 50, h//2 - 30], [w//2 + 50, h//2 + 30]], np.int32)
            cv2.fillPoly(frame, [pts], color)
        
        # Success overlay
        if result.state.name == 'SUCCESS':
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (0, 100, 0), -1)
            frame = cv2.addWeighted(overlay, 0.2, frame, 0.8, 0)
            
            cv2.putText(
                frame, "ACCESS GRANTED",
                (w//2 - 150, h//2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 136), 3
            )
        
        return frame
    
    def _draw_rppg_indicator(self, frame: np.ndarray) -> np.ndarray:
        """Draw rPPG/pulse indicator."""
        h, w = frame.shape[:2]
        
        if self.pulse_bpm:
            bpm_text = f"Pulse: {self.pulse_bpm:.0f} BPM"
            cv2.putText(
                frame, bpm_text,
                (w - 180, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )
        
        # Draw forehead ROI if available
        if self.rppg_extractor and self.rppg_extractor.get_forehead_roi():
            roi = self.rppg_extractor.get_forehead_roi()
            if roi is not None and len(roi) >= 4:
                cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (0, 255, 255), 1)
        
        return frame
    
    def _draw_no_face(self, frame: np.ndarray) -> np.ndarray:
        """Draw 'no face detected' message."""
        h, w = frame.shape[:2]
        
        cv2.putText(
            frame, "No face detected - Please position your face",
            (w//2 - 250, h//2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2
        )
        
        # Draw face outline guide
        center = (w // 2, h // 2 - 30)
        cv2.ellipse(frame, center, (100, 130), 0, 0, 360, (0, 165, 255), 2)
        
        return frame
    
    def _draw_error(self, frame: np.ndarray, error: str) -> np.ndarray:
        """Draw error message."""
        cv2.putText(
            frame, f"Error: {error}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )
        return frame


# ============================================
# Fallback Camera Processor (non-webrtc)
# ============================================

def process_camera_frame(frame: np.ndarray, processor: SecureFaceVideoProcessor) -> np.ndarray:
    """Process a single camera frame."""
    return processor._process_frame(frame)


# ============================================
# Page Header
# ============================================

st.markdown("""
<div style="text-align: center; padding: 20px 0;">
    <h1 style="font-size: 2rem; letter-spacing: 3px;"> LIVE SCANNER</h1>
    <p style="color: #8b949e; font-size: 0.9rem;">
        Real-time face recognition with liveness verification
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ============================================
# Main Scanner Interface
# ============================================

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 🎥 Live Feed")
    
    # Scanner mode selection
    scanner_mode = st.radio(
        "Scanner Mode",
        ["Camera Capture", "WebRTC Stream"],
        horizontal=True,
        index=0
    )
    
    # Normalize mode name
    is_camera_mode = "Camera Capture" in scanner_mode
    
    if is_camera_mode:
        # Show liveness instruction if active
        if st.session_state.liveness_started and st.session_state.liveness_step > 0:
            step_instructions = {
                1: ("Look STRAIGHT at the camera", "#00f5ff", "CENTER"),
                2: ("Turn your head LEFT", "#ff8800", "LEFT"),
                3: ("Turn your head RIGHT", "#ff8800", "RIGHT"),
                4: ("Liveness COMPLETE!", "#00ff88", "SUCCESS")
            }
            instruction, color, step_name = step_instructions.get(st.session_state.liveness_step, ("", "#8b949e", ""))
            
            st.markdown(f"""
            <div style="background: rgba(0, 0, 0, 0.4); padding: 20px; border-radius: 12px; 
                        border: 2px solid {color}; margin-bottom: 15px; text-align: center;">
                <p style="color: {color}; font-size: 1.5rem; margin: 0; font-weight: bold; font-family: 'Orbitron', sans-serif;">
                    Step {st.session_state.liveness_step}/3: {step_name}
                </p>
                <p style="color: #e4e6eb; font-size: 1.1rem; margin: 10px 0 0 0;">
                    {instruction}
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        # Simple camera capture mode
        st.markdown("""
        <div style="background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 12px; 
                    border: 1px solid #2d3748; margin-bottom: 15px;">
        """, unsafe_allow_html=True)
        
        camera_image = st.camera_input(
            "Position your face in the camera",
            key=f"live_scanner_camera_{st.session_state.liveness_step}"
        )
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        if camera_image is not None:
            # Process captured frame
            file_bytes = np.asarray(bytearray(camera_image.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            # Initialize processor
            processor = SecureFaceVideoProcessor()
            
            # Process frame
            with st.spinner("Processing..."):
                processed_frame = process_camera_frame(frame, processor)
            
            # Display processed frame
            st.image(
                cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB),
                caption="Processed Frame",
                use_container_width=True
            )
            
            # Check liveness step if active
            if st.session_state.liveness_started and st.session_state.liveness_step > 0 and st.session_state.liveness_step < 4:
                if processor.last_detection:
                    pitch, yaw, roll = processor.last_detection.pose
                    
                    # Verify pose for current step
                    step_passed = False
                    if st.session_state.liveness_step == 1:  # CENTER
                        if abs(yaw) < 15:
                            step_passed = True
                            st.success("CENTER verified - Now look LEFT")
                    elif st.session_state.liveness_step == 2:  # LEFT
                        if yaw > 20:
                            step_passed = True
                            st.success("LEFT verified - Now look RIGHT")
                    elif st.session_state.liveness_step == 3:  # RIGHT
                        if yaw < -20:
                            step_passed = True
                            st.session_state.liveness_step = 4  # Complete
                            st.session_state.video_data['liveness_complete'] = True
                            st.success("LIVENESS CHECK COMPLETE!")
                    
                    if step_passed and st.session_state.liveness_step < 4:
                        st.session_state.liveness_step += 1
                        st.rerun()
                    elif not step_passed:
                        st.warning("Pose not correct - Try again")
            
            # Update state from processor
            if processor.recognized_user:
                st.session_state.recognized_user = processor.recognized_user
                st.session_state.recognition_confidence = processor.confidence
                
                # Determine if liveness passed
                liveness_passed = st.session_state.liveness_step >= 4 or st.session_state.video_data.get('liveness_complete', False)
                
                # Show ACCESS GRANTED banner
                st.markdown(f"""
                <div style="background: linear-gradient(145deg, #00ff88, #00cc6a); padding: 20px; 
                            border-radius: 12px; text-align: center; margin: 15px 0;
                            box-shadow: 0 0 30px rgba(0, 255, 136, 0.4);">
                    <h2 style="color: #000; margin: 0; font-family: 'Orbitron', sans-serif; letter-spacing: 3px;">
                        ACCESS GRANTED
                    </h2>
                    <p style="color: #000; margin: 10px 0 0 0; font-size: 1.2rem;">
                        Welcome, <strong>{processor.recognized_user}</strong>
                    </p>
                    <p style="color: #333; margin: 5px 0 0 0; font-size: 0.9rem;">
                        Confidence: {processor.confidence:.1%} | Liveness: {'PASSED' if liveness_passed else 'Not checked'}
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Auto-log access if not already logged this session
                if not st.session_state.access_granted:
                    try:
                        from utils.database import get_metadata_database
                        db = get_metadata_database()
                        db.log_access(
                            event_type='entry',
                            user_name=processor.recognized_user,
                            confidence=processor.confidence,
                            liveness_passed=liveness_passed,
                            pulse_bpm=st.session_state.video_data.get('bpm')
                        )
                        st.session_state.access_granted = True
                        st.success("Access logged")
                    except Exception:
                        pass  # Silent fail for auto-log
            else:
                # Show UNKNOWN FACE for unrecognized face
                st.markdown("""
                <div style="background: linear-gradient(145deg, #ff8800, #cc6600); padding: 20px; 
                            border-radius: 12px; text-align: center; margin: 15px 0;
                            box-shadow: 0 0 30px rgba(255, 136, 0, 0.4);">
                    <h2 style="color: #fff; margin: 0; font-family: 'Orbitron', sans-serif; letter-spacing: 3px;">
                        UNKNOWN FACE
                    </h2>
                    <p style="color: #fff; margin: 10px 0 0 0; font-size: 0.9rem;">
                        Face not enrolled - Please enroll first
                    </p>
                </div>
                """, unsafe_allow_html=True)
    
    else:
        # WebRTC mode (Beta)
        
        try:
            from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
            import av
            
            # Simple lightweight video processor - uses GLOBAL SHARED face engine
            class SimpleVideoProcessor(VideoProcessorBase):
                def __init__(self):
                    self.frame_count = 0
                    self.last_user = None
                    self.last_confidence = 0.0
                
                @staticmethod
                def get_engine():
                    """Get GLOBAL shared face engine (singleton across entire app)."""
                    from utils.ai_engine import get_shared_face_engine
                    return get_shared_face_engine()
                
                def recv(self, frame):
                    img = frame.to_ndarray(format="bgr24")
                    self.frame_count += 1
                    
                    # Only process every 5th frame
                    if self.frame_count % 5 == 0:
                        engine = SimpleVideoProcessor.get_engine()
                        
                        if engine:
                            try:
                                detections = engine.detect_faces(img)
                                if detections:
                                    det = detections[0]
                                    x1, y1, x2, y2 = [int(v) for v in det.bbox]
                                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 245, 255), 2)
                                    
                                    from utils.database import verify_user
                                    user_id, confidence, name = verify_user(det.embedding, threshold=0.5)
                                    
                                    if name:
                                        self.last_user = name
                                        self.last_confidence = confidence
                                        cv2.putText(img, f"{name} ({confidence:.0%})", 
                                                  (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 136), 2)
                                        cv2.putText(img, "ACCESS GRANTED", 
                                                  (x1, y2+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 136), 2)
                                    else:
                                        cv2.putText(img, "Unknown", 
                                                  (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                            except Exception as e:
                                logging.debug(f"Frame error: {e}")
                    
                    return av.VideoFrame.from_ndarray(img, format="bgr24")
            
            # RTC Configuration
            rtc_config = RTCConfiguration({
                "iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]},
                    {"urls": ["stun:stun1.l.google.com:19302"]}
                ]
            })
            
            ctx = webrtc_streamer(
                key="secureface-scanner",
                video_processor_factory=SimpleVideoProcessor,
                rtc_configuration=rtc_config,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True
            )
            
            if ctx.state.playing:
                st.success("Stream active")
                
        except ImportError:
            st.error("WebRTC not available")
    
    # Control buttons
    st.markdown("<br>", unsafe_allow_html=True)
    
    btn_col1, btn_col2, btn_col3 = st.columns(3)
    
    with btn_col1:
        if st.button("Start Liveness Check", use_container_width=True):
            st.session_state.liveness_started = True
            st.session_state.liveness_step = 1  # Start at step 1 (CENTER)
            st.session_state.liveness_state = 'CENTER'
            st.session_state.webrtc_liveness_trigger = True  # Trigger for WebRTC mode
            st.session_state.video_data['liveness_complete'] = False
            st.session_state.video_data['current_state'] = 'CENTER'
            st.session_state.access_granted = False  # Reset access log flag
            st.rerun()
    
    with btn_col2:
        if st.button("Reset Scanner", use_container_width=True):
            st.session_state.liveness_started = False
            st.session_state.liveness_step = 0
            st.session_state.liveness_state = 'IDLE'
            st.session_state.recognized_user = None
            st.session_state.recognition_confidence = 0.0
            st.session_state.access_granted = False
            st.session_state.webrtc_liveness_trigger = False
            st.session_state.video_data['liveness_complete'] = False
            st.session_state.video_data['user_name'] = None
            st.session_state.video_data['current_state'] = 'IDLE'
            st.rerun()
    
    # Get recognized user from either direct state or video_data
    recognized_user = st.session_state.recognized_user or st.session_state.video_data.get('user_name')
    recognition_confidence = st.session_state.recognition_confidence or st.session_state.video_data.get('confidence', 0.0)
    liveness_passed = st.session_state.liveness_state == 'SUCCESS' or st.session_state.video_data.get('liveness_complete', False)
    
    with btn_col3:
        if st.button("Log Access", use_container_width=True, 
                    disabled=not recognized_user):
            if recognized_user:
                try:
                    from utils.database import get_metadata_database
                    db = get_metadata_database()
                    db.log_access(
                        event_type='entry',
                        user_name=recognized_user,
                        confidence=recognition_confidence,
                        liveness_passed=liveness_passed,
                        pulse_bpm=st.session_state.video_data.get('bpm') or st.session_state.pulse_bpm
                    )
                    st.success("Access logged")
                    st.session_state.access_granted = True
                except Exception as e:
                    st.error(f"Failed to log access: {e}")

with col2:
    # Status Panel
    st.markdown("###  Status Panel")
    
    # Get display values from either source
    display_user = st.session_state.recognized_user or st.session_state.video_data.get('user_name')
    display_confidence = st.session_state.recognition_confidence or st.session_state.video_data.get('confidence', 0.0)
    
    # Recognition Status
    st.markdown("""
    <div style="background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 12px; 
                border: 1px solid #2d3748; margin-bottom: 15px;">
        <h4 style="color: #00f5ff; margin-bottom: 10px;"> Recognition</h4>
    """, unsafe_allow_html=True)
    
    if display_user:
        st.markdown(f"""
        <div style="text-align: center;">
            <p style="font-size: 1.5rem; color: #00ff88; margin: 0;">
                {display_user}
            </p>
            <p style="color: #8b949e; font-size: 0.9rem; margin: 5px 0;">
                Confidence: {display_confidence:.1%}
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align: center;">
            <p style="font-size: 1.2rem; color: #8b949e; margin: 0;">
                No match found
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Liveness Status
    st.markdown("""
    <div style="background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 12px; 
                border: 1px solid #2d3748; margin-bottom: 15px;">
        <h4 style="color: #00ff88; margin-bottom: 10px;"> Liveness Check</h4>
    """, unsafe_allow_html=True)
    
    liveness_state = st.session_state.video_data.get('current_state', 'IDLE')
    instruction = st.session_state.video_data.get('instruction', 'Press Start to begin')
    
    state_colors = {
        'IDLE': '#8b949e',
        'CENTER': '#00f5ff',
        'LOOK_LEFT': '#ff8800',
        'LOOK_RIGHT': '#ff8800',
        'SUCCESS': '#00ff88',
        'FAILED': '#ff3366',
        'TIMEOUT': '#ff3366'
    }
    
    color = state_colors.get(liveness_state, '#8b949e')
    
    st.markdown(f"""
    <div style="text-align: center;">
        <p style="font-size: 1.2rem; color: {color}; margin: 0; font-weight: bold;">
            {liveness_state}
        </p>
        <p style="color: #8b949e; font-size: 0.85rem; margin: 10px 0 0 0;">
            {instruction}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Pulse/rPPG Status
    st.markdown("""
    <div style="background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 12px; 
                border: 1px solid #2d3748; margin-bottom: 15px;">
        <h4 style="color: #9945ff; margin-bottom: 10px;">rPPG Pulse</h4>
    """, unsafe_allow_html=True)
    
    bpm = st.session_state.video_data.get('bpm')
    pulse_frames = len(st.session_state.video_data.get('pulse_signal', []))
    
    if bpm and bpm > 0:
        st.markdown(f"""
        <div style="text-align: center;">
            <p style="font-size: 2rem; color: #ff3366; margin: 0; font-family: 'Orbitron', sans-serif;">
                {bpm:.0f} <span style="font-size: 1rem;">BPM</span>
            </p>
        </div>
        """, unsafe_allow_html=True)
    elif pulse_frames > 0:
        progress = min(100, (pulse_frames / 60) * 100)
        st.markdown(f"""
        <div style="text-align: center;">
            <p style="color: #8b949e; margin: 0;">Collecting: {pulse_frames}/60 frames</p>
            <div style="background: #2d3748; height: 4px; border-radius: 2px; margin-top: 8px;">
                <div style="background: #9945ff; height: 100%; width: {progress}%; border-radius: 2px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align: center;">
            <p style="color: #8b949e; margin: 0; font-size: 0.85rem;">--</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Quick Stats
    st.markdown("""
    <div style="background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 12px; 
                border: 1px solid #2d3748;">
        <h4 style="color: #00f5ff; margin-bottom: 10px;"> Today's Stats</h4>
    """, unsafe_allow_html=True)
    
    try:
        from utils.database import get_metadata_database
        db = get_metadata_database()
        today_entries = db.get_today_entries()
        spoof_attempts = db.get_spoof_attempts(days=1)
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Entries", today_entries)
        with col_b:
            st.metric("Blocked", spoof_attempts)
    except Exception:
        st.metric("Entries", "N/A")
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Recent Logs Preview
    st.markdown("""
    <div style="background: rgba(0, 0, 0, 0.2); padding: 15px; border-radius: 12px; 
                border: 1px solid #2d3748; margin-top: 15px;">
        <h4 style="color: #00ff88; margin-bottom: 10px;"> Recent Logs</h4>
    """, unsafe_allow_html=True)
    
    try:
        from utils.database import get_metadata_database
        db = get_metadata_database()
        recent_logs = db.get_access_logs(limit=5)
        if recent_logs:
            for log in recent_logs[:3]:
                log_dict = log.to_dict()
                event_color = {'entry': '#00ff88', 'denied': '#ff8800', 'spoof_attempt': '#ff3366'}.get(log_dict.get('event_type', ''), '#8b949e')
                st.markdown(f"""
                <div style="padding: 8px; margin: 5px 0; background: rgba(0,0,0,0.2); border-radius: 4px; border-left: 3px solid {event_color};">
                    <p style="margin: 0; font-size: 0.75rem; color: #e4e6eb;">
                        <strong>{log_dict.get('user_name', 'Unknown')}</strong>
                    </p>
                    <p style="margin: 0; font-size: 0.65rem; color: #8b949e;">
                        {log_dict.get('event_type', 'N/A')} • {str(log_dict.get('timestamp', ''))[:16]}
                    </p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("<p style='color: #8b949e; font-size: 0.8rem;'>No logs yet</p>", unsafe_allow_html=True)
    except Exception:
        st.markdown("<p style='color: #8b949e; font-size: 0.8rem;'>Unable to load logs</p>", unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# ============================================
# Live Pulse Wave Chart
# ============================================

st.markdown("###  Live rPPG Pulse Wave")

pulse_container = st.empty()

# Get pulse data from session state
pulse_signal = st.session_state.video_data.get('pulse_signal', [])

if len(pulse_signal) > 10:
    import pandas as pd
    
    # Create dataframe for chart
    df = pd.DataFrame({
        'Sample': range(len(pulse_signal)),
        'Green Channel': pulse_signal
    })
    
    # Display line chart
    pulse_container.line_chart(df.set_index('Sample'), use_container_width=True, height=200)
else:
    pulse_container.markdown("""
    <div style="background: rgba(0, 0, 0, 0.2); padding: 40px; border-radius: 12px; 
                border: 1px dashed #2d3748; text-align: center;">
        <p style="color: #8b949e;">Pulse wave data will appear here during scanning</p>
        <p style="color: #00f5ff; font-size: 0.85rem;">
            The green channel is extracted from the forehead region
        </p>
    </div>
    """, unsafe_allow_html=True)

# ============================================
# Sidebar
# ============================================

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h2 style="color: #00f5ff; font-size: 1.2rem;"> SCANNER</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### Liveness Challenge")
    st.markdown("""
    <div style="background: rgba(0,0,0,0.3); padding: 15px; border-radius: 8px;">
        <p style="color: #8b949e; font-size: 0.8rem; margin: 0;">
            The liveness check requires:
        </p>
        <ol style="color: #00f5ff; font-size: 0.8rem; margin: 10px 0;">
            <li>Look at center</li>
            <li>Turn head LEFT</li>
            <li>Turn head RIGHT</li>
        </ol>
        <p style="color: #8b949e; font-size: 0.75rem; margin: 0;">
            Hold each pose for 0.5 seconds
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### Settings")
    
    recognition_threshold = st.slider(
        "Recognition Threshold",
        min_value=0.3,
        max_value=0.9,
        value=0.6,
        step=0.05,
        help="Minimum confidence for face recognition"
    )
    
    yaw_threshold = st.slider(
        "Yaw Threshold (degrees)",
        min_value=15,
        max_value=40,
        value=25,
        help="Head turn angle for liveness"
    )
    
    st.divider()
    
    st.markdown("### System Info")
    st.markdown(f"""
    <div style="background: rgba(0,0,0,0.3); padding: 10px; border-radius: 8px;">
        <p style="color: #8b949e; font-size: 0.75rem; margin: 0;">
            Model: Buffalo_L<br>
            Embedding: 512-D ArcFace<br>
            rPPG Buffer: 100 frames
        </p>
    </div>
    """, unsafe_allow_html=True)


