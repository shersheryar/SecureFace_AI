"""
SecureFace AI - Multi-Modal Liveness Detection
===============================================
Implements Active Pose Challenge state machine and rPPG Pulse Extraction
for robust anti-spoofing verification.

Research Features:
- Active Liveness: Pose-based challenge-response system
- Passive Liveness: Remote photoplethysmography (rPPG) for pulse detection

Author: SecureFace AI Research Team
"""

import cv2
import numpy as np
from enum import Enum, auto
from typing import Tuple, Optional, List, Deque
from collections import deque
from dataclasses import dataclass, field
import time
import logging
from scipy import signal

logger = logging.getLogger(__name__)


class PoseState(Enum):
    """States for the Active Pose Challenge state machine."""
    IDLE = auto()
    CENTER = auto()
    LOOK_LEFT = auto()
    LOOK_RIGHT = auto()
    SUCCESS = auto()
    FAILED = auto()
    TIMEOUT = auto()


@dataclass
class LivenessConfig:
    """Configuration for liveness detection."""
    # Pose thresholds
    yaw_threshold_left: float = 25.0    # Yaw > 25 for looking left
    yaw_threshold_right: float = -25.0  # Yaw < -25 for looking right
    yaw_center_threshold: float = 10.0  # |Yaw| < 10 for center position
    
    # Timing
    state_hold_time: float = 0.5        # Seconds to hold each pose
    challenge_timeout: float = 15.0      # Total challenge timeout
    
    # rPPG settings
    rppg_buffer_size: int = 100         # Frames for pulse extraction
    rppg_fps: int = 30                  # Expected frame rate
    rppg_freq_min: float = 0.7          # Min heart rate frequency (42 BPM)
    rppg_freq_max: float = 4.0          # Max heart rate frequency (240 BPM)
    
    # Anti-spoof thresholds
    min_face_size: int = 100            # Minimum face size in pixels
    max_pose_change_rate: float = 50.0  # Max degrees per frame (detect video replay)


@dataclass
class LivenessResult:
    """Result of liveness detection."""
    is_live: bool
    confidence: float
    state: PoseState
    message: str
    pulse_bpm: Optional[float] = None
    pulse_quality: float = 0.0
    details: dict = field(default_factory=dict)


class LivenessDetector:
    """
    Multi-Modal Liveness Detection System.
    
    Combines Active Pose Challenge with rPPG pulse detection
    for comprehensive anti-spoofing verification.
    """
    
    def __init__(self, config: Optional[LivenessConfig] = None):
        """Initialize liveness detector with configuration."""
        self.config = config or LivenessConfig()
        
        # State machine variables
        self._current_state = PoseState.IDLE
        self._state_start_time = 0.0
        self._challenge_start_time = 0.0
        self._state_confirmed = False
        
        # Pose history for anti-replay
        self._pose_history: Deque[Tuple[float, float, float]] = deque(maxlen=10)
        
        # rPPG extractor
        self._rppg = rPPGExtractor(
            buffer_size=self.config.rppg_buffer_size,
            fps=self.config.rppg_fps
        )
        
        # Statistics
        self._attempts = 0
        self._successes = 0
        self._spoof_detections = 0
    
    def reset(self):
        """Reset the liveness challenge."""
        self._current_state = PoseState.IDLE
        self._state_start_time = 0.0
        self._challenge_start_time = 0.0
        self._state_confirmed = False
        self._pose_history.clear()
        self._rppg.reset()
    
    def start_challenge(self):
        """Start a new liveness challenge."""
        self.reset()
        self._current_state = PoseState.CENTER
        self._challenge_start_time = time.time()
        self._state_start_time = time.time()
        self._attempts += 1
        logger.info("Liveness challenge started")
    
    @property
    def current_state(self) -> PoseState:
        """Get current state of the challenge."""
        return self._current_state
    
    @property
    def is_active(self) -> bool:
        """Check if challenge is currently active."""
        return self._current_state not in [
            PoseState.IDLE, PoseState.SUCCESS, PoseState.FAILED, PoseState.TIMEOUT
        ]
    
    def get_instruction(self) -> str:
        """Get current instruction for the user."""
        instructions = {
            PoseState.IDLE: "Press Start to begin liveness check",
            PoseState.CENTER: "Look straight at the camera",
            PoseState.LOOK_LEFT: "Please turn your head LEFT",
            PoseState.LOOK_RIGHT: "Please turn your head RIGHT",
            PoseState.SUCCESS: "✓ Liveness Verified!",
            PoseState.FAILED: "✗ Verification Failed - Try Again",
            PoseState.TIMEOUT: "⏱ Time Out - Try Again"
        }
        return instructions.get(self._current_state, "")
    
    def process_frame(
        self, 
        frame: np.ndarray,
        pose: Tuple[float, float, float],
        bbox: Optional[np.ndarray] = None
    ) -> LivenessResult:
        """
        Process a frame through the liveness detection pipeline.
        
        Args:
            frame: BGR image
            pose: (pitch, yaw, roll) tuple from face detection
            bbox: Face bounding box [x1, y1, x2, y2]
            
        Returns:
            LivenessResult with current state and analysis
        """
        current_time = time.time()
        pitch, yaw, roll = pose
        
        # Extract rPPG signal if face detected
        pulse_bpm = None
        pulse_quality = 0.0
        if bbox is not None:
            self._rppg.add_frame(frame, bbox)
            pulse_bpm, pulse_quality = self._rppg.get_heart_rate()
        
        # Check for timeout
        if self.is_active:
            elapsed = current_time - self._challenge_start_time
            if elapsed > self.config.challenge_timeout:
                self._current_state = PoseState.TIMEOUT
                return LivenessResult(
                    is_live=False,
                    confidence=0.0,
                    state=self._current_state,
                    message="Challenge timed out",
                    pulse_bpm=pulse_bpm,
                    pulse_quality=pulse_quality
                )
        
        # Anti-replay: Check for unnatural pose changes
        if self._pose_history:
            last_pose = self._pose_history[-1]
            pose_change = abs(yaw - last_pose[1])
            if pose_change > self.config.max_pose_change_rate:
                self._spoof_detections += 1
                logger.warning(f"Potential replay attack detected: pose change {pose_change:.1f}")
        
        self._pose_history.append(pose)
        
        # Process state machine
        result = self._process_state_machine(yaw, current_time)
        
        # Add rPPG data to result
        result.pulse_bpm = pulse_bpm
        result.pulse_quality = pulse_quality
        result.details['yaw'] = yaw
        result.details['pitch'] = pitch
        result.details['roll'] = roll
        
        return result
    
    def _process_state_machine(self, yaw: float, current_time: float) -> LivenessResult:
        """
        Process the pose challenge state machine.
        
        State Flow: CENTER -> LOOK_LEFT -> LOOK_RIGHT -> SUCCESS
        """
        state = self._current_state
        
        if state == PoseState.IDLE:
            return LivenessResult(
                is_live=False,
                confidence=0.0,
                state=state,
                message=self.get_instruction()
            )
        
        elif state == PoseState.CENTER:
            # Check if looking center
            if abs(yaw) < self.config.yaw_center_threshold:
                if not self._state_confirmed:
                    self._state_confirmed = True
                    self._state_start_time = current_time
                elif current_time - self._state_start_time >= self.config.state_hold_time:
                    # Move to next state
                    self._current_state = PoseState.LOOK_LEFT
                    self._state_confirmed = False
                    logger.info("CENTER confirmed, moving to LOOK_LEFT")
            else:
                self._state_confirmed = False
            
            progress = self._get_state_progress(current_time)
            return LivenessResult(
                is_live=False,
                confidence=0.25 * progress,
                state=self._current_state,
                message=self.get_instruction(),
                details={'progress': progress}
            )
        
        elif state == PoseState.LOOK_LEFT:
            # Check if looking left (positive yaw)
            if yaw > self.config.yaw_threshold_left:
                if not self._state_confirmed:
                    self._state_confirmed = True
                    self._state_start_time = current_time
                elif current_time - self._state_start_time >= self.config.state_hold_time:
                    # Move to next state
                    self._current_state = PoseState.LOOK_RIGHT
                    self._state_confirmed = False
                    logger.info("LOOK_LEFT confirmed, moving to LOOK_RIGHT")
            else:
                self._state_confirmed = False
            
            progress = self._get_state_progress(current_time)
            return LivenessResult(
                is_live=False,
                confidence=0.25 + 0.25 * progress,
                state=self._current_state,
                message=self.get_instruction(),
                details={'progress': progress}
            )
        
        elif state == PoseState.LOOK_RIGHT:
            # Check if looking right (negative yaw)
            if yaw < self.config.yaw_threshold_right:
                if not self._state_confirmed:
                    self._state_confirmed = True
                    self._state_start_time = current_time
                elif current_time - self._state_start_time >= self.config.state_hold_time:
                    # Challenge complete!
                    self._current_state = PoseState.SUCCESS
                    self._successes += 1
                    logger.info("LOOK_RIGHT confirmed, challenge SUCCESS")
            else:
                self._state_confirmed = False
            
            progress = self._get_state_progress(current_time)
            return LivenessResult(
                is_live=False,
                confidence=0.50 + 0.25 * progress,
                state=self._current_state,
                message=self.get_instruction(),
                details={'progress': progress}
            )
        
        elif state == PoseState.SUCCESS:
            return LivenessResult(
                is_live=True,
                confidence=1.0,
                state=state,
                message="✓ Access Granted - Liveness Verified!"
            )
        
        else:
            return LivenessResult(
                is_live=False,
                confidence=0.0,
                state=state,
                message=self.get_instruction()
            )
    
    def _get_state_progress(self, current_time: float) -> float:
        """Get progress within current state (0-1)."""
        if not self._state_confirmed:
            return 0.0
        elapsed = current_time - self._state_start_time
        return min(1.0, elapsed / self.config.state_hold_time)
    
    def get_statistics(self) -> dict:
        """Get liveness detection statistics."""
        return {
            'attempts': self._attempts,
            'successes': self._successes,
            'failures': self._attempts - self._successes,
            'spoof_detections': self._spoof_detections,
            'success_rate': self._successes / max(1, self._attempts)
        }


class rPPGExtractor:
    """
    Remote Photoplethysmography (rPPG) for pulse extraction.
    
    Extracts heart rate from subtle color changes in the face
    caused by blood flow. Uses the green channel which shows
    the strongest plethysmographic signal.
    
    Research Reference:
    - Verkruysse et al. "Remote plethysmographic imaging using ambient light"
    """
    
    def __init__(self, buffer_size: int = 100, fps: int = 30):
        """
        Initialize rPPG extractor.
        
        Args:
            buffer_size: Number of frames to buffer for analysis
            fps: Expected frame rate for frequency analysis
        """
        self.buffer_size = buffer_size
        self.fps = fps
        
        # Signal buffers
        self._green_signal: Deque[float] = deque(maxlen=buffer_size)
        self._timestamps: Deque[float] = deque(maxlen=buffer_size)
        
        # Forehead region cache
        self._forehead_roi = None
        
        # Heart rate cache
        self._last_bpm = None
        self._last_quality = 0.0
    
    def reset(self):
        """Reset the signal buffers."""
        self._green_signal.clear()
        self._timestamps.clear()
        self._last_bpm = None
        self._last_quality = 0.0
    
    def add_frame(self, frame: np.ndarray, bbox: np.ndarray) -> float:
        """
        Add a frame and extract green channel mean from forehead.
        
        Args:
            frame: BGR image
            bbox: Face bounding box [x1, y1, x2, y2]
            
        Returns:
            Green channel mean value
        """
        # Extract forehead region (upper third of face)
        x1, y1, x2, y2 = bbox.astype(int)
        
        face_height = y2 - y1
        face_width = x2 - x1
        
        # Forehead ROI: top 30% of face, center 60% width
        forehead_y1 = y1 + int(face_height * 0.05)
        forehead_y2 = y1 + int(face_height * 0.30)
        forehead_x1 = x1 + int(face_width * 0.2)
        forehead_x2 = x2 - int(face_width * 0.2)
        
        # Ensure valid ROI
        forehead_y1 = max(0, forehead_y1)
        forehead_y2 = min(frame.shape[0], forehead_y2)
        forehead_x1 = max(0, forehead_x1)
        forehead_x2 = min(frame.shape[1], forehead_x2)
        
        if forehead_y2 <= forehead_y1 or forehead_x2 <= forehead_x1:
            return 0.0
        
        # Extract forehead region
        forehead = frame[forehead_y1:forehead_y2, forehead_x1:forehead_x2]
        
        # Cache ROI for visualization
        self._forehead_roi = (forehead_x1, forehead_y1, forehead_x2, forehead_y2)
        
        # Extract green channel mean
        green_mean = np.mean(forehead[:, :, 1])  # Green channel in BGR
        
        # Store in buffer
        self._green_signal.append(green_mean)
        self._timestamps.append(time.time())
        
        return green_mean
    
    def get_signal(self) -> np.ndarray:
        """Get the raw green channel signal."""
        return np.array(self._green_signal)
    
    def get_filtered_signal(self) -> np.ndarray:
        """Get bandpass filtered signal for heart rate range."""
        if len(self._green_signal) < 30:
            return np.array([])
        
        signal_array = np.array(self._green_signal)
        
        # Detrend to remove DC offset
        signal_detrended = signal_array - np.mean(signal_array)
        
        # Bandpass filter for heart rate range (0.7-4 Hz = 42-240 BPM)
        try:
            # Normalize frequencies to Nyquist
            nyq = self.fps / 2
            low = 0.7 / nyq
            high = min(4.0 / nyq, 0.99)  # Ensure < 1
            
            b, a = signal.butter(2, [low, high], btype='band')
            filtered = signal.filtfilt(b, a, signal_detrended)
            
            return filtered
            
        except Exception as e:
            logger.debug(f"Filter error: {e}")
            return signal_detrended
    
    def get_heart_rate(self) -> Tuple[Optional[float], float]:
        """
        Estimate heart rate from the green channel signal.
        
        Returns:
            Tuple of (heart_rate_bpm, signal_quality)
            - heart_rate_bpm: Estimated BPM or None if insufficient data
            - signal_quality: 0-1 confidence in the measurement
        """
        if len(self._green_signal) < 60:  # Need at least 2 seconds of data
            return None, 0.0
        
        try:
            filtered = self.get_filtered_signal()
            if len(filtered) == 0:
                return self._last_bpm, self._last_quality
            
            # Compute FFT for frequency analysis
            n = len(filtered)
            fft = np.abs(np.fft.rfft(filtered))
            freqs = np.fft.rfftfreq(n, 1.0 / self.fps)
            
            # Find peak in heart rate range
            hr_mask = (freqs >= 0.7) & (freqs <= 4.0)
            
            if not np.any(hr_mask):
                return self._last_bpm, self._last_quality
            
            hr_fft = fft[hr_mask]
            hr_freqs = freqs[hr_mask]
            
            # Find dominant frequency
            peak_idx = np.argmax(hr_fft)
            peak_freq = hr_freqs[peak_idx]
            peak_power = hr_fft[peak_idx]
            
            # Convert to BPM
            bpm = peak_freq * 60
            
            # Calculate signal quality based on peak prominence
            total_power = np.sum(hr_fft)
            quality = peak_power / total_power if total_power > 0 else 0
            quality = min(1.0, quality * 3)  # Scale up
            
            # Sanity check
            if 40 <= bpm <= 200:
                self._last_bpm = bpm
                self._last_quality = quality
                return bpm, quality
            else:
                return self._last_bpm, self._last_quality * 0.9
                
        except Exception as e:
            logger.debug(f"Heart rate estimation error: {e}")
            return self._last_bpm, self._last_quality * 0.9
    
    def get_forehead_roi(self) -> Optional[Tuple[int, int, int, int]]:
        """Get the last forehead ROI coordinates."""
        return self._forehead_roi
    
    def draw_roi_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw forehead ROI overlay on frame."""
        if self._forehead_roi is None:
            return frame
        
        frame = frame.copy()
        x1, y1, x2, y2 = self._forehead_roi
        
        # Draw forehead region
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)
        cv2.putText(
            frame, "rPPG ROI",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1
        )
        
        return frame


def draw_liveness_overlay(
    frame: np.ndarray,
    result: LivenessResult,
    show_rppg: bool = True
) -> np.ndarray:
    """
    Draw comprehensive liveness detection overlay.
    
    Args:
        frame: BGR image
        result: LivenessResult from liveness detector
        show_rppg: Whether to show rPPG data
        
    Returns:
        Frame with overlays
    """
    frame = frame.copy()
    h, w = frame.shape[:2]
    
    # State colors
    state_colors = {
        PoseState.IDLE: (128, 128, 128),
        PoseState.CENTER: (255, 255, 0),
        PoseState.LOOK_LEFT: (255, 165, 0),
        PoseState.LOOK_RIGHT: (255, 165, 0),
        PoseState.SUCCESS: (0, 255, 0),
        PoseState.FAILED: (0, 0, 255),
        PoseState.TIMEOUT: (0, 0, 255)
    }
    
    color = state_colors.get(result.state, (255, 255, 255))
    
    # Draw instruction banner
    banner_height = 60
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Instruction text
    cv2.putText(
        frame, result.message,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2
    )
    
    # Progress bar
    if result.state in [PoseState.CENTER, PoseState.LOOK_LEFT, PoseState.LOOK_RIGHT]:
        progress = result.details.get('progress', 0)
        bar_width = int((w - 40) * result.confidence)
        cv2.rectangle(frame, (20, h - 30), (w - 20, h - 10), (50, 50, 50), -1)
        cv2.rectangle(frame, (20, h - 30), (20 + bar_width, h - 10), color, -1)
    
    # rPPG info
    if show_rppg and result.pulse_bpm is not None:
        bpm_text = f"Pulse: {result.pulse_bpm:.0f} BPM"
        quality_text = f"(Q: {result.pulse_quality:.0%})"
        cv2.putText(
            frame, bpm_text,
            (w - 200, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        cv2.putText(
            frame, quality_text,
            (w - 200, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1
        )
    
    # Pose indicator arrows
    if result.state == PoseState.LOOK_LEFT:
        # Draw left arrow
        pts = np.array([[w//2 - 100, h//2], [w//2 - 50, h//2 - 30], [w//2 - 50, h//2 + 30]], np.int32)
        cv2.fillPoly(frame, [pts], color)
    elif result.state == PoseState.LOOK_RIGHT:
        # Draw right arrow
        pts = np.array([[w//2 + 100, h//2], [w//2 + 50, h//2 - 30], [w//2 + 50, h//2 + 30]], np.int32)
        cv2.fillPoly(frame, [pts], color)
    
    return frame


