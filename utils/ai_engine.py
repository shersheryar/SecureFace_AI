"""
SecureFace AI - AI Recognition Engine
=====================================
Implements InsightFace (Buffalo_L model) for high-accuracy ArcFace embeddings
with RetinaFace for robust face detection.

Author: SecureFace AI Research Team
"""

import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
import streamlit as st
from dataclasses import dataclass
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FaceDetection:
    """Data class for face detection results."""
    bbox: np.ndarray          # Bounding box [x1, y1, x2, y2]
    embedding: np.ndarray     # 512-D face embedding vector
    landmark: np.ndarray      # 5-point facial landmarks
    pose: Tuple[float, float, float]  # (pitch, yaw, roll)
    det_score: float          # Detection confidence score
    age: Optional[int] = None
    gender: Optional[str] = None


class FaceRecognitionEngine:
    """
    High-performance face recognition engine using InsightFace.
    
    Uses Buffalo_L model which includes:
    - RetinaFace: For robust face detection
    - ArcFace: For generating 512-D face embeddings
    
    The engine is designed to be cached using Streamlit's cache_resource
    to prevent memory leaks and improve performance.
    """
    
    def __init__(self, model_name: str = 'buffalo_l', ctx_id: int = 0):
        """
        Initialize the face recognition engine.
        
        Args:
            model_name: InsightFace model pack name ('buffalo_l' recommended)
            ctx_id: GPU context ID (-1 for CPU, 0+ for GPU)
        """
        self.model_name = model_name
        self.ctx_id = ctx_id
        self._app = None
        self._initialized = False
        
    def initialize(self) -> bool:
        """
        Lazy initialization of InsightFace model.
        
        Returns:
            bool: True if initialization successful
        """
        if self._initialized:
            return True
            
        try:
            import insightface
            from insightface.app import FaceAnalysis
            
            logger.info(f"Initializing InsightFace with model: {self.model_name}")
            
            # Initialize FaceAnalysis with specified model
            self._app = FaceAnalysis(
                name=self.model_name,
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            
            # Prepare the model with detection size
            self._app.prepare(ctx_id=self.ctx_id, det_size=(640, 640))
            
            self._initialized = True
            logger.info("InsightFace initialized successfully")
            return True
            
        except ImportError as e:
            logger.error(f"InsightFace not installed: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize InsightFace: {e}")
            return False
    
    @property
    def is_initialized(self) -> bool:
        """Check if engine is initialized."""
        return self._initialized
    
    def detect_faces(self, frame: np.ndarray) -> List[FaceDetection]:
        """
        Detect faces in frame and extract embeddings.
        
        Args:
            frame: BGR image as numpy array
            
        Returns:
            List of FaceDetection objects
        """
        if not self._initialized:
            if not self.initialize():
                return []
        
        try:
            # Run face analysis
            faces = self._app.get(frame)
            
            detections = []
            for face in faces:
                # Extract pose angles from face landmarks
                pose = self._estimate_pose(face)
                
                detection = FaceDetection(
                    bbox=face.bbox.astype(np.int32),
                    embedding=face.embedding,
                    landmark=face.landmark_2d_106 if hasattr(face, 'landmark_2d_106') else face.kps,
                    pose=pose,
                    det_score=float(face.det_score),
                    age=int(face.age) if hasattr(face, 'age') else None,
                    gender='Male' if hasattr(face, 'gender') and face.gender == 1 else 'Female' if hasattr(face, 'gender') else None
                )
                detections.append(detection)
            
            return detections
            
        except Exception as e:
            logger.error(f"Face detection error: {e}")
            return []
    
    def _estimate_pose(self, face) -> Tuple[float, float, float]:
        """
        Estimate head pose (pitch, yaw, roll) from InsightFace face object.
        
        Args:
            face: InsightFace face object
            
        Returns:
            Tuple of (pitch, yaw, roll) in degrees
        """
        try:
            # InsightFace provides pose estimation
            if hasattr(face, 'pose'):
                pose = face.pose
                return (float(pose[0]), float(pose[1]), float(pose[2]))
            
            # Fallback: estimate from landmarks
            if hasattr(face, 'kps') and face.kps is not None:
                return self._pose_from_landmarks(face.kps)
            
            return (0.0, 0.0, 0.0)
            
        except Exception:
            return (0.0, 0.0, 0.0)
    
    def _pose_from_landmarks(self, landmarks: np.ndarray) -> Tuple[float, float, float]:
        """
        Estimate pose from 5-point landmarks (fallback method).
        
        Landmarks order: [left_eye, right_eye, nose, left_mouth, right_mouth]
        """
        try:
            left_eye = landmarks[0]
            right_eye = landmarks[1]
            nose = landmarks[2]
            
            # Calculate eye center
            eye_center = (left_eye + right_eye) / 2
            
            # Estimate yaw from nose position relative to eye center
            eye_width = np.linalg.norm(right_eye - left_eye)
            nose_offset = nose[0] - eye_center[0]
            yaw = np.degrees(np.arctan2(nose_offset, eye_width)) * 2
            
            # Estimate pitch from vertical positions
            pitch = np.degrees(np.arctan2(nose[1] - eye_center[1], eye_width)) - 15
            
            # Roll from eye angle
            roll = np.degrees(np.arctan2(
                right_eye[1] - left_eye[1],
                right_eye[0] - left_eye[0]
            ))
            
            return (float(pitch), float(yaw), float(roll))
            
        except Exception:
            return (0.0, 0.0, 0.0)
    
    def get_embedding(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Get face embedding from frame (single face expected).
        
        Args:
            frame: BGR image
            
        Returns:
            512-D embedding vector or None
        """
        detections = self.detect_faces(frame)
        if detections:
            return detections[0].embedding
        return None
    
    def compare_embeddings(
        self, 
        embedding1: np.ndarray, 
        embedding2: np.ndarray,
        metric: str = 'cosine'
    ) -> float:
        """
        Compare two face embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            metric: Similarity metric ('cosine' or 'euclidean')
            
        Returns:
            Similarity score (0-1 for cosine, distance for euclidean)
        """
        if metric == 'cosine':
            # Normalize embeddings
            e1_norm = embedding1 / np.linalg.norm(embedding1)
            e2_norm = embedding2 / np.linalg.norm(embedding2)
            
            # Cosine similarity
            similarity = np.dot(e1_norm, e2_norm)
            return float(similarity)
        
        elif metric == 'euclidean':
            distance = np.linalg.norm(embedding1 - embedding2)
            return float(distance)
        
        else:
            raise ValueError(f"Unknown metric: {metric}")


@st.cache_resource
def get_face_recognition_engine() -> FaceRecognitionEngine:
    """
    Get cached instance of FaceRecognitionEngine.
    
    Uses Streamlit's cache_resource to ensure single instance
    across all sessions, preventing memory leaks.
    """
    engine = FaceRecognitionEngine(model_name='buffalo_l', ctx_id=0)
    engine.initialize()
    return engine


def get_face_embeddings(frame: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray], List[Tuple[float, float, float]]]:
    """
    Convenience function to get face embeddings from a frame.
    
    Args:
        frame: BGR image as numpy array
        
    Returns:
        Tuple of (bboxes, embeddings, poses)
        - bboxes: List of bounding boxes [x1, y1, x2, y2]
        - embeddings: List of 512-D embedding vectors
        - poses: List of (pitch, yaw, roll) tuples
    """
    engine = get_face_recognition_engine()
    detections = engine.detect_faces(frame)
    
    bboxes = [d.bbox for d in detections]
    embeddings = [d.embedding for d in detections]
    poses = [d.pose for d in detections]
    
    return bboxes, embeddings, poses


def draw_face_overlay(
    frame: np.ndarray,
    detection: FaceDetection,
    name: str = "Unknown",
    confidence: float = 0.0,
    status: str = "Scanning",
    status_color: Tuple[int, int, int] = (0, 255, 255)
) -> np.ndarray:
    """
    Draw face detection overlay on frame.
    
    Args:
        frame: BGR image
        detection: FaceDetection object
        name: Recognized name
        confidence: Recognition confidence
        status: Current status text
        status_color: BGR color for status text
        
    Returns:
        Frame with overlays drawn
    """
    frame = frame.copy()
    
    x1, y1, x2, y2 = detection.bbox
    
    # Draw bounding box with gradient effect
    thickness = 2
    
    # Main box color based on confidence
    if confidence > 0.7:
        box_color = (0, 255, 0)  # Green - high confidence
    elif confidence > 0.5:
        box_color = (0, 255, 255)  # Yellow - medium confidence
    else:
        box_color = (0, 165, 255)  # Orange - low confidence
    
    # Draw corner brackets instead of full box for modern look
    corner_length = min(30, (x2 - x1) // 4, (y2 - y1) // 4)
    
    # Top-left corner
    cv2.line(frame, (x1, y1), (x1 + corner_length, y1), box_color, thickness)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_length), box_color, thickness)
    
    # Top-right corner
    cv2.line(frame, (x2, y1), (x2 - corner_length, y1), box_color, thickness)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_length), box_color, thickness)
    
    # Bottom-left corner
    cv2.line(frame, (x1, y2), (x1 + corner_length, y2), box_color, thickness)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_length), box_color, thickness)
    
    # Bottom-right corner
    cv2.line(frame, (x2, y2), (x2 - corner_length, y2), box_color, thickness)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_length), box_color, thickness)
    
    # Draw scanning line effect
    scan_y = y1 + int((y2 - y1) * 0.5)
    cv2.line(frame, (x1, scan_y), (x2, scan_y), box_color, 1)
    
    # Name and confidence label
    label = f"{name} ({confidence:.1%})" if confidence > 0 else name
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, font_thickness
    )
    
    # Draw label background
    label_y = y1 - 10 if y1 > 30 else y2 + 25
    cv2.rectangle(
        frame,
        (x1, label_y - text_height - 5),
        (x1 + text_width + 10, label_y + 5),
        (0, 0, 0),
        -1
    )
    
    # Draw label text
    cv2.putText(
        frame, label,
        (x1 + 5, label_y),
        font, font_scale, box_color, font_thickness
    )
    
    # Draw status below the box
    status_font_scale = 0.7
    cv2.putText(
        frame, status,
        (x1, y2 + 50),
        font, status_font_scale, status_color, 2
    )
    
    # Draw pose indicator
    pitch, yaw, roll = detection.pose
    pose_text = f"Yaw: {yaw:.1f}"
    cv2.putText(
        frame, pose_text,
        (x2 + 10, y1 + 20),
        font, 0.4, (200, 200, 200), 1
    )
    
    return frame


# ============================================
# Global Singleton - Shared Face Engine
# ============================================
# This ensures only ONE instance of the face engine exists
# across the entire application, saving memory.

_global_face_engine = None
_engine_lock = None

def get_shared_face_engine(model_name: str = 'buffalo_l', ctx_id: int = 0) -> Optional[FaceRecognitionEngine]:
    """
    Get the global shared face recognition engine (singleton).
    
    This function ensures only one instance of FaceRecognitionEngine
    exists in the entire application, preventing memory leaks from
    loading the AI model multiple times.
    
    Args:
        model_name: InsightFace model name
        ctx_id: GPU context ID
        
    Returns:
        Shared FaceRecognitionEngine instance or None on failure
    """
    global _global_face_engine, _engine_lock
    import threading
    
    if _engine_lock is None:
        _engine_lock = threading.Lock()
    
    if _global_face_engine is None:
        with _engine_lock:
            if _global_face_engine is None:
                try:
                    logger.info("Creating global shared face engine...")
                    _global_face_engine = FaceRecognitionEngine(model_name=model_name, ctx_id=ctx_id)
                    _global_face_engine.initialize()
                    logger.info("Global face engine ready (singleton)")
                except Exception as e:
                    logger.error(f"Failed to create global face engine: {e}")
                    return None
    
    return _global_face_engine

