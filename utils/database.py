"""
SecureFace AI - Database Integration
====================================
Implements ChromaDB for vector embeddings storage and
SQLite via SQLAlchemy for metadata and access logs.

Author: SecureFace AI Research Team
"""

import os
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging
import json

import streamlit as st
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

# SQLAlchemy Base
Base = declarative_base()


# ============================================
# SQLAlchemy Models
# ============================================

class User(Base):
    """User table for storing registered users."""
    __tablename__ = 'users'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(50), unique=True, nullable=False)
    name = Column(String(100), nullable=False)
    email = Column(String(100), nullable=True)
    department = Column(String(100), nullable=True)
    role = Column(String(50), default='user')
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    embedding_count = Column(Integer, default=1)
    metadata_json = Column(Text, nullable=True)
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'user_id': self.user_id,
            'name': self.name,
            'email': self.email,
            'department': self.department,
            'role': self.role,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'is_active': self.is_active,
            'embedding_count': self.embedding_count
        }


class AccessLog(Base):
    """Access log table for tracking entries/exits."""
    __tablename__ = 'access_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(50), nullable=True)  # Null for unknown faces
    user_name = Column(String(100), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    event_type = Column(String(20), nullable=False)  # 'entry', 'exit', 'denied', 'spoof_attempt'
    confidence = Column(Float, nullable=True)
    liveness_passed = Column(Boolean, default=False)
    pulse_bpm = Column(Float, nullable=True)
    location = Column(String(100), default='Main Entrance')
    details_json = Column(Text, nullable=True)
    
    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'user_id': self.user_id,
            'user_name': self.user_name,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'event_type': self.event_type,
            'confidence': self.confidence,
            'liveness_passed': self.liveness_passed,
            'pulse_bpm': self.pulse_bpm,
            'location': self.location
        }


class LivenessLog(Base):
    """Liveness detection logs for analytics."""
    __tablename__ = 'liveness_logs'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    session_id = Column(String(50), nullable=True)
    challenge_passed = Column(Boolean, nullable=False)
    challenge_duration = Column(Float, nullable=True)  # seconds
    pulse_data_json = Column(Text, nullable=True)  # JSON array of pulse readings
    avg_bpm = Column(Float, nullable=True)
    spoof_indicators = Column(Text, nullable=True)


# ============================================
# Metadata Database (SQLite)
# ============================================

class MetadataDatabase:
    """
    SQLite database for user metadata and access logs.
    
    Uses SQLAlchemy ORM for clean database operations.
    """
    
    def __init__(self, db_path: str = "data/secureface.db"):
        """Initialize the metadata database."""
        self.db_path = db_path
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Create engine and session
        self.engine = create_engine(f'sqlite:///{db_path}', echo=False)
        Base.metadata.create_all(self.engine)
        
        self.SessionLocal = sessionmaker(bind=self.engine)
    
    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()
    
    # ---- User Management ----
    
    def add_user(
        self,
        user_id: str,
        name: str,
        email: Optional[str] = None,
        department: Optional[str] = None,
        role: str = 'user',
        metadata: Optional[dict] = None
    ) -> User:
        """Add a new user to the database."""
        with self.get_session() as session:
            user = User(
                user_id=user_id,
                name=name,
                email=email,
                department=department,
                role=role,
                metadata_json=json.dumps(metadata) if metadata else None
            )
            session.add(user)
            session.commit()
            session.refresh(user)
            logger.info(f"Added user: {name} ({user_id})")
            return user
    
    def get_user(self, user_id: str) -> Optional[User]:
        """Get user by user_id."""
        with self.get_session() as session:
            return session.query(User).filter(User.user_id == user_id).first()
    
    def get_user_by_name(self, name: str) -> Optional[User]:
        """Get user by name."""
        with self.get_session() as session:
            return session.query(User).filter(User.name == name).first()
    
    def get_all_users(self, active_only: bool = True) -> List[User]:
        """Get all users."""
        with self.get_session() as session:
            query = session.query(User)
            if active_only:
                query = query.filter(User.is_active == True)
            return query.all()
    
    def update_user(self, user_id: str, **kwargs) -> bool:
        """Update user fields."""
        with self.get_session() as session:
            user = session.query(User).filter(User.user_id == user_id).first()
            if user:
                for key, value in kwargs.items():
                    if hasattr(user, key):
                        setattr(user, key, value)
                session.commit()
                return True
            return False
    
    def delete_user(self, user_id: str) -> bool:
        """Soft delete a user (set inactive)."""
        return self.update_user(user_id, is_active=False)
    
    def get_total_users(self) -> int:
        """Get total number of active users."""
        with self.get_session() as session:
            return session.query(User).filter(User.is_active == True).count()
    
    # ---- Access Logging ----
    
    def log_access(
        self,
        event_type: str,
        user_id: Optional[str] = None,
        user_name: Optional[str] = None,
        confidence: Optional[float] = None,
        liveness_passed: bool = False,
        pulse_bpm: Optional[float] = None,
        location: str = 'Main Entrance',
        details: Optional[dict] = None
    ) -> AccessLog:
        """Log an access event."""
        with self.get_session() as session:
            log = AccessLog(
                user_id=user_id,
                user_name=user_name,
                event_type=event_type,
                confidence=confidence,
                liveness_passed=liveness_passed,
                pulse_bpm=pulse_bpm,
                location=location,
                details_json=json.dumps(details) if details else None
            )
            session.add(log)
            session.commit()
            session.refresh(log)
            logger.info(f"Logged access: {event_type} - {user_name or 'Unknown'}")
            return log
    
    def get_access_logs(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        event_type: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 100
    ) -> List[AccessLog]:
        """Get access logs with optional filters."""
        with self.get_session() as session:
            query = session.query(AccessLog)
            
            if start_date:
                query = query.filter(AccessLog.timestamp >= start_date)
            if end_date:
                query = query.filter(AccessLog.timestamp <= end_date)
            if event_type:
                query = query.filter(AccessLog.event_type == event_type)
            if user_id:
                query = query.filter(AccessLog.user_id == user_id)
            
            return query.order_by(AccessLog.timestamp.desc()).limit(limit).all()
    
    def get_today_entries(self) -> int:
        """Get count of successful entries today."""
        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        with self.get_session() as session:
            return session.query(AccessLog).filter(
                AccessLog.timestamp >= today_start,
                AccessLog.event_type == 'entry'
            ).count()
    
    def get_spoof_attempts(self, days: int = 7) -> int:
        """Get count of spoof attempts in last N days."""
        start_date = datetime.utcnow() - timedelta(days=days)
        with self.get_session() as session:
            return session.query(AccessLog).filter(
                AccessLog.timestamp >= start_date,
                AccessLog.event_type == 'spoof_attempt'
            ).count()
    
    def get_access_stats(self, days: int = 7) -> Dict[str, Any]:
        """Get access statistics for dashboard."""
        start_date = datetime.utcnow() - timedelta(days=days)
        
        with self.get_session() as session:
            total_entries = session.query(AccessLog).filter(
                AccessLog.timestamp >= start_date,
                AccessLog.event_type == 'entry'
            ).count()
            
            spoof_attempts = session.query(AccessLog).filter(
                AccessLog.timestamp >= start_date,
                AccessLog.event_type == 'spoof_attempt'
            ).count()
            
            denied = session.query(AccessLog).filter(
                AccessLog.timestamp >= start_date,
                AccessLog.event_type == 'denied'
            ).count()
            
            unique_users = session.query(AccessLog.user_id).filter(
                AccessLog.timestamp >= start_date,
                AccessLog.event_type == 'entry',
                AccessLog.user_id.isnot(None)
            ).distinct().count()
            
            return {
                'total_entries': total_entries,
                'spoof_attempts': spoof_attempts,
                'denied': denied,
                'unique_users': unique_users,
                'period_days': days
            }
    
    # ---- Liveness Logging ----
    
    def log_liveness(
        self,
        challenge_passed: bool,
        session_id: Optional[str] = None,
        duration: Optional[float] = None,
        pulse_data: Optional[List[float]] = None,
        avg_bpm: Optional[float] = None,
        spoof_indicators: Optional[List[str]] = None
    ) -> LivenessLog:
        """Log a liveness detection attempt."""
        with self.get_session() as session:
            log = LivenessLog(
                session_id=session_id,
                challenge_passed=challenge_passed,
                challenge_duration=duration,
                pulse_data_json=json.dumps(pulse_data) if pulse_data else None,
                avg_bpm=avg_bpm,
                spoof_indicators=json.dumps(spoof_indicators) if spoof_indicators else None
            )
            session.add(log)
            session.commit()
            return log


# ============================================
# Vector Database (ChromaDB)
# ============================================

class VectorDatabase:
    """
    ChromaDB-based vector database for face embeddings.
    
    Provides efficient cosine similarity search for face recognition.
    """
    
    def __init__(self, persist_directory: str = "data/chromadb"):
        """Initialize ChromaDB vector database."""
        self.persist_directory = persist_directory
        
        # Ensure directory exists
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create face embeddings collection
        self.collection = self.client.get_or_create_collection(
            name="face_embeddings",
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        logger.info(f"VectorDB initialized with {self.collection.count()} embeddings")
    
    def add_embedding(
        self,
        user_id: str,
        embedding: np.ndarray,
        metadata: Optional[dict] = None
    ) -> str:
        """
        Add a face embedding to the database.
        
        Args:
            user_id: Unique user identifier
            embedding: 512-D face embedding vector
            metadata: Optional metadata dict
            
        Returns:
            Embedding ID
        """
        # Generate unique embedding ID
        embedding_id = f"{user_id}_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        
        # Prepare metadata
        meta = metadata or {}
        meta['user_id'] = user_id
        meta['created_at'] = datetime.now().isoformat()
        
        # Normalize embedding
        embedding_normalized = embedding / np.linalg.norm(embedding)
        
        # Add to collection
        self.collection.add(
            ids=[embedding_id],
            embeddings=[embedding_normalized.tolist()],
            metadatas=[meta]
        )
        
        logger.info(f"Added embedding for user: {user_id}")
        return embedding_id
    
    def add_embeddings_batch(
        self,
        user_id: str,
        embeddings: List[np.ndarray],
        metadata: Optional[dict] = None
    ) -> List[str]:
        """Add multiple embeddings for a user."""
        embedding_ids = []
        
        for i, emb in enumerate(embeddings):
            emb_id = f"{user_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}_{i}"
            
            meta = metadata.copy() if metadata else {}
            meta['user_id'] = user_id
            meta['created_at'] = datetime.now().isoformat()
            meta['index'] = i
            
            emb_normalized = emb / np.linalg.norm(emb)
            
            self.collection.add(
                ids=[emb_id],
                embeddings=[emb_normalized.tolist()],
                metadatas=[meta]
            )
            embedding_ids.append(emb_id)
        
        logger.info(f"Added {len(embeddings)} embeddings for user: {user_id}")
        return embedding_ids
    
    def search(
        self,
        embedding: np.ndarray,
        n_results: int = 1,
        threshold: float = 0.5
    ) -> List[Tuple[str, float, dict]]:
        """
        Search for similar faces.
        
        Args:
            embedding: Query embedding vector
            n_results: Number of results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of (user_id, similarity, metadata) tuples
        """
        if self.collection.count() == 0:
            return []
        
        # Normalize query embedding
        embedding_normalized = embedding / np.linalg.norm(embedding)
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[embedding_normalized.tolist()],
            n_results=min(n_results, self.collection.count())
        )
        
        # Process results
        matches = []
        if results['ids'] and results['ids'][0]:
            for i, emb_id in enumerate(results['ids'][0]):
                # ChromaDB returns distance, convert to similarity for cosine
                distance = results['distances'][0][i]
                similarity = 1 - distance  # Cosine distance to similarity
                
                metadata = results['metadatas'][0][i]
                user_id = metadata.get('user_id', 'unknown')
                
                if similarity >= threshold:
                    matches.append((user_id, similarity, metadata))
        
        return matches
    
    def delete_user_embeddings(self, user_id: str) -> int:
        """Delete all embeddings for a user."""
        # Get all embedding IDs for this user
        results = self.collection.get(
            where={"user_id": user_id}
        )
        
        if results['ids']:
            self.collection.delete(ids=results['ids'])
            logger.info(f"Deleted {len(results['ids'])} embeddings for user: {user_id}")
            return len(results['ids'])
        
        return 0
    
    def get_user_embeddings(self, user_id: str) -> List[np.ndarray]:
        """Get all embeddings for a user."""
        results = self.collection.get(
            where={"user_id": user_id},
            include=["embeddings"]
        )
        
        if results['embeddings']:
            return [np.array(emb) for emb in results['embeddings']]
        return []
    
    def count(self) -> int:
        """Get total number of embeddings."""
        return self.collection.count()
    
    def get_all_user_ids(self) -> List[str]:
        """Get all unique user IDs in the database."""
        results = self.collection.get(include=["metadatas"])
        
        user_ids = set()
        if results['metadatas']:
            for meta in results['metadatas']:
                if 'user_id' in meta:
                    user_ids.add(meta['user_id'])
        
        return list(user_ids)


# ============================================
# High-Level Interface Functions
# ============================================

@st.cache_resource
def get_vector_database() -> VectorDatabase:
    """Get cached VectorDatabase instance."""
    return VectorDatabase(persist_directory="data/chromadb")


@st.cache_resource
def get_metadata_database() -> MetadataDatabase:
    """Get cached MetadataDatabase instance."""
    return MetadataDatabase(db_path="data/secureface.db")


def verify_user(
    embedding: np.ndarray,
    threshold: float = 0.6
) -> Tuple[Optional[str], float, Optional[str]]:
    """
    Verify a user by their face embedding.
    
    Performs cosine similarity search in the vector database
    and returns the best match if above threshold.
    
    Args:
        embedding: 512-D face embedding vector
        threshold: Minimum similarity threshold (0-1)
        
    Returns:
        Tuple of (user_id, confidence, name)
        Returns (None, 0.0, None) if no match found
    """
    vector_db = get_vector_database()
    metadata_db = get_metadata_database()
    
    # Search for similar faces
    matches = vector_db.search(embedding, n_results=1, threshold=threshold)
    
    if not matches:
        return None, 0.0, None
    
    user_id, confidence, _ = matches[0]
    
    # Get user name from metadata database
    user = metadata_db.get_user(user_id)
    name = user.name if user else user_id
    
    return user_id, confidence, name


def enroll_user(
    user_id: str,
    name: str,
    embeddings: List[np.ndarray],
    email: Optional[str] = None,
    department: Optional[str] = None
) -> bool:
    """
    Enroll a new user in the system.
    
    Args:
        user_id: Unique user identifier
        name: User's full name
        embeddings: List of face embedding vectors
        email: Optional email address
        department: Optional department
        
    Returns:
        True if enrollment successful
    """
    try:
        vector_db = get_vector_database()
        metadata_db = get_metadata_database()
        
        # Add user to metadata database
        metadata_db.add_user(
            user_id=user_id,
            name=name,
            email=email,
            department=department,
            metadata={'embedding_count': len(embeddings)}
        )
        
        # Add embeddings to vector database
        vector_db.add_embeddings_batch(
            user_id=user_id,
            embeddings=embeddings,
            metadata={'name': name}
        )
        
        logger.info(f"Successfully enrolled user: {name} ({user_id})")
        return True
        
    except Exception as e:
        logger.error(f"Enrollment failed: {e}")
        return False

                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        
