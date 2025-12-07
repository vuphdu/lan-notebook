"""Database models using SQLAlchemy"""

from datetime import datetime
from typing import Optional, List
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, ForeignKey, JSON, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker, AsyncEngine

from backend.config import settings

Base = declarative_base()
SYNC_ENGINE = create_engine(settings.database_url, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=SYNC_ENGINE)

_ASYNC_ENGINE: Optional[AsyncEngine] = None
_ASYNC_SESSION_FACTORY: Optional[async_sessionmaker] = None
_INITIALIZED = False

class Notebook(Base):
    __tablename__ = "notebooks"
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    documents = relationship("Document", back_populates="notebook", cascade="all, delete-orphan")
    chats = relationship("Chat", back_populates="notebook", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True)
    notebook_id = Column(Integer, ForeignKey("notebooks.id"), nullable=False)
    filename = Column(String(255), nullable=False)
    file_type = Column(String(50))
    file_path = Column(String(500))
    content = Column(Text)
    file_metadata = Column(JSON)
    embedding_status = Column(String(50), default="pending")  # pending, processing, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    notebook = relationship("Notebook", back_populates="documents")
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    chunk_index = Column(Integer)
    content = Column(Text)
    embedding = Column(JSON)  # Store as JSON array for SQLite
    chunk_metadata = Column(JSON)
    
    # Relationships
    document = relationship("Document", back_populates="chunks")


class Chat(Base):
    __tablename__ = "chats"
    
    id = Column(Integer, primary_key=True)
    notebook_id = Column(Integer, ForeignKey("notebooks.id"), nullable=False)
    title = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    notebook = relationship("Notebook", back_populates="chats")
    messages = relationship("ChatMessage", back_populates="chat", cascade="all, delete-orphan")


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    
    id = Column(Integer, primary_key=True)
    chat_id = Column(Integer, ForeignKey("chats.id"), nullable=False)
    role = Column(String(50), nullable=False)  # user, assistant, system
    content = Column(Text)
    context_used = Column(JSON)  # Store which document chunks were used
    model_used = Column(String(255))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    chat = relationship("Chat", back_populates="messages")


# Database setup
def get_engine(async_mode=False):
    """Create database engine"""
    if async_mode:
        # For async operations
        db_url = settings.database_url.replace("sqlite:///", "sqlite+aiosqlite:///")
        global _ASYNC_ENGINE
        if _ASYNC_ENGINE is None:
            _ASYNC_ENGINE = create_async_engine(db_url, echo=False)
        return _ASYNC_ENGINE
    else:
        # For sync operations
        return SYNC_ENGINE


def init_db():
    """Initialize database tables"""
    global _INITIALIZED
    if not _INITIALIZED:
        Base.metadata.create_all(bind=SYNC_ENGINE)
        _INITIALIZED = True
    return SYNC_ENGINE


# Session factories
def get_session():
    """Get sync database session"""
    init_db()
    return SessionLocal()


async def get_async_session():
    """Get async database session"""
    engine = get_engine(async_mode=True)
    global _ASYNC_SESSION_FACTORY
    if _ASYNC_SESSION_FACTORY is None:
        _ASYNC_SESSION_FACTORY = async_sessionmaker(
            engine,
            class_=AsyncSession,
            expire_on_commit=False
        )
    async with _ASYNC_SESSION_FACTORY() as session:
        yield session
