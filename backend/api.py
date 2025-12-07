"""FastAPI backend for Open Notebook LAN"""

import os
import shutil
from typing import List, Optional
from pathlib import Path
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger
from sqlalchemy.orm import Session
import json

from backend.config import settings
from backend.models import (
    init_db, get_session, Notebook, Document, 
    DocumentChunk, Chat, ChatMessage
)
from backend.llm_manager import LLMManager
from backend.embeddings import EmbeddingManager, DocumentProcessor
from backend.document_loader import DocumentLoader

# Initialize components
app = FastAPI(title="Open Notebook LAN API", version="0.1.0")
llm_manager = LLMManager()
embedding_manager = EmbeddingManager()
document_loader = DocumentLoader()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize database
init_db()

# Pydantic models
class NotebookCreate(BaseModel):
    name: str
    description: Optional[str] = None

class NotebookResponse(BaseModel):
    id: int
    name: str
    description: Optional[str]
    created_at: datetime
    document_count: int = 0
    chat_count: int = 0

class ChatCreate(BaseModel):
    notebook_id: int
    title: Optional[str] = None

class ChatMessageCreate(BaseModel):
    chat_id: int
    content: str
    use_context: bool = True

class ChatMessageResponse(BaseModel):
    id: int
    role: str
    content: str
    created_at: datetime
    context_used: Optional[List[dict]] = None

class SearchRequest(BaseModel):
    query: str
    notebook_id: Optional[int] = None
    limit: int = 5

class StreamChatRequest(BaseModel):
    content: str
    use_context: bool = True

# Dependency
def get_db():
    db = get_session()
    try:
        yield db
    finally:
        db.close()

# API Endpoints

@app.get("/")
async def root():
    return {"message": "Open Notebook LAN API", "status": "running"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": llm_manager.model is not None,
        "model_name": llm_manager.model_name
    }

# Notebook endpoints
@app.post("/api/notebooks", response_model=NotebookResponse)
async def create_notebook(notebook: NotebookCreate, db: Session = Depends(get_db)):
    """Create a new notebook"""
    db_notebook = Notebook(
        name=notebook.name,
        description=notebook.description
    )
    db.add(db_notebook)
    db.commit()
    db.refresh(db_notebook)
    
    return NotebookResponse(
        id=db_notebook.id,
        name=db_notebook.name,
        description=db_notebook.description,
        created_at=db_notebook.created_at
    )

@app.get("/api/notebooks", response_model=List[NotebookResponse])
async def list_notebooks(db: Session = Depends(get_db)):
    """List all notebooks"""
    notebooks = db.query(Notebook).all()
    result = []
    
    for notebook in notebooks:
        doc_count = db.query(Document).filter(Document.notebook_id == notebook.id).count()
        chat_count = db.query(Chat).filter(Chat.notebook_id == notebook.id).count()
        
        result.append(NotebookResponse(
            id=notebook.id,
            name=notebook.name,
            description=notebook.description,
            created_at=notebook.created_at,
            document_count=doc_count,
            chat_count=chat_count
        ))
    
    return result

@app.delete("/api/notebooks/{notebook_id}")
async def delete_notebook(notebook_id: int, db: Session = Depends(get_db)):
    """Delete a notebook"""
    notebook = db.query(Notebook).filter(Notebook.id == notebook_id).first()
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook not found")
    
    # Remove embeddings for all documents
    documents = db.query(Document).filter(Document.notebook_id == notebook_id).all()
    doc_ids = [doc.id for doc in documents]
    if doc_ids:
        embedding_manager.remove_documents(doc_ids)
    
    # Remove document files from disk
    for document in documents:
        doc_path = Path(document.file_path) if document.file_path else None
        if doc_path and doc_path.exists():
            try:
                doc_path.unlink()
            except Exception as file_error:
                logger.warning(f"Không thể xóa file {doc_path}: {file_error}")
    
    upload_dir = Path("./data/uploads") / str(notebook_id)
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)
    
    db.delete(notebook)
    db.commit()
    
    return {"message": "Notebook deleted"}

# Document endpoints
@app.post("/api/notebooks/{notebook_id}/documents")
async def upload_document(
    notebook_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Upload a document to a notebook"""
    # Check notebook exists
    notebook = db.query(Notebook).filter(Notebook.id == notebook_id).first()
    if not notebook:
        raise HTTPException(status_code=404, detail="Notebook not found")
    
    # Save file
    upload_dir = Path("./data/uploads") / str(notebook_id)
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    original_filename = file.filename or ""
    safe_filename = Path(original_filename).name
    if not safe_filename:
        raise HTTPException(status_code=400, detail="Invalid filename provided")
    if safe_filename != original_filename:
        logger.warning(
            "Sanitized potentially unsafe filename",
            original=original_filename,
            sanitized=safe_filename,
        )
    
    def _next_available_name(directory: Path, filename: str) -> str:
        candidate = filename
        suffix = ''.join(Path(filename).suffixes)
        stem = filename[:-len(suffix)] if suffix else filename
        if not stem:
            stem = "file"
        counter = 1
        while (directory / candidate).exists():
            candidate = f"{stem} ({counter}){suffix}"
            counter += 1
        return candidate

    safe_filename = _next_available_name(upload_dir, safe_filename)
    file_path = upload_dir / safe_filename
    
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # Load document content
    try:
        content = document_loader.load(file_path)
    except Exception as e:
        os.remove(file_path)
        raise HTTPException(status_code=400, detail=f"Failed to load document: {str(e)}")
    
    # Create document record
    document = Document(
        notebook_id=notebook_id,
        filename=safe_filename,
        file_type=safe_filename.split('.')[-1].lower() if '.' in safe_filename else "",
        file_path=str(file_path),
        content=content,
        embedding_status="pending"
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    
    # Process embeddings
    try:
        chunks = DocumentProcessor.chunk_text(content)
        chunk_metadata = []
        
        for i, chunk in enumerate(chunks):
            # Create chunk record
            db_chunk = DocumentChunk(
                document_id=document.id,
                chunk_index=i,
                content=chunk
            )
            db.add(db_chunk)
            
            # Prepare metadata for embedding
            chunk_metadata.append({
                "document_id": document.id,
                "notebook_id": notebook_id,
                "filename": safe_filename,
                "chunk_index": i,
                "content": chunk
            })
        
        # Add to vector database
        embedding_manager.add_documents(chunks, chunk_metadata)
        
        # Update status
        document.embedding_status = "completed"
        db.commit()
        
    except Exception as e:
        logger.error(f"Failed to process embeddings: {e}")
        document.embedding_status = "failed"
        db.commit()
    
    return {
        "id": document.id,
        "filename": document.filename,
        "status": document.embedding_status
    }

@app.get("/api/notebooks/{notebook_id}/documents")
async def list_documents(notebook_id: int, db: Session = Depends(get_db)):
    """List documents in a notebook"""
    documents = db.query(Document).filter(Document.notebook_id == notebook_id).all()
    return [
        {
            "id": doc.id,
            "filename": doc.filename,
            "file_type": doc.file_type,
            "embedding_status": doc.embedding_status,
            "created_at": doc.created_at
        }
        for doc in documents
    ]

@app.delete("/api/notebooks/{notebook_id}/documents/{document_id}")
async def delete_document(
    notebook_id: int,
    document_id: int,
    db: Session = Depends(get_db)
):
    """Delete a document from a notebook"""
    document = (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.notebook_id == notebook_id
        )
        .first()
    )
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    # Remove embeddings for this document
    try:
        embedding_manager.remove_documents([document.id])
    except Exception as e:
        logger.error(f"Failed to remove document embeddings: {e}")

    # Delete file from disk if present
    file_path = Path(document.file_path) if document.file_path else None
    if file_path and file_path.exists():
        try:
            file_path.unlink()
        except Exception as file_error:
            logger.warning(f"Không thể xóa file {file_path}: {file_error}")

    # Remove database entry (chunks cascade automatically)
    db.delete(document)
    db.commit()

    return {"message": "Document deleted", "document_id": document_id}

# Chat endpoints
@app.post("/api/chats", response_model=dict)
async def create_chat(chat: ChatCreate, db: Session = Depends(get_db)):
    """Create a new chat session"""
    db_chat = Chat(
        notebook_id=chat.notebook_id,
        title=chat.title or f"Chat {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )
    db.add(db_chat)
    db.commit()
    db.refresh(db_chat)
    
    return {
        "id": db_chat.id,
        "notebook_id": db_chat.notebook_id,
        "title": db_chat.title,
        "created_at": db_chat.created_at
    }

@app.post("/api/chat/message")
async def send_message(message: ChatMessageCreate, db: Session = Depends(get_db)):
    """Send a message and get AI response"""
    # Get chat
    chat = db.query(Chat).filter(Chat.id == message.chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    # Save user message
    user_msg = ChatMessage(
        chat_id=message.chat_id,
        role="user",
        content=message.content
    )
    db.add(user_msg)
    db.commit()
    
    # Get context if requested
    context_chunks = []
    if message.use_context:
        search_results = embedding_manager.search(message.content, k=5)
        context_chunks = [result[0] for result in search_results]
    
    # Build prompt with context
    system_prompt = "You are a helpful assistant. Answer questions based on the provided context."
    
    if context_chunks:
        context_text = "\n\n".join([chunk["content"] for chunk in context_chunks])
        full_prompt = f"""Context:
{context_text}

Question: {message.content}

Answer based on the context provided above:"""
    else:
        full_prompt = message.content
    
    # Generate response
    try:
        response = llm_manager.generate(full_prompt, system_prompt=system_prompt)
    except Exception as e:
        logger.error(f"Failed to generate response: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate response")
    
    # Save assistant message
    assistant_msg = ChatMessage(
        chat_id=message.chat_id,
        role="assistant",
        content=response,
        context_used=context_chunks if context_chunks else None,
        model_used=llm_manager.model_name
    )
    db.add(assistant_msg)
    db.commit()
    
    return {
        "response": response,
        "context_used": context_chunks
    }

@app.post("/api/chat/stream/{chat_id}")
async def stream_message(
    chat_id: int,
    request: StreamChatRequest,
    db: Session = Depends(get_db)
):
    """Stream chat response"""
    content = request.content
    use_context = request.use_context
    # Get chat
    chat = db.query(Chat).filter(Chat.id == chat_id).first()
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    # Save user message similar to the non-streaming endpoint
    user_msg = ChatMessage(
        chat_id=chat_id,
        role="user",
        content=content
    )
    db.add(user_msg)
    db.commit()
    
    # Get context if requested
    context_chunks = []
    if use_context:
        search_results = embedding_manager.search(content, k=5)
        context_chunks = [result[0] for result in search_results]
    
    # Build prompt
    system_prompt = "You are a helpful assistant. Answer questions based on the provided context."
    
    if context_chunks:
        context_text = "\n\n".join([chunk["content"] for chunk in context_chunks])
        full_prompt = f"""Context:
{context_text}

Question: {content}

Answer based on the context provided above:"""
    else:
        full_prompt = content

    assistant_response = {"text": ""}
    
    def generate():
        try:
            for chunk in llm_manager.stream_generate(full_prompt, system_prompt=system_prompt):
                assistant_response["text"] += chunk
                yield chunk
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            error_message = f"\n\nError: {str(e)}"
            assistant_response["text"] += error_message
            yield error_message
        finally:
            response_text = assistant_response["text"].strip()
            if response_text:
                assistant_msg = ChatMessage(
                    chat_id=chat_id,
                    role="assistant",
                    content=response_text,
                    context_used=context_chunks if context_chunks else None,
                    model_used=llm_manager.model_name
                )
                db.add(assistant_msg)
                try:
                    db.commit()
                except Exception as commit_error:
                    db.rollback()
                    logger.error(f"Failed to save streamed assistant message: {commit_error}")
    
    return StreamingResponse(generate(), media_type="text/plain")

@app.get("/api/chats/{chat_id}/messages")
async def get_chat_messages(chat_id: int, db: Session = Depends(get_db)):
    """Get messages for a chat"""
    messages = db.query(ChatMessage).filter(ChatMessage.chat_id == chat_id).order_by(ChatMessage.created_at).all()
    return [
        ChatMessageResponse(
            id=msg.id,
            role=msg.role,
            content=msg.content,
            created_at=msg.created_at,
            context_used=msg.context_used
        )
        for msg in messages
    ]

# Search endpoint
@app.post("/api/search")
async def search_documents(request: SearchRequest):
    """Search documents using vector similarity"""
    results = embedding_manager.search(request.query, k=request.limit)
    
    # Filter by notebook if specified
    if request.notebook_id:
        results = [
            (meta, score) for meta, score in results 
            if meta.get("notebook_id") == request.notebook_id
        ]
    
    return {
        "query": request.query,
        "results": [
            {
                "content": meta["content"],
                "filename": meta.get("filename"),
                "score": score
            }
            for meta, score in results
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.api_host, port=settings.api_port, reload=True)
