"""Streamlit frontend for Open Notebook LAN"""

import streamlit as st
import requests
from typing import Optional, List, Dict
import os
from pathlib import Path
import time
from datetime import datetime

# Configure page
st.set_page_config(
    page_title="Open Notebook LAN",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration
API_BASE = os.getenv("API_URL", "http://localhost:8000")

# Initialize session state
if "current_notebook" not in st.session_state:
    st.session_state.current_notebook = None
if "current_chat" not in st.session_state:
    st.session_state.current_chat = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# Helper functions
def api_call(method: str, endpoint: str, **kwargs):
    """Make API call"""
    url = f"{API_BASE}{endpoint}"
    try:
        response = requests.request(method, url, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None

def create_notebook(name: str, description: str = None):
    """Create a new notebook"""
    return api_call("POST", "/api/notebooks", json={"name": name, "description": description})

def get_notebooks():
    """Get all notebooks"""
    return api_call("GET", "/api/notebooks")

def delete_notebook(notebook_id: int):
    """Delete a notebook"""
    return api_call("DELETE", f"/api/notebooks/{notebook_id}")

def upload_document(notebook_id: int, file):
    """Upload a document"""
    files = {"file": (file.name, file, file.type)}
    return api_call("POST", f"/api/notebooks/{notebook_id}/documents", files=files)

def delete_document(notebook_id: int, document_id: int):
    """Delete a document"""
    return api_call("DELETE", f"/api/notebooks/{notebook_id}/documents/{document_id}")

def get_documents(notebook_id: int):
    """Get documents in a notebook"""
    return api_call("GET", f"/api/notebooks/{notebook_id}/documents")

def create_chat(notebook_id: int, title: str = None):
    """Create a new chat"""
    return api_call("POST", "/api/chats", json={"notebook_id": notebook_id, "title": title})

def stream_chat_completion(chat_id: int, content: str, use_context: bool = True):
    """Stream chat response from the API"""
    url = f"{API_BASE}/api/chat/stream/{chat_id}"
    payload = {"content": content, "use_context": use_context}
    with requests.post(
        url,
        json=payload,
        stream=True,
        timeout=None
    ) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1024, decode_unicode=True):
            if chunk:
                yield chunk

def get_chat_messages(chat_id: int):
    """Get chat messages"""
    return api_call("GET", f"/api/chats/{chat_id}/messages")

def search_documents(query: str, notebook_id: Optional[int] = None, limit: int = 5):
    """Search documents"""
    payload = {"query": query, "limit": limit}
    if notebook_id:
        payload["notebook_id"] = notebook_id
    return api_call("POST", "/api/search", json=payload)

# Sidebar
with st.sidebar:
    st.title("📚 Open Notebook LAN")
    st.caption("Local AI Research Assistant")
    
    # Check API health
    health = api_call("GET", "/health")
    if health:
        if health.get("model_loaded"):
            st.success(f"✅ Model: {health.get('model_name', 'Unknown')}")
        else:
            st.warning("⚠️ No model loaded")
    else:
        st.error("❌ API not available")
    
    st.divider()
    
    # Notebook management
    st.subheader("📓 Notebooks")
    
    # Create new notebook
    with st.expander("➕ Create Notebook"):
        new_name = st.text_input("Name", key="new_notebook_name")
        new_desc = st.text_area("Description", key="new_notebook_desc")
        if st.button("Create", key="create_notebook"):
            if new_name:
                result = create_notebook(new_name, new_desc)
                if result:
                    st.success("Notebook created!")
                    st.rerun()
    
    # List notebooks
    notebooks = get_notebooks()
    if notebooks and st.session_state.current_notebook:
        refreshed = next(
            (nb for nb in notebooks if nb["id"] == st.session_state.current_notebook.get("id")),
            None
        )
        if refreshed:
            st.session_state.current_notebook = refreshed
        else:
            st.session_state.current_notebook = None
    if notebooks:
        for notebook in notebooks:
            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button(
                    f"📗 {notebook['name']}",
                    key=f"notebook_{notebook['id']}",
                    use_container_width=True
                ):
                    st.session_state.current_notebook = notebook
                    st.session_state.current_chat = None
                    st.session_state.messages = []
            with col2:
                if st.button("🗑️", key=f"delete_{notebook['id']}"):
                    delete_notebook(notebook['id'])
                    if st.session_state.current_notebook and st.session_state.current_notebook['id'] == notebook['id']:
                        st.session_state.current_notebook = None
                    st.rerun()
            
            st.caption(f"📄 {notebook.get('document_count', 0)} docs | 💬 {notebook.get('chat_count', 0)} chats")
    else:
        st.info("No notebooks yet. Create one to get started!")

# Main content
if st.session_state.current_notebook:
    notebook = st.session_state.current_notebook
    
    # Header
    st.title(f"📗 {notebook['name']}")
    if notebook.get('description'):
        st.caption(notebook['description'])
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "📄 Documents", "🔍 Search", "ℹ️ Info"])
    
    with tab1:
        # Chat interface
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.subheader("💬 Chat")
        
        with col2:
            if st.button("➕ New Chat", use_container_width=True):
                chat = create_chat(notebook['id'])
                if chat:
                    st.session_state.current_chat = chat
                    st.session_state.messages = []
                    st.rerun()
        
        # Create or get chat
        if not st.session_state.current_chat:
            chat = create_chat(notebook['id'])
            if chat:
                st.session_state.current_chat = chat
        
        if st.session_state.current_chat:
            # Load existing messages if empty
            if not st.session_state.messages:
                messages = get_chat_messages(st.session_state.current_chat['id'])
                if messages:
                    st.session_state.messages = [
                        {
                            "role": msg["role"],
                            "content": msg["content"],
                            "context": msg.get("context_used")
                        }
                        for msg in messages
                    ]
            
            # Display messages
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if message["role"] == "assistant" and message.get("context"):
                        with st.expander("📎 Sources used"):
                            for ctx in message["context"]:
                                st.caption(f"📄 {ctx.get('filename', 'Unknown')}")
                                st.text(ctx.get("content", "")[:200] + "...")
            
            # Chat input
            if prompt := st.chat_input("Ask a question..."):
                # Add user message
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                
                # Get response
                with st.chat_message("assistant"):
                    message_placeholder = st.empty()
                    streamed_text = ""
                    assistant_context = None
                    assistant_text = ""
                    try:
                        for chunk in stream_chat_completion(
                            st.session_state.current_chat['id'],
                            prompt,
                            use_context=True
                        ):
                            streamed_text += chunk
                            message_placeholder.markdown(streamed_text)
                    except requests.exceptions.RequestException as e:
                        error_note = f"Streaming error: {str(e)}"
                        fallback_message = "Sorry, I couldn't generate a response due to a streaming error."
                        message_placeholder.markdown(f"⚠️ {fallback_message}")
                        st.error(error_note)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": fallback_message,
                                "context": None
                            }
                        )
                    else:
                        # Refresh messages from API so history and context stay in sync
                        latest_messages = get_chat_messages(st.session_state.current_chat['id'])
                        if latest_messages:
                            st.session_state.messages = [
                                {
                                    "role": msg["role"],
                                    "content": msg["content"],
                                    "context": msg.get("context_used")
                                }
                                for msg in latest_messages
                            ]
                            # Find the latest assistant reply for display/context
                            assistant_entry = next(
                                (msg for msg in reversed(latest_messages) if msg["role"] == "assistant"),
                                None
                            )
                            if assistant_entry:
                                assistant_text = assistant_entry["content"]
                                assistant_context = assistant_entry.get("context_used")
                            else:
                                assistant_text = streamed_text.strip() or "Sorry, I couldn't generate a response."
                        else:
                            assistant_text = streamed_text.strip() or "Sorry, I couldn't generate a response."
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": assistant_text,
                                    "context": None
                                }
                            )
                        message_placeholder.markdown(assistant_text)
                        if assistant_context:
                            with st.expander("📎 Sources used"):
                                for ctx in assistant_context:
                                    st.caption(f"📄 {ctx.get('filename', 'Unknown')}")
                                    st.text(ctx.get("content", "")[:200] + "...")
    
    with tab2:
        # Document management
        st.subheader("📄 Documents")
        
        # Upload document
        uploaded_file = st.file_uploader(
            "Upload a document",
            type=["pdf", "docx", "txt", "md", "html"],
            key="doc_upload"
        )
        
        if uploaded_file:
            if st.button("📤 Upload"):
                with st.spinner("Processing document..."):
                    result = upload_document(notebook['id'], uploaded_file)
                    if result:
                        if result.get("status") == "completed":
                            st.success(f"✅ Document uploaded: {result['filename']}")
                        else:
                            st.warning(f"⚠️ Document uploaded but embedding failed: {result['filename']}")
                        st.rerun()
        
        # List documents
        documents = get_documents(notebook['id'])
        if documents:
            st.divider()
            for doc in documents:
                col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
                with col1:
                    st.text(f"📄 {doc['filename']}")
                with col2:
                    status = doc.get('embedding_status', 'unknown')
                    if status == 'completed':
                        st.success("✅ Ready")
                    elif status == 'pending':
                        st.warning("⏳ Processing")
                    else:
                        st.error("❌ Failed")
                with col3:
                    st.caption(doc.get('file_type', '').upper())
                with col4:
                    if st.button("🗑️", key=f"delete_doc_{doc['id']}"):
                        result = delete_document(notebook['id'], doc['id'])
                        if result:
                            # Refresh notebook stats for current session
                            latest = get_notebooks() or []
                            updated = next((nb for nb in latest if nb["id"] == notebook["id"]), None)
                            if updated:
                                st.session_state.current_notebook = updated
                            st.success("Document deleted")
                            st.rerun()
        else:
            st.info("No documents uploaded yet.")
    
    with tab3:
        # Search interface
        st.subheader("🔍 Search")
        
        search_query = st.text_input("Search query", key="search_input")
        search_limit = st.slider("Number of results", 1, 20, 5)
        
        if st.button("🔍 Search", disabled=not search_query):
            with st.spinner("Searching..."):
                results = search_documents(search_query, notebook['id'], search_limit)
                
                if results and results.get("results"):
                    st.success(f"Found {len(results['results'])} results")
                    
                    for i, result in enumerate(results["results"], 1):
                        distance = float(result.get("score", 0.0))
                        with st.expander(f"Result {i} - {result.get('filename', 'Unknown')} (Distance: {distance:.2f})"):
                            st.caption("Khoảng cách càng nhỏ thì văn bản càng giống nhau.")
                            st.text(result.get("content", ""))
                else:
                    st.info("No results found.")
    
    with tab4:
        # Notebook info
        st.subheader("ℹ️ Notebook Information")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Documents", notebook.get('document_count', 0))
            st.metric("Created", notebook.get('created_at', 'Unknown')[:10])
        with col2:
            st.metric("Chats", notebook.get('chat_count', 0))
            st.metric("ID", notebook['id'])
        
        if notebook.get('description'):
            st.divider()
            st.text_area("Description", notebook['description'], disabled=True)

else:
    # Welcome screen
    st.title("🎯 Welcome to Open Notebook LAN")
    st.markdown("""
    ### Your Local AI Research Assistant
    
    Open Notebook LAN helps you:
    - 📚 **Organize research** in notebooks
    - 📄 **Process documents** locally
    - 💬 **Chat with AI** using your documents as context
    - 🔍 **Search** through your knowledge base
    - 🔒 **Keep everything private** on your machine
    
    **Get started:**
    1. Create a notebook in the sidebar
    2. Upload documents
    3. Start chatting with your AI assistant!
    
    ---
    
    *All processing happens locally using your own models. No data leaves your machine.*
    """)
    
    # System info
    with st.expander("⚙️ System Information"):
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**API URL:** {API_BASE}")
        with col2:
            health = api_call("GET", "/health")
            if health:
                st.success(f"**Model:** {health.get('model_name', 'Not loaded')}")

if __name__ == "__main__":
    # This will be run when the script is executed directly
    pass
