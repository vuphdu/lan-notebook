# Báo cáo Dự án: Open Notebook LAN

## 1. Mục tiêu dự án
- Cung cấp trợ lý nghiên cứu chạy hoàn toàn cục bộ (offline), cho phép người dùng quản lý notebook, tải tài liệu và trò chuyện với mô hình ngôn ngữ.
- Đảm bảo dữ liệu không rời khỏi máy người dùng, hỗ trợ cả mô hình GGUF (llama.cpp) và HuggingFace transformers để linh hoạt theo tài nguyên CPU/GPU.

## 2. Kiến trúc tổng quan

```
open-notebook-lan/
├── backend/
│   ├── api.py             # FastAPI endpoints (notebooks, documents, chat, search)
│   ├── models.py          # ORM models và session management với SQLAlchemy
│   ├── llm_manager.py     # Quản lý nạp và gọi mô hình GGUF/HF, streaming
│   ├── embeddings.py      # Sinh embeddings, quản lý FAISS index & chunking
│   └── document_loader.py # Đọc tài liệu PDF/DOCX/TXT/MD/HTML
├── app.py                 # Frontend Streamlit
├── models/                # Thư mục chứa file mô hình cục bộ (.gguf / transformer cache)
├── data/                  # SQLite DB, vector index, uploads, cache
├── requirements.txt       # Danh sách dependencies Python
└── report.md              # (tài liệu này)
```

**Frontend (Streamlit – `app.py`)**
- Giao diện sidebar quản lý notebook, tab cho Chat / Documents / Search / Info.
- Gọi API bằng `requests`; hỗ trợ streaming phản hồi chat.

**Backend (FastAPI – `backend/api.py`)**
- REST endpoints để tạo/lấy/xóa notebook, upload tài liệu, gửi tin nhắn và tìm kiếm.
- Streaming response cho chat; health check model.
- Tạo chunk, lưu DB, quản lý embeddings, kích hoạt mô hình LLM.

**LLM Layer (`backend/llm_manager.py`)**
- Nạp model mặc định từ `.env`. 
- Hai lớp triển khai: `GGUFModel` sử dụng `llama_cpp`, `TransformerModel` sử dụng `transformers`.
- Hỗ trợ generate và stream_generate.

**Xử lý tài liệu (`backend/document_loader.py`)**
- Hỗ trợ nhiều định dạng: PDF (pypdf), DOCX (python-docx), Markdown, HTML (BeautifulSoup), TXT với fallback encoding.
- Lỗi được log qua Loguru.

**Embeddings & Vector Store (`backend/embeddings.py`)**
- Sử dụng SentenceTransformer (mặc định `all-MiniLM-L6-v2`) để sinh vector.
- Tự động xác định dimension, rebuild FAISS nếu index cũ không khớp.
- Lưu trữ metadata (document_id, notebook_id, filename, chunk text), quản lý clear/remove.
- Chunking: tách câu dựa regex, giữ nguyên dấu câu gốc, overlap theo số ký tự.

**Cơ sở dữ liệu (`backend/models.py`)**
- SQLAlchemy ORM với SQLite.
- Engine và session factory được khởi tạo một lần, tái sử dụng (sync/async).
- Mô hình dữ liệu:
  - Notebook -> Document -> DocumentChunk
  - Notebook -> Chat -> ChatMessage
  - Document lưu trạng thái embedding (pending/completed/failed).

## 3. Luồng hoạt động chính

### 3.1. Tạo Notebook
1. Frontend gửi `POST /api/notebooks`.
2. Backend tạo bản ghi Notebook, trả thông tin để hiển thị.

### 3.2. Upload tài liệu
1. Frontend gửi multipart `POST /api/notebooks/{id}/documents`.
2. Backend sanitize tên file, tự động đổi tên nếu trùng (`name (n).ext`), ghi vào `data/uploads/<notebook_id>/`.
3. Đọc nội dung bằng `DocumentLoader`, lưu Document + DocumentChunks vào DB.
4. Gọi `DocumentProcessor.chunk_text` để tạo chunk với overlap.
5. Sinh embeddings thông qua `EmbeddingManager`, lưu vào FAISS + metadata.
6. Cập nhật trạng thái `embedding_status`.

### 3.3. Chat với AI
1. Frontend gọi `POST /api/chats` để tạo chat; lưu chat ID.
2. Mỗi tin nhắn user gửi, API `POST /api/chat/message` hoặc `/api/chat/stream/{chat_id}`:
   - Lưu message của user.
   - Tìm kiếm 5 chunk liên quan qua FAISS.
   - Xây prompt: system prompt + context + câu hỏi.
   - Gọi `llm_manager.generate()` hoặc `stream_generate()`; trả kết quả, lưu ChatMessage (assistant) cùng context metadata.

### 3.4. Tìm kiếm tài liệu
- Endpoint `POST /api/search`: embed câu hỏi → truy vấn FAISS → trả danh sách nội dung và điểm gần.

### 3.5. Xóa Notebook
1. Gọi `DELETE /api/notebooks/{id}`.
2. Backend gỡ embeddings liên quan.
3. Xóa file tài liệu trong `data/uploads/<notebook_id>` và metadata DB.
4. Xóa bản ghi notebook, chat, document… khỏi DB.

## 4. Cấu hình & vận hành

- Tạo `.env` từ `.env.example`.
- Các biến chính:
  - `MODEL_PATH`, `DEFAULT_MODEL` cho GGUF; `HF_MODEL_NAME` cho transformers.
  - `API_HOST`, `API_PORT`, `STREAMLIT_PORT`.
  - Tham số mô hình (`MAX_CONTEXT_LENGTH`, `MAX_NEW_TOKENS`, `TEMPERATURE`, `TOP_P`, `N_THREADS`, `N_GPU_LAYERS`).
  - Embedding (`EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`).

**Chạy ứng dụng**
```bash
# Backend
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload

# Frontend
streamlit run app.py --server.port 8501
```

**API Swagger:** `http://localhost:8000/docs`

## 5. Các cải tiến đáng chú ý gần đây
- Auto-versioning tên file upload, tránh ghi đè và đồng bộ metadata (`backend/api.py`).
- Xóa file vật lý và thư mục khi notebook bị xóa (`backend/api.py`).
- Chunking dựa regex, giữ dấu câu chuẩn, xử lý overlap theo chiều dài chuỗi (`backend/embeddings.py`).
- Phát hiện kích thước embedding tự động, rebuild FAISS nếu lệch (`backend/embeddings.py`).
- Tối ưu DB session: reuse engine & session factory để tránh lock SQLite (`backend/models.py`).

## 6. Rủi ro & Khuyến nghị
- **Bảo mật**: API chưa có xác thực; nếu triển khai ngoài máy cá nhân cần bổ sung token hoặc lớp bảo vệ (VPN, reverse proxy).
- **Test**: Thiếu test unit/integration; nên bổ sung pytest cho upload, chat, search.
- **Quan sát**: Cần log/metrics chi tiết cho embedding và inference thời gian thực.
- **Giao diện**: Khi auto đổi tên file, chưa hiển thị thông báo cho người dùng; nên bổ sung cảnh báo nhẹ.
- **Tài nguyên**: FAISS IndexFlatL2 sử dụng nhiều RAM nếu dữ liệu lớn; cân nhắc IVF hoặc phân tầng khi mở rộng.

## 7. Roadmap đề xuất
1. Thêm lớp xác thực (simple token) cho backend.
2. Viết test tự động (pytest) cho các luồng chính.
3. Cải thiện UI: preview tài liệu, hiển thị nguồn context rõ ràng, thông báo đổi tên file.
4. Cho phép chọn model embedding và mô hình LLM từ UI.
5. Đóng gói deployment (Docker Compose, hướng dẫn GPU).
6. Bổ sung queue hoặc worker khi xử lý tài liệu lớn để không block API.

## 8. Tài liệu tham khảo nội bộ
- `README.md`: hướng dẫn cài đặt, sử dụng.
- `backend/api.py`: logic chi tiết từng endpoint.
- `backend/embeddings.py`: cơ chế chunking & vector search.
- `backend/llm_manager.py`: hỗ trợ nạp mô hình.
- `.env.example`: cấu hình mặc định.
