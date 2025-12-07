# 📚 Open Notebook LAN

**Open Notebook LAN** là phiên bản đơn giản, tập trung vào chat với local AI models, được xây dựng hoàn toàn bằng Python. Project này là alternative nhẹ cho Google Notebook LM, chạy 100% offline với các model AI local.

## ✨ Tính năng chính

- 🤖 **Local AI Models**: Hỗ trợ cả .gguf (llama.cpp) và HuggingFace transformers
- 📚 **Multi-Notebook**: Quản lý nhiều dự án nghiên cứu riêng biệt
- 📄 **Document Processing**: Hỗ trợ PDF, DOCX, TXT, Markdown, HTML
- 💬 **Context-Aware Chat**: Chat với AI sử dụng context từ documents
- 🔍 **Vector Search**: Tìm kiếm thông minh với embeddings
- 🔒 **100% Private**: Tất cả dữ liệu và xử lý đều local
- 🐍 **Pure Python**: Backend (FastAPI) và Frontend (Streamlit) đều Python
- ⚡ **Simple & Fast**: Tối ưu cho hiệu suất và dễ sử dụng

## 🚀 Quick Start

### 1. Clone repository

```bash
git clone <your-repo-url>
cd open-notebook-lan
```

### 2. Cài đặt dependencies

```bash
# Tạo virtual environment (khuyến nghị)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Cài đặt dependencies
pip install -r requirements.txt
```

### 3. Download model

Tải một trong các model sau và đặt vào thư mục `models/`:

**Tùy chọn A: GGUF Model (Khuyến nghị cho CPU)**
- [Llama 3.2 3B Instruct](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF) - Nhẹ và nhanh
- [Qwen 2.5 7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) - Cân bằng
- [Phi 3.5 Mini](https://huggingface.co/microsoft/Phi-3.5-mini-instruct-gguf) - Siêu nhẹ

**Tùy chọn B: HuggingFace Model (Cần GPU)**
```bash
# Model sẽ tự động download khi chạy lần đầu
# Hoặc download trước:
python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; \
model = AutoModelForCausalLM.from_pretrained('microsoft/Phi-3.5-mini-instruct'); \
tokenizer = AutoTokenizer.from_pretrained('microsoft/Phi-3.5-mini-instruct')"
```

### 4. Cấu hình

Tạo file `.env` từ template:

```bash
cp .env.example .env
```

Chỉnh sửa `.env`:

```env
# Đường dẫn đến model
MODEL_PATH=./models
DEFAULT_MODEL=llama-3.2-3b-instruct-q4_k_m.gguf

# Hoặc dùng HuggingFace model
# HF_MODEL_NAME=microsoft/Phi-3.5-mini-instruct

# Cấu hình server
API_HOST=127.0.0.1
API_PORT=8000
STREAMLIT_PORT=8501
```

### 5. Chạy ứng dụng

**Terminal 1 - Chạy Backend:**
```bash
python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 - Chạy Frontend:**
```bash
streamlit run app.py --server.port 8501
```

Mở trình duyệt và truy cập: http://localhost:8501

## 📖 Hướng dẫn sử dụng

1. **Tạo Notebook**: Click "Create Notebook" ở sidebar
2. **Upload Documents**: Vào tab Documents, upload PDF/DOCX/TXT files
3. **Chat**: Vào tab Chat để hỏi đáp với AI về nội dung documents
4. **Search**: Tìm kiếm nhanh trong knowledge base

## 🏗️ Kiến trúc

```
open-notebook-lan/
├── backend/           # FastAPI backend
│   ├── api.py        # API endpoints
│   ├── models.py     # Database models (SQLAlchemy)
│   ├── llm_manager.py # Local LLM handling
│   ├── embeddings.py  # Vector embeddings & search
│   └── document_loader.py # Document processing
├── frontend/          # Streamlit frontend
│   └── (future UI components)
├── models/           # Local AI models (.gguf, transformers)
├── data/            # SQLite database & uploads
├── app.py           # Streamlit main app
└── requirements.txt # Python dependencies
```

## 🛠️ Cấu hình nâng cao

### Model Settings

Trong `.env`:

```env
# LLM Parameters
MAX_CONTEXT_LENGTH=4096  # Context window
MAX_NEW_TOKENS=2048      # Max response length
TEMPERATURE=0.7          # Creativity (0.0-1.0)
TOP_P=0.95              # Nucleus sampling
N_THREADS=8             # CPU threads (cho GGUF)
N_GPU_LAYERS=-1         # GPU layers (-1 = auto)

# Embedding & Search
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=500          # Document chunk size
CHUNK_OVERLAP=50        # Overlap between chunks
```

### Hỗ trợ GPU

**Cho GGUF models:**
```bash
# Cài đặt llama-cpp-python với CUDA support
CMAKE_ARGS="-DLLAMA_CUDA=on" pip install llama-cpp-python --force-reinstall
```

**Cho Transformer models:**
```bash
# Cài đặt PyTorch với CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 🐞 Troubleshooting

### Lỗi thường gặp

**1. Model không load được:**
- Kiểm tra đường dẫn trong `.env`
- Đảm bảo file model tồn tại trong thư mục `models/`
- Kiểm tra RAM/VRAM đủ cho model

**2. Out of memory:**
- Dùng model nhỏ hơn hoặc quantized version
- Giảm `MAX_CONTEXT_LENGTH` trong `.env`
- Tăng `N_GPU_LAYERS` để offload lên GPU

**3. Embeddings chậm:**
- Giảm `CHUNK_SIZE` để có chunks nhỏ hơn
- Dùng GPU cho sentence-transformers nếu có

## 📝 API Documentation

Backend API chạy tại: http://localhost:8000/docs (Swagger UI)

### Endpoints chính:

- `POST /api/notebooks` - Tạo notebook
- `GET /api/notebooks` - Liệt kê notebooks
- `POST /api/notebooks/{id}/documents` - Upload document
- `POST /api/chat/message` - Gửi chat message
- `GET /api/chat/stream/{chat_id}` - Stream response
- `POST /api/search` - Tìm kiếm documents

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

MIT License - Tự do sử dụng cho mọi mục đích.

## 🙏 Acknowledgments

- Dựa trên ý tưởng từ [Open Notebook AI](https://github.com/lfnovo/open-notebook)
- Sử dụng [llama.cpp](https://github.com/ggerganov/llama.cpp) cho GGUF models
- [Sentence Transformers](https://www.sbert.net/) cho embeddings
- [Streamlit](https://streamlit.io/) cho giao diện

---

**Made with ❤️ for local AI enthusiasts**
