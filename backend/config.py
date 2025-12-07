"""Configuration management for Open Notebook LAN"""

import os
from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings(BaseSettings):
    """Application settings"""
    
    # Model Configuration
    model_path: Path = Field(default=Path("./models"), description="Path to model directory")
    default_model: str = Field(default="llama-3.2-3b-instruct-q4_k_m.gguf", description="Default model name")
    hf_model_name: Optional[str] = Field(default=None, description="HuggingFace model name")
    hf_model_path: Optional[Path] = Field(default=None, description="HuggingFace model local path")
    
    # Embedding Configuration
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_dim: int = Field(default=384)
    
    # Server Configuration
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)
    streamlit_port: int = Field(default=8501)
    
    # Database Configuration
    database_url: str = Field(default="sqlite:///./data/notebook.db")
    vector_db_path: Path = Field(default=Path("./data/vector_db"))
    
    # Model Parameters
    max_context_length: int = Field(default=4096)
    max_new_tokens: int = Field(default=2048)
    temperature: float = Field(default=0.7)
    top_p: float = Field(default=0.95)
    top_k: int = Field(default=40)
    n_threads: int = Field(default=8)
    n_gpu_layers: int = Field(default=-1)  # -1 for auto
    
    # Chat Configuration
    max_history_length: int = Field(default=10)
    chunk_size: int = Field(default=500)
    chunk_overlap: int = Field(default=50)
    
    class Config:
        env_file = ".env"
        case_sensitive = False

    def get_model_path(self) -> Path:
        """Get full path to the model file"""
        if self.default_model.endswith('.gguf'):
            return self.model_path / self.default_model
        return self.model_path
    
    def ensure_directories(self):
        """Ensure all required directories exist"""
        self.model_path.mkdir(parents=True, exist_ok=True)
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        Path("./data").mkdir(parents=True, exist_ok=True)
        Path("./data/uploads").mkdir(parents=True, exist_ok=True)

# Global settings instance
settings = Settings()
settings.ensure_directories()
