"""Local LLM Manager for handling .gguf and transformer models"""

import os
import json
from typing import Optional, List, Dict, Any, Generator
from pathlib import Path
from loguru import logger
from abc import ABC, abstractmethod

# Import model libraries
try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    logger.warning("llama-cpp-python not available. GGUF models will not work.")
    LLAMA_CPP_AVAILABLE = False

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    logger.warning("transformers not available. HuggingFace models will not work.")
    TRANSFORMERS_AVAILABLE = False

from backend.config import settings


class BaseLLM(ABC):
    """Base class for LLM implementations"""
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from prompt"""
        pass
    
    @abstractmethod
    def stream_generate(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        """Stream generate text from prompt"""
        pass


class GGUFModel(BaseLLM):
    """Handler for GGUF models using llama-cpp-python"""
    
    def __init__(self, model_path: Path):
        if not LLAMA_CPP_AVAILABLE:
            raise ImportError("llama-cpp-python is not installed")
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        logger.info(f"Loading GGUF model from {model_path}")
        
        self.llm = Llama(
            model_path=str(model_path),
            n_ctx=settings.max_context_length,
            n_threads=settings.n_threads,
            n_gpu_layers=settings.n_gpu_layers,
            verbose=False
        )

        gpu_layers = getattr(self.llm, "n_gpu_layers", settings.n_gpu_layers)
        if isinstance(gpu_layers, (list, tuple)):
            gpu_layers = gpu_layers[0]
        using_gpu = isinstance(gpu_layers, int) and gpu_layers != 0
        logger.info(f"GGUF compute backend: {'GPU' if using_gpu else 'CPU'} (n_gpu_layers={gpu_layers})")
        
        logger.success(f"GGUF model loaded successfully")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from prompt"""
        response = self.llm(
            prompt,
            max_tokens=kwargs.get('max_tokens', settings.max_new_tokens),
            temperature=kwargs.get('temperature', settings.temperature),
            top_p=kwargs.get('top_p', settings.top_p),
            top_k=kwargs.get('top_k', settings.top_k),
            stop=kwargs.get('stop', None),
            echo=False
        )
        return response['choices'][0]['text']
    
    def stream_generate(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        """Stream generate text from prompt"""
        stream = self.llm(
            prompt,
            max_tokens=kwargs.get('max_tokens', settings.max_new_tokens),
            temperature=kwargs.get('temperature', settings.temperature),
            top_p=kwargs.get('top_p', settings.top_p),
            top_k=kwargs.get('top_k', settings.top_k),
            stop=kwargs.get('stop', None),
            echo=False,
            stream=True
        )
        
        for output in stream:
            yield output['choices'][0]['text']


class TransformerModel(BaseLLM):
    """Handler for HuggingFace transformer models"""
    
    def __init__(self, model_name_or_path: str):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers is not installed")
        
        logger.info(f"Loading transformer model from {model_name_or_path}")
        
        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        logger.info(f"Transformer compute backend: {'GPU' if self.device == 'cuda' else 'CPU'}")
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            low_cpu_mem_usage=True
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        logger.success(f"Transformer model loaded successfully")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text from prompt"""
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=settings.max_context_length)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=kwargs.get('max_tokens', settings.max_new_tokens),
                temperature=kwargs.get('temperature', settings.temperature),
                top_p=kwargs.get('top_p', settings.top_p),
                top_k=kwargs.get('top_k', settings.top_k),
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return response
    
    def stream_generate(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        """Stream generate text from prompt"""
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=settings.max_context_length)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Use TextStreamer for streaming
        from transformers import TextIteratorStreamer
        from threading import Thread
        
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            **inputs,
            max_new_tokens=kwargs.get('max_tokens', settings.max_new_tokens),
            temperature=kwargs.get('temperature', settings.temperature),
            top_p=kwargs.get('top_p', settings.top_p),
            top_k=kwargs.get('top_k', settings.top_k),
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            streamer=streamer
        )
        
        # Run generation in a separate thread
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        # Yield generated text
        for text in streamer:
            yield text
        
        thread.join()


class LLMManager:
    """Manager for loading and using local LLM models"""
    
    def __init__(self):
        self.model: Optional[BaseLLM] = None
        self.model_name: Optional[str] = None
        self.load_default_model()
    
    def load_default_model(self):
        """Load the default model specified in settings"""
        try:
            if settings.default_model.endswith('.gguf'):
                model_path = settings.get_model_path()
                self.load_gguf_model(model_path)
                self.model_name = settings.default_model
            elif settings.hf_model_name:
                model_path = settings.hf_model_path or settings.hf_model_name
                self.load_transformer_model(str(model_path))
                self.model_name = settings.hf_model_name
            else:
                logger.warning("No default model configured")
        except Exception as e:
            logger.error(f"Failed to load default model: {e}")
    
    def load_gguf_model(self, model_path: Path):
        """Load a GGUF model"""
        self.model = GGUFModel(model_path)
        self.model_name = model_path.name
        logger.info(f"Loaded GGUF model: {self.model_name}")
    
    def load_transformer_model(self, model_name_or_path: str):
        """Load a transformer model"""
        self.model = TransformerModel(model_name_or_path)
        self.model_name = model_name_or_path
        logger.info(f"Loaded transformer model: {self.model_name}")
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """Generate text from prompt"""
        if not self.model:
            raise ValueError("No model loaded")
        
        # Format prompt with system prompt if provided
        if system_prompt:
            full_prompt = self._format_prompt(prompt, system_prompt)
        else:
            full_prompt = prompt
        
        return self.model.generate(full_prompt, **kwargs)
    
    def stream_generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> Generator[str, None, None]:
        """Stream generate text from prompt"""
        if not self.model:
            raise ValueError("No model loaded")
        
        # Format prompt with system prompt if provided
        if system_prompt:
            full_prompt = self._format_prompt(prompt, system_prompt)
        else:
            full_prompt = prompt
        
        for chunk in self.model.stream_generate(full_prompt, **kwargs):
            yield chunk
    
    def _format_prompt(self, user_prompt: str, system_prompt: str) -> str:
        """Format prompt with system instructions"""
        # Simple format - can be customized based on model requirements
        return f"""System: {system_prompt}

User: {user_prompt}
Assistant: """
