"""Document loader for various file formats"""

import os
from pathlib import Path
from typing import Optional
from loguru import logger

# Import document processing libraries
try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    logger.warning("pypdf not available. PDF loading will not work.")
    PDF_AVAILABLE = False

try:
    from docx import Document as DocxDocument
    DOCX_AVAILABLE = True
except ImportError:
    logger.warning("python-docx not available. DOCX loading will not work.")
    DOCX_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    logger.warning("beautifulsoup4 not available. HTML loading will not work.")
    BS4_AVAILABLE = False

import markdown


class DocumentLoader:
    """Load various document formats"""
    
    def load(self, file_path: Path) -> str:
        """Load a document and return its text content"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        
        # Route to appropriate loader
        if extension == '.pdf':
            return self.load_pdf(file_path)
        elif extension in ['.docx', '.doc']:
            return self.load_docx(file_path)
        elif extension == '.txt':
            return self.load_text(file_path)
        elif extension == '.md':
            return self.load_markdown(file_path)
        elif extension in ['.html', '.htm']:
            return self.load_html(file_path)
        else:
            # Try to load as text
            return self.load_text(file_path)
    
    def load_pdf(self, file_path: Path) -> str:
        """Load PDF file"""
        if not PDF_AVAILABLE:
            raise ImportError("pypdf is not installed")
        
        try:
            reader = PdfReader(file_path)
            text_parts = []
            
            for page_num, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if text:
                    text_parts.append(f"Page {page_num}:\n{text}")
            
            return "\n\n".join(text_parts)
        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {e}")
            raise
    
    def load_docx(self, file_path: Path) -> str:
        """Load DOCX file"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx is not installed")
        
        try:
            doc = DocxDocument(file_path)
            paragraphs = []
            
            for para in doc.paragraphs:
                if para.text.strip():
                    paragraphs.append(para.text)
            
            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        paragraphs.append(" | ".join(row_text))
            
            return "\n\n".join(paragraphs)
        except Exception as e:
            logger.error(f"Failed to load DOCX {file_path}: {e}")
            raise
    
    def load_text(self, file_path: Path) -> str:
        """Load plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def load_markdown(self, file_path: Path) -> str:
        """Load Markdown file and convert to plain text"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                md_content = f.read()
            
            # Convert to HTML then extract text
            html = markdown.markdown(md_content)
            
            if BS4_AVAILABLE:
                soup = BeautifulSoup(html, 'html.parser')
                return soup.get_text()
            else:
                # Simple removal of HTML tags
                import re
                text = re.sub('<[^<]+?>', '', html)
                return text
        except Exception as e:
            logger.error(f"Failed to load Markdown {file_path}: {e}")
            raise
    
    def load_html(self, file_path: Path) -> str:
        """Load HTML file and extract text"""
        if not BS4_AVAILABLE:
            raise ImportError("beautifulsoup4 is not installed")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Get text
            text = soup.get_text()
            
            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = '\n'.join(chunk for chunk in chunks if chunk)
            
            return text
        except Exception as e:
            logger.error(f"Failed to load HTML {file_path}: {e}")
            raise
