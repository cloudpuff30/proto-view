import re
from typing import List, Dict, Any
import tiktoken
from config import CHUNK_SIZE, CHUNK_OVERLAP


class DocumentProcessor:
    """Handles markdown document processing and text chunking."""
    
    def __init__(self):
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    def extract_text_from_markdown(self, markdown_content: str) -> str:
        """Extract plain text from markdown content."""
        # Remove markdown formatting
        text = re.sub(r'#{1,6}\s+', '', markdown_content)  # Headers
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*(.*?)\*', r'\1', text)  # Italic
        text = re.sub(r'`(.*?)`', r'\1', text)  # Code
        text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)  # Links
        text = re.sub(r'!\[.*?\]\(.*?\)', '', text)  # Images
        
        return text.strip()
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text))
    
    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current_chunk = ""
        chunk_id = 0
        
        for sentence in sentences:
            # Check if adding this sentence would exceed chunk size
            test_chunk = current_chunk + " " + sentence if current_chunk else sentence
            
            if self.count_tokens(test_chunk) <= CHUNK_SIZE:
                current_chunk = test_chunk
            else:
                # Save current chunk if it has content
                if current_chunk.strip():
                    chunks.append({
                        "id": chunk_id,
                        "text": current_chunk.strip(),
                        "token_count": self.count_tokens(current_chunk)
                    })
                    chunk_id += 1
                
                # Start new chunk with current sentence
                current_chunk = sentence
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append({
                "id": chunk_id,
                "text": current_chunk.strip(),
                "token_count": self.count_tokens(current_chunk)
            })
        
        return chunks
    
    def process_document(self, markdown_content: str) -> List[Dict[str, Any]]:
        """Process markdown document and return text chunks.
        
        Args:
            markdown_content: Markdown content string
        
        Returns:
            List of text chunks with metadata
        """
        # Extract text from markdown
        text = self.extract_text_from_markdown(markdown_content)
        
        # Create chunks
        chunks = self.chunk_text(text)
        
        # Add document metadata to each chunk
        for chunk in chunks:
            chunk.update({
                "document_format": "markdown",
                "source": "protocol_document"
            })
        
        return chunks
