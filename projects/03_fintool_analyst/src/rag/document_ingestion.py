# src/rag/document_ingestion.py
import os
import json
import pdfplumber
import docx
from typing import List, Dict, Any, Optional
from datetime import datetime
import hashlib
import re
from pathlib import Path


class DocumentIngestor:
    """Ingest various document formats for RAG"""

    SUPPORTED_EXTENSIONS = {
        ".pdf": "pdf",
        ".txt": "text",
        ".csv": "csv",
        ".json": "json",
        ".docx": "docx",
        ".md": "markdown",
    }

    def __init__(self, vector_memory):
        self.vector_memory = vector_memory

    async def ingest_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> Dict[str, Any]:
        """Ingest a document"""

        file_ext = os.path.splitext(file_path)[1].lower()

        if file_ext not in self.SUPPORTED_EXTENSIONS:
            return {"error": f"Unsupported file type: {file_ext}"}

        try:
            # Read document based on type
            if file_ext == ".pdf":
                content = await self._read_pdf(file_path)
            elif file_ext == ".docx":
                content = await self._read_docx(file_path)
            elif file_ext == ".json":
                content = await self._read_json(file_path)
            elif file_ext == ".csv":
                content = await self._read_csv(file_path)
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

            # Generate document ID
            doc_id = self._generate_document_id(file_path, content)

            # Chunk document
            chunks = self._chunk_document(content, chunk_size, chunk_overlap)

            # Prepare metadata
            doc_metadata = {
                "source": file_path,
                "file_type": self.SUPPORTED_EXTENSIONS[file_ext],
                "file_size": os.path.getsize(file_path),
                "ingestion_date": datetime.now().isoformat(),
                "chunk_count": len(chunks),
                **(metadata or {}),
            }

            # Store in vector memory
            result = await self.vector_memory.store_document(
                document_id=doc_id,
                content=content,
                metadata=doc_metadata,
                chunks=chunks,
            )

            return {
                "document_id": doc_id,
                "file_path": file_path,
                "content_length": len(content),
                "chunks_created": len(chunks),
                "storage_result": result,
                "metadata": doc_metadata,
            }

        except Exception as e:
            return {"error": f"Failed to ingest document: {str(e)}"}

    async def ingest_directory(
        self,
        directory_path: str,
        file_pattern: str = "*",
        recursive: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        """Ingest all documents in a directory"""

        results = []
        errors = []

        path = Path(directory_path)

        # Find files
        if recursive:
            files = list(path.rglob(file_pattern))
        else:
            files = list(path.glob(file_pattern))

        # Filter by supported extensions
        files = [f for f in files if f.suffix.lower() in self.SUPPORTED_EXTENSIONS]

        print(f"Found {len(files)} files to ingest")

        # Process files
        for file_path in files:
            print(f"  Ingesting: {file_path.name}")

            result = await self.ingest_document(str(file_path), **kwargs)

            if "error" in result:
                errors.append({"file": str(file_path), "error": result["error"]})
            else:
                results.append(result)

        return {
            "total_files": len(files),
            "successful": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors,
        }

    async def _read_pdf(self, file_path: str) -> str:
        """Read PDF file"""
        content = []
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    content.append(text)
        return "\n".join(content)

    async def _read_docx(self, file_path: str) -> str:
        """Read DOCX file"""
        doc = docx.Document(file_path)
        content = []
        for para in doc.paragraphs:
            if para.text.strip():
                content.append(para.text)
        return "\n".join(content)

    async def _read_json(self, file_path: str) -> str:
        """Read JSON file and convert to text"""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Convert JSON to readable text
        if isinstance(data, dict):
            return self._dict_to_text(data)
        elif isinstance(data, list):
            return "\n".join(str(item) for item in data)
        else:
            return str(data)

    async def _read_csv(self, file_path: str) -> str:
        """Read CSV file and convert to text"""
        import pandas as pd

        df = pd.read_csv(file_path)

        # Convert to text representation
        text_parts = []

        # Add header
        text_parts.append(", ".join(df.columns))

        # Add sample rows
        for _, row in df.head(20).iterrows():
            text_parts.append(", ".join(str(val) for val in row))

        if len(df) > 20:
            text_parts.append(f"... and {len(df) - 20} more rows")

        return "\n".join(text_parts)

    def _dict_to_text(self, data: Dict[str, Any], indent: int = 0) -> str:
        """Convert dictionary to readable text"""
        lines = []
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append(f"{'  ' * indent}{key}:")
                lines.append(self._dict_to_text(value, indent + 1))
            elif isinstance(value, list):
                lines.append(f"{'  ' * indent}{key}:")
                for item in value[:10]:  # Limit list items
                    if isinstance(item, dict):
                        lines.append(self._dict_to_text(item, indent + 1))
                    else:
                        lines.append(f"{'  ' * (indent + 1)}- {item}")
                if len(value) > 10:
                    lines.append(
                        f"{'  ' * (indent + 1)}... and {len(value) - 10} more items"
                    )
            else:
                lines.append(f"{'  ' * indent}{key}: {value}")
        return "\n".join(lines)

    def _generate_document_id(self, file_path: str, content: str) -> str:
        """Generate unique document ID"""
        # Use file path and content hash
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        file_name = os.path.basename(file_path)
        return f"doc_{file_name}_{content_hash}"

    def _chunk_document(
        self, content: str, chunk_size: int = 1000, chunk_overlap: int = 200
    ) -> List[str]:
        """Split document into overlapping chunks"""

        # Split by paragraphs first
        paragraphs = content.split("\n\n")

        chunks = []
        current_chunk = []
        current_length = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_length = len(para)

            # If paragraph itself is too long, split it
            if para_length > chunk_size:
                sentences = re.split(r"(?<=[.!?])\s+", para)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    sentence_length = len(sentence)

                    if current_length + sentence_length > chunk_size and current_chunk:
                        # Save current chunk
                        chunks.append(" ".join(current_chunk))

                        # Start new chunk with overlap
                        overlap_start = max(
                            0, len(current_chunk) - 5
                        )  # Last 5 sentences
                        current_chunk = current_chunk[overlap_start:]
                        current_length = sum(len(s) for s in current_chunk)

                    current_chunk.append(sentence)
                    current_length += sentence_length

            else:
                # Regular paragraph
                if current_length + para_length > chunk_size and current_chunk:
                    # Save current chunk
                    chunks.append(" ".join(current_chunk))

                    # Start new chunk with overlap
                    overlap_start = max(0, len(current_chunk) - 2)  # Last 2 paragraphs
                    current_chunk = current_chunk[overlap_start:]
                    current_length = sum(len(p) for p in current_chunk)

                current_chunk.append(para)
                current_length += para_length

        # Add final chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document from vector memory"""
        return await self.vector_memory.delete_document(document_id)

    async def get_document_stats(self) -> Dict[str, Any]:
        """Get statistics about ingested documents"""
        stats = await self.vector_memory.get_collection_stats()

        # Add ingestion-specific stats
        stats["supported_extensions"] = list(self.SUPPORTED_EXTENSIONS.keys())

        return stats
