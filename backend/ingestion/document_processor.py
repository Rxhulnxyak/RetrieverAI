from pathlib import Path
from typing import List, Dict, Any
import hashlib
from dataclasses import dataclass
from abc import ABC, abstractmethod

@dataclass
class Document:
    """Document with metadata"""
    id: str
    content: str
    source: str
    source_type: str  # pdf, docx, txt, website, database
    metadata: Dict[str, Any]
    chunks: List['Chunk'] = None
    hash: str = ""

@dataclass
class Chunk:
    """Document chunk with metadata for retrieval"""
    id: str
    document_id: str
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any]  # page number, section title, etc.
    embedding: List[float] = None

class DocumentProcessor(ABC):
    """Abstract base for document type-specific processing"""

    @abstractmethod
    def load(self, file_path: str) -> str:
        """Load document and return raw text"""
        pass

    @abstractmethod
    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """Extract metadata like author, creation date, title"""
        pass

class PDFProcessor(DocumentProcessor):
    """
    Extract text from PDFs with structure preservation.
    """

    def load(self, file_path: str) -> str:
        import fitz  # PyMuPDF — best for complex PDFs

        text_parts = []
        doc = fitz.open(file_path)

        for page_num, page in enumerate(doc):
            text = page.get_text(sort=True)

            if len(text.strip()) < 100:  
                try:
                    import pytesseract
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  
                    text = pytesseract.image_to_string(pix.tobytes())
                except ImportError:
                    pass

            text = self._clean_text(text)
            text_parts.append(f"\n--- Page {page_num + 1} ---\n{text}")

        doc.close()
        return "\n".join(text_parts)

    def extract_metadata(self, file_path: str) -> Dict:
        import fitz
        doc = fitz.open(file_path)
        metadata = doc.metadata or {}
        return {
            'title': metadata.get('title', Path(file_path).stem),
            'author': metadata.get('author', 'Unknown'),
            'creation_date': metadata.get('creationDate', ''),
            'total_pages': len(doc),
        }

    def _clean_text(self, text: str) -> str:
        import re
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        text = re.sub(r'^[\d\s]+$', '', text, flags=re.MULTILINE)
        return text.strip()

class DOCXProcessor(DocumentProcessor):
    """Extract text from Word documents preserving structure"""

    def load(self, file_path: str) -> str:
        from docx import Document as DocxDocument

        doc = DocxDocument(file_path)
        text_parts = []

        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)

        for table in doc.tables:
            table_text = []
            for row in table.rows:
                row_text = [cell.text for cell in row.cells]
                table_text.append(" | ".join(row_text))
            text_parts.append("\n".join(table_text))

        return "\n".join(text_parts)

    def extract_metadata(self, file_path: str) -> Dict:
        from docx import Document as DocxDocument
        doc = DocxDocument(file_path)
        return {
            'title': doc.core_properties.title or Path(file_path).stem,
            'author': doc.core_properties.author or 'Unknown',
            'created': str(doc.core_properties.created),
        }

class TextProcessor(DocumentProcessor):
    def load(self, file_path: str) -> str:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()

    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        return {'title': Path(file_path).stem}

class DocumentIngestionPipeline:
    """Full ingestion pipeline"""

    def __init__(self, chunker, embedder, vectorstore, db):
        self.chunker = chunker
        self.embedder = embedder
        self.vectorstore = vectorstore
        self.db = db
        self.processors = {
            '.pdf': PDFProcessor(),
            '.docx': DOCXProcessor(),
            '.txt': TextProcessor(),
        }

    async def ingest_file(self, file_path: str, workspace_id: str) -> Dict[str, Any]:
        file_path = Path(file_path)
        file_suffix = file_path.suffix.lower()

        if file_suffix not in self.processors:
            raise ValueError(f"Unsupported file type: {file_suffix}")

        processor = self.processors[file_suffix]

        content = processor.load(str(file_path))
        metadata = processor.extract_metadata(str(file_path))

        doc_hash = hashlib.md5(content.encode()).hexdigest()
        document = Document(
            id=f"doc_{workspace_id}_{doc_hash[:8]}",
            content=content,
            source=file_path.name,
            source_type=file_suffix.strip('.'),
            metadata=metadata,
            hash=doc_hash,
        )

        chunks = await self.chunker.chunk_document(document)

        chunk_texts = [chunk.content for chunk in chunks]
        embeddings = await self.embedder.embed_batch(chunk_texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        vector_ids = await self.vectorstore.add_chunks(chunks, workspace_id)

        await self.db.store_document(document, chunks)

        return {
            'document_id': document.id,
            'chunks_created': len(chunks),
            'vector_ids': vector_ids,
            'metadata': metadata,
        }
