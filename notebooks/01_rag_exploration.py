# Notebook 01: RAG Exploration
# This notebook demonstrates loading documents, chunking them, and testing the ingestion pipeline.

import sys
import os
sys.path.append(os.path.abspath(os.path.join('..')))

import asyncio
from backend.ingestion.document_processor import PDFProcessor, DOCXProcessor, TextProcessor
from backend.ingestion.chunking import ChunkingStrategy

def run_exploration():
    print("--- RAG Exploration Notebook ---")
    
    sample_text = """
    RetrieverAI Return Policy.
    Items purchased more than 30 days ago cannot be returned, except for defective electronics which have a 90-day warranty.
    To process a return, you must provide your original receipt.
    """
    
    # 1. Test Chunking
    chunks = ChunkingStrategy.sentence_aware(sample_text, target_chunk_size=50)
    print("\nSentence-aware chunks:")
    for c in chunks:
        print(f"- [{len(c.content)} chars] {c.content}")
        
    # 2. Test Document Parsers (mock usage)
    txt_processor = TextProcessor()
    # If we had a sample.txt
    print("\nText Processor initialized successfully.")
    
if __name__ == "__main__":
    run_exploration()
