import re
from typing import List
from .document_processor import Chunk

class ChunkingStrategy:
    @staticmethod
    def fixed_size_overlap(
        text: str,
        chunk_size: int = 1000,
        overlap: int = 200,
    ) -> List[Chunk]:
        chunks = []
        chunk_id = 0

        for start in range(0, len(text), chunk_size - overlap):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]

            chunk = Chunk(
                id=f"chunk_{chunk_id}",
                document_id="",  
                content=chunk_text,
                chunk_index=chunk_id,
                start_char=start,
                end_char=end,
                metadata={'strategy': 'fixed_size_overlap'},
            )
            chunks.append(chunk)
            chunk_id += 1

        return chunks

    @staticmethod
    def sentence_aware(
        text: str,
        target_chunk_size: int = 1000,
    ) -> List[Chunk]:
        sentences = re.split(r'(?<=[.!?])\s+', text)

        chunks = []
        chunk_id = 0
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence) < target_chunk_size:
                current_chunk += " " + sentence
            else:
                if current_chunk:
                    chunks.append(Chunk(
                        id=f"chunk_{chunk_id}",
                        document_id="",
                        content=current_chunk.strip(),
                        chunk_index=chunk_id,
                        start_char=0,  
                        end_char=len(current_chunk),
                        metadata={'strategy': 'sentence_aware'},
                    ))
                    chunk_id += 1
                current_chunk = sentence

        if current_chunk:
            chunks.append(Chunk(
                id=f"chunk_{chunk_id}",
                document_id="",
                content=current_chunk.strip(),
                chunk_index=chunk_id,
                start_char=0,
                end_char=len(current_chunk),
                metadata={'strategy': 'sentence_aware'},
            ))

        return chunks

    @staticmethod
    def markdown_aware(text: str) -> List[Chunk]:
        chunks = []
        lines = text.split('\n')

        current_chunk = []
        current_level = 0
        chunk_id = 0

        for line in lines:
            level = 0
            match = re.match(r'^(#+)', line)
            if match:
                level = len(match.group(1))

            if level > 0 and level <= current_level and current_chunk:
                chunk_text = '\n'.join(current_chunk).strip()
                if chunk_text:
                    chunks.append(Chunk(
                        id=f"chunk_{chunk_id}",
                        document_id="",
                        content=chunk_text,
                        chunk_index=chunk_id,
                        start_char=0,
                        end_char=len(chunk_text),
                        metadata={'strategy': 'markdown_aware', 'level': current_level},
                    ))
                    chunk_id += 1
                current_chunk = []
                current_level = level

            current_chunk.append(line)

        if current_chunk:
            chunk_text = '\n'.join(current_chunk).strip()
            chunks.append(Chunk(
                id=f"chunk_{chunk_id}",
                document_id="",
                content=chunk_text,
                chunk_index=chunk_id,
                start_char=0,
                end_char=len(chunk_text),
                metadata={'strategy': 'markdown_aware'},
            ))

        return chunks

    @staticmethod
    def semantic_chunking(text: str, embedder, threshold: float = 0.85) -> List[Chunk]:
        import numpy as np

        sentences = re.split(r'(?<=[.!?])\s+', text)
        embeddings = embedder.embed_batch(sentences)  

        chunks = []
        chunk_id = 0
        current_chunk_sentences = [sentences[0]]
        current_chunk_embeddings = [embeddings[0]]

        for i in range(1, len(sentences)):
            similarity = np.dot(embeddings[i], current_chunk_embeddings[-1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(current_chunk_embeddings[-1]) + 1e-8
            )

            if similarity < threshold and len(current_chunk_sentences) > 1:
                chunk_text = ' '.join(current_chunk_sentences)
                chunks.append(Chunk(
                    id=f"chunk_{chunk_id}",
                    document_id="",
                    content=chunk_text,
                    chunk_index=chunk_id,
                    start_char=0,
                    end_char=len(chunk_text),
                    metadata={'strategy': 'semantic', 'similarity_break': similarity},
                ))
                chunk_id += 1
                current_chunk_sentences = [sentences[i]]
                current_chunk_embeddings = [embeddings[i]]
            else:
                current_chunk_sentences.append(sentences[i])
                current_chunk_embeddings.append(embeddings[i])

        if current_chunk_sentences:
            chunk_text = ' '.join(current_chunk_sentences)
            chunks.append(Chunk(
                id=f"chunk_{chunk_id}",
                document_id="",
                content=chunk_text,
                chunk_index=chunk_id,
                start_char=0,
                end_char=len(chunk_text),
                metadata={'strategy': 'semantic'},
            ))

        return chunks
