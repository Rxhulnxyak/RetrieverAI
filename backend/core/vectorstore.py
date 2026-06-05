import faiss
import numpy as np
from typing import List, Tuple, Dict, Optional
import pickle
import json
from backend.ingestion.document_processor import Chunk

class SimpleVectorStore:
    def __init__(self, dimension: int, index_type: str = "flat"):
        self.dimension = dimension
        self.index_type = index_type
        self.vectors = np.empty((0, dimension), dtype=np.float32)
        self.metadata = []
        self.id_map = {}  
        self.index = None

        self._build_index()

    def _build_index(self):
        if self.index_type == "flat":
            self.index = faiss.IndexFlatL2(self.dimension)  
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatL2(self.dimension)
            nlist = max(1, len(self.vectors) // 100)  
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
            if len(self.vectors) > 0:
                self.index.train(self.vectors)
        elif self.index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(self.dimension, 16)

    def add_chunks(self, chunks: List[Chunk], workspace_id: str) -> List[str]:
        # Helper to match ingestion pipeline interface
        vectors = np.array([chunk.embedding for chunk in chunks])
        return self.add_vectors(vectors, chunks)

    def add_vectors(self, vectors: np.ndarray, chunks: List[Chunk]) -> List[str]:
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8)

        start_idx = len(self.vectors)
        self.index.add(vectors)

        self.vectors = np.vstack([self.vectors, vectors])

        vector_ids = []
        for i, chunk in enumerate(chunks):
            vector_idx = start_idx + i
            vector_id = chunk.id
            self.id_map[vector_id] = vector_idx
            self.metadata.append({
                'id': vector_id,
                'document_id': chunk.document_id,
                'chunk_index': chunk.chunk_index,
                'content': chunk.content,
                'metadata': chunk.metadata,
            })
            vector_ids.append(vector_id)

        return vector_ids

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict] = None,
    ) -> List[Tuple[str, float, str]]:
        if len(query_vector.shape) == 1:
            query_vector = query_vector.reshape(1, -1)

        query_vector = query_vector / (np.linalg.norm(query_vector, axis=1, keepdims=True) + 1e-8)

        distances, indices = self.index.search(query_vector, top_k * 3)  

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue

            metadata = self.metadata[idx]

            if filters:
                match = True
                for key, value in filters.items():
                    if metadata['metadata'].get(key) != value:
                        match = False
                        break
                if not match:
                    continue

            similarity = 1 / (1 + dist)

            results.append((
                metadata['id'],
                similarity,
                metadata['content'],
            ))

            if len(results) >= top_k:
                break

        return results

    def save(self, filepath: str):
        data = {
            'vectors': self.vectors,
            'metadata': self.metadata,
            'id_map': self.id_map,
            'dimension': self.dimension,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        faiss.write_index(self.index, filepath + '.faiss')

    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        self.vectors = data['vectors']
        self.metadata = data['metadata']
        self.id_map = data['id_map']
        self.dimension = data['dimension']
        self.index = faiss.read_index(filepath + '.faiss')
