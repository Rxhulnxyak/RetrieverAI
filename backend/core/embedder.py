import numpy as np
from typing import List, Union
import asyncio
from abc import ABC, abstractmethod
from backend.ingestion.document_processor import Chunk

class EmbeddingModel(ABC):
    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        pass

    @abstractmethod
    async def embed_batch_async(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        pass

class SentenceTransformersEmbedder(EmbeddingModel):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.model_name = model_name

    def embed(self, text: str) -> np.ndarray:
        return self.model.encode([text], normalize_embeddings=True)[0]

    async def embed_batch_async(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self.model.encode(texts, batch_size=batch_size,
                                     normalize_embeddings=True, show_progress_bar=True)
        )
        return [embeddings[i] for i in range(len(texts))]

class OpenAIEmbedder(EmbeddingModel):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self.dimension = 1536

    def embed(self, text: str) -> np.ndarray:
        import asyncio
        return asyncio.run(self.embed_async(text))

    async def embed_async(self, text: str) -> np.ndarray:
        response = await self.client.embeddings.create(
            input=text,
            model=self.model,
        )
        return np.array(response.data[0].embedding)

    async def embed_batch_async(self, texts: List[str], batch_size: int = 20) -> List[np.ndarray]:
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            response = await self.client.embeddings.create(
                input=batch,
                model=self.model,
            )
            for data in response.data:
                embeddings.append(np.array(data.embedding))
            await asyncio.sleep(0.1)
        return embeddings

class EmbeddingPipeline:
    def __init__(self, embedder: EmbeddingModel, cache_client=None):
        self.embedder = embedder
        self.cache = cache_client

    async def embed_chunks(self, chunks: List[Chunk]) -> List[np.ndarray]:
        texts_to_embed = []
        cache_hits = []
        embeddings_map = {}

        for chunk in chunks:
            text_hash = hash(chunk.content)

            if self.cache:
                cached = await self.cache.get(f"emb:{text_hash}")
                if cached:
                    cache_hits.append(cached)
                    embeddings_map[text_hash] = cached
                    continue

            if text_hash not in embeddings_map:
                texts_to_embed.append((text_hash, chunk.content))
                embeddings_map[text_hash] = None

        print(f"Cache hits: {len(cache_hits)}/{len(chunks)} ({100*len(cache_hits)/len(chunks):.1f}%)")

        if texts_to_embed:
            texts_only = [t[1] for t in texts_to_embed]
            embeddings = await self.embedder.embed_batch_async(texts_only)

            for (text_hash, text), embedding in zip(texts_to_embed, embeddings):
                embeddings_map[text_hash] = embedding

                if self.cache:
                    await self.cache.set(f"emb:{text_hash}", embedding, ex=86400)

        result = []
        for chunk in chunks:
            text_hash = hash(chunk.content)
            result.append(embeddings_map[text_hash])

        return result
