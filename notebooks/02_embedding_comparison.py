import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time
from typing import List
from backend.core.embedder import SentenceTransformersEmbedder

def compare_embeddings(benchmark_texts: List[str]):
    """
    Compare different embedding models on speed, quality, size.
    """

    models_to_test = [
        ("all-MiniLM-L6-v2", SentenceTransformersEmbedder("all-MiniLM-L6-v2")),
        ("all-mpnet-base-v2", SentenceTransformersEmbedder("all-mpnet-base-v2")),
    ]

    for model_name, embedder in models_to_test:
        start = time.time()
        import asyncio
        embeddings = asyncio.run(embedder.embed_batch_async(benchmark_texts[:1000]))
        speed_sec = time.time() - start
        speed_per_sec = len(benchmark_texts[:1000]) / speed_sec if speed_sec > 0 else 0

        print(f"\n{model_name}:")
        print(f"  Dimension: {embedder.dimension}")
        print(f"  Speed: {speed_per_sec:.0f} texts/sec")
        print(f"  Memory per 1M texts: {(embedder.dimension * 4 * 1_000_000 / 1e9):.1f} GB")

        query = "Return policy for damaged items"
        query_emb = embedder.embed(query)

        similarities = []
        for text in benchmark_texts[:100]:
            text_emb = embedder.embed(text)
            sim = cosine_similarity([query_emb], [text_emb])[0][0]
            similarities.append(sim)

        if similarities:
            print(f"  Avg similarity to query: {np.mean(similarities):.3f}")
            print(f"  Similarity std dev: {np.std(similarities):.3f}")
