from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict
import time
import json

# These would typically be dependency injected
# from backend.retrieval.query_expansion import QueryExpander
# from backend.retrieval.hybrid_retriever import HybridRetriever
# from backend.ranking.cross_encoder import CrossEncoderRanker
# from backend.core.generator import RAGGenerator

router = APIRouter()

# Mock instances for the router
query_expander = None
hybrid_retriever = None
cross_encoder_ranker = None
generator = None

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_expansion: bool = True
    explain: bool = False
    streaming: bool = True

class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: List[Dict]
    metrics: Dict[str, float]
    latency_ms: float

@router.post("/query")
async def query_rag(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
):
    start_time = time.time()
    metrics = {}

    expansion_start = time.time()
    if request.use_expansion and query_expander:
        queries = await query_expander.expand_query(request.query)
    else:
        queries = [request.query]
    metrics['query_expansion_ms'] = (time.time() - expansion_start) * 1000

    retrieval_start = time.time()
    all_results = []
    if hybrid_retriever:
        for q in queries:
            results = hybrid_retriever.retrieve(q, top_k=request.top_k*2)
            all_results.extend(results)
    
    unique_results = {r[0]: r for r in all_results} if all_results else {}
    top_results = sorted(unique_results.values(), key=lambda x: x[1], reverse=True)[:request.top_k]
    metrics['retrieval_ms'] = (time.time() - retrieval_start) * 1000

    rerank_start = time.time()
    context_texts = [r[2] for r in top_results]
    if cross_encoder_ranker and context_texts:
        reranked = cross_encoder_ranker.rerank(request.query, context_texts)
    else:
        reranked = [(r[2], r[1]) for r in top_results]
    metrics['reranking_ms'] = (time.time() - rerank_start) * 1000

    generate_start = time.time()
    full_answer = ""
    
    if request.streaming and generator:
        async def event_generator():
            async for token in generator.generate_with_context(
                query=request.query,
                context_chunks=[r[0] for r in reranked],
            ):
                yield f"data: {json.dumps({'token': token})}\n\n"

            metrics['generation_ms'] = (time.time() - generate_start) * 1000
            metrics['total_ms'] = (time.time() - start_time) * 1000
            yield f"event: metadata\ndata: {json.dumps(metrics)}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    elif generator:
        async for token in generator.generate_with_context(
            query=request.query,
            context_chunks=[r[0] for r in reranked],
        ):
            full_answer += token

    metrics['generation_ms'] = (time.time() - generate_start) * 1000
    metrics['total_ms'] = (time.time() - start_time) * 1000

    return {
        'query': request.query,
        'answer': full_answer,
        'sources': [{'content': r[0], 'score': r[1]} for r in reranked],
        'metrics': metrics,
    }
