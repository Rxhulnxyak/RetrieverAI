# Notebook 06: Evaluation Metrics
# This notebook evaluates the pipeline using our custom RAGEvaluator metrics

import sys
import os
sys.path.append(os.path.abspath(os.path.join('..')))

import asyncio
from backend.evaluation.metrics import RAGEvaluator

# Mock LLM Client for testing the Evaluator
class MockLLM:
    async def generate(self, prompt: str, temperature: float = 0.7) -> str:
        # Mocking the llm returning a score
        if "faithfulness" in prompt.lower():
            return "Based on the context, the answer is fully supported. Score: 1.00"
        elif "relevancy" in prompt.lower():
            return "The answer directly addresses the user query. Score: 0.95"
        elif "relevant" in prompt.lower():
            return "Almost all context is highly relevant. Percentage: 0.90"
        return "Score: 0.85"

async def run_evaluation():
    print("--- Evaluation Metrics Notebook ---")
    evaluator = RAGEvaluator(llm_client=MockLLM())
    
    query = "What is the return policy for electronics?"
    context = "Electronics can be returned within 90 days if defective."
    answer = "Defective electronics can be returned within 90 days."
    
    metrics = await evaluator.evaluate_full_rag(query, context, answer)
    
    print("\nEvaluation Results:")
    for metric, score in metrics.items():
        print(f" - {metric}: {score:.2f}")

if __name__ == "__main__":
    asyncio.run(run_evaluation())
