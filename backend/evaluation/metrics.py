import numpy as np
from typing import List, Dict

class RAGEvaluator:
    def __init__(self, llm_client):
        self.llm = llm_client

    async def evaluate_faithfulness(self, answer: str, context: str) -> float:
        prompt = f"""Evaluate how faithful the answer is to the context.

Context: {context}

Answer: {answer}

For each claim in the answer:
1. Is it supported by the context?
2. Is it contradicted?
3. Is it unknown?

Return a faithfulness score 0-1 where:
- 1.0 = All claims are supported
- 0.5 = Some claims unsupported
- 0.0 = Claims contradict context

Score:"""

        response = await self.llm.generate(prompt)
        try:
            score = float(response.strip()[-3:])  
            return float(np.clip(score, 0, 1))
        except:
            return 0.5  

    async def evaluate_answer_relevancy(self, query: str, answer: str) -> float:
        prompt = f"""Does this answer address the question?

Question: {query}

Answer: {answer}

Rate relevancy 0-1:
- 1.0 = Directly answers question
- 0.5 = Partially relevant
- 0.0 = Not relevant

Score:"""

        response = await self.llm.generate(prompt)
        try:
            return float(np.clip(float(response.strip()[-3:]), 0, 1))
        except:
            return 0.5

    async def evaluate_context_precision(self, query: str, context: str) -> float:
        prompt = f"""Evaluate if the context is relevant to answering the question.

Question: {query}

Context: {context}

What percentage of context is relevant? (0-100%)

Percentage:"""

        response = await self.llm.generate(prompt)
        try:
            pct = int(response.strip()[-3:])
            return float(np.clip(pct, 0, 100) / 100)
        except:
            return 0.5

    async def evaluate_full_rag(
        self,
        query: str,
        context: str,
        answer: str,
    ) -> Dict[str, float]:
        faithfulness = await self.evaluate_faithfulness(answer, context)
        answer_relevancy = await self.evaluate_answer_relevancy(query, answer)
        context_precision = await self.evaluate_context_precision(query, context)

        overall_score = (faithfulness + answer_relevancy + context_precision) / 3

        return {
            'faithfulness': faithfulness,
            'answer_relevancy': answer_relevancy,
            'context_precision': context_precision,
            'overall': overall_score,
        }
