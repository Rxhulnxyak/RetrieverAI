import asyncio
from typing import Optional, AsyncGenerator, List, Dict

class RAGGenerator:
    def __init__(self, llm_client, context_limit_tokens: int = 3000):
        self.llm = llm_client
        self.context_limit_tokens = context_limit_tokens

    async def generate_with_context(
        self,
        query: str,
        context_chunks: List[str],
        conversation_history: Optional[List[Dict]] = None,
        explain: bool = False,
    ) -> AsyncGenerator[str, None]:
        context_str = self._build_context_string(context_chunks)

        system_prompt = """You are a helpful AI assistant. 
Answer questions based ONLY on the provided context.
If the answer is not in the context, say "I don't have information about that."
Do NOT make up information.
Be concise and accurate.
"""

        messages = []
        if conversation_history:
            messages.extend(conversation_history)

        messages.append({
            "role": "user",
            "content": f"""Context:
{context_str}

Question: {query}

Answer:"""
        })

        async for token in self.llm.stream_generate(
            messages=messages,
            system_prompt=system_prompt,
            max_tokens=1000,
            temperature=0.1,  
        ):
            yield token

    def _build_context_string(self, chunks: List[str]) -> str:
        context_lines = []

        for i, chunk in enumerate(chunks, 1):
            if len(chunk) > 500:
                chunk = chunk[:500] + "..."

            context_lines.append(f"[Source {i}]\n{chunk}")

        return "\n\n".join(context_lines)

    async def extract_citations(self, answer: str, context_chunks: List[str]) -> List[Dict]:
        prompt = f"""Given the answer and source documents, identify which source each sentence came from.

Answer: {answer}

Sources:
{self._build_context_string(context_chunks)}

For each main sentence, identify its source. Format: sentence | Source N"""

        response = await self.llm.generate(prompt)
        return []
