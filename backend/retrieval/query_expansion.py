from typing import List, Dict, Optional

class QueryExpander:
    def __init__(self, llm_client, synonym_dict: Optional[Dict] = None):
        self.llm = llm_client
        self.synonym_dict = synonym_dict or self._default_synonyms()

    def _default_synonyms(self) -> Dict[str, List[str]]:
        return {
            'return': ['refund', 'send back', 'exchange'],
            'buy': ['purchase', 'order', 'acquire'],
            'broken': ['defective', 'damaged', 'faulty'],
            'money': ['payment', 'cost', 'price'],
            'free': ['no cost', 'complimentary', 'gratis'],
        }

    async def expand_query(self, query: str, num_expansions: int = 3) -> List[str]:
        prompt = f"""Generate {num_expansions} alternative ways to ask this question.
Each should be a different phrasing that might match different documents.

Original: {query}

Return only the {num_expansions} alternatives, one per line:"""

        response = await self.llm.generate(prompt, temperature=0.7)
        alternatives = response.split('\n')[:num_expansions]

        return [query] + [alt.strip() for alt in alternatives if alt.strip()]

    def decompose_query(self, query: str) -> List[str]:
        import re
        sub_queries = []

        noun_phrases = re.findall(r'\b\w+\s+\w+\b', query)
        for phrase in noun_phrases:
            if len(phrase.split()) > 1:
                sub_queries.append(phrase)

        if 'day' in query.lower():
            days = re.findall(r'(\d+)\s*day', query)
            if days:
                sub_queries.append(f"{days[0]} day return")

        return sub_queries

    def classify_intent(self, query: str) -> str:
        query_lower = query.lower()

        if any(word in query_lower for word in ['how', 'procedure', 'steps']):
            return 'procedure'
        elif any(word in query_lower for word in ['what', 'policy', 'rule']):
            return 'policy'
        elif any(word in query_lower for word in ['can', 'am i', 'eligible']):
            return 'status'
        elif 'difference' in query_lower or 'vs' in query_lower:
            return 'comparison'
        elif any(word in query_lower for word in ['why', 'problem', 'not working']):
            return 'troubleshooting'
        else:
            return 'general'
