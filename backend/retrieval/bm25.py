import math
from collections import defaultdict
from typing import Dict, List, Tuple

class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.idf_dict: Dict[str, float] = {}
        self.doc_freq: Dict[str, int] = defaultdict(int)
        self.doc_lengths: Dict[str, int] = {}
        self.avg_doc_length: float = 0
        self.corpus_size: int = 0
        self.doc_term_freq: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def fit(self, docs: List[Dict]):
        self.corpus_size = len(docs)
        doc_tokens_map = {}

        for doc in docs:
            doc_id = doc['id']
            tokens = self._tokenize(doc['text'])
            doc_tokens_map[doc_id] = tokens

            self.doc_lengths[doc_id] = len(tokens)

            unique_tokens = set(tokens)
            for token in tokens:
                self.doc_term_freq[doc_id][token] += 1
                
            for token in unique_tokens:
                self.doc_freq[token] += 1

        self.avg_doc_length = sum(self.doc_lengths.values()) / self.corpus_size

        for term, freq in self.doc_freq.items():
            idf = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            self.idf_dict[term] = max(0, idf)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        query_tokens = self._tokenize(query)
        scores = defaultdict(float)

        for token in query_tokens:
            idf = self.idf_dict.get(token, 0)
            if idf == 0:
                continue

            for doc_id, doc_length in self.doc_lengths.items():
                freq = self._get_token_frequency(doc_id, token)

                if freq > 0:
                    score = idf * (freq * (self.k1 + 1)) / (
                        freq + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
                    )
                    scores[doc_id] += score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def _tokenize(self, text: str) -> List[str]:
        import re
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens

    def _get_token_frequency(self, doc_id: str, token: str) -> int:
        return self.doc_term_freq[doc_id][token]
