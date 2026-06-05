import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from typing import List, Tuple

class CrossEncoderRanker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-12-v2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

        if torch.cuda.is_available():
            self.model = self.model.cuda()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def rerank(
        self,
        query: str,
        candidates: List[str],
        top_k: int = 5,
        batch_size: int = 32,
    ) -> List[Tuple[str, float]]:
        scores = []

        for i in range(0, len(candidates), batch_size):
            batch_candidates = candidates[i:i+batch_size]

            pairs = [[query, doc] for doc in batch_candidates]

            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt',
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_scores = outputs.logits.squeeze(-1).cpu().numpy()
                
                # Handling single item batch score properly
                if batch_scores.ndim == 0:
                    batch_scores = [batch_scores.item()]

            scores.extend(batch_scores)

        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
