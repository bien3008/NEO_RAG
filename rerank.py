
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict
model_path = "./best_reranker_model"
class Reranker: 
    def __init__(self, model_name: str = model_path, device: str = None):

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        print(f"Khởi tạo Reranker trên thiết bị: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        self.model.to(self.device)
        self.model.eval()

    def rerank(self, query: str, passages: List[dict], top_k: int) -> List[Dict]: 
        if not passages:
            return []

        pairs = [[str(query), str(passage['information'])] for passage in passages]

        with torch.no_grad():
            inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512).to(self.device)
            scores = self.model(**inputs, return_dict=True).logits.view(-1, ).float()
            normalized_scores = torch.sigmoid(scores)

        reranked_results = []
        for i, passage in enumerate(passages):
            reranked_results.append({
                'title' : passage['title'],
                'information': passage['information'],
                'score': normalized_scores[i].item()
            })

        reranked_results.sort(key=lambda x: x['score'], reverse=True)

        return reranked_results[:top_k]
 