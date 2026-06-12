"""
Real embedding backends using sentence-transformers.
Replace SyntheticEmbeddingBackend with these for production CMTIP.
"""

import numpy as np
from cmtip import EmbeddingBackend


class SentenceTransformerBackend(EmbeddingBackend):
    """
    Real embedding backend using sentence-transformers.
    
    Supports any model from https://huggingface.co/sentence-transformers
    Popular options:
      - all-MiniLM-L6-v2     (384-dim, 80MB, fast CPU)  
      - all-mpnet-base-v2    (768-dim, 420MB, best quality)
      - multi-qa-MiniLM-L6   (384-dim, 80MB, optimized for search)
      - all-distilroberta-v1 (768-dim, 290MB)
    """
    
    def __init__(self, model_id: str, model_name: str):
        from sentence_transformers import SentenceTransformer
        super().__init__(model_id, model_name.split('/')[-1].split('-')[0][:12])
        print(f"  Loading {model_name}...")
        self.model = SentenceTransformer(model_name)
        # Update dim from the actual model
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"  → {model_id}: d={self.dim}")
    
    def embed(self, text: str) -> np.ndarray:
        return self.model.encode(text, normalize_embeddings=True).astype(np.float32)
    
    def embed_batch(self, texts: list) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True).astype(np.float32)


class OpenAIEmbeddingBackend(EmbeddingBackend):
    """
    OpenAI embedding backend via API.
    Requires: pip install openai, OPENAI_API_KEY set.
    
    Models:
      - text-embedding-3-small  (1536-dim, $0.02/1M tokens)
      - text-embedding-3-large  (3072-dim, $0.13/1M tokens)
    """
    
    def __init__(self, model_id: str, model_name: str = "text-embedding-3-small",
                 api_key: str = None):
        import os
        super().__init__(model_id, 1536 if "small" in model_name else 3072)
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model_name = model_name
    
    def embed(self, text: str) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model_name, input=text)
        vec = np.array(resp.data[0].embedding, dtype=np.float32)
        return vec / (np.linalg.norm(vec) + 1e-8)
    
    def embed_batch(self, texts: list) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.model_name, input=texts)
        vecs = np.array([r.embedding for r in resp.data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / (norms + 1e-8)
