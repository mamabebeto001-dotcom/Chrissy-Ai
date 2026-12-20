"""Semantic embeddings are intentionally disabled until Chrissy's own encoder is trained."""
import math

class EmbeddingError(RuntimeError):
    pass

async def embed_texts(texts, settings=None):
    if texts:
        raise EmbeddingError("Chrissy's proprietary embedding encoder is not trained yet; use lexical retrieval.")
    return []

def cosine_similarity(left:list[float],right:list[float])->float:
    if not left or len(left)!=len(right): return 0.0
    dot=sum(a*b for a,b in zip(left,right))
    ln=math.sqrt(sum(a*a for a in left)); rn=math.sqrt(sum(b*b for b in right))
    return dot/(ln*rn) if ln and rn else 0.0
