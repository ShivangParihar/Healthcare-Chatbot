from functools import lru_cache
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from app.config import settings

EMBED_DIM = 384  # size of vectors made by all-MiniLM-L6-v2


@lru_cache()
def clients():
    if not settings.pinecone_api_key:
        raise ValueError("Pinecone API key must be set in the .env file.")
    return OpenAI(api_key=settings.openai_api_key or "unused"), Pinecone(api_key=settings.pinecone_api_key)


@lru_cache()
def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def ensure_index():
    _, pc = clients()
    name = settings.pinecone_index
    if not pc.has_index(name):
        print(f"Creating index '{name}' with dimension {EMBED_DIM}")
        pc.create_index(name=name, dimension=EMBED_DIM, metric='cosine', spec=ServerlessSpec(cloud='aws', region='us-east-1'))
    actual = pc.describe_index(name).dimension
    print(f"Using index '{name}' (dimension {actual})")
    if actual != EMBED_DIM:
        raise SystemExit(f"Index '{name}' has dimension {actual}, but this code needs {EMBED_DIM}. Delete that index in the Pinecone dashboard or change pinecone_index to a new name.")
    return pc.Index(name)


def embed(texts):
    return get_model().encode(texts).tolist()


def search_kb(query, top_k=5):
    index = ensure_index()
    vector = embed([query])[0]
    result = index.query(vector=vector, top_k=top_k, include_metadata=True)
    return [{'page': m.metadata.get('page'), 'text': m.metadata.get('text',''), 'score': round(m.score,3), 'source': 'Gale Encyclopedia (2002)'} for m in result.matches if m.score >= 0.30]