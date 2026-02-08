
from sentence_transformers import SentenceTransformer
import faiss
import os

embedder = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
index = None

def load_documents(folder_path="documents"):
    global documents, index

    texts = []
    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            with open(os.path.join(folder_path, file), "r", encoding="utf-8") as f:
                texts.append(f.read())

    documents = texts
    embeddings = embedder.encode(texts, convert_to_numpy=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

def retrieve_context(query, top_k=2):
    if index is None:
        return ""

    query_embedding = embedder.encode([query])
    _, indices = index.search(query_embedding, top_k)

    return "\n".join([documents[i] for i in indices[0]])
