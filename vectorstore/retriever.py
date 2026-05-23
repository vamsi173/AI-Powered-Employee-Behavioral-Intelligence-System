import os

# Tell transformers to ignore TensorFlow completely to avoid protobuf import crash
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

# pyrefly: ignore [missing-import]
from langchain_community.vectorstores import FAISS
from embeddings.embedder import get_embedder

INDEX_PATH = "vectorstore/faiss_index"

import time

def build_and_save_index(chunks):
    embedder = get_embedder()
    print("Building FAISS index...")
    
    # Local embeddings have no rate limits! We build the entire FAISS index instantly in a single call.
    vectorstore = FAISS.from_documents(chunks, embedder)
            
    vectorstore.save_local(INDEX_PATH)
    print(f"Index saved to {INDEX_PATH}")
    return vectorstore

def load_index():
    embedder = get_embedder()
    if os.path.exists(INDEX_PATH) and os.path.exists(os.path.join(INDEX_PATH, "index.faiss")):
        return FAISS.load_local(INDEX_PATH, embedder, allow_dangerous_deserialization=True)
    return None

def get_retriever(k=5):
    vectorstore = load_index()
    if vectorstore:
        return vectorstore.as_retriever(search_kwargs={"k": k})
    return None

