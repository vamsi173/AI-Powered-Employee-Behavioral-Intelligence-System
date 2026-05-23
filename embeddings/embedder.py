import os

# Tell transformers to ignore TensorFlow completely to avoid protobuf import crash
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedder():
    # Local HuggingFace embeddings are loaded offline, 100% free, extremely fast, and require no API key
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return embeddings

