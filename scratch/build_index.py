import os
import sys

# Tell transformers to ignore TensorFlow completely to avoid protobuf import crash
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

import time
from dotenv import load_dotenv

# Add current directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__) + "/.."))

load_dotenv()

from utils.data_loader import load_and_transform_data
from utils.chunking import split_documents
from vectorstore.retriever import build_and_save_index

def main():
    print("=" * 60)
    print("Starting offline local index build...")
    print("=" * 60)
    
    start_total = time.time()
    
    # Ingest 15 records for a solid prototype index
    start = time.time()
    docs = load_and_transform_data(max_rows=15)
    print(f"Loaded {len(docs)} records in {time.time() - start:.2f} seconds.")
    
    start = time.time()
    chunks = split_documents(docs)
    print(f"Created {len(chunks)} chunks in {time.time() - start:.4f} seconds.")
    
    start = time.time()
    build_and_save_index(chunks)
    print(f"FAISS index built and saved in {time.time() - start:.2f} seconds!")
    
    print("-" * 60)
    print(f"Offline index build finished successfully in {time.time() - start_total:.2f} seconds!")
    print("=" * 60)

if __name__ == "__main__":
    main()

