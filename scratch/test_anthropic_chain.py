import os
import sys

# Tell transformers to ignore TensorFlow completely
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

# Add current directory to path
sys.path.append(os.path.abspath(os.path.dirname(__file__) + "/.."))

from dotenv import load_dotenv
load_dotenv()

from vectorstore.retriever import get_retriever
from utils.gemini_llm import get_llm
from templates.prompt_templates import QA_PROMPT
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

def test_chain():
    print("Testing full RAG pipeline with Claude ChatAnthropic...")
    
    retriever = get_retriever(k=2)
    if not retriever:
        print("Error: FAISS Index not found. Building a fast temporary index...")
        from utils.data_loader import load_and_transform_data
        from utils.chunking import split_documents
        from vectorstore.retriever import build_and_save_index
        docs = load_and_transform_data(max_rows=5)
        chunks = split_documents(docs)
        build_and_save_index(chunks)
        retriever = get_retriever(k=2)
        
    print("Retriever loaded.")
    llm = get_llm()
    print("Claude LLM loaded.")
    
    combine_docs_chain = create_stuff_documents_chain(llm, QA_PROMPT)
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
    
    print("Invoking retrieval chain with test prompt...")
    try:
        response = retrieval_chain.invoke({"input": "Find employees with low efficacy"})
        print("Success!")
        print("Answer:", response["answer"])
    except Exception as e:
        print(f"Chain invocation failed: {e}")

if __name__ == "__main__":
    test_chain()
