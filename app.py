import os

# Tell transformers to ignore TensorFlow completely to avoid protobuf import crash
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from utils.data_loader import load_and_transform_data
from utils.chunking import split_documents
from vectorstore.retriever import build_and_save_index, get_retriever, load_index
from utils.gemini_llm import get_llm
from templates.prompt_templates import QA_PROMPT
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# Streamlit Caching for Retriever and LLM resources
@st.cache_resource
def get_cached_retriever(k=5):
    return get_retriever(k=k)

@st.cache_resource
def get_cached_llm(provider="Claude", api_key=None):
    return get_llm(provider=provider)



st.set_page_config(page_title="AI Behavioral Intelligence", layout="wide")

st.title("🧠 AI-Powered Employee Behavioral Intelligence System")
st.markdown("Ask natural language questions about employee behavior, workplace analytics, and team performance.")

# Sidebar for initialization
with st.sidebar:
    st.header("⚙️ System Configuration")
    
    # Allow user to choose between Gemini and Claude (Gemini is working and defaults to index 0)
    llm_provider = st.selectbox("LLM Provider", ["Gemini AI (Google)", "Claude AI (Anthropic)"], index=0)

    
    if llm_provider == "Claude AI (Anthropic)":
        api_key = st.text_input("Claude API Key", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""))
        if api_key:
            os.environ["ANTHROPIC_API_KEY"] = api_key
    else:
        api_key = st.text_input("Gemini API Key", type="password", value=os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")))
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            os.environ["GOOGLE_API_KEY"] = api_key

        
    st.markdown("---")
    st.subheader("Data Ingestion")
    max_rows = st.number_input("Max records to index", min_value=5, max_value=411948, value=15, step=5, help="Using local embeddings, indexing is incredibly fast and unlimited!")
    if st.button("Process Data & Build Index"):
        with st.spinner("Loading and transforming data..."):
            try:
                start_time = time.time() if 'time' in globals() else 0
                import time
                start_time = time.time()
                
                docs = load_and_transform_data(max_rows=max_rows)
                st.success(f"Loaded {len(docs)} employee records.")
                
                chunks = split_documents(docs)
                st.success(f"Created {len(chunks)} text chunks.")
                
                build_and_save_index(chunks)
                
                # Invalidate cached retriever so that the newly built index is reloaded immediately
                st.cache_resource.clear()
                
                st.success(f"FAISS vector database built successfully in {time.time() - start_time:.2f} seconds!")
            except Exception as e:
                st.error(f"Error: {str(e)}")

# Initialize session state for chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if prompt := st.chat_input("E.g., Find employees with low efficacy but high commitment"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing behavioral data..."):
            try:
                selected_provider = "Claude" if llm_provider == "Claude AI (Anthropic)" else "Gemini"
                
                if selected_provider == "Claude" and not os.getenv("ANTHROPIC_API_KEY"):
                    st.error("Please provide a Claude API Key in the sidebar.")
                    st.stop()
                elif selected_provider == "Gemini" and not os.getenv("GEMINI_API_KEY"):
                    st.error("Please provide a Gemini API Key in the sidebar.")
                    st.stop()
                
                import time
                query_start = time.time()
                
                # Use in-memory cached retriever
                retriever = get_cached_retriever(k=5)
                if not retriever:
                    st.error("Vector index not found. Please click 'Process Data & Build Index' in the sidebar first.")
                    st.stop()
                
                # Use in-memory cached LLM (cache invalidated instantly when API Key changes)
                current_key = os.getenv("ANTHROPIC_API_KEY") if selected_provider == "Claude" else os.getenv("GEMINI_API_KEY")
                llm = get_cached_llm(provider=selected_provider, api_key=current_key)


                
                # Create LangChain Retrieval Chain
                combine_docs_chain = create_stuff_documents_chain(llm, QA_PROMPT)
                retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
                
                # Get response
                response = retrieval_chain.invoke({"input": prompt})
                answer = response["answer"]
                source_documents = response["context"]
                
                # Display query execution time to show how fast it is
                st.markdown(f"*Response generated in {time.time() - query_start:.2f} seconds.*")
                st.markdown(answer)
                
                with st.expander("📄 View Retrieved Behavioral Context"):
                    for i, doc in enumerate(source_documents):
                        st.markdown(f"**Chunk {i+1}**")
                        st.text(doc.page_content)
                        st.markdown("---")
                        
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                err_msg = str(e).lower()
                if "authentication" in err_msg or "401" in err_msg or "api-key" in err_msg or "unauthorized" in err_msg:
                    st.error("🔒 **Authentication Error**: The API Key for your selected LLM Provider is invalid, expired, or has insufficient credits.")
                    if selected_provider == "Claude":
                        st.info("💡 **Quick Solution**: Switch the **LLM Provider** dropdown in the sidebar to **Gemini AI (Google)** to immediately query your data using your working Gemini key!")
                else:
                    st.error(f"An error occurred: {str(e)}")


