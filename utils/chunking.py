# pyrefly: ignore [missing-import]
from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_documents(documents, chunk_size=1500, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return text_splitter.split_documents(documents)

