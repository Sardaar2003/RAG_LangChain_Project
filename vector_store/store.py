from langchain_community.vectorstores import Chroma
from langchain_classic.embeddings import HuggingFaceEmbeddings

def create_vector_store(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory="./db"
    )

    return vectordb
