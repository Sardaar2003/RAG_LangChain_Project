import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings

@st.cache_resource
def load_embedder():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

class Embedder:

    def get(self):
        return load_embedder()
