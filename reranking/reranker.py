from sentence_transformers import CrossEncoder
import streamlit as st

@st.cache_resource
def load_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

class Reranker:

    def __init__(self):
        self.model = load_reranker()

    def rerank(self, query, passages):

        pairs = [(query, p) for p in passages]
        scores = self.model.predict(pairs)

        ranked = sorted(
            zip(passages, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [r[0] for r in ranked]