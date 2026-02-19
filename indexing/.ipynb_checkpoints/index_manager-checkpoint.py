from langchain_community.vectorstores import Chroma
from rank_bm25 import BM25Okapi

class IndexManager:

    def build_vector_index(self, chunks, embeddings):

        return Chroma.from_documents(
            chunks,
            embedding=embeddings
        )

    def build_keyword_index(self, chunks):

        texts = [c.page_content for c in chunks]
        tokenized = [t.split() for t in texts]

        return BM25Okapi(tokenized), texts
