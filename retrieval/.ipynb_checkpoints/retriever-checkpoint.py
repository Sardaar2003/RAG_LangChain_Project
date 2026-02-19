class Retriever:

    def __init__(self, vector_db, bm25, texts):
        self.vector_db = vector_db
        self.bm25 = bm25
        self.texts = texts

    def vector_search(self, query, k=3):
        return self.vector_db.similarity_search(query, k=k)

    def keyword_search(self, query, k=3):

        scores = self.bm25.get_scores(query.split())
        top_idx = sorted(range(len(scores)),
                         key=lambda i: scores[i],
                         reverse=True)[:k]

        return [self.texts[i] for i in top_idx]

    def hybrid_search(self, query, k=3):

        vec = self.vector_search(query, k)
        key = self.keyword_search(query, k)

        merged = list(set(
            [v.page_content for v in vec] + key
        ))

        return merged[:k]