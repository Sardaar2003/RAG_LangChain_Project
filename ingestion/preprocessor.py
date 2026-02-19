class Preprocessor:

    def clean(self, docs):

        for d in docs:
            d.page_content = " ".join(d.page_content.split())
            d.metadata["length"] = len(d.page_content)

        return docs
