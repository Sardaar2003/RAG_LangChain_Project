from langchain_community.document_loaders import PyPDFLoader,TextLoader
from langchain_community.document_loaders import UnstructuredExcelLoader

class DocumentProcessor:

    def load(self, path):

        if path.endswith(".pdf"):
            return PyPDFLoader(path).load()

        elif path.endswith(".txt"):
            return TextLoader(path).load()

        elif path.endswith(".xlsx"):
            return UnstructuredExcelLoader(path).load()

        raise ValueError("Unsupported document type")