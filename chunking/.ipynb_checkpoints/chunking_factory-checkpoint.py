from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.text_splitter import CharacterTextSplitter
import re


class ChunkingFactory:

    @staticmethod
    def get(strategy="fixed"):

        # Fixed size chunking
        if strategy == "fixed":
            return CharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=0
            )

        # Overlapping chunking
        if strategy == "overlap":
            return RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )

        # Large context chunking
        if strategy == "large":
            return CharacterTextSplitter(
                chunk_size=1200,
                chunk_overlap=200
            )

        # Semantic chunking (paragraph based)
        if strategy == "semantic":
            return RecursiveCharacterTextSplitter(
                separators=["\n\n"],
                chunk_size=800
            )

        # Section based chunking (header detection)
        if strategy == "section":
            return RecursiveCharacterTextSplitter(
                separators=["\n#", "\n##", "\n###"],
                chunk_size=1000
            )

        # Table aware chunking (split by rows)
        if strategy == "table":
            return RecursiveCharacterTextSplitter(
                separators=["\n|", "\n,"],
                chunk_size=1500
            )

        raise ValueError("Invalid chunk strategy")