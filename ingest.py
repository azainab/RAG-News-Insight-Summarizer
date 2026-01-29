from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
from langchain_core.documents import Document
import os


class ArticleLoader:
    """Utility class for loading and chunking article documents."""

    def __init__(self, path: str) -> None:
        """Initialise file path."""
        self.path = path

    def document_load(self) -> List[Document]:
        """
        Load articles from data/articles.txt text file.

        Must return a list of Document objects.
        Raise FileNotFoundError if the file is not found.
        """
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"File not found at path: {self.path}")

        loader = TextLoader(self.path, encoding="utf-8")
        documents = loader.load()
        return documents

    def create_chunks(self, documents: List[Document]) -> List[Document]:
        """
        Split the documents into chunks of size 500 and overlap of 50.
        Returns the created chunks.
        """
        if not documents:
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )
        chunks = text_splitter.split_documents(documents)
        return chunks
    