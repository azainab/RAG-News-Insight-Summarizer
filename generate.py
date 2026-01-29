from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever


class GenerateResponse:
    def __init__(self, retriever: VectorStoreRetriever) -> None:
        """Initialize the generator with retriever and output parser."""
        self.retriever = retriever
        self.output_parser = StrOutputParser()

    def create_rag_chain(self, model):
        """
        This function should return a chain object with the following structure:

        - Using the retriever to fetch relevant context
        - Combining the context with the query
        - Passing this to the language model

        Note: Ensure that the first part of the chain includes both 'context'
        and 'query' keys.
        """
        prompt = ChatPromptTemplate.from_template(
            (
                "You are a helpful news assistant.\n"
                "Use the provided context to answer the user's question.\n\n"
                "Context:\n{context}\n\n"
                "Question: {query}\n\n"
                "Answer in a concise, well-structured paragraph."
            )
        )

        # Map query -> {"context": retrieved_docs, "query": query}
        rag_chain = (
                {
                    "context": self.retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)),
                    "query": RunnablePassthrough(),
                }
                | prompt
                | model
                | self.output_parser
        )
        return rag_chain

    def generate_relevant_text(self, query: str, rag_chain) -> str:
        """
        Query the RAG chain to get response and return it.

        IMPORTANT:
        - Empty queries or queries shorter than 10 characters MUST be rejected
          with ValueError.
        - The exact error message should be: "Query too short."

        Raises:
            ValueError: If query is empty or too short (less than 10 characters)
        """
        if not query or len(query.strip()) < 10:
            raise ValueError("Query too short.")

        # invoke chain with query; the chain handles retrieval + generation
        response = rag_chain.invoke(query.strip())
        return response
