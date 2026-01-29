# Movie Search and Q&A System Using RAG

## Problem Description

Lets create a **News Search and Question-Answering system** using Retrieval-Augmented Generation (RAG) that allows users to search for news articles and ask questions about them. The system should use a combination of vector search and language models to provide accurate and contextual responses.

## Requirements

### 1. Data Processing

- Use the provided articles dataset sample (1000 articles)
- Process news article information
- Create embeddings for efficient search

### 2. Core Features

- Search for news articles by description
- Answer questions about specific news articles
- Handle natural language queries effectively

### 3. Technical Requirements

- Use LangChain for RAG implementation
- Use FAISS for vector storage
- Use OpenAI's GPT-4 (use `gpt-4o-mini`) for text generation

### 4. Implementation Details

- Let's Implement proper error handling
- Let's Ensure efficient vector search

## Tasks associated with the system

1. `ingest.py` contains the `ArticleLoader` class
2. `retrieve.py` contains the `ArticleRetriever` class
3. `generate.py` contains the `GenerateResponse` class
4. We will add tests to make sure it passes all the features

> **Note:** Lets also make sure the code Implements proper error handling for `FileNotFoundError` as this scenario will covered in the unit tests.

## Sample Data Format

"text"
KARACHI: State Bank of Pakistan (SBP) governor on Thursday urged the country’s Islamic banks to develop ways to reward their customers in line with a surge in the sector’s profitability
New York: Oil tumbled to near a six-year low Wednesday as US crude stocks soared to a record high, sparking fresh fears over the growing global supply glut. US benchmark West Texas Intermediate (WTI)

## Commands

Use the following commands to work with this package:

    virtualenv venv && source venv/bin/activate
    pip install -r requirements.txt

    ### Run tests

python3 -m pytest

    ### Run app

streamlit run app.py --server.port 8000

    undefined