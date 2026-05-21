# Animal Facts RAG

A simple Retrieval-Augmented Generation (RAG) pipeline for answering animal-related questions using a PDF data source, sentence embeddings, a Qdrant vector store, and Google Gemini for generation.

## Project Overview

This repository builds a minimal RAG system that:
- reads an animal facts PDF,
- splits it into text chunks,
- generates vector embeddings for each chunk,
- stores the embeddings in Qdrant,
- performs similarity search on a user query,
- passes retrieved context to Google Gemini to generate an answer.

## Files

- `main.py`
  - Ingests `animal-facts.pdf`.
  - Extracts text from each PDF page.
  - Chunks text by headings.
  - Generates embeddings with `sentence-transformers`.
  - Stores vectors in a Qdrant collection named `animal_facts`.

- `llm.py`
  - Initializes the Google Gemini LLM via `langchain_google_genai`.
  - Uses the `gemini-2.5-flash-lite` model.

- `retrieval.py`
  - Loads the Qdrant vector store.
  - Encodes a user query into an embedding.
  - Retrieves the top 3 most similar text chunks.
  - Builds a prompt with retrieved context.
  - Sends the prompt to the LLM and prints the generated answer.

- `requirements.txt`
  - Lists Python dependencies needed to run the project.

## Tech Stack

- Python 3.x
- `python-dotenv` for environment variables
- `pymupdf` for PDF text extraction
- `sentence-transformers` for sentence embeddings
- `qdrant-client` for vector storage and similarity search
- `langchain` + `langchain-google-genai` for LLM orchestration
- Google Gemini (`gemini-2.5-flash-lite`) as the generative model

## Features

- PDF ingestion and text chunking
- Embedding generation for semantic search
- Vector database storage in Qdrant
- Retrieval-based context construction
- LLM answer generation based on retrieved facts
- Concise, context-grounded responses
- Langsmith for tracing and debugging

## Setup

1. Clone the repository.

2. Create a Python environment and activate it.

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies.

   ```bash
   pip install -r requirements.txt
   ```

4. Add your environment variables.

   Create a `.env` file in the project root or export the variables directly:

   ```env
   QDRANT_URL=<your-qdrant-url>
   QDRANT_API_KEY=<your-qdrant-api-key>
   ```

5. Place `animal-facts.pdf` in the project root.

6. Ensure your Google AI/Vertex credentials are configured if required by `langchain-google-genai`.

## Usage

### 1. Build the vector store

Run the ingestion script to create embeddings and upload them to Qdrant:

```bash
python main.py
```

This will:
- read `animal-facts.pdf`
- chunk the text
- generate embeddings
- create a Qdrant collection if needed
- upload points to Qdrant

### 2. Query the data

Run the retrieval script to ask a question:

```bash
python retrieval.py
```

Then enter your query when prompted.

## Workflow

1. `main.py` extracts and indexes PDF data.
2. Embeddings are stored in Qdrant.
3. `retrieval.py` accepts a user query.
4. The query is embedded and matched against stored vectors.
5. Relevant chunks are collected into a prompt context.
6. The prompt is sent to Google Gemini.
7. The generated response is printed.

## Notes

- `main.py` currently uses a heading-based chunking approach by splitting on capitalized lines.
- `retrieval.py` retrieves the top 3 results from Qdrant and combines them into the LLM prompt.
- The LLM prompt instructs the model to answer only from the provided context.