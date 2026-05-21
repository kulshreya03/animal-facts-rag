from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from dotenv import load_dotenv
load_dotenv()
import os
from llm import llm

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
collection_name = "animal_facts"

model = SentenceTransformer("all-MiniLM-L6-v2")

#query = "Which animal hops on two legs?"
query = input("Enter your query>>")
query_embedding = model.encode(query).tolist()

results = client.query_points(
    collection_name=collection_name,
    query=query_embedding,
    limit=3
)
#print(results)
context = []
for i, point in enumerate(results.points):
    print(f"--- Result {i+1} (Score: {point.score}) ---")
    print(f"Page: {point.payload["page"]}")
    print(point.payload["text"])
    print("\n")
    context.append(f"Page: {point.payload['page']} , Text: {point.payload['text']}")
context = "\n\n".join(context)

prompt = f"""
You are an expert assistant for answering animal-related questions.

Answer the user's question ONLY using the provided context.
If the answer is not present in the context, say:
"I could not find the answer in the provided documents."

Be concise, accurate, and factual.
Do not make up information.

Context:
{context}

Question:
{query}

Answer:
"""
response = llm.invoke(prompt)
print(response.content)