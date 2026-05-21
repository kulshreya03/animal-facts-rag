import fitz 
import re
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import os
from qdrant_client.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv
load_dotenv()

# Data Intake
pdf_path = "animal-facts.pdf"
doc = fitz.open(pdf_path)

#Chunking
chunks = []
for page_num, page in enumerate(doc):

    text = page.get_text("text")

    # Remove excessive spaces/newlines
    text = re.sub(r'\n+', '\n', text)

    # Split by headings (capitalized lines)
    sections = re.split(r'\n(?=[A-Z][A-Za-z ]+\n)', text)

    for section in sections:
        cleaned = section.strip()

        if cleaned:
            chunks.append({
                "page": page_num + 1,
                "text": cleaned
            })
#print(chunks[1])

#Embedding
model = SentenceTransformer("all-MiniLM-L6-v2")
texts = [chunk["text"] for chunk in chunks]
embeddings = model.encode(texts)
#print(embeddings.shape) -> (34,384)

#Vector Storage
client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
collection_name = "animal_facts"
VECTOR_SIZE = 384

collections = client.get_collections().collections
names = [c.name for c in collections]
if collection_name not in names:
    client.create_collection(
        collection_name=collection_name,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )
    
points = []
for id, (chunk,embedding) in enumerate(zip(chunks, embeddings)):
    point = PointStruct(
        id=id,
        vector=embedding.tolist(),
        payload={
            "page": chunk["page"],
            "text": chunk["text"]
        }
    )

    points.append(point)

client.upsert(
    collection_name=collection_name,
    points=points
)

print("Embeddings stored successfully!")