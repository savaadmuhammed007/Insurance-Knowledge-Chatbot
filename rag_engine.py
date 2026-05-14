import os
import numpy as np
import faiss
import tiktoken
from pypdf import PdfReader

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
os.environ["OPENAI_API_KEY"]= os.getenv("OPENAI_API_KEY","")
client = OpenAI()

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

def read_pdf(path):

    reader = PdfReader(path)

    text = ""

    for page in reader.pages:
        text += page.extract_text()

    return text

# --------------------
# CHUNK TEXT
# --------------------
def chunk_text(text: str, chunk_tokens: int = 450, overlap_tokens: int = 80):

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)

    chunks = []
    start = 0

    while start < len(tokens):

        end = start + chunk_tokens

        chunk = enc.decode(tokens[start:end])
        chunks.append(chunk)

        start = end - overlap_tokens
    

    return chunks

# --------------------
# CREATE EMBEDDINGS
# --------------------
def embed_texts(texts: list[str]) -> np.ndarray:

    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )

    vectors = [item.embedding for item in resp.data]

    return np.array(vectors, dtype="float32")


def build_index(vectors):

    dimensions = vectors.shape[1]
    index = faiss.IndexFlatL2(dimensions)
    index.add(vectors) # type: ignore
    return index

def embed_query(query):

    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=[query]
    )

    vector = np.array(resp.data[0].embedding, dtype="float32")
    return vector.reshape(1, -1) 


def retrieve(query, index, chunks, k=4): #k is th no. of result to retrieve

    query_vector = embed_query(query) #this converts question into vector embedding
    scores, ids=index.search(query_vector, k) #this search the index for the most similar vectors to the query vector and returns their scores and indices

    results = [] 
    for i in ids[0]:
        if i == -1: #if no more similar vectors are found, break the loop
            continue
        results.append(chunks[i]) #append the corresponding chunk of text to the results list using the index i
    return results

def generate_answer(question, retrieved_chunks):
    context = "\n\n".join(retrieved_chunks) #this joins the retrieved chunks of text into a single string with two newlines between each chunk

    prompt = f"Use the following context to answer the question:\n\nContext:\n{context} \n\nQuestion: {question} \nAnswer:"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0.7,
    )

    content = response.choices[0].message.content
    return content.strip() if content is not None else ""