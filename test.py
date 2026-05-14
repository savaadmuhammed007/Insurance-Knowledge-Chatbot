import os
import numpy as np
import faiss
import tiktoken

from fastapi import FastAPI
from pydantic import BaseModel

from pypdf import PdfReader
from openai import OpenAI


# -----------------------------
# CONFIG
# -----------------------------

EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

client = OpenAI()

app = FastAPI(title="RAG Insurance Chatbot API")


# -----------------------------
# REQUEST MODEL
# -----------------------------

class QuestionRequest(BaseModel):
    question: str


# -----------------------------
# READ PDF
# -----------------------------

def read_pdf(path):

    reader = PdfReader(path)

    text = ""

    for page in reader.pages:
        text += page.extract_text() + "\n"

    return text


# -----------------------------
# CHUNK TEXT
# -----------------------------

def chunk_text(text, chunk_tokens=450, overlap_tokens=80):

    enc = tiktoken.get_encoding("cl100k_base")

    tokens = enc.encode(text)

    chunks = []

    start = 0

    while start < len(tokens):

        end = start + chunk_tokens

        chunk = enc.decode(tokens[start:end])

        chunks.append(chunk)

        start = end - overlap_tokens

        if start < 0:
            start = 0

    return chunks


# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------

def embed_texts(texts):

    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts
    )

    vectors = [d.embedding for d in resp.data]

    return np.array(vectors).astype("float32")


# -----------------------------
# BUILD VECTOR INDEX
# -----------------------------

def build_index(vectors):

    dimension = vectors.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(vectors)

    return index


# -----------------------------
# EMBED QUERY
# -----------------------------

def embed_query(query):

    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=[query]
    )

    vector = np.array(resp.data[0].embedding).astype("float32")

    return vector.reshape(1, -1)


# -----------------------------
# RETRIEVE CHUNKS
# -----------------------------

def retrieve(query, index, chunks, k=4):

    qvec = embed_query(query)

    scores, ids = index.search(qvec, k)

    results = []

    for i in ids[0]:

        if i == -1:
            continue

        results.append(chunks[i])

    return results


# -----------------------------
# GENERATE ANSWER
# -----------------------------

def generate_answer(question, retrieved_chunks):

    context = "\n\n---\n\n".join(retrieved_chunks)

    prompt = f"""
Answer the question using ONLY the context below.


"""

    resp = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    return resp.output_text


# -----------------------------
# LOAD KNOWLEDGE BASE
# (RUNS WHEN SERVER STARTS)
# -----------------------------

PDF_PATH = "data/knowledge.pdf"

text = read_pdf(PDF_PATH)

chunks = chunk_text(text)

vectors = embed_texts(chunks)

index = build_index(vectors)


# -----------------------------
# FASTAPI ENDPOINT
# -----------------------------

@app.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question

    retrieved = retrieve(question, index, chunks)

    answer = generate_answer(question, retrieved)

    return {
        "question": question,
        "answer": answer,
        "sources": retrieved
    }