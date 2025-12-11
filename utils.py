import os
import io
import math
import time
import numpy as np
import openai
from PyPDF2 import PdfReader

def extract_text_from_pdf(uploaded_file):
    """
    uploaded_file: a file-like object from Streamlit's file_uploader
    returns combined text from all pages
    """
    reader = PdfReader(uploaded_file)
    texts = []
    for page in reader.pages:
        try:
            txt = page.extract_text()
        except Exception:
            txt = ""
        if txt:
            texts.append(txt)
    return "\n\n".join(texts)

def chunk_text(text, size=1200, overlap=200):
    """
    splits text into overlapping chunks (by characters) to preserve context
    """
    chunks = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + size, text_length)
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if start >= text_length:
            break
    return chunks

def get_openai_key():
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable or paste it into the sidebar.")
    return key

def get_embeddings(texts, model="text-embedding-3-small"):
    """
    texts: list of strings
    returns list of embeddings (numpy arrays)
    """
    openai.api_key = get_openai_key()
    # call embeddings in batches
    embeddings = []
    for i in range(0, len(texts), 16):
        batch = texts[i:i+16]
        resp = openai.Embedding.create(input=batch, model=model)
        for item in resp["data"]:
            embeddings.append(np.array(item["embedding"], dtype=np.float32))
    return embeddings

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def semantic_search(query_emb, doc_embeddings, chunks, top_k=3):
    """
    returns top_k chunk texts most similar to query_emb
    """
    scores = [float(cosine_sim(query_emb, de)) for de in doc_embeddings]
    idx_scores = sorted(list(enumerate(scores)), key=lambda x: x[1], reverse=True)[:top_k]
    return [chunks[idx] for idx, sc in idx_scores]

def call_chat_completion(prompt, model="gpt-3.5-turbo", temperature=0.2, max_tokens=600):
    openai.api_key = get_openai_key()
    # ChatCompletion API call
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"user","content":prompt}],
            temperature=temperature,
            max_tokens=max_tokens
        )
        return resp["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"Error calling OpenAI API: {e}"
