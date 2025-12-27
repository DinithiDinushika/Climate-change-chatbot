# =========================
# %% Imports
# =========================
import os
import re
from urllib import response

import streamlit as st
import chromadb
from pypdf import PdfReader

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    SentenceTransformersTokenTextSplitter
)

from huggingface_hub import InferenceClient
from dotenv import load_dotenv

# =========================
# %% Load environment variables
# =========================
load_dotenv()

# =========================
# %% Hugging Face Config
# =========================
HF_TOKEN = os.environ["HF_TOKEN"]
HF_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

hf_client = InferenceClient(
    model=HF_MODEL,
    token=HF_TOKEN
)

# =========================
# %% Configuration
# =========================
PDF_PATH = "data/IPCC_AR6_WGII_TechnicalSummary.pdf"
CHROMA_PATH = "db"
COLLECTION_NAME = "ipcc"

# =========================
# %% Initialize Chroma
# =========================
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

# =========================
# %% Build Vector DB (Only Once)
# =========================
def build_vector_db():
    if chroma_collection.count() > 0:
        print("✅ Vector DB already exists. Skipping creation.")
        return

    print("🚀 Building Vector Database...")

    reader = PdfReader(PDF_PATH)
    ipcc_texts = [page.extract_text().strip() for page in reader.pages]

    ipcc_texts = ipcc_texts[5:-5]

    cleaned_texts = []
    for text in ipcc_texts:
        text = re.sub(r'\d+\nTechnical Summary', '', text)
        text = re.sub(r'\nTS', '', text)
        text = re.sub(r'TS\n', '', text)
        cleaned_texts.append(text)

    char_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )

    char_chunks = char_splitter.split_text("\n\n".join(cleaned_texts))

    token_splitter = SentenceTransformersTokenTextSplitter(
        tokens_per_chunk=256,
        chunk_overlap=50
    )

    token_chunks = []
    for chunk in char_chunks:
        try:
            token_chunks.extend(token_splitter.split_text(chunk))
        except Exception:
            continue

    ids = [str(i) for i in range(len(token_chunks))]
    chroma_collection.add(
        ids=ids,
        documents=token_chunks
    )

    print(f"✅ Vector DB created with {len(token_chunks)} chunks")

# =========================
# %% RAG Function (Hugging Face)
# =========================
def rag(query, n_results=3):
    results = chroma_collection.query(
        query_texts=[query],
        n_results=n_results
    )

    docs = results["documents"][0]
    context = "\n\n".join(docs)

    prompt = f"""
You are a climate change expert.

INSTRUCTIONS:
- Answer using ONLY the information in the document.
- Do NOT use external knowledge.
- If the answer is not present, say:
  "The provided document does not contain this information."

DOCUMENT:
{context}

QUESTION:
{query}

ANSWER:
"""

   # Use chat() with messages
    response = hf_client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.2
    )

    # Extract the generated text
    answer = response.choices[0].message.content

    return answer, docs

# =========================
# %% Streamlit UI
# =========================
def main():
    st.set_page_config(page_title="Climate Change RAG Chatbot")
    st.header("🌍 Climate Change Chatbot (IPCC AR6)")

    user_query = st.text_input(
        label="",
        placeholder="Ask a question about climate change..."
    )

    if user_query:
        with st.spinner("Thinking..."):
            answer, raw_docs = rag(user_query)

        st.subheader("📚 Retrieved Evidence")
        for i, doc in enumerate(raw_docs):
            st.text(f"Chunk {i+1}: {doc[:100]}...")

        st.subheader("🤖 Answer")
        st.write(answer)

# =========================
# %% Run App
# =========================
if __name__ == "__main__":
    build_vector_db()
    main()
