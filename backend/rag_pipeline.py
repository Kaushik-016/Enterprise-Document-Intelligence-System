import fitz  # PyMuPDF — for reading PDFs
import faiss
import numpy as np
import os
import pickle
from sentence_transformers import SentenceTransformer

# Load the embedding model once when this file is imported
# This model converts text → vectors (numbers)
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# We'll store our FAISS index and text chunks in memory
faiss_index = None
stored_chunks = []

def extract_text_from_pdf(pdf_path):
    """
    Opens a PDF file and extracts all text from every page.
    Returns one big string of all the text.
    """
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text

def split_into_chunks(text, chunk_size=500, overlap=100):
    """
    Splits a long text into smaller overlapping chunks.
    
    chunk_size = 500 means each chunk has ~500 characters
    overlap = 100 means consecutive chunks share 100 characters
    
    Why overlap? So if an answer spans two chunks, we don't miss it.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap  # move forward but keep overlap
    return chunks

def build_faiss_index(chunks):
    """
    Takes a list of text chunks and:
    1. Converts each chunk into a vector (embedding)
    2. Stores all vectors in a FAISS index for fast search
    """
    global faiss_index, stored_chunks
    
    stored_chunks = chunks
    
    # Convert all chunks to vectors — this is the embedding step
    embeddings = embedder.encode(chunks, show_progress_bar=True)
    
    # Convert to float32 numpy array (FAISS requires this format)
    embeddings = np.array(embeddings).astype('float32')
    
    # Build the FAISS index
    # embeddings.shape[1] = the dimension of each vector (384 for this model)
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dimension)  # L2 = Euclidean distance
    faiss_index.add(embeddings)
    
    print(f"FAISS index built with {faiss_index.ntotal} chunks.")

def retrieve_relevant_chunks(query, top_k=3):
    """
    Given a user's question, find the top_k most relevant chunks.
    
    Steps:
    1. Convert the query into a vector
    2. Ask FAISS to find the nearest vectors (most similar chunks)
    3. Return those chunk texts
    """
    global faiss_index, stored_chunks
    
    if faiss_index is None:
        return []
    
    # Embed the query
    query_vector = embedder.encode([query]).astype('float32')
    
    # Search FAISS — returns distances and indices of top_k matches
    distances, indices = faiss_index.search(query_vector, top_k)
    
    # Get the actual text of those chunks
    relevant_chunks = [stored_chunks[i] for i in indices[0] if i < len(stored_chunks)]
    return relevant_chunks

def process_document(pdf_path):
    """
    Master function: takes a PDF path, processes it end-to-end
    and builds the FAISS index ready for querying.
    """
    print("Extracting text from PDF...")
    text = extract_text_from_pdf(pdf_path)
    
    print("Splitting into chunks...")
    chunks = split_into_chunks(text)
    print(f"Created {len(chunks)} chunks.")
    
    print("Building FAISS index...")
    build_faiss_index(chunks)
    
    return len(chunks)