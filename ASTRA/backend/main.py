import os
import re
import json
import fitz
import numpy as np
import faiss
import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="ASTRA RAG API",
    description="An API for document summarization, querying, and quiz generation using RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
dimension = 384
index = faiss.IndexFlatL2(dimension)
doc_store = []
document_name = None

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {GROQ_API_KEY}",
    "Content-Type": "application/json"
}

def call_groq(messages, model="llama3-8b-8192", temperature=0.2):
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not configured.")
    
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature
    }
    
    try:
        response = requests.post(GROQ_URL, headers=HEADERS, json=payload)
        response.raise_for_status()
        
        try:
            result = response.json()
            if "choices" in result and result["choices"]:
                return result["choices"][0]["message"]["content"]
            else:
                # Handle cases where Groq returns a valid JSON but without choices
                error_detail = result.get("error", {}).get("message", "No choices in response.")
                raise HTTPException(status_code=500, detail=f"API Error: {error_detail}")
        except json.JSONDecodeError:
            # Handle cases where the response is not valid JSON
            raise HTTPException(status_code=500, detail=f"Failed to decode API response. Response text: {response.text}")

    except requests.exceptions.RequestException as e:
        # Handle network errors or HTTP error codes
        raise HTTPException(status_code=500, detail=f"API request failed: {e}")

def chunk_text(text, size=350, overlap=50):
    words = re.split(r'\s+', text)
    if not words:
        return []
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i + size])
        chunks.append(chunk)
    return chunks

def clean_json_response(text: str):
    match = re.search(r'```(json)?(.*)```', text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(2).strip()
    return text.strip()

def check_document_is_loaded():
    if not doc_store or index.ntotal == 0:
        raise HTTPException(status_code=400, detail="No document has been uploaded. Please upload a document first.")

@app.get("/", summary="Root endpoint to check API status")
async def read_root():
    return {"message": "Welcome to the ASTRA RAG API. The server is running."}

@app.post("/upload", summary="Upload and process a PDF document")
async def upload_document(file: UploadFile = File(...)):
    global index, doc_store, document_name

    index.reset()
    doc_store.clear()
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    with open(file_path, "wb") as f:
        f.write(await file.read())
        
    try:
        doc = fitz.open(file_path)
        all_chunks = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                all_chunks.extend(chunk_text(text))
        
        if not all_chunks:
            raise HTTPException(status_code=400, detail="Could not extract any text from the document.")

        embeddings = embedding_model.encode(all_chunks, show_progress_bar=True)
        index.add(np.array(embeddings, dtype=np.float32))
        doc_store.extend(all_chunks)
        document_name = file.filename
        
        return {
            "status": "success",
            "filename": document_name,
            "chunks_added": len(doc_store)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process file: {e}")

@app.post("/query", summary="Ask a question about the uploaded document")
async def query_document(query: str = Form(...)):
    check_document_is_loaded()
    
    query_embedding = embedding_model.encode([query])
    D, I = index.search(np.array(query_embedding, dtype=np.float32), k=3)
    
    context = "\n---\n".join([doc_store[i] for i in I[0] if i != -1])
    
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Answer the user's question based *only* on the provided context. If the answer is not in the context, state that you cannot find the answer in the document."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    ]
    
    answer = call_groq(messages)
    return {"query": query, "answer": answer}

@app.post("/summarize", summary="Generate a summary of the document")
async def summarize_document():
    check_document_is_loaded()
    
    full_text = " ".join(doc_store)
    max_length = 12000 
    truncated_text = full_text[:max_length]
    
    messages = [
        {"role": "system", "content": "You are an expert summarizer. Provide a concise but comprehensive summary of the following text."},
        {"role": "user", "content": f"Please summarize this document:\n\n{truncated_text}"}
    ]
    
    summary = call_groq(messages, model="llama3-70b-8192")
    return {"filename": document_name, "summary": summary}

@app.post("/generate-quiz", summary="Generate a quiz from the document")
async def generate_quiz():
    check_document_is_loaded()
    
    full_text = " ".join(doc_store)
    max_length = 12000
    truncated_text = full_text[:max_length]
    
    prompt = f"""
    Based on the following document context, generate a JSON array of 5 unique multiple-choice questions (MCQs).
    Each object in the array must have three keys: "question" (a string), "options" (an array of 4 strings), and "answer" (the correct string from the options).
    Do not output any text or markdown formatting outside of the main JSON array.

    Context:
    {truncated_text}
    """
    
    messages = [
        {"role": "system", "content": "You are a quiz generation bot. You will only output a valid JSON array based on the user's request."},
        {"role": "user", "content": prompt}
    ]
    
    raw_response = call_groq(messages, model="llama3-70b-8192")
    
    try:
        cleaned_response = clean_json_response(raw_response)
        quiz_data = json.loads(cleaned_response)
        return JSONResponse(content=quiz_data)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Failed to generate a valid JSON quiz. The model returned a malformed response.",
        )

