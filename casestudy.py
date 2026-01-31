import os
from typing import List

import pdfplumber
from fastapi import FastAPI
from pydantic import BaseModel

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENT_FOLDER = "."
TOP_K = 3




class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]


# ======================
# DOCUMENT LOADING
# ======================

def load_documents(folder_path: str) -> List[str]:
    documents = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            with pdfplumber.open(os.path.join(folder_path, filename)) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

                documents.append(text)

    return documents


def chunk_text(text: str, chunk_size: int = 400) -> List[str]:
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))

    return chunks



class VectorStore:
    def __init__(self, chunks: List[str]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.vectors = self.vectorizer.fit_transform(chunks)

    def search(self, query: str, top_k: int):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.vectors)[0]

        best_indices = scores.argsort()[-top_k:][::-1]
        return [(self.chunks[i], scores[i]) for i in best_indices]




def answer_question(question: str, store: VectorStore):
    results = store.search(question, TOP_K)
    filtered = [chunk for chunk, score in results if score > 0.1]

    if not filtered:
        return "Not found in provided documents.", []

    answer = "\n\n---\n\n".join(filtered)
    return answer, filtered



app = FastAPI(title="Extractive 10-K MCP Server")

documents = load_documents(DOCUMENT_FOLDER)

chunks = []
for doc in documents:
    chunks.extend(chunk_text(doc))

vector_store = VectorStore(chunks)


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    answer, sources = answer_question(request.question, vector_store)

    return AnswerResponse(answer=answer, sources=sources)
