from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
import google.generativeai as genai
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid
from dotenv import load_dotenv
from agents import Agent, Runner, set_tracing_disabled, OpenAIChatCompletionsModel
import os
from openai import AsyncOpenAI

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

set_tracing_disabled(True)

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client
)

agent = Agent(
    name="RAG Agent",
    instructions="""You are a retrieval-augmented generation (RAG) agent. Use the provided context to answer the user's query accurately and concisely. If the context does not contain relevant information, respond with "I don't know."
""", 
    model=model
)

async def get_answer(query: str, context: str) -> str:
    result = await Runner.run(agent, query, context=context)
    print(result.final_output)
    return result.final_output



# Initialize FastAPI app
app = FastAPI(
    title="RAG Chat API",
    description="Retrieval-Augmented Generation API with Qdrant and Gemini",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")

# Validate environment variables
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY environment variable is required")
if not QDRANT_URL:
    raise ValueError("QDRANT_URL environment variable is required")
if not QDRANT_API_KEY:
    raise ValueError("QDRANT_API_KEY environment variable is required")

# Initialize Gemini
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Qdrant client
qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

# Embedding configuration
EMBEDDING_MODEL = "models/text-embedding-004"
EMBEDDING_DIMENSION = 768  # Using truncated dimension for efficiency
CHAT_MODEL = "gemini-2.0-flash"


# Pydantic models
class Document(BaseModel):
    text: str
    metadata: Optional[dict] = {}


class Query(BaseModel):
    question: str
    top_k: Optional[int] = 3


class ChatRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3
    use_history: Optional[bool] = False
    conversation_id: Optional[str] = None


class DocumentResponse(BaseModel):
    id: str
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict]


# Helper functions
def get_embedding(text: str) -> List[float]:
    """Generate embedding using Gemini embedding model"""
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_document",
        )
        return result['embedding']
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")


def get_query_embedding(text: str) -> List[float]:
    """Generate embedding for query"""
    try:
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_query",
        )
        return result['embedding']
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query embedding generation failed: {str(e)}")


def ensure_collection_exists():
    """Create collection if it doesn't exist"""
    try:
        collections = qdrant_client.get_collections().collections
        collection_names = [col.name for col in collections]
        
        if COLLECTION_NAME not in collection_names:
            qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIMENSION,
                    distance=Distance.COSINE
                )
            )
            return {"message": "Collection created"}
        return {"message": "Collection already exists"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Collection creation failed: {str(e)}")



# API Routes
@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "RAG Chat API",
        "endpoints": {
            "add_document": "/documents",
            "query": "/query",
            "chat": "/chat",
            "list_documents": "/documents/list"
        }
    }


@app.post("/documents", response_model=DocumentResponse)
async def add_document(document: Document):
    """Add a document to the vector database"""
    try:
        # Ensure collection exists
        ensure_collection_exists()
        
        # Generate embedding
        embedding = get_embedding(document.text)
        
        # Generate unique ID
        doc_id = str(uuid.uuid4())
        
        # Create point
        point = PointStruct(
            id=doc_id,
            vector=embedding,
            payload={
                "text": document.text,
                **(document.metadata or {})
            }
        )
        
        # Upload to Qdrant
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=[point]
        )
        
        return DocumentResponse(
            id=doc_id,
            message="Document added successfully"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents/batch")
async def add_documents_batch(documents: List[Document]):
    """Add multiple documents at once"""
    try:
        ensure_collection_exists()
        
        points = []
        doc_ids = []
        
        for document in documents:
            embedding = get_embedding(document.text)
            doc_id = str(uuid.uuid4())
            doc_ids.append(doc_id)
            
            point = PointStruct(
                id=doc_id,
                vector=embedding,
                payload={
                    "text": document.text,
                    **(document.metadata or {})
                }
            )
            points.append(point)
        
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        
        return {
            "ids": doc_ids,
            "message": f"{len(documents)} documents added successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint with RAG"""
    try:
        # Generate query embedding
        query_embedding = get_query_embedding(request.question)
        
        # Search in Qdrant using query_points
        search_results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=request.top_k or 3
        ).points
        
        # Prepare context from search results
        context_parts = []
        sources = []
        
        for i, result in enumerate(search_results, 1):
            payload = result.payload or {}
            context_parts.append(f"[Source {i}] {payload.get('text')}")
            sources.append({
                "id": result.id,
                "score": float(result.score),
                "text": payload.get("text"),
                "metadata": {k: v for k, v in payload.items() if k != "text"}
            })
        
        context = "\n\n".join(context_parts)
        
        # Generate answer
        answer = await get_answer(request.question, context)
        
        # Generate or use conversation ID
        
        return ChatResponse(
            answer=answer,
            sources=sources,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))





# For local testing
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)