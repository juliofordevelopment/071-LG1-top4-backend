from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load .env file so OPENAI_API_KEY is available
load_dotenv()

app = FastAPI()

# Include the coding assistant router
from routers import coding
app.include_router(coding.router)

# CORS: allow the frontend (running on port 3000) to call our backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    return {"message": "LangGraph Coding Assistant API is running!"}
