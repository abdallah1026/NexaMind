from fastapi import FastAPI
from dotenv import load_dotenv
import os

load_dotenv()

app = FastAPI(
    title="NexaMind Finance AI",
    description="AI-powered financial intelligence for business companies",
    version="0.1.0"
)

@app.get("/")
async def root():
    return {
        "message": "Welcome to NexaMind Finance AI",
        "status": "operational",
        "version": "0.1.0"
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}

# Import routers later
# app.include_router(finance_router, prefix="/api/v1/finance", tags=["finance"])