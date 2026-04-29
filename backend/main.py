from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api import detect

app = FastAPI(
    title="Deep-Audio REST API",
    description="Real-Time Emergency Detection Backend",
    version="1.0.0"
)

# Allow frontend dashboard to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], # NO trailing slash! 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register endpoints
app.include_router(detect.router, prefix="/api/v1")

@app.get("/")
def health_check():
    """Simple endpoint to verify server is running."""
    return {"status": "healthy", "service": "Deep-Audio API"}