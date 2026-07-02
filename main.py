import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()  # reads .env into os.environ before anything else runs

from src.api.routes import router as api_router

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/app.log"),
        logging.StreamHandler(),  # also print to console
    ],
)

app = FastAPI(title="RAG Project")
app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
