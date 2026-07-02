from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from src.ingestion.pipeline import ingest_document

router = APIRouter()


@router.post("/ingest")
async def ingest(thread_id: str = Form(...), file: UploadFile = File(...)):
    file_bytes = await file.read()
    try:
        meta = ingest_document(file_bytes, thread_id, filename=file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return meta
