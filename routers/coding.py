from fastapi import APIRouter
import schemas
from graph import run_coding_assistant

router = APIRouter(
    prefix="/coding"  # All endpoints start with /coding
)


@router.post("/generate", response_model=schemas.CodingResponse)
async def generate_code(request: schemas.CodingRequest):
    """Generate Python code from a plain English description.

    The LangGraph agent will:
    1. Generate code based on the request.
    2. Execute it to check for errors.
    3. Automatically fix and retry if needed (up to 3 attempts).
    """
    result = run_coding_assistant(request.question)

    return schemas.CodingResponse(
        code=result["code"],
        output=result["output"],
        success=result["success"],
        iterations=result["iterations"],
    )
