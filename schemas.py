from pydantic import BaseModel


class CodingRequest(BaseModel):
    """What the frontend sends to us."""
    question: str  # The user's request in plain English


class CodingResponse(BaseModel):
    """What we send back to the frontend."""
    code: str           # The final generated Python code
    output: str         # The output from running the code
    success: bool       # True if the code ran without errors
    iterations: int     # How many attempts it took (1 = first try worked)
