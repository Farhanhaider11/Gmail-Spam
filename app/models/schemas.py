from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000, description="Raw email text")

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Text input must not be empty.")
        return cleaned


class PredictionResponse(BaseModel):
    prediction: str
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

