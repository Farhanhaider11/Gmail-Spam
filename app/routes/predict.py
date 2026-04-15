import logging

from fastapi import APIRouter, HTTPException, status

from app.models.schemas import PredictionRequest, PredictionResponse
from app.services.model_service import model_service

logger = logging.getLogger(__name__)

router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict_email(payload: PredictionRequest) -> PredictionResponse:
    try:
        result = model_service.predict(payload.text)
        logger.info("Prediction completed with label=%s", result["prediction"])
        return PredictionResponse(**result)
    except RuntimeError as exc:
        logger.exception("Model service is unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected prediction failure.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an internal error.",
        ) from exc

