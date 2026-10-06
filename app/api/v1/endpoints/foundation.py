import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.core.observability import log_duration
from app.schemas.book import BookClassifierRequest, BookClassifierResponse, LLMProviderEnum
from app.services.anthropic_ai_service import AnthropicAIService
from app.services.google_ai_service import GoogleAIService
from app.services.open_ai_service import OpenAIService

router = APIRouter(prefix='/foundation', tags=['Foundation Model'])

logger = logging.getLogger(__name__)


@router.post(
	'/book/verify',
	response_model=BookClassifierResponse,
	status_code=status.HTTP_200_OK,
)
def classify_book(
	request: BookClassifierRequest,
	settings: Annotated[Settings, Depends(get_settings)],
) -> BookClassifierResponse:
	try:
		if request.provider == LLMProviderEnum.OPENAI:
			service = OpenAIService(settings)
		elif request.provider == LLMProviderEnum.GOOGLE:
			service = GoogleAIService(settings)
		else:
			service = AnthropicAIService(settings)
		with log_duration(
			logger,
			'service_call_completed',
			operation='classify_book',
			provider=request.provider.value,
		):
			return service.classify_book(request)
	except Exception as exc:
		logger.exception(
			'book_classification_failed',
			extra={'provider': request.provider.value, 'error_type': type(exc).__name__},
		)
		raise HTTPException(
			status_code=status.HTTP_502_BAD_GATEWAY,
			detail='Book classification request failed.',
		) from exc
