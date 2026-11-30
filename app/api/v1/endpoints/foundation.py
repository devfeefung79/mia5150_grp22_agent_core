import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.core.config import Settings, get_settings
from app.core.observability import experiment_trace_metadata, log_duration, trace_operation
from app.core.run_config import build_run_config
from app.schemas.book import BookClassifierRequest, BookClassifierResponse, LLMProviderEnum
from app.services.anthropic_ai_service import AnthropicAIService
from app.services.google_ai_service import GoogleAIService
from app.services.open_ai_service import OpenAIService
from app.services.opencode_service import OpenCodeAIService

router = APIRouter(prefix='/foundation', tags=['Foundation Model'])

logger = logging.getLogger(__name__)


@router.post(
	'/book/verify',
	response_model=BookClassifierResponse,
	status_code=status.HTTP_200_OK,
)
def classify_book(
	request: BookClassifierRequest,
	http_request: Request,
	http_response: Response,
	settings: Annotated[Settings, Depends(get_settings)],
) -> BookClassifierResponse:
	try:
		if request.provider == LLMProviderEnum.OPENAI:
			service = OpenAIService(settings)
		elif request.provider == LLMProviderEnum.GOOGLE:
			service = GoogleAIService(settings)
		elif request.provider == LLMProviderEnum.ANTHROPIC:
			service = AnthropicAIService(settings)
		elif request.provider == LLMProviderEnum.OPENCODE:
			service = OpenCodeAIService(settings)
		else:
			raise HTTPException(
				status_code=status.HTTP_400_BAD_REQUEST,
				detail=f'Unsupported provider: {request.provider}',
			)
		with trace_operation(
			settings,
			'classify-book',
			{'book': request.book_metadata},
			provider=request.provider.value,
			feature='foundation',
			**experiment_trace_metadata(http_request.headers),
		) as trace:
			with log_duration(
				logger,
				'service_call_completed',
				operation='classify_book',
				provider=request.provider.value,
			):
				response = service.classify_book(request)
			model_override = (
				request.opencode_model.value
				if request.provider == LLMProviderEnum.OPENCODE
				and request.opencode_model is not None
				else None
			)
			response.run_config = build_run_config(
				settings, request.provider.value, model_override=model_override
			)
			if trace is not None:
				trace.update(
					output=response.result.model_dump(mode='json'),
					metadata=response.run_config.model_dump(mode='json'),
				)
				http_response.headers['X-Langfuse-Trace-ID'] = trace.trace_id
			return response
	except Exception as exc:
		logger.exception(
			'book_classification_failed',
			extra={'provider': request.provider.value, 'error_type': type(exc).__name__},
		)
		raise HTTPException(
			status_code=status.HTTP_502_BAD_GATEWAY,
			detail='Book classification request failed.',
		) from exc
