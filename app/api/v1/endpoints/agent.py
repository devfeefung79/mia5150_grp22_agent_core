import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.core.config import Settings, get_settings
from app.core.observability import experiment_trace_metadata, log_duration, trace_operation
from app.schemas.audit import AgentBookVerifyResponse
from app.schemas.book import BookClassifierRequest, LLMProviderEnum
from app.services.agent_service import AgentService

router = APIRouter(prefix='/agent', tags=['Agent'])

logger = logging.getLogger(__name__)


@router.post(
	'/book/verify',
	response_model=AgentBookVerifyResponse,
	status_code=status.HTTP_200_OK,
)
async def verify_book(
	request: BookClassifierRequest,
	http_request: Request,
	http_response: Response,
	settings: Annotated[Settings, Depends(get_settings)],
) -> AgentBookVerifyResponse:
	if request.provider not in (
		LLMProviderEnum.GOOGLE,
		LLMProviderEnum.OPENAI,
		LLMProviderEnum.ANTHROPIC,
		LLMProviderEnum.OPENCODE,
	):
		raise HTTPException(
			status_code=status.HTTP_400_BAD_REQUEST,
			detail='The agent supports only the google, openai, anthropic, and opencode providers.',
		)
	try:
		service = AgentService(settings)
		with trace_operation(
			settings,
			'verify-book-agent',
			{'book': request.book_metadata},
			provider=request.provider.value,
			feature='agent',
			**experiment_trace_metadata(http_request.headers),
		) as trace:
			with log_duration(
				logger,
				'service_call_completed',
				operation='agent_verify_book',
				provider=request.provider.value,
			):
				response = await service.verify_book(request)
			if trace is not None:
				# Add the run settings (model, commit, tools) to the trace so experiment runs can be
				# filtered by configuration in Langfuse. Metadata keys merge with the existing
				# experiment IDs; None leaves them untouched when a service sets no run_config.
				trace.update(
					output=response.result.model_dump(mode='json'),
					metadata=response.run_config.model_dump(mode='json')
					if response.run_config
					else None,
				)
				http_response.headers['X-Langfuse-Trace-ID'] = trace.trace_id
			return response
	except Exception as exc:
		# exception() keeps the traceback, e.g. a missing package in the MCP server subprocess.
		logger.exception(
			'agent_verification_failed',
			extra={'provider': request.provider.value, 'error_type': type(exc).__name__},
		)
		raise HTTPException(
			status_code=status.HTTP_502_BAD_GATEWAY,
			detail='Agent verification request failed.',
		) from exc
