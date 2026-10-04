from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.config import Settings, get_settings
from app.schemas.anthropic_ai import AnthropicRequest, AnthropicResponse
from app.schemas.google_ai import (
	GoogleCandidate,
	GoogleContent,
	GooglePart,
	GoogleRequest,
	GoogleResponse,
	GoogleUsageMetadata,
)
from app.schemas.openai import ChatCompletionRequest, ChatCompletionResponse
from app.services.anthropic_ai_service import AnthropicAIService
from app.services.google_ai_service import GoogleAIService
from app.services.open_ai_service import OpenAIService

router = APIRouter(prefix='/foundation', tags=['foundation'])


def get_openai_chat_completion_service(
	settings: Annotated[Settings, Depends(get_settings)],
) -> OpenAIService:
	return OpenAIService(api_key=settings.openai_api_key.get_secret_value())


def get_google_ai_service(
	settings: Annotated[Settings, Depends(get_settings)],
) -> GoogleAIService:
	return GoogleAIService(
		api_key=settings.gemini_api_key.get_secret_value(),
		model=settings.gemini_model,
	)


def get_anthropic_ai_service(
	settings: Annotated[Settings, Depends(get_settings)],
) -> AnthropicAIService:
	return AnthropicAIService(
		api_key=settings.claude_api_key.get_secret_value(),
		model=settings.claude_model,
	)


def _sdk_payload(response: Any) -> Any:
	if hasattr(response, 'model_dump'):
		return response.model_dump()
	if hasattr(response, 'to_dict'):
		return response.to_dict()
	return response


def _enum_value(value: Any) -> str | None:
	if value is None:
		return None
	return getattr(value, 'name', str(value))


@router.post(
	'/openai/chat/completions',
	response_model=ChatCompletionResponse,
	status_code=status.HTTP_200_OK,
)
def create_openai_chat_completion(
	request: ChatCompletionRequest,
	service: Annotated[OpenAIService, Depends(get_openai_chat_completion_service)],
) -> ChatCompletionResponse:
	try:
		if request.stream:
			raise HTTPException(
				status_code=status.HTTP_400_BAD_REQUEST,
				detail='Streaming responses are not supported.',
			)
		response = service.generate_chat_completion(
			messages=[message.model_dump() for message in request.messages],
			model=request.model,
			max_tokens=request.max_tokens or 150,
			temperature=request.temperature,
			top_p=request.top_p,
		)
		return ChatCompletionResponse.model_validate(_sdk_payload(response))
	except Exception as exc:
		if isinstance(exc, HTTPException):
			raise
		raise HTTPException(
			status_code=status.HTTP_502_BAD_GATEWAY,
			detail='OpenAI chat completion request failed.',
		) from exc


@router.post(
	'/google/generate-content',
	response_model=GoogleResponse,
	status_code=status.HTTP_200_OK,
)
def create_google_generation(
	request: GoogleRequest,
	service: Annotated[GoogleAIService, Depends(get_google_ai_service)],
) -> GoogleResponse:
	try:
		response = service.generate_response(
			contents=[content.model_dump() for content in request.contents],
			system_instruction=(
				' '.join(part.text for part in request.system_instruction.parts)
				if request.system_instruction
				else None
			),
			generation_config=(
				request.generation_config.model_dump(exclude_none=True)
				if request.generation_config
				else None
			),
		)
		candidates = []
		for index, candidate in enumerate(response.candidates):
			content = candidate.content
			candidates.append(
				GoogleCandidate(
					content=GoogleContent(
						role='model',
						parts=[GooglePart(text=part.text) for part in content.parts if part.text],
					),
					finish_reason=_enum_value(candidate.finish_reason),
					index=index,
				)
			)
		usage = getattr(response, 'usage_metadata', None)
		return GoogleResponse(
			candidates=candidates,
			usage_metadata=(
				GoogleUsageMetadata(
					prompt_token_count=usage.prompt_token_count,
					candidates_token_count=usage.candidates_token_count,
					total_token_count=usage.total_token_count,
				)
				if usage
				else None
			),
			model_version=getattr(response, 'model_version', None),
			response_id=getattr(response, 'response_id', None),
		)
	except Exception as exc:
		raise HTTPException(
			status_code=status.HTTP_502_BAD_GATEWAY,
			detail='Google generation request failed.',
		) from exc


@router.post(
	'/claude/messages',
	response_model=AnthropicResponse,
	status_code=status.HTTP_200_OK,
)
def create_anthropic_message(
	request: AnthropicRequest,
	service: Annotated[AnthropicAIService, Depends(get_anthropic_ai_service)],
) -> AnthropicResponse:
	try:
		response = service.generate_response(
			messages=[message.model_dump() for message in request.messages],
			model=request.model,
			max_tokens=request.max_tokens,
			system=request.system,
			temperature=request.temperature,
			top_p=request.top_p,
			top_k=request.top_k,
			stop_sequences=request.stop_sequences,
		)
		return AnthropicResponse.model_validate(_sdk_payload(response))
	except Exception as exc:
		raise HTTPException(
			status_code=status.HTTP_502_BAD_GATEWAY,
			detail='Claude message request failed.',
		) from exc
