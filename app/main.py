import logging
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, Request

from app.api.v1.endpoints.agent import router as agent_router
from app.api.v1.endpoints.foundation import router as foundation_router
from app.core.config import get_settings
from app.core.observability import configure_logging, request_id_context

load_dotenv()

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
	configure_logging()
	settings = get_settings()
	fastapi_app = FastAPI(title=settings.app_name)
	fastapi_app.include_router(foundation_router, prefix='/api/v1')
	fastapi_app.include_router(agent_router, prefix='/api/v1')

	@fastapi_app.middleware('http')
	async def log_request(request: Request, call_next):
		request_id = uuid4().hex
		token = request_id_context.set(request_id)
		started_at = perf_counter()
		status_code = 500
		error_type: str | None = None
		try:
			response = await call_next(request)
			status_code = response.status_code
			response.headers['X-Request-ID'] = request_id
			return response
		except Exception as exc:
			error_type = type(exc).__name__
			raise
		finally:
			route = request.scope.get('route')
			log_fields: dict[str, object] = {
				'method': request.method,
				'route': getattr(route, 'path', '<unmatched>'),
				'status_code': status_code,
				'duration_ms': round((perf_counter() - started_at) * 1000, 2),
			}
			if error_type is not None:
				log_fields['error_type'] = error_type
			logger.info('http_request_completed', extra=log_fields)
			request_id_context.reset(token)

	return fastapi_app


app = create_app()
