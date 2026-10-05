import logging

from fastapi import FastAPI

from app.api.v1.endpoints.foundation import router as foundation_router
from app.core.config import get_settings

logging.basicConfig(level=logging.DEBUG)


def create_app() -> FastAPI:
	settings = get_settings()
	fastapi_app = FastAPI(title=settings.app_name)
	fastapi_app.include_router(foundation_router, prefix='/api/v1')
	return fastapi_app


app = create_app()
