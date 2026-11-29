import logging
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterator

from langfuse import Langfuse

request_id_context: ContextVar[str | None] = ContextVar('request_id', default=None)
_logging_configured = False


@lru_cache(maxsize=1)
def _langfuse_client(public_key: str, secret_key: str, base_url: str) -> Langfuse:
	return Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url)


def langfuse_enabled(settings: object) -> bool:
	def configured(value: object) -> bool:
		if value is None:
			return False
		if hasattr(value, 'get_secret_value'):
			value = value.get_secret_value()
		return bool(str(value).strip())

	return configured(getattr(settings, 'langfuse_public_key', None)) and configured(
		getattr(settings, 'langfuse_secret_key', None)
	)


def _get_langfuse(settings: object) -> Langfuse:
	public_key = settings.langfuse_public_key.get_secret_value()
	secret_key = settings.langfuse_secret_key.get_secret_value()
	return _langfuse_client(public_key, secret_key, settings.langfuse_base_url)


@contextmanager
def trace_operation(settings: object, name: str, input: object, **metadata: object):
	"""Create a request trace when configured; keep tracing optional for local use."""
	if not langfuse_enabled(settings):
		yield None
		return
	client = _get_langfuse(settings)
	with client.start_as_current_observation(
		as_type='span',
		name=name,
		input=input,
		metadata=metadata,
	) as span:
		yield span


@contextmanager
def trace_generation(settings: object, name: str, model: str, input: object):
	"""Record a provider call as a generation nested under its request trace."""
	if not langfuse_enabled(settings):
		yield None
		return
	client = _get_langfuse(settings)
	with client.start_as_current_observation(
		as_type='generation', name=name, model=model, input=input
	) as generation:
		yield generation


def langfuse_callback(settings: object):
	"""Create LangChain's native callback handler only when tracing is configured."""
	if not langfuse_enabled(settings):
		return None
	from langfuse.langchain import CallbackHandler

	return CallbackHandler()


def experiment_trace_metadata(headers: Mapping[str, str]) -> dict[str, str]:
	"""Copy experiment identifiers into trace metadata when supplied by the runner."""
	header_fields = {
		'X-Experiment-Run-ID': 'experiment_run_id',
		'X-Experiment-Work-ID': 'experiment_work_id',
		'X-Experiment-System': 'experiment_system',
	}
	return {
		metadata_key: value
		for header, metadata_key in header_fields.items()
		if (value := headers.get(header))
	}


class ApplicationFormatter(logging.Formatter):
	log_fields = (
		'method',
		'route',
		'status_code',
		'duration_ms',
		'outcome',
		'operation',
		'provider',
		'model',
		'error_type',
	)

	def format(self, record: logging.LogRecord) -> str:
		message = super().format(record)
		fields = [
			f'{field}={getattr(record, field)!r}'
			for field in self.log_fields
			if hasattr(record, field)
		]
		return f'{message} {" ".join(fields)}' if fields else message


class RequestIdFilter(logging.Filter):
	def filter(self, record: logging.LogRecord) -> bool:
		record.request_id = request_id_context.get() or '-'
		return True


def configure_logging() -> None:
	global _logging_configured
	if _logging_configured:
		return

	log_dir = Path.cwd() / 'logs'
	log_dir.mkdir(parents=True, exist_ok=True)

	logger = logging.getLogger('app')
	logger.setLevel(logging.INFO)
	logger.propagate = False

	formatter = ApplicationFormatter(
		'%(asctime)s %(levelname)s [request_id=%(request_id)s] %(name)s %(message)s'
	)
	request_id_filter = RequestIdFilter()

	console_handler = logging.StreamHandler()
	console_handler.setFormatter(formatter)
	console_handler.addFilter(request_id_filter)
	logger.addHandler(console_handler)

	file_handler = RotatingFileHandler(
		log_dir / 'app.log',
		maxBytes=5 * 1024 * 1024,
		backupCount=5,
		encoding='utf-8',
	)
	file_handler.setFormatter(formatter)
	file_handler.addFilter(request_id_filter)
	logger.addHandler(file_handler)
	_logging_configured = True


@contextmanager
def log_duration(logger: logging.Logger, event: str, **fields: object) -> Iterator[None]:
	started_at = time.perf_counter()
	outcome = 'success'
	error_type: str | None = None

	try:
		yield
	except BaseException as exc:
		outcome = 'error'
		error_type = type(exc).__name__
		raise
	finally:
		log_fields = {
			**fields,
			'duration_ms': round((time.perf_counter() - started_at) * 1000, 2),
			'outcome': outcome,
		}
		if error_type is not None:
			log_fields['error_type'] = error_type
		logger.info(event, extra=log_fields)
