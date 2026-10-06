import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterator

request_id_context: ContextVar[str | None] = ContextVar('request_id', default=None)
_logging_configured = False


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
