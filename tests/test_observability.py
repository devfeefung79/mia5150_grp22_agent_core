from contextlib import contextmanager
from types import SimpleNamespace

from app.core import observability


def test_trace_operation_uses_supported_langfuse_observation_arguments(monkeypatch) -> None:
	captured = {}
	expected_span = object()

	class FakeLangfuse:
		@contextmanager
		def start_as_current_observation(self, *, as_type, name, input, metadata):
			captured.update(
				as_type=as_type,
				name=name,
				input=input,
				metadata=metadata,
			)
			yield expected_span

	settings = SimpleNamespace(langfuse_public_key='public', langfuse_secret_key='secret')
	monkeypatch.setattr(observability, '_get_langfuse', lambda _: FakeLangfuse())

	with observability.trace_operation(
		settings, 'classify-book', {'work_id': 'OL1'}, provider='google'
	) as span:
		assert span is expected_span

	assert captured == {
		'as_type': 'span',
		'name': 'classify-book',
		'input': {'work_id': 'OL1'},
		'metadata': {'provider': 'google'},
	}


def test_experiment_trace_metadata_uses_runner_headers() -> None:
	assert observability.experiment_trace_metadata(
		{
			'X-Experiment-Run-ID': 'run-1',
			'X-Experiment-Work-ID': 'OL1',
			'X-Experiment-System': 'agent',
		}
	) == {
		'experiment_run_id': 'run-1',
		'experiment_work_id': 'OL1',
		'experiment_system': 'agent',
	}


def test_experiment_trace_metadata_omits_unsupplied_headers() -> None:
	assert observability.experiment_trace_metadata({}) == {}
