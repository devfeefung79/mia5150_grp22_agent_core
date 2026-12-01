import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.audit import budget_exhausted_result
from app.schemas.book import CODEBOOK_CRITERIA, BookClassifierResult, Flag
from app.schemas.book import BookClassifierResultEnum as Label
from tests.fakes import assessment

EXPECTED_ORDER = [*CODEBOOK_CRITERIA, 'rationale', 'label', 'confidence_score']


def test_model_assesses_criteria_before_choosing_a_label() -> None:
	# Structured output is generated in schema order, so the label must come last.
	assert list(BookClassifierResult.model_fields) == EXPECTED_ORDER
	assert list(BookClassifierResult.model_json_schema()['properties']) == EXPECTED_ORDER


def test_label_must_be_0_1_or_2() -> None:
	assert BookClassifierResult.model_validate(assessment(label=2)).label == Label.UNKNOWN
	for invalid in (-1, 3):
		with pytest.raises(ValidationError):
			BookClassifierResult.model_validate(assessment(label=invalid))


def test_label_schema_has_no_integer_enum() -> None:
	# Gemini rejects integer enums in tool schemas; the range is expressed with min and max.
	label = BookClassifierResult.model_json_schema()['properties']['label']
	assert 'enum' not in label and '$ref' not in label
	assert (label['minimum'], label['maximum']) == (0, 2)


def test_result_schema_remains_provider_neutral() -> None:
	schema = BookClassifierResult.model_json_schema()
	assert 'additionalProperties' not in schema
	assert 'additionalProperties' not in schema['$defs']['CriterionAssessment']


def test_budget_exhausted_result_is_an_unknown_placeholder() -> None:
	result = budget_exhausted_result()
	assert result.label == Label.UNKNOWN
	assert result.confidence_score == 0
	assert all(getattr(result, criterion).flag == Flag.NEUTRAL for criterion in CODEBOOK_CRITERIA)


@pytest.mark.parametrize(
	('field_name', 'invalid_value'),
	[
		('max_tokens', 0),
		('top_k', 0),
		('top_p', 0),
		('top_p', 1.1),
		('temperature', -0.1),
		('temperature', 2.1),
	],
)
def test_sampling_settings_reject_invalid_provider_ranges(
	field_name: str,
	invalid_value: float,
) -> None:
	values = {
		'OPENAI_API_KEY': 'test',
		'OPENCODE_API_KEY': 'test',
		'GEMINI_API_KEY': 'test',
		'CLAUDE_API_KEY': 'test',
		field_name: invalid_value,
	}

	with pytest.raises(ValidationError):
		Settings(_env_file=None, **values)
