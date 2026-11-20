import pytest

from app.schemas.audit import BookAudit, CriterionAssessment, Flag, label_from_audit
from app.schemas.book import BookClassifierResultEnum as Label

FLAG_CODES = {'R': Flag.RED, 'G': Flag.GREEN, 'N': Flag.NEUTRAL}


def make_audit(codes: str) -> BookAudit:
	"""Build an audit from six letters (R, G, N) in codebook order."""
	criteria = list(BookAudit.model_fields)
	return BookAudit(
		**{
			name: CriterionAssessment(flag=FLAG_CODES[code], evidence='test')
			for name, code in zip(criteria, codes, strict=True)
		}
	)


@pytest.mark.parametrize(
	('codes', 'expected'),
	[
		('RRRRRR', Label.ILLEGITIMATE),
		('GGGRRR', Label.ILLEGITIMATE),  # criteria 1-3 do not affect the label
		('GGGGGG', Label.LEGITIMATE),
		('RRRGGG', Label.LEGITIMATE),  # high volume alone never makes a book illegitimate
		('RGGGGN', Label.LEGITIMATE),  # recognition may be neutral for a legitimate book
		('RRRRRG', Label.UNKNOWN),  # held by libraries despite red publisher and author
		('GGGGGR', Label.UNKNOWN),
		('NRNRRN', Label.UNKNOWN),
		('GGGNGG', Label.UNKNOWN),  # publisher unresolved
	],
)
def test_label_from_audit(codes: str, expected: Label) -> None:
	assert label_from_audit(make_audit(codes)) == expected
