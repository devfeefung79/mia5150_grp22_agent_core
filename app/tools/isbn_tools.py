import re

# TODO: Below is placeholder code - Update and verify the logic


def validate_isbn(isbn: str) -> dict:
	"""
	Validate ISBN-10 or ISBN-13 format and checksum.
	"""

	isbn = re.sub(r'[\s-]', '', isbn).upper()

	# ISBN-13 validation
	if len(isbn) == 13 and isbn.isdigit():
		total = sum(int(digit) * (1 if i % 2 == 0 else 3) for i, digit in enumerate(isbn))

		valid = total % 10 == 0

		return {'isbn': isbn, 'valid': valid, 'type': 'ISBN-13'}

	# ISBN-10 validation
	if len(isbn) == 10:
		if not re.fullmatch(r'\d{9}[\dX]', isbn):
			return {'isbn': isbn, 'valid': False, 'type': 'ISBN-10'}

		digits = [10 if char == 'X' else int(char) for char in isbn]

		total = sum(digit * (10 - i) for i, digit in enumerate(digits))

		valid = total % 11 == 0

		return {'isbn': isbn, 'valid': valid, 'type': 'ISBN-10'}

	return {'isbn': isbn, 'valid': False, 'type': 'Unknown'}
