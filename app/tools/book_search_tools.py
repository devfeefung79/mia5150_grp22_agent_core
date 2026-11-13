import json
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# TODO: Below is placeholder code - Update and verify the logic


def search_book_by_isbn(isbn: str) -> dict:
	"""
	Search book information using Open Library API.
	"""

	isbn = re.sub(r'[\s-]', '', isbn).upper()

	url = f'https://openlibrary.org/isbn/{isbn}.json'

	request = Request(url, headers={'User-Agent': 'BookLegitimacyAgent/1.0'})

	try:
		with urlopen(request, timeout=10) as response:
			data = json.loads(response.read().decode('utf-8'))

		return {
			'found': True,
			'isbn': isbn,
			'title': data.get('title'),
			'publishers': data.get('publishers', []),
			'publish_date': data.get('publish_date'),
			'number_of_pages': data.get('number_of_pages'),
		}

	except HTTPError as error:
		if error.code == 404:
			return {'found': False, 'isbn': isbn, 'message': 'Book not found'}

		return {'found': False, 'message': f'HTTP error: {error.code}'}

	except (URLError, TimeoutError) as error:
		return {'found': False, 'message': f'Connection error: {error}'}
