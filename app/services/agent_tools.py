"""Development tools for the agent.

These are used only when MCP_URL is not set, so the agent loop can be built and tested before
the MCP tool server is ready. The real tools are served over MCP.
"""

import httpx
from langchain_core.tools import tool

OPEN_LIBRARY_SEARCH_URL = 'https://openlibrary.org/search.json'
USER_AGENT = 'mia5150-grp22-agent (University of Ottawa course project)'


@tool
async def search_open_library(title: str, author: str) -> dict:
	"""Search the Open Library catalogue for works matching a title and author.

	Returns up to 5 matches with their authors, publishers, first publication year and edition
	count. Use it to check who publishes the book and whether it exists in the catalogue.
	"""
	try:
		async with httpx.AsyncClient(timeout=20, headers={'User-Agent': USER_AGENT}) as client:
			response = await client.get(
				OPEN_LIBRARY_SEARCH_URL,
				params={
					'title': title,
					'author': author,
					'limit': 5,
					'fields': 'key,title,author_name,first_publish_year,publisher,edition_count',
				},
			)
			response.raise_for_status()
	except httpx.HTTPError as exc:
		return {'error': f'Open Library search failed: {type(exc).__name__}'}

	docs = response.json().get('docs', [])
	return {
		'matches': [
			{
				'work_key': doc.get('key'),
				'title': doc.get('title'),
				'authors': doc.get('author_name'),
				'first_publish_year': doc.get('first_publish_year'),
				'publishers': (doc.get('publisher') or [])[:5],
				'edition_count': doc.get('edition_count'),
			}
			for doc in docs
		]
	}


DEV_TOOLS = [search_open_library]
