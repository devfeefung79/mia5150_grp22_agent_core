from fastmcp import FastMCP

from app.tools.bibliographic_tools import (
	search_crossref_publication_metadata,
	search_google_books_editions,
	search_library_of_congress_digitized_books,
	search_openalex_scholarly_works,
)
from app.tools.isbn_lookup import inspect_open_library_work_editions_and_check_isbn
from app.tools.open_library_tools import search_open_library
from app.tools.web import read_webpage, search_web

mcp = FastMCP('Book Legitimacy MCP Server')

# Register tools with the MCP server
mcp.tool(search_open_library)
mcp.tool(search_google_books_editions)
mcp.tool(search_crossref_publication_metadata)
mcp.tool(search_openalex_scholarly_works)
mcp.tool(search_library_of_congress_digitized_books)
mcp.tool(inspect_open_library_work_editions_and_check_isbn)
# search_web and read_webpage are LangChain tools; register their underlying coroutines so MCP
# exposes the same names, docstrings and type hints.
mcp.tool(search_web.coroutine, name='search_web')
mcp.tool(read_webpage.coroutine, name='read_webpage')

if __name__ == '__main__':
	# Start the MCP Server using STDIO transport.
	# The server communicates with the MCP Client through
	# standard input (stdin) and standard output (stdout)
	# using the MCP protocol.
	# This allows the client to launch and communicate with
	# the server as a local subprocess.
	mcp.run(transport='stdio', show_banner=False)
