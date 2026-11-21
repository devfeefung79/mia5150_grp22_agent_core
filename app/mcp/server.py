from fastmcp import FastMCP

from app.tools.book_search_tools import search_book_by_isbn
from app.tools.isbn_tools import validate_isbn
from app.tools.open_library_tools import search_open_library
from app.tools.web import read_webpage, search_web

mcp = FastMCP('Book Legitimacy MCP Server')

# Register tools with the MCP server
mcp.tool(validate_isbn)
mcp.tool(search_book_by_isbn)
mcp.tool(search_open_library)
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
