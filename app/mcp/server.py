from fastmcp import FastMCP

from app.tools.book_search_tools import search_book_by_isbn
from app.tools.isbn_tools import validate_isbn

mcp = FastMCP('Book Legitimacy MCP Server')

# TODO: update the tool list once integration is done
# Register tools with the MCP server
mcp.tool(validate_isbn)
mcp.tool(search_book_by_isbn)


if __name__ == '__main__':
	# Start the MCP Server using STDIO transport.
	# The server communicates with the MCP Client through
	# standard input (stdin) and standard output (stdout)
	# using the MCP protocol.
	# This allows the client to launch and communicate with
	# the server as a local subprocess.
	mcp.run(transport='stdio')
