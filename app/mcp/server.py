from fastmcp import FastMCP

from app.tools.open_library_tools import search_open_library
from app.tools.web import search_bookstores, search_web

mcp = FastMCP('Book Legitimacy MCP Server')

# Register tools with the MCP server
mcp.tool(search_open_library)
# search_web is a LangChain tool; register its underlying coroutine so MCP exposes the same
# name, docstring and type hints.
mcp.tool(search_web.coroutine, name='search_web')
mcp.tool(search_bookstores.coroutine, name='search_bookstores')

if __name__ == '__main__':
	# Start the MCP Server using STDIO transport.
	# The server communicates with the MCP Client through
	# standard input (stdin) and standard output (stdout)
	# using the MCP protocol.
	# This allows the client to launch and communicate with
	# the server as a local subprocess.
	mcp.run(transport='stdio', show_banner=False)
