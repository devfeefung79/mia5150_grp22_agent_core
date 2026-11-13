from langchain.mcp import MCPAdapter

from app.mcp.config import MCP_SERVER_PATH


class MCPClient:
	def __init__(self):
		self.server_path = MCP_SERVER_PATH

	async def get_tools(self):
		"""
		Connect to MCP Server and retrieve available tools.
		"""

		async with MCPAdapter(self.server_path) as adapter:
			tools = await adapter.list_tools()

		return tools
