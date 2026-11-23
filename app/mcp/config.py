from pathlib import Path

# Get the directory of this config.py file
MCP_DIR = Path(__file__).resolve().parent

# Repository root: the stdio server is started from here so it finds .env and the app package
PROJECT_DIR = MCP_DIR.parent.parent

# MCP Server script path
MCP_SERVER_PATH = MCP_DIR / 'server.py'

# Module form of the server, used to launch it as a subprocess (python -m app.mcp.server)
MCP_SERVER_MODULE = 'app.mcp.server'
