# Agent

## Setup

### Python Package Manager

uv is used for the package manager given its robustness and performance.

Make sure you have uv installed in your environment.

```bash
pip install uv
```

### Python Virtual Environement

It is always a best practice to create a virtual environment for running a Python project instead of the global python environment.

Make sure you create and activate the project virtual environment.

```bash
uv venv ./venv
source venv/Scripts/activate
```

### Project Dependency

Install required dependencies

```bash
uv pip install -r requirements.txt
```

### Linter and Formatter

Ruff is used in this project as linter and formatter, promote code quality and team collaboration.

Here are some commonly used commands:

Check Python error

```bash
ruff check
```

Format all Python files

```bash
ruff format
```

### Running the FastAPI Application Locally

To start the FastAPI application, use the following command:

```bash
uvicorn app.main:app --reload
```

The application will be hosted at the default port 8000, go to `/docs` for Swagger UI.

### Request and provider logs

Application logs are written to `logs/app.log` under the current working directory and
also printed to the console. The file rotates at 5 MB, retaining up to five backups.
Each HTTP request gets a server-generated `X-Request-ID` response header. Use that ID
to correlate the `http_request_completed`, `service_call_completed`, and
`provider_call_completed` log entries and compare their `duration_ms` values. Logs
record route, provider, model, outcome, and error type without recording request or
model response bodies.
