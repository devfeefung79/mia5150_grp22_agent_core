# Viewing Langfuse traces

This application sends a Langfuse trace for each successful book-classification request
when both Langfuse API keys are configured. Foundation requests create a `classify-book`
trace; agent requests create a `verify-book-agent` trace.

## 1. Configure Langfuse

1. In Langfuse, open the project you want this application to write to and create or copy
   its public and secret API keys from the project settings.
2. Put the keys in the project-root `.env` file. Keep the secret private and do not commit
   or share it:

   ```dotenv
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_BASE_URL=https://cloud.langfuse.com
   ```

   Use the base URL for your Langfuse region or self-hosted instance. For example, the US
   Cloud URL is `https://us.cloud.langfuse.com`.
3. Restart the application after changing `.env`. Tracing is disabled if either key is
   missing.

## 2. Start the API

From the repository root in PowerShell (Windows):

```powershell
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

Or in a terminal on Linux:

```bash
source venv/bin/activate
uvicorn app.main:app --reload
```

The API listens at `http://localhost:8000`; its Swagger UI is at
`http://localhost:8000/docs`.

## 3. Send a request that creates a trace

For example, call the foundation endpoint from another PowerShell window:

```powershell
$body = @{
    provider = 'google'
    book_metadata = @{
        title = 'Example Book'
        authors = @('Example Author')
        publication_years = @(2020)
        subjects = @('History')
        publishers = @('Example Press')
    }
} | ConvertTo-Json -Depth 10

$response = Invoke-RestMethod `
    -Method Post `
    -Uri 'http://localhost:8000/api/v1/foundation/book/verify' `
    -ContentType 'application/json' `
    -Body $body

$response.result
```

On Linux, use `curl` from another terminal:

```bash
curl --fail-with-body -sS \
    -X POST 'http://localhost:8000/api/v1/foundation/book/verify' \
    -H 'Content-Type: application/json' \
    -d '{
        "provider": "google",
        "book_metadata": {
            "title": "Example Book",
            "authors": ["Example Author"],
            "publication_years": [2020],
            "subjects": ["History"],
            "publishers": ["Example Press"]
        }
    }' | python3 -m json.tool
```

The classification is in the `result` field of the JSON response.

The agent endpoint can also be traced. It currently accepts only the Google provider:

```powershell
$body = @{
    provider = 'google'
    book_metadata = @{
        title = 'Example Book'
        authors = @('Example Author')
        publication_years = @(2020)
        subjects = @('History')
        publishers = @('Example Press')
    }
} | ConvertTo-Json -Depth 10

Invoke-RestMethod `
    -Method Post `
    -Uri 'http://localhost:8000/api/v1/agent/book/verify' `
    -ContentType 'application/json' `
    -Body $body
```

On Linux:

```bash
curl --fail-with-body -sS \
    -X POST 'http://localhost:8000/api/v1/agent/book/verify' \
    -H 'Content-Type: application/json' \
    -d '{
        "provider": "google",
        "book_metadata": {
            "title": "Example Book",
            "authors": ["Example Author"],
            "publication_years": [2020],
            "subjects": ["History"],
            "publishers": ["Example Press"]
        }
    }' | python3 -m json.tool
```

## 4. Find and inspect the trace

1. Open the **same Langfuse project** whose API keys are in `.env`, then open its traces
   view.
2. Look for the recent `classify-book` or `verify-book-agent` trace. Refresh after a short
   wait if it has not appeared yet; the SDK queues and sends trace data asynchronously.
3. Open the trace to inspect its input/output and observation tree. Foundation traces
   include the request metadata, provider generation, and classification result. Agent
   traces include the agent's model and tool steps when captured by the LangChain callback.
   The trace metadata includes the provider and feature.

The trace input and output contain book metadata and classification content. Only send
data to Langfuse that is approved for the configured project.

## If no trace appears

- Confirm both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, and that they
  belong to the project you are viewing.
- Confirm `LANGFUSE_BASE_URL` matches your Langfuse region or self-hosted deployment.
- Restart Uvicorn after changing `.env`, send a successful request, and wait briefly before
  refreshing the traces view.
- Check the Uvicorn console and `logs/app.log` for request or provider errors. A failed
  classification may not produce the normal completed trace output.

For details on Langfuse tracing concepts and trace structure, see the
[Langfuse observability overview](https://langfuse.com/docs/observability/overview) and
[trace best practices](https://langfuse.com/docs/observability/best-practices).
