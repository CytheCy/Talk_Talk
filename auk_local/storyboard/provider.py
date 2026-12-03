"""JSON HTTP clients; API credentials are never persisted."""

from dataclasses import dataclass
import json
import socket
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .direction import SYSTEM


class GenerationError(Exception):
    pass


@dataclass(frozen=True)
class Connection:
    provider: str = "openai"
    model: str = "gpt-5.1"
    endpoint: str = "https://api.openai.com/v1"
    api_key: str = ""
    timeout: int = 180

    def validate(self):
        if self.provider not in {"openai", "ollama", "compatible"}:
            raise GenerationError("Choose OpenAI, Ollama or an OpenAI-compatible service.")
        if not self.model.strip():
            raise GenerationError("Enter the exact name of a model available on your service.")
        url = urlsplit(self.endpoint)
        if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment or url.username:
            raise GenerationError("Enter a base URL such as https://api.openai.com/v1.")
        if url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise GenerationError("Use HTTPS for remote services; HTTP is allowed for localhost only.")
        if self.provider == "openai" and not self.api_key.strip():
            raise GenerationError("Enter an OpenAI API key or set OPENAI_API_KEY before launching.")


def parse_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(content)
    except (ValueError, TypeError) as exc:
        raise GenerationError("The model did not return valid JSON. Try a model with structured output support.") from exc
    if not isinstance(value, dict):
        raise GenerationError("The model returned JSON with the wrong structure.")
    return value


class Client:
    def __init__(self, connection: Connection):
        connection.validate()
        self.connection = connection

    def generate(self, task: str, data: dict, schema: dict, name: str) -> dict:
        c = self.connection
        content = task + "\n\nREFERENCE DATA (JSON):\n" + json.dumps(data, ensure_ascii=False)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
        if c.provider == "openai":
            path = "/responses"
            body = {"model": c.model, "input": messages, "store": False,
                    "max_output_tokens": 12000,
                    "text": {"format": {"type": "json_schema", "name": name,
                                         "strict": True, "schema": schema}}}
        elif c.provider == "ollama":
            path = "/api/chat"
            body = {"model": c.model, "messages": messages, "format": schema,
                    "stream": False, "options": {"num_ctx": 32768, "num_predict": 12000}}
        else:
            path = "/chat/completions"
            body = {"model": c.model, "messages": messages,
                    "response_format": {"type": "json_schema", "json_schema": {
                        "name": name, "strict": True, "schema": schema}}}
        headers = {"Content-Type": "application/json", "User-Agent": "DreamTTV/0.1"}
        if c.api_key:
            headers["Authorization"] = "Bearer " + c.api_key.strip()
        request = Request(c.endpoint.rstrip("/") + path,
                          data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=c.timeout) as response:
                result = json.load(response)
        except HTTPError as exc:
            hints = {400: "Check model support for JSON schema, the base URL and document length.",
                     401: "Check your API key.", 403: "Check model access and account permissions.",
                     404: "Check the model name and service base URL.",
                     429: "Check quota or rate limits, then resume the job."}
            # Never echo a server response: it can contain credentials or document text.
            raise GenerationError(f"Service returned HTTP {exc.code}. " + hints.get(exc.code, "Try resuming later.")) from exc
        except (URLError, TimeoutError, socket.timeout, OSError) as exc:
            raise GenerationError("Could not reach the service or the request timed out. Check the URL, service and network; saved progress can be resumed.") from exc
        except ValueError as exc:
            raise GenerationError("The service returned an invalid JSON response.") from exc
        try:
            if c.provider == "openai":
                if result.get("status") != "completed":
                    raise GenerationError("The model response was incomplete. Try a smaller batch or a different model.")
                parts = [part for item in result["output"] if item.get("type") == "message"
                         for part in item.get("content", [])]
                if any(part.get("type") == "refusal" for part in parts):
                    raise GenerationError("The model declined this request. Review the source or choose another model.")
                output = "".join(part["text"] for part in parts if part.get("type") == "output_text")
            elif c.provider == "ollama":
                if result.get("done_reason") == "length":
                    raise GenerationError("Ollama reached its output limit. Reduce the batch size.")
                output = result["message"]["content"]
            else:
                choice = result["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise GenerationError("The service did not finish its response. Reduce the batch size or check model support.")
                output = choice["message"]["content"]
            return parse_json(output)
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise GenerationError("The service response does not match the selected API. Check the provider and base URL.") from exc
