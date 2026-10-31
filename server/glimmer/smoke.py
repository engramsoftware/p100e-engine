"""Exercise a running native Glimmer server. Use the same key file as the server."""
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

url = os.getenv("GLIMMER_URL", "http://127.0.0.1:8080").rstrip("/")
key = Path(os.environ["KEY_FILE"]).read_text().strip()
name = os.getenv("GLIMMER_ALIAS", "glimmer-q8")


def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    return urlopen(Request(url + path, data, headers), timeout=600)


def chat(messages, tools=None):
    payload = dict(messages=messages, model=name, stream=True, max_tokens=256)
    if tools:
        payload["tools"] = tools
    answer, calls = "", []
    with request("/v1/chat/completions", payload) as response:
        for line in response:
            if line.strip() == b"data: [DONE]":
                break
            if line.startswith(b"data: "):
                delta = json.loads(line[6:])["choices"][0]["delta"]
                answer += delta.get("content", "")
                calls.extend(delta.get("tool_calls", []))
        else:
            raise RuntimeError("Incomplete stream")
    assert "<|" not in answer
    for call in calls:
        call.pop("index", None)
    return answer.strip(), calls


if __name__ == "__main__":
    with request("/v1/models") as response:
        assert json.load(response)["data"][0]["id"] == name
    question = [{"role": "user", "content": "What is 17 times 9? Answer in digits only."}]
    assert chat(question)[0] == "153"
    tools = [{"type": "function", "function": {
        "name": "lookup_code", "description": "Look up the secret numeric code for the given city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    messages = [
        {"role": "system", "content": "Use lookup_code for city codes. Never guess. After the tool result, return only the numeric code."},
        {"role": "user", "content": "Use lookup_code to get the code for Portland."}]
    _, calls = chat(messages, tools)
    assert len(calls) == 1 and calls[0]["function"]["name"] == "lookup_code"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Portland"}
    messages += [{"role": "assistant", "content": "", "tool_calls": calls},
                 {"role": "tool", "tool_call_id": calls[0]["id"], "content": "58429"}]
    assert "58429" in chat(messages, tools)[0]
    print("Model listing, streaming, tool request and tool result passed")
