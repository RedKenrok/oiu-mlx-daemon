"""Normalise uio requests and render them with Python transformers.

For each request body in the conversations directory this writes two files:
NAME.input.json holds the messages, tools and template arguments that both
renderers get, and NAME.python.json holds the text and token IDs that
transformers produces from them. The Swift side reads the same input file, so
any difference comes from the renderer and not from the preparation.
"""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


def normalise(request):
    """Turn an OpenAI request body into chat template arguments.

    Qwen templates iterate over tool call arguments with the items filter, so
    the JSON string of the request must become an object first. Invalid JSON
    stays a string, which shows how each renderer fails on it.
    """
    messages = []
    for message in request["messages"]:
        message = dict(message)
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                call = json.loads(json.dumps(call))
                try:
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                except (ValueError, TypeError):
                    pass
                calls.append(call)
            message["tool_calls"] = calls
        messages.append(message)
    kwargs = {}
    # Qwen3.5 thinks only when enable_thinking is true. uio sends an effort
    # only when the user configured one, so its presence turns thinking on.
    if request.get("reasoning_effort") not in (None, "none", "off"):
        kwargs["enable_thinking"] = True
    return {"messages": messages, "tools": request.get("tools"), "kwargs": kwargs}


def main(model_directory, conversations_directory, output_directory):
    tokenizer = AutoTokenizer.from_pretrained(model_directory)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(conversations_directory).glob("conv*.json")):
        prepared = normalise(json.loads(path.read_text()))
        (output / f"{path.stem}.input.json").write_text(json.dumps(prepared, ensure_ascii=False, indent=1))
        try:
            text = tokenizer.apply_chat_template(
                prepared["messages"], tools=prepared["tools"], add_generation_prompt=True,
                tokenize=False, **prepared["kwargs"])
            result = {"text": text, "tokens": tokenizer.encode(text, add_special_tokens=False)}
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        (output / f"{path.stem}.python.json").write_text(json.dumps(result, ensure_ascii=False))
        print(path.stem, len(result.get("tokens", [])), result.get("error", ""))


if __name__ == "__main__":
    main(*sys.argv[1:4])
