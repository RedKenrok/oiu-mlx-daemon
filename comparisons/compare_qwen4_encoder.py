"""Compare the Qwen4 Jinja template that oiu uses with the official Qwen4 encoder.

oiu renders Qwen4 prompts with the compat Jinja template, while oMLX loads the
checkpoint's own tokenizer, which renders through encoding_qwen4.py. For each
request body this prints the token count of both and where they first differ.
It writes no text, so no prompt text leaves memory except the short windows
around a difference that it prints.

TOKENIZER_JSON is the tokenizer.json that oiu derives from tiktoken.model into its
cache directory (`tokenizers/*.json`), and TEMPLATE is the Jinja file that
`oiu models template` saves. Neither ships with the checkpoint.

With `--official-tokens DIRECTORY` first, it also writes the official token IDs
of each request to DIRECTORY/NAME.json. Qwen4SegmentTokenTests compares oiu's own
tokens with those files. Use a directory under the cache directory.
"""

import importlib.util
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerFast

try:
    # Present only when this runs in oMLX's own Python, which adds a third rendering.
    from omlx.api.tool_calling import convert_tools_for_template
except ImportError:
    convert_tools_for_template = None


def load_normalise():
    """Load normalise() from render_python.py, so both comparisons prepare requests the same way."""
    path = Path(__file__).with_name("render_python.py")
    spec = importlib.util.spec_from_file_location("render_python", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalise


def qwen4_effort(effort):
    """Map an OpenAI or uio effort to a Qwen4 level, as PromptRenderer.templateEffort does in oiu."""
    levels = {"none": "off", "off": "off", "minimal": "off", "low": "low", "medium": "high", "high": "high",
              "xhigh": "xhigh", "max": "xhigh"}
    return levels.get(effort)


def first_difference(left, right):
    """Return the first index where the two sequences differ, or None when they are equal."""
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return None if len(left) == len(right) else min(len(left), len(right))


def main(*arguments):
    tokens_directory = None
    if arguments[0] == "--official-tokens":
        tokens_directory = Path(arguments[1])
        tokens_directory.mkdir(parents=True, exist_ok=True)
        arguments = arguments[2:]
    tokenizer_path, template_path, official_directory, *request_paths = arguments
    normalise = load_normalise()
    compat = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
    template = Path(template_path).read_text()
    # The official tokenizer is the checkpoint's own code, the same that oMLX runs.
    official = AutoTokenizer.from_pretrained(official_directory, trust_remote_code=True)
    for path in request_paths:
        prepared = normalise(json.loads(Path(path).read_text()))
        messages = prepared["messages"]
        kwargs = prepared["kwargs"]
        request = json.loads(Path(path).read_text())
        if request.get("reasoning_effort") is not None:
            # Qwen4's template takes the effort itself, and oiu then leaves enable_thinking out.
            level = qwen4_effort(request["reasoning_effort"])
            kwargs = {"reasoning_effort": level} if level is not None else {}
        arguments = dict(tools=prepared["tools"], add_generation_prompt=True, **kwargs)
        jinja_text = compat.apply_chat_template(messages, chat_template=template, tokenize=False, **arguments)
        jinja_tokens = compat.encode(jinja_text, add_special_tokens=False)
        official_text = official.apply_chat_template(messages, tokenize=False, **arguments)
        official_tokens = official.apply_chat_template(messages, tokenize=True, **arguments)
        if tokens_directory is not None:
            (tokens_directory / f"{Path(path).stem}.json").write_text(json.dumps(official_tokens))
        text_at = first_difference(jinja_text, official_text)
        line = f"{Path(path).stem}: tokens jinja={len(jinja_tokens)} official={len(official_tokens)}"
        if text_at is None:
            line += " text IDENTICAL"
        else:
            line += f" text differs at {text_at}: jinja={jinja_text[max(0, text_at - 60):text_at + 80]!r} official={official_text[max(0, text_at - 60):text_at + 80]!r}"
        token_at = first_difference(jinja_tokens, official_tokens)
        if token_at is not None:
            # The token pieces around the difference show which segment boundary splits differently.
            window = slice(max(0, token_at - 3), token_at + 4)
            jinja_pieces = [compat.decode([token]) for token in jinja_tokens[window]]
            official_pieces = [official.decode([token]) for token in official_tokens[window]]
            line += f" first token difference at {token_at}: jinja={jinja_pieces!r} official={official_pieces!r}"
        print(line)
        if convert_tools_for_template is not None:
            # oMLX rewrites the tool schemas before rendering, then tokenizes the whole text at once.
            omlx_arguments = dict(arguments, tools=convert_tools_for_template(prepared["tools"]))
            omlx_text = official.apply_chat_template(messages, tokenize=False, **omlx_arguments)
            omlx_tokens = official.encode(omlx_text)
            omlx_at = first_difference(official_text, omlx_text)
            line = f"{Path(path).stem}: tokens omlx={len(omlx_tokens)}"
            if omlx_at is not None:
                line += f" text differs from official at {omlx_at}: official={official_text[max(0, omlx_at - 60):omlx_at + 80]!r} omlx={omlx_text[max(0, omlx_at - 60):omlx_at + 80]!r}"
            print(line)


if __name__ == "__main__":
    main(*sys.argv[1:])
