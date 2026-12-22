"""Teacher forcing with Python mlx-lm, the reference for the Swift engine.

make: reads the prompt tokens of a rendered conversation, lets mlx-lm append a
greedy answer, and writes the full sequence with the index where the answer
starts. Both engines then read this same sequence.

logits: feeds the sequence in chunks of the given size and writes, for each
answer position, the top 5 log-probabilities and the log-probability of the
token that follows. The output format matches the Swift "logits" command.

Usage:
  teacher_forcing.py make MODEL_DIR RENDERED_JSON ANSWER_TOKENS OUTPUT
  teacher_forcing.py logits MODEL_DIR SEQUENCE_JSON CHUNK OUTPUT
"""

import json
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache


def make(model_directory, rendered, answer_tokens, output):
    model, _ = load(model_directory)
    prompt = json.load(open(rendered))["tokens"]
    answer = [token for token, _ in generate_step(mx.array(prompt), model, max_tokens=int(answer_tokens))]
    json.dump({"tokens": prompt + answer, "start": len(prompt)}, open(output, "w"))


def logits(model_directory, sequence, chunk, output):
    model, _ = load(model_directory)
    data = json.load(open(sequence))
    tokens, start, chunk = data["tokens"], data["start"], int(chunk)
    cache = make_prompt_cache(model)
    top_ids, top_logprobs, target_logprobs = [], [], []
    offset = 0
    while offset < len(tokens) - 1:
        end = min(offset + chunk, len(tokens) - 1)
        out = model(mx.array(tokens[offset:end])[None], cache=cache)
        first = max(start - 1, offset)
        if first < end:
            rows = out[0, first - offset:end - offset].astype(mx.float32)
            logprobs = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
            order = mx.argsort(-logprobs, axis=-1)[:, :5]
            values = mx.take_along_axis(logprobs, order, axis=-1)
            targets = mx.array(tokens[first + 1:end + 1])[:, None]
            target_values = mx.take_along_axis(logprobs, targets, axis=-1)[:, 0]
            top_ids += order.tolist()
            top_logprobs += values.tolist()
            target_logprobs += target_values.tolist()
        else:
            mx.eval([c.state for c in cache])
        offset = end
    json.dump({"top_ids": top_ids, "top_logprobs": top_logprobs, "target_logprobs": target_logprobs,
               "start": start, "chunk": chunk}, open(output, "w"))


if __name__ == "__main__":
    {"make": make, "logits": logits}[sys.argv[1]](*sys.argv[2:])
