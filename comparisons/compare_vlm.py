"""Reference image prompt rendering and teacher forcing with Python mlx-vlm.

render: runs mlx_vlm's processor and chat template on one image and user prompt,
and writes the expanded token IDs and pixel tensor shape as JSON.

make: generates a greedy answer from mlx_vlm for one image and user prompt, and
writes the prompt tokens, answer tokens, and answer text as JSON.

logits: runs teacher forcing over a sequence produced by "make" and writes the
top-5 log-probabilities and fixed-answer target log-probabilities at every
answer position, matching the format read by comparisons/compare-logits.swift.

score: reads a request and oiu's answer to it (temperature 0, logprobs true and
no thinking), and compares the prompt token count and the log-probability of
every answer token with oMLX's engine. oMLX loads checkpoints that mlx_vlm alone
cannot, such as Qwen4 on 32 GB. The reference reads the sequence at once and
again with the answer token by token. The largest difference between these two
reads is the noise, and the limit is twice the noise. Exits 1 above the limit.
Run it in oMLX's Python environment, while no other model is loaded.

Usage:
  compare_vlm.py render MODEL_DIR IMAGE_PATH PROMPT OUTPUT_JSON
  compare_vlm.py make MODEL_DIR IMAGE_PATH PROMPT ANSWER_TOKENS OUTPUT_JSON
  compare_vlm.py logits MODEL_DIR IMAGE_PATH SEQUENCE_JSON OUTPUT_JSON
  compare_vlm.py score MODEL_DIR TEMPLATE_PATH REQUEST_JSON RESPONSE_JSON [...]
"""

import asyncio
import base64
import io
import json
import sys

import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config, prepare_inputs


def build_prompt_inputs(model_directory, image_path, prompt_text):
    """Load the processor and prepare token IDs and image tensors for one image."""
    model, processor = load(model_directory)
    config = load_config(model_directory)
    formatted = apply_chat_template(
        processor,
        config,
        prompt_text,
        num_images=1,
    )
    inputs = prepare_inputs(
        processor,
        images=[image_path],
        prompts=formatted,
        image_token_index=getattr(config, "image_token_index", None),
    )
    return model, processor, config, formatted, inputs


def render(model_directory, image_path, prompt_text, output_path):
    """Write mlx_vlm's rendered text, expanded token IDs, and pixel tensor shape."""
    _, _, _, formatted, inputs = build_prompt_inputs(model_directory, image_path, prompt_text)
    input_ids = inputs["input_ids"][0].tolist()
    pixel_values = inputs.get("pixel_values")
    image_grid = inputs.get("image_grid_thw")
    payload = {
        "formatted": formatted,
        "tokens": input_ids,
        "token_count": len(input_ids),
        "pixel_values_shape": list(pixel_values.shape) if pixel_values is not None else None,
        "image_grid_thw": image_grid.tolist() if image_grid is not None else None,
    }
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)


def make(model_directory, image_path, prompt_text, answer_tokens, output_path):
    """Generate a greedy answer with mlx_vlm and save the full token sequence."""
    model, processor, _, formatted, inputs = build_prompt_inputs(
        model_directory, image_path, prompt_text
    )
    prompt_ids = inputs["input_ids"][0].tolist()
    result = generate(
        model,
        processor,
        formatted,
        image=[image_path],
        max_tokens=int(answer_tokens),
        temperature=0.0,
        verbose=False,
    )
    answer_text = result.text if hasattr(result, "text") else str(result)
    tokenizer = getattr(processor, "tokenizer", processor)
    answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
    payload = {
        "image": image_path,
        "prompt": prompt_text,
        "tokens": prompt_ids + answer_ids,
        "start": len(prompt_ids),
        "answer_text": answer_text,
    }
    with open(output_path, "w") as handle:
        json.dump(payload, handle, indent=2)


def logits(model_directory, image_path, sequence_path, output_path):
    """Compute top-5 and target log-probabilities over the saved answer positions."""
    with open(sequence_path) as handle:
        sequence = json.load(handle)
    prompt_text = sequence["prompt"]
    all_tokens = sequence["tokens"]
    start = int(sequence["start"])

    model, _, _, _, inputs = build_prompt_inputs(model_directory, image_path, prompt_text)
    model_kwargs = {
        key: value
        for key, value in inputs.items()
        if key not in ("input_ids", "attention_mask")
    }
    full_ids = mx.array(all_tokens[:-1])[None]
    output = model(full_ids, **model_kwargs)
    raw_logits = output.logits if hasattr(output, "logits") else output
    rows = raw_logits[0, start - 1 : len(all_tokens) - 1].astype(mx.float32)
    logprobs = rows - mx.logsumexp(rows, axis=-1, keepdims=True)
    order = mx.argsort(-logprobs, axis=-1)[:, :5]
    values = mx.take_along_axis(logprobs, order, axis=-1)
    targets = mx.array(all_tokens[start:])[:, None]
    target_values = mx.take_along_axis(logprobs, targets, axis=-1)[:, 0]
    mx.eval(order, values, target_values)

    payload = {
        "top_ids": order.tolist(),
        "top_logprobs": values.tolist(),
        "target_logprobs": target_values.tolist(),
        "start": start,
        "chunk": len(all_tokens) - 1,
    }
    with open(output_path, "w") as handle:
        json.dump(payload, handle)


def load_with_omlx(model_directory):
    """Load a model and its processor the way oMLX's server does."""
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.model_settings import ModelSettings

    # The n-gram table of Qwen4 does not fit in 32 GB beside the model.
    settings = ModelSettings(qwen4_ple_ssd_offload=True)
    engine = VLMBatchedEngine(model_directory, model_settings=settings)
    asyncio.run(engine.start())
    return engine, engine._vlm_model, engine._processor


def request_inputs(processor, template, request):
    """Render a request without thinking and prepare its token IDs and image tensors."""
    from PIL import Image

    images = []
    messages = []
    for message in request["messages"]:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "image_url":
                    encoded = part["image_url"]["url"].split(",", 1)[1]
                    images.append(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            content = parts
        messages.append({**message, "content": content})
    tokenizer = getattr(processor, "tokenizer", processor)
    # Qwen3.5 and Qwen3.8 turn thinking off with the first. Qwen4 and Inkling 2 only read the second.
    # Muse Glimmer cannot turn reasoning off, so it gets its lowest level.
    thinking = {"enable_thinking": False}
    if "assistant to=self" in template:
        thinking = {"reasoning_effort": "low"}
    elif "enable_thinking" not in template:
        thinking = {"reasoning_effort": "off" if "'off'" in template or '"off"' in template else "none"}
    formatted = tokenizer.apply_chat_template(
        messages, chat_template=template, tokenize=False, add_generation_prompt=True, **thinking
    )
    inputs = prepare_inputs(processor, images=images or None, prompts=formatted)
    # A template that writes the start token itself can get a second one from the processor.
    tokens = inputs["input_ids"]
    if tokenizer.bos_token_id is not None and tokens[0, :2].tolist() == [tokenizer.bos_token_id] * 2:
        inputs["input_ids"] = tokens[:, 1:]
    return inputs


def answer_opening(template, message):
    """Return the text between the prompt and the answer.

    Inkling 2 opens every answer with a message frame, and it reasons even at effort none. Muse Glimmer
    addresses each message to a recipient, and its prompt ends inside the first header.
    """
    reasoning = message.get("reasoning_content")
    if "assistant to=self" in template:
        thinking = f" to=self<|message|>{reasoning}<|eom|><|start|>assistant" if reasoning else ""
        return thinking + " to=user<|message|>"
    if "<|content_text|>" not in template:
        return ""
    thinking = f"<|message_model|><|content_thinking|>{reasoning}<|end_message|>" if reasoning else ""
    return thinking + "<|message_model|><|content_text|>"


def answer_logprobs(model, inputs, opening, answer, one_by_one):
    """Return the log-probabilities [answer, vocabulary] that precede each answer token."""
    prompt = inputs["input_ids"]
    if opening:
        prompt = mx.concatenate([prompt, mx.array(opening, dtype=prompt.dtype)[None]], axis=1)
    keep = {key: value for key, value in inputs.items() if key not in ("input_ids", "attention_mask")}
    language = model.language_model
    cache = language.make_cache()
    whole = mx.concatenate([prompt, mx.array(answer[:-1], dtype=prompt.dtype)[None]], axis=1)

    def forward(tokens, **arguments):
        output = language(tokens, cache=cache, **arguments)
        return (output.logits if hasattr(output, "logits") else output)[0].astype(mx.float32)

    def embeddings(tokens):
        features = model.get_input_embeddings(tokens, **keep)
        return {key: value for key, value in vars(features).items() if value is not None}

    if one_by_one:
        rows = [forward(prompt, **embeddings(prompt))[-1:]]
        mx.eval(rows)
        for token in answer[:-1]:
            rows.append(forward(mx.array([[token]], dtype=prompt.dtype)))
            mx.eval(rows[-1])
        logits_rows = mx.concatenate(rows)
    else:
        logits_rows = forward(whole, **embeddings(whole))[prompt.shape[1] - 1 :]
    result = logits_rows - mx.logsumexp(logits_rows, axis=-1, keepdims=True)
    mx.eval(result)
    return result


def score(model_directory, template_path, *paths):
    """Compare oiu's answers with the reference, one request and response pair at a time."""
    from omlx.engine_core import get_mlx_executor

    with open(template_path) as handle:
        template = handle.read()
    engine, model, processor = load_with_omlx(model_directory)
    tokenizer = getattr(processor, "tokenizer", processor)
    failed = False

    def compare(request_path, response_path):
        """Return False when the prompt differs or the answer is outside the limit."""
        with open(request_path) as handle:
            request = json.load(handle)
        with open(response_path) as handle:
            response = json.load(handle)
        entries = response["choices"][0]["logprobs"]["content"]
        text = b"".join(bytes(entry["bytes"]) for entry in entries).decode("utf-8", "ignore")
        answer = tokenizer.encode(text, add_special_tokens=False)
        opening = tokenizer.encode(
            answer_opening(template, response["choices"][0]["message"]), add_special_tokens=False
        )
        inputs = request_inputs(processor, template, request)
        count = inputs["input_ids"].shape[1]
        expected = response["usage"]["prompt_tokens"]
        if len(answer) != len(entries):
            print(f"{response_path}: the answer has {len(entries)} tokens, but encodes to {len(answer)}")
            return False
        together = answer_logprobs(model, inputs, opening, answer, one_by_one=False)
        stepped = answer_logprobs(model, inputs, opening, answer, one_by_one=True)
        positions = mx.arange(len(answer))
        targets = mx.array(answer)
        reference = stepped[positions, targets]
        noise = mx.abs(together[positions, targets] - reference).max().item()
        ours = mx.array([entry["logprob"] for entry in entries])
        difference = mx.abs(ours - reference)
        ordered = mx.sort(stepped, axis=-1)
        lead = ordered[:, -1] - ordered[:, -2]
        changed = (mx.argmax(stepped, axis=-1) != targets) & (lead > noise)
        passed = count == expected and changed.sum().item() == 0
        passed = passed and difference.max().item() <= 2 * noise
        for position in range(len(answer)):
            if difference[position].item() > 2 * noise or changed[position].item():
                print(
                    f"  position {position}, token {answer[position]}: oiu {ours[position].item():.4f}, "
                    f"reference {reference[position].item():.4f}, together "
                    f"{together[position, answer[position]].item():.4f}, "
                    f"top {mx.argmax(stepped[position]).item()}, lead {lead[position].item():.4f}"
                )
        print(
            f"{response_path}: prompt {expected} reference {count}, answer {len(answer)}, "
            f"largest {difference.max().item():.4f} mean {difference.mean().item():.4f}, "
            f"noise {noise:.4f}, changed top tokens {changed.sum().item()}, "
            f"{'pass' if passed else 'FAIL'}"
        )
        return passed

    for request_path, response_path in zip(paths[::2], paths[1::2]):
        # MLX binds arrays to the thread that made them, and oMLX loads on this one.
        if not get_mlx_executor().submit(compare, request_path, response_path).result():
            failed = True
    del engine
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    commands = {"render": render, "make": make, "logits": logits, "score": score}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
