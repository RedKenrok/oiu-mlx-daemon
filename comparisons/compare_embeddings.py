#!/usr/bin/env python3
"""Compare oiu POST /v1/embeddings vectors against a Python reference.

The reference is sentence-transformers, or mlx_embeddings for quantised MLX checkpoints, which
sentence-transformers cannot load. Run it in two steps on a Mac that cannot hold two models:
save the reference vectors first, then start oiu and compare.

Usage:
    python3 comparisons/compare_embeddings.py \
        --model /path/to/embedding-checkpoint \
        --model-id bge-small-en-v1.5 \
        --socket ~/run/oiu.sock

    python3 comparisons/compare_embeddings.py --model DIR --engine mlx --save-reference FILE
    python3 comparisons/compare_embeddings.py --model DIR --reference FILE --socket ~/run/oiu.sock
"""

import argparse
import http.client
import json
import math
import os
import socket
import sys


class UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 client connected to a local Unix domain socket."""

    def __init__(self, socket_path: str):
        super().__init__("localhost")
        self.socket_path = os.path.expanduser(socket_path)

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(self.socket_path)


def fetch_oiu_embeddings(socket_path: str, model_id: str, texts: list[str]) -> list[list[float]]:
    """Send a POST /v1/embeddings request to oiu and return the embedding matrix."""
    connection = UnixHTTPConnection(socket_path)
    payload = json.dumps({"model": model_id, "input": texts}).encode("utf-8")
    connection.request(
        "POST",
        "/v1/embeddings",
        body=payload,
        headers={"Content-Type": "application/json"},
    )
    response = connection.getresponse()
    body = response.read().decode("utf-8")
    if response.status != 200:
        raise RuntimeError(f"oiu returned HTTP {response.status}: {body}")
    parsed = json.loads(body)
    items = sorted(parsed["data"], key=lambda item: item["index"])
    return [item["embedding"] for item in items]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


def reference_embeddings(
    engine: str, model_path: str, texts: list[str]
) -> tuple[list[list[float]], float, float]:
    """Embed the texts one at a time, so padding cannot change the numbers of the reference.

    Returns the vectors, and the reference's own rounding noise as a difference and a cosine similarity.
    """
    if engine == "sentence-transformers":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_path, local_files_only=True)
        return [model.encode([text], normalize_embeddings=True).tolist()[0] for text in texts], 0.0, 1.0

    import mlx.core as mx
    from mlx_embeddings.utils import load
    from transformers import AutoTokenizer

    model, _ = load(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def embed_all() -> list[list[float]]:
        """Embed every text at the model's current precision."""
        vectors = []
        for text in texts:
            output = model(mx.array([tokenizer(text)["input_ids"]]))
            # Normalise in float32, because a norm summed in bfloat16 is off by up to a percent.
            last = output.last_hidden_state[0, -1].astype(mx.float32)
            vectors.append((last / mx.linalg.norm(last)).tolist())
        return vectors

    # The checkpoint's own precision rounds visibly. The distance to float32 is the noise that oiu may show too.
    rounded = embed_all()
    model.set_dtype(mx.float32)
    exact = embed_all()
    return exact, largest_difference(rounded, exact), lowest_cosine(rounded, exact)


def largest_difference(left: list[list[float]], right: list[list[float]]) -> float:
    """Return the largest element-wise difference between two lists of vectors."""
    return max(abs(a - b) for one, other in zip(left, right) for a, b in zip(one, other))


def lowest_cosine(left: list[list[float]], right: list[list[float]]) -> float:
    """Return the lowest cosine similarity between vectors at the same position."""
    return min(cosine_similarity(one, other) for one, other in zip(left, right))


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare oiu embeddings against sentence-transformers.")
    parser.add_argument("--model", required=True, help="Local path to the embedding checkpoint folder.")
    parser.add_argument("--model-id", help="Model ID advertised by oiu (defaults to folder basename).")
    parser.add_argument("--socket", default="~/run/oiu.sock", help="Path to oiu Unix socket.")
    parser.add_argument("--tolerance", type=float, default=1e-3, help="Maximum allowed element-wise difference.")
    parser.add_argument("--engine", choices=["sentence-transformers", "mlx"], default="sentence-transformers")
    parser.add_argument("--save-reference", help="Write the reference vectors to this file and stop.")
    parser.add_argument("--reference", help="Read the reference vectors from this file.")
    args = parser.parse_args()

    model_path = os.path.expanduser(args.model)
    model_id = args.model_id or os.path.basename(model_path.rstrip("/"))
    prompts = [
        "The quick brown fox jumps over the lazy dog.",
        "Local model servers keep source code on the user's machine.",
        "func embed(_ request: EmbeddingsRequest) async throws -> [[Float]]",
    ]

    if args.reference:
        with open(args.reference, encoding="utf-8") as handle:
            saved = json.load(handle)
        reference_vectors = saved["vectors"]
        noise_difference = saved["noise_difference"]
        noise_cosine = saved["noise_cosine"]
    else:
        reference_vectors, noise_difference, noise_cosine = reference_embeddings(args.engine, model_path, prompts)
    if args.save_reference:
        with open(args.save_reference, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "vectors": reference_vectors,
                    "noise_difference": noise_difference,
                    "noise_cosine": noise_cosine,
                },
                handle,
            )
        return 0

    batch_vectors = fetch_oiu_embeddings(args.socket, model_id, prompts)
    single_vectors = [fetch_oiu_embeddings(args.socket, model_id, [prompt])[0] for prompt in prompts]

    max_ref_diff = 0.0
    min_cosine = 1.0
    max_batch_diff = 0.0
    for index, prompt in enumerate(prompts):
        ref = reference_vectors[index]
        batched = batch_vectors[index]
        single = single_vectors[index]
        if len(ref) != len(batched):
            raise RuntimeError(f"Dimension mismatch for input {index}: ref={len(ref)} oiu={len(batched)}")
        ref_diff = max(abs(a - b) for a, b in zip(ref, batched))
        batch_diff = max(abs(a - b) for a, b in zip(single, batched))
        cosine = cosine_similarity(ref, batched)
        max_ref_diff = max(max_ref_diff, ref_diff)
        max_batch_diff = max(max_batch_diff, batch_diff)
        min_cosine = min(min_cosine, cosine)
        print(
            f"input[{index}] len={len(batched)} max_ref_diff={ref_diff:.6f} "
            f"cosine={cosine:.6f} max_batch_vs_single={batch_diff:.6f}"
        )

    print(
        f"summary: max_ref_diff={max_ref_diff:.6f} min_cosine={min_cosine:.6f} "
        f"max_batch_vs_single={max_batch_diff:.6f}"
    )
    allowed_difference = max(args.tolerance, 2 * noise_difference)
    lowest_allowed_cosine = min(0.9999, 1 - 2 * (1 - noise_cosine))
    print(f"limits: max_ref_diff={allowed_difference:.6f} min_cosine={lowest_allowed_cosine:.6f}")
    if max_ref_diff > allowed_difference or min_cosine < lowest_allowed_cosine:
        print("FAIL: embeddings exceeded tolerance", file=sys.stderr)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
