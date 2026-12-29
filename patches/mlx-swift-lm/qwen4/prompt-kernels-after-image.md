# Use the Qwen4 prompt kernels for text after an image

## Why

After an image, the position of a text token is no longer its index in the cache. The fast prompt kernels for the norms, the rotary, the block scores and the attention took one offset for both, so they were skipped for the rest of the conversation. The slower path also writes a full score matrix.

## The change

- The kernels get the position offset (cache offset plus shift) for the rotary, and the cache offset for the block indices.
- `Qwen4ExpIndexerKeyCache.textShift` keeps the shift as a number. A prompt step reads it back from the GPU once after an image, and later steps reuse it. A trim, a restored state or a new image clears it.
- `Qwen4MoE.prepare` only passes positions to chunks that hold image or video tokens. The other chunks continue as text from the cache, which gives the same positions.

A chunk that holds an image still takes the slower path.

## Checks

`Qwen4MoETests.testPromptKernelsReadTheTextAfterAnImage` compares an image prompt with and without the kernels, with several chunk sizes, for the tensor units, the simdgroup kernels and `Qwen4ExpSparseAttention`. It fails when the shift is off by two.

## Results

On the Mac mini (M6, 32 GB), Qwen4-35B-A3B-oQ4e reads a small image and 20,300 tokens of text in 13.5 to 13.9 s, against 14.3 to 14.5 s without this patch. The same text without the image takes 13.1 to 13.9 s.

## Licence

This patch and this note use the [MIT License](../../LICENSE-MIT).
