# Images for Muse Glimmer 1.5

Goal: oiu answers questions about screenshots with Muse Glimmer 1.5, and its numbers match the Python reference. This follows [the family plan](muse-glimmer-family.md), because it needs `MuseGlimmerFamily`.

## What is missing

The vision encoder itself is in mlx-swift-lm and loads on the first image. oiu prepares image prompts on its own path, though, and three parts of that path do not know this model:

1. **Size rule.** `MuseGlimmerFamily.imageSizeRule` must match `museSmartResize`: blocks of 28 pixels (patch size 14, merged 2 by 2), and at most 4,096 tokens per image, about 3.2 million pixels.
2. **Placeholder geometry.** `ImagePlaceholderGeometry` needs a `museGlimmer` case with `image_token_id` 200092 (`<|patch|>`).
3. **Pixel preparation.** `MuseGlimmerProcessor` must adopt `ImagePromptPreparing`, as `required/0003` does for Qwen3-VL and Inkling 2. This is a new patch in `patches/mlx-swift-lm/required/`.

Until these exist, `/v1/models` reports vision for a model that refuses every image. If this plan is not started soon after the family plan, make the capability check honest first.

## Steps

### 1. Expand the placeholder, with its markers

The template writes one `<|patch|>` per image. The model expects `<|image_start|>` (200080), then one `<|patch|>` per block, then `<|image_end|>` (200081).

`ImagePlaceholderGeometry.expand` only repeats the placeholder and cannot add tokens around it. `PromptRenderer.expandedPosition` also assumes that an image adds only its repeated tokens. Both must count the two markers. Otherwise every snapshot after an image is two tokens off, and the turn cache would resume at the wrong place. Add tests with zero, one and two images, and with a snapshot point directly before and after an image.

### 2. Size rule and patch

Compare the size rule with `museSmartResize` in a test over many shapes, including very wide, very tall and very small images. The planned and prepared token counts must be equal, or `PromptImagePayload.materialize` returns a server error. Use the filter of the reference processor (`resample` 1, Lanczos) when oiu scales an image on arrival.

Write the patch with the `vendor-patches` skill, and run `make test-vendor`.

### 3. Position order of version 1.0 (optional)

The Swift port always uses the row-first order, which is right for version 1.5 (`use_ij_pos_encoding: true`). Version 1.0 swaps height and width. Only read the setting if someone wants to run 1.0. The existing upstream test expects the row-first order for a 2 by 3 grid, so it must then name the setting.

### 4. Compare with Python

`compare_vlm.py score` needs three changes:

- It asks for effort `none`, which this template refuses. Use `low` for both sides.
- `answer_opening` must write this model's frames: the reasoning in a `to=self` frame, then `<|start|>assistant to=user<|message|>`.
- The reference must respect `use_ij_pos_encoding`. The `mlx_vlm` 0.8.1 inside oMLX 0.8.8 does not, but oMLX ships its own copy of the model that does. Check that this copy is the one in use, or non-square images compare against wrong numbers.

oMLX also describes an "image-first" prompt order in that copy. If the token counts match but the numbers do not, compare the token IDs first.

Use the three images in `comparisons/images/`. All three are non-square, so they also test the position order. Run both checkpoints, although their vision weights should be the same.

### 5. Memory and uio

The encoder adds 3.8 GB on the first image and brings the weights to 19.5 to 20.6 GB. Measure the peak with one image of 4,096 tokens and a long conversation, and check that the calibrated context window leaves room for it. Then let uio describe a PNG that it printed with `cat`, with `image_input = "supported"`.

## Not in this plan

Video. `MuseGlimmerProcessor` refuses it, and oiu has no video input.

## Done when

- The three image answers pass `compare_vlm.py score` on both checkpoints.
- A second turn after an image reuses the cache, and passes the turn cache check.
- The image columns in the [user documentation](../README.md) and the image notes in [correctness](../technical/correctness.md#images) include Muse Glimmer.
