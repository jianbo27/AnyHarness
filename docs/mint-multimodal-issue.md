# asample silently drops image chunks — VLM inputs never reach the vision encoder

## Summary

A multimodal `asample` request carrying an `image` (or `image_asset_pointer`)
chunk in `prompt.chunks` is **accepted (HTTP 200) and processed to a 64-token
reply**, but the image is **silently discarded** along the sampling path — the
served VL model receives only the `encoded_text` chunks' token IDs (no image
data reaches vLLM) and answers as if no image were sent:

> "there is no image, no object, no context provided" / "I am an AI text model.
> I cannot see images unless they are…"

The wire types `ImageChunk` / `ImageAssetPointerChunk` are fully defined and
parsed (`mint_server/models/types.py`), and `ModelInput.to_ints()` /
`to_token_ids()` is a **text-only** flatten — so by the time the sampling path
hands the prompt to the engine, only token IDs remain and the image chunk's
bytes are dropped. Nothing threads the image payload into vLLM's
`multi_modal_data`.

## Observed behavior (live deployment, 2026-07-31)

Endpoint `POST /api/v1/asample`, base model `Qwen/Qwen3.5-4B` (a VL model —
`Qwen3_5ForConditionalGeneration` with `vision_config`). Prompt rendered by the
client as `[encoded_text(prefix)] + [image(JPEG, expected_tokens=64)] +
[encoded_text(suffix)]`, where prefix/suffix are the chat-template tokens around
the `<|vision_start|><|image_pad|>×N<|vision_end|>` placeholder run (the image
chunk replaces the placeholder run, per the tinker SDK `prompt.chunks`
interleaving contract).

| image chunk variant | asample | retrieve_future | output | model says |
|---|---|---|---|---|
| `image` JPEG, `expected_tokens=64` | **200** | 200, 64 tok | text-only answer | "there is no image… I cannot see images" |
| `image` JPEG, `expected_tokens=9999` (wrong) | **200** | 200, 48 tok | identical text | same |
| `image` JPEG, no `expected_tokens` | **200** | 200, 48 tok | identical text | same |

Three telling signals:

1. **All three return HTTP 200** (accepted) + a real 200 `retrieve_future` with
   generated tokens — not a 400/500.
2. **The reply is byte-identical regardless of the image chunk** — the model
   never sees it; it answers the text prompt alone.
3. **`expected_tokens` is not validated at all** (9999 is accepted) — the server
   isn't even reading the image chunk to compute/verify its token footprint.

This is a silent drop: the client gets a successful-looking 200 + real tokens,
but the result is semantically wrong (blind), with **no error signal** to detect
it programmatically.

## Control: identical request succeeds on tinker-prod (color-sensitive)

The **exact same chunk payload** (JPEG + `expected_tokens=64`, placeholder run
replaced by the image chunk — the same `prompt.chunks` wire shape mint accepts)
was sent to Thinking Machines' tinker-prod `asample` with the same base model
(`Qwen/Qwen3.5-4B`). tinker-prod **does** run the vision encoder and is
color-sensitive:

| image | tinker-prod output |
|---|---|
| solid red 64×64 | "…a solid red square (or rectangle, though it looks square)" |
| solid green 64×64 | "…a solid block of bright green pixels… the dominant color is clear" |

mint on the same two images returns an identical blind "no image" reply for
both. Both clients emit the same `prompt.chunks`; the divergence is server-side
(mint drops the image chunk on the sampling path; tinker threads it into the
vision encoder). This rules out a client/chunk-shape problem and localizes the
bug to mint's sampling path.

## Root cause

`ModelInput.to_ints()` / `to_token_ids()`
(`mint_server/models/types.py:102-113`) is a strict text-only flatten — it only
walks `EncodedTextChunk.tokens`, ignoring (and, in the committed source,
rejecting) any non-text chunk:

```python
def to_ints(self) -> list[int]:
    if not all(isinstance(chunk, EncodedTextChunk) for chunk in self.chunks):
        raise ValueError(
            "to_ints only supported for ModelInput with EncodedTextChunks, "
            f"got {[type(chunk).__name__ for chunk in self.chunks]}")
    return [token for chunk in self.chunks for token in chunk.tokens]

def to_token_ids(self) -> list[int]:
    """Backward-compatible alias for strict text-only flattening."""
    return self.to_ints()
```

The sampling route flattens via only this path and forwards the result to the
engine as token IDs — the image chunk is never read again:

- `mint_server/routes/sampling.py:1362`, `:1427` — preflight length gates
  (`request.prompt.to_token_ids()`)
- `mint_server/routes/sampling.py:1840` — `token_ids = request.prompt.to_token_ids()`
  in the background sampler
- the `engine.generate` / `generate_many` calls then pass only
  `prompt_ids=token_ids`; **no** `multi_modal_data`
- `mint_server/backend/inference/multi_lora_engine.py:856` / `:986` —
  `async def generate(*, prompt_ids: list[int], …)` / `generate_many(prompt_ids:
  list[int], …)`; the vLLM dispatch (`generate_base.remote` /
  `generate_with_lora.remote`) forwards only `prompt_ids` +
  temperature/top_k/top_p/max_tokens/stop/logprobs — no image / multimodal field

So image bytes parsed from the request are dropped at the flatten boundary and
never reach vLLM. (Note: the committed `to_ints()` `raise`s on image chunks, but
the **live deployment returns 200** — so the deployed server skips/drops
non-text chunks rather than raising. Either way the image never reaches the
engine; the observable effect is the silent 200-drop reported here. A clear
error would at least be detectable.)

> Multimodal **training** works over the same `image` chunk protocol
> (`engines/scripts/run_multimodal.py`); this issue is the inference/sampling
> counterpart.

## Reproduction

```bash
# Render the Qwen3.5-4B chat template for [text + image + text], split the
# placeholder run into prefix/suffix token-id lists, and interleave the image
# chunk in its place (the tinker SDK prompt.chunks contract). JPEG + expected_tokens=64.

curl -i "$MINT_BASE_URL/api/v1/asample" \
  -H "Authorization: Bearer $MINT_API_KEY" \
  -H "Content-Type: application/json" \
  -H "x-tinker-sampling-backpressure: 1" \
  --data '{
    "num_samples": 1,
    "prompt": {"chunks": [
      {"type":"encoded_text","tokens":[<prefix token ids>]},
      {"type":"image","data":"<64x64 red JPEG base64>","format":"jpeg","expected_tokens":64},
      {"type":"encoded_text","tokens":[<suffix token ids incl. generation prompt>]}
    ]},
    "sampling_params": {"max_tokens": 64, "temperature": 0},
    "sampling_session_id": "<sampling session on Qwen/Qwen3.5-4B>",
    "seq_id": 1,
    "prompt_logprobs": false,
    "topk_prompt_logprobs": 0,
    "type": "sample"
  }'
```

Then poll `POST /api/v1/retrieve_future {"request_id": …}` until `sequences[0]`
arrives. Expected: a reply describing the image (e.g. "red"). Actual: a 200 with
an image-blind text reply. Repeating with `expected_tokens: 9999` or omitting it
yields the identical reply — confirming the image chunk is not processed.

## Suggested fix (sketch)

Thread the image through the sampling path in the shape vLLM expects
(`multi_modal_data={"image": [bytes|base64, …]}` keyed to the placeholder run
in `prompt_token_ids`):

1. Add `ModelInput.to_request_inputs()` (or similar) returning
   `(prompt_token_ids: list[int], multi_modal_data: dict | None)` instead of the
   text-only `to_token_ids()`. `expected_tokens` is already on each image chunk
   for length accounting; use it for the preflight gate instead of raising.
2. In `mint_server/routes/sampling.py`, call it once (replacing the `:1362`,
   `:1427`, `:1840` flatten sites) and pass `multi_modal_data` into
   `engine.generate` / `generate_many` and the coalesced (`_coalesced_generate`)
   path.
3. In `mint_server/backend/inference/multi_lora_engine.py`, thread
   `multi_modal_data` through `generate_base.remote` / `generate_with_lora.remote`
   into vLLM's `SamplingParams` / `LLM.generate(prompt_token_ids=…,
   multi_modal_data=…)`.

The placeholder tokens must be **kept** in `prompt_token_ids` for vLLM (unlike
tinker/mint's chunk-interleaving, which *replaces* them) — the client already
emits both shapes; the server just needs to stop dropping the image.

## Related

- #814 (open) — Rust OpenAI chat route forwards raw messages to token-only
  sampling. Same "token-only sampling" root, different symptom (text prompts) and
  route.
- `engines/scripts/run_multimodal.py` — multimodal **training** over the same
  `image` chunk protocol; this issue is the inference-side counterpart.

## Environment

- mint-server live deployment (base model `Qwen/Qwen3.5-4B`), probed 2026-07-31.
- Committed source inspected at `64f2036d5f377e763b77e07f5f660452db6f7e4d`.
- Serving backend: vLLM.
- Client: AnyHarness `call_mint_sample` → `MetaAdapter.tokenizer.render_prompt_chunks`
  (PromptChunk hierarchy + MultimodalProcessor: PNG→JPEG re-encode, expected_tokens
  via smart_resize). The identical client path succeeds on tinker-prod.
