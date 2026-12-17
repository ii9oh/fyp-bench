# Model registry

Every GGUF used in the study: its source, the conversion, and its checksum. llama.cpp is commit 5e03bdd (vendor/llama.cpp) for both conversion and quantization.

| Model | HF repo @ revision | Variant | File | sha256 |
|---|---|---|---|---|
| llama-3.2-1b-instruct | bartowski/Llama-3.2-1B-Instruct-GGUF (spike only, pre-quantized) | Q4_K_M | spike/Llama-3.2-1B-Instruct-Q4_K_M.gguf | 6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83 |
| qwen3.5-2b | Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc | F16 (master) | gguf/Qwen3.5-2B-F16.gguf | (master, not deployed) |
| qwen3.5-2b | Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc | Q4_K_M | gguf/Qwen3.5-2B-Q4_K_M.gguf | 33f15bd8a3888fa1ef88ad0d58bde92af5e0e128c80dabc3b2488d679dc61499 |
| qwen3.5-2b | Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc | Q4_0 (5.05 BPW) | gguf/Qwen3.5-2B-Q4_0.gguf | 29d17f89d11450f64817c830b1585b6b5e09bf833dd28aa84725b903e580ffd3 |
| qwen3.5-2b | Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc | Q3_K_M (4.60 BPW) | gguf/Qwen3.5-2B-Q3_K_M.gguf | 526c7a94750166c15e409596a1f13623786fcfc3aa1a82a06573661ab2301597 |
| phi-4-mini-instruct | microsoft/Phi-4-mini-instruct @ cfbefacb99257ffa30c83adab238a50856ac3083 | F16 (master) | gguf/Phi-4-mini-instruct-F16.gguf | (master, not deployed) |
| phi-4-mini-instruct | microsoft/Phi-4-mini-instruct @ cfbefacb99257ffa30c83adab238a50856ac3083 | Q4_K_M | gguf/Phi-4-mini-instruct-Q4_K_M.gguf | 108a89b553455167bd0bcb502163e03710b918968585f1aeb2bce51b0f2b3379 |
| qwen3.5-4b | Qwen/Qwen3.5-4B @ 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a | F16 (master) | gguf/Qwen3.5-4B-F16.gguf | (master, not deployed) |
| qwen3.5-4b | Qwen/Qwen3.5-4B @ 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a | Q4_K_M | gguf/Qwen3.5-4B-Q4_K_M.gguf | 9ab03d05c8a23837fd47ed3c351745751c8babe6e81dc4f148242f447c103daf |
| gemma-4-e2b-it | google/gemma-4-E2B-it @ 4adf15748de9e1a0097b6274cee9c15836c41c37 | F16 (master, text only) | gguf/gemma-4-E2B-it-F16.gguf | (master, not deployed) |
| gemma-4-e2b-it | google/gemma-4-E2B-it @ 4adf15748de9e1a0097b6274cee9c15836c41c37 | Q4_K_M (3.18 GiB, 4.65 B params incl. per-layer embeddings) | gguf/gemma-4-E2B-it-Q4_K_M.gguf | bdf11791220f39d71edc032903b726af956ccdf066363f6389fbfd1fa83469a3 |

Conversion: `~/venvs/llama-convert/bin/python vendor/llama.cpp/convert_hf_to_gguf.py <hf dir> --outtype f16` (torch 2.11.0, transformers 4.57.6). Exception: Gemma 4 needs transformers 5 (its tokenizer_config lists `extra_special_tokens`), so it was converted with `~/venvs/llama-convert-tf5` (torch 2.11.0, transformers 5.24.1). Quantization: `vendor/llama.cpp/build-mac/bin/llama-quantize <F16.gguf> <out.gguf> <TYPE>`.
Qwen3.5 runs with `chat_template_kwargs: {"enable_thinking": false}` (requests/smoke30-nothink.jsonl); the template then emits an empty think block.
For the main study, Llama 3.2 1B must be re-made from meta-llama/Llama-3.2-1B-Instruct the same way (gated: needs an HF login with the licence accepted).
