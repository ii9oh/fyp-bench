# llama-parity

## Bottom line
Build the engine around llama.cpp's own **`server-context` static library** (Option A below). It is the exact code llama-server runs, with no HTTP: load it in-process and call `server_routes::post_chat_completions` directly with the same JSON body that `runner.query` sends. This gives the same output as the server by construction. The existing iOS app (`ios/FYPBench`) already links `libserver-context.a` and runs `llama_server()` with HTTP, so on the iPhone this is the same code path minus the socket. A hand-written loop (Option B) can match only if it copies about 15 server behaviours listed below, and some of them (prompt-batch splitting for SWA and hybrid models, KV-cache cell layout, CPU flash-attention thread splitting) are easy to get wrong.

Paths: llama.cpp is `fyp-bench/vendor/llama.cpp` at commit 5e03bdd. Server code is in `tools/server/{server-common.cpp, server-context.cpp, server-schema.cpp, server-task.cpp, server.cpp}`; shared code is in `common/{chat.cpp, chat-auto-parser-generator.cpp, sampling.cpp, common.cpp, arg.cpp}`.

---
## 1. Chat request → `common_chat_templates_inputs` (`oaicompat_chat_params_parse`, server-common.cpp:1265)
- **Server-wide chat settings** (`chat_params`, built in `server_context_impl::load_model` → server-context.cpp:1583):
  - `use_jinja=true` (also the default in `common_params`).
  - `reasoning_format=COMMON_REASONING_FORMAT_DEEPSEEK` (default).
  - `prefill_assistant=true`.
  - `chat_template_kwargs = params.default_template_kwargs`. Note that arg.cpp:965 **always adds `preserve_reasoning:"true"`** to these kwargs.
  - `enable_thinking = use_jinja && common_chat_templates_support_enable_thinking(tmpls) && enable_reasoning!=0`. `enable_reasoning` defaults to -1 (auto).
  - `reasoning_budget=-1`, `force_pure_content=false`.
  - Templates come from `common_chat_templates_init(model, params.chat_template)`. This also sets `add_bos=llama_vocab_get_add_bos`, `add_eos`, and the bos/eos token text.
- **Per-request inputs:**
  - `messages = common_chat_msgs_parse_oaicompat(body.messages)`.
  - Tools are empty, so `params.tools` is null and the default template is used. `tool_choice=AUTO`.
  - `inputs.grammar = body.grammar`. In the jinja path this is not copied into `chat_params.grammar`, so the grammar stays a **USER** grammar.
  - `add_generation_prompt = body.add_generation_prompt ?? true`. `continue_final_message=NONE`, because the last message is from the user.
  - `reasoning_format` = server default unless the body overrides it.
  - `enable_thinking` = server default, overridden by the `chat_template_kwargs.enable_thinking` value `"true"`/`"false"`.
  - `chat_template_kwargs` = defaults merged with the request (`item.value().dump()`). The merged values reach the template as `extra_context` (chat.cpp:1299) and override `common_chat_extra_context()`.
- **Date injection:** `common_chat_extra_context()` **injects `date_string` and `datetime` from `std::localtime(now)`**. Llama-3.x templates print `Today Date: <date_string>`, so the prompt depends on the device's local date and timezone.
- The template context always gets `enable_thinking`, `bos_token`, `eos_token` and `add_generation_prompt`.

## 2. Rendering and tokenisation
- **Template selection:** `common_chat_templates_apply` → `_apply_jinja` → either a specialised template (gpt-oss, gemma4, qwen3-coder, …) or the differential **autoparser**: `peg_generator::generate_parser`.
  - `prompt = common_chat_template_direct_apply(tmpl, inputs)`.
  - `generation_prompt` = the difference between rendering with and without the generation prompt.
  - Also produced: `preserved_tokens`, `additional_stops`, `parser` (serialised PEG), `thinking_start_tag` / `thinking_end_tags`, and `format=PEG_NATIVE`.
- **BOS de-duplication** happens in `common_chat_template_direct_apply_impl`: if `add_bos` is set and the rendered text starts with the bos text, that text is stripped (same for eos at the end). Tokenisation does not de-duplicate; it only warns.
- **Tokenisation:** `tokenize_input_prompts(vocab, nullptr, prompt, add_special=true, parse_special=true)` → `common_tokenize(vocab, prompt, true, true)`, so BOS is added if the vocab asks for it. Special-token text inside user content becomes special tokens.
- **Prompt batching** (`pre_decode`):
  - One `llama_batch_ext` of up to `n_batch=2048` tokens, `seq_id=slot.id`, output only on the last token. `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, …)` splits it into ubatches of 512.
  - **Exception:** when `n_swa>0` or the memory type is `FULL`/`RS` (hybrid or recurrent models), the server splits the prompt at the last user-message start and at `n−(4+n_ubatch)` and `n−4` to create checkpoints. **Option B would have to copy this.**
  - Because `cache_prompt:false`, `n_past=0` and `seq_rm(slot,0,-1)`.

## 3. Sampling (`server_schema::eval_llama_cmpl_schema` + `common_sampler_init`)
- **Base parameters:** start from `params_base.sampling`, after `common_init_sampler_from_model` has applied any GGUF `general.sampling.*` keys (top_k, top_p, min_p, temp, penalty_repeat, sequence…). **A GGUF `penalty_repeat≠1` would change greedy output.**
- **Request fields:**
  - `max_tokens` is an alias of `n_predict`; the first of `n_predict` / `max_completion_tokens` / `max_tokens` that is present wins.
  - `temperature=0`, `seed=0` (fresh RNG per request).
  - `grammar` → `{COMMON_GRAMMAR_TYPE_USER, gbnf}`. A USER grammar is **not prefilled** with `generation_prompt`.
  - `grammar_lazy=false`, `grammar_triggers=[]`.
  - `preserved_tokens`: each one is tokenised and kept only if it is a single token.
  - Reasoning-budget fields are set only when the template has thinking tags. The budget sampler is created only if budget≥0, the grammar is lazy, or `reasoning_control` is set, so **none of these apply here**.
  - `logit_bias` = request biases plus the vocab's suppress tokens at −inf.
- **Default sampler chain:** logit_bias(if any) → penalties(64, 1.0, 0, 0 = no-op) → dry(0 = no-op) → top_n_sigma(−1) → top_k(40) → typical(1.0) → top_p(0.95) → min_p(0.05) → xtc(0) → temp_ext(0) → dist(seed).
  - `temp<=0` keeps the first max logit and sets the rest to −inf; `dist` then picks it. **So temperature 0 is argmax over the tokens the grammar allows.**
- **Grammar handling in `common_sampler_sample`:** run the chain first, check the chosen token against the grammar, and if it fails, apply the grammar to the full logits and run the chain again.
- **Sampler priming:** the server creates a fresh sampler per request, and `init_sampler` calls `common_sampler_accept(tok, false)` for every prompt token. This affects nothing when penalties are 1.0.
- **Speculative decoding** is off (`types={NONE}`), and so is backend sampling.

## 4. Stop conditions (`process_token`, server-context.cpp:1966)
- **Detokenisation:** `piece = common_token_to_piece(ctx, tok, special = params.special || preserved_tokens.count(tok))`, so end-of-generation (EOG) tokens add "".
- **Stop strings:** a full match on `antiprompt` truncates `generated_text`. `antiprompt` = request `stop` plus `chat_params.additional_stops`; if empty it falls back to the server's own list (empty).
  - The check is skipped while the text ends in incomplete UTF-8.
  - A partial match at the very end is NOT trimmed.
- **Context limit:** stop with `LIMIT` and `truncated` when `prompt.n_tokens()+1 >= n_ctx_slot` (prompt + earlier sampled tokens).
- **Length limit:** stop with `LIMIT` when `n_gen >= n_predict`, so the output has exactly `max_tokens` tokens.
- **EOG:** `llama_vocab_is_eog` → `STOP_TYPE_EOS`. The EOG token **is counted** in `n_gen` / `predicted_n` but is not decoded.
- **Finish reason:** `"stop"` for EOS or a stop word, `"length"` otherwise.

## 5. What `message.content` contains
- `server_task_result_cmpl_final::update` → `common_chat_parse(generated_text, false, parser_params)`. Inside, `common_chat_peg_parse(parser, generation_prompt+text, LENIENT)`.
- `parser_params` = `{format, reasoning_format=deepseek, generation_prompt, parser.load(chat_parser), parse_tool_calls=true}`.
- **Content may be modified:**
  - Reasoning between thinking tags is moved to `reasoning_content` and removed from `content`.
  - Invalid UTF-8 becomes U+FFFD.
  - For pure-content templates (Llama 3.2), `content` is the raw text with no trimming. An empty result gives `content:""`.
- `usage`: `completion_tokens = n_gen`, `prompt_tokens = task tokens`.

## 6. Timings (`server_slot_stats`, server-common.h:393)
- `t_start` is set when the slot enters PROCESSING_PROMPT. It does not include template rendering, tokenisation or the prompt-cache load.
- `t_prompt_last` is set after each prompt decode (synchronised) and **again after the first token is sampled**.
- `prompt_ms = t_prompt_last − t_start` (this is the TTFT).
- `predicted_ms = max(1µs, t_gen_last − t_prompt_last)`, where `t_gen_last` is set after each sample.
- `prompt_n = n_prompt_processed`; `predicted_n = n_gen`, which includes the first token and the EOG token.
- `predicted_per_second = (n_gen−1)/predicted_ms`.

## 7. Context and backend settings that can change numerics
- **Settings from the launch arguments** (`-c 4096 --jinja`, plus `-ngl 99` on iOS/Mac and `-t N` on Android):
  - `n_ctx=4096`, `n_batch=2048`, `n_ubatch=512`.
  - `flash_attn_type=AUTO`, `type_k=type_v=F16`, `swa_full=false`, `offload_kqv` and `op_offload` on.
  - `fit_params=true`, `warmup=true`.
  - **`n_parallel=-1` → 4 slots with `kv_unified=true`** (server.cpp:168). This is set in `llama_server()`, not in the argument parser.
  - `cache_ram=8192 MiB` and `cache_idle_slots=true`, so idle slots are saved to RAM and **cleared on every new task**. The KV cache is therefore empty with head=0 for each sequential request. That is why llama-server gives the same output regardless of request order.
- Threads default to `cpu_get_num_math()` (`n_threads_batch` = `n_threads`).
- **CPU flash-attention decode splits the KV cache into `nth` (thread-count) chunks once n_kv≥512** (`ggml-cpu/ops.cpp:9489`). Android parity therefore needs the exact same `-t`.
- **Build flags must match.** Android: NDK 27.0.12077973, `GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16`, `GGML_LLAMAFILE=OFF`, `GGML_OPENMP=OFF`, `GGML_CPU_REPACK=ON`, `KLEIDIAI=OFF`, Release. iOS: `build-ios` libs (Metal embedded, Accelerate BLAS, `GGML_METAL_TARGET_OS=macos`).

---
## Option A (recommended) — `engine.cpp` wraps `server_context` in-process
```c
// fyp_engine.h
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define FYP_API __attribute__((visibility("default"))) __attribute__((used))
typedef struct fyp_engine fyp_engine;
// argv = exact reference command line minus --host/--port, e.g.
// {"llama-server","-m",path,"-c","4096","--jinja","-ngl","99","--log-file",log}   (iOS)
// {"llama-server","-m",path,"-c","4096","-t","8","--jinja"}                        (Android)
FYP_API fyp_engine * fyp_engine_load(int32_t argc, const char ** argv, char ** err_out);
// request_json = identical body to runner.query; returns /v1/chat/completions JSON
FYP_API char * fyp_engine_chat(fyp_engine * e, const char * request_json, int32_t * status_out);
typedef struct { const char * messages_json; const char * grammar; int32_t max_tokens;
                 float temperature; int32_t seed; const char * chat_template_kwargs_json; } fyp_gen_request;
typedef struct { char * text; char * reasoning; char * finish_reason; int32_t prompt_tokens; int32_t output_tokens;
                 double prompt_ms; double gen_ms; double wall_ms; char * raw_json; char * error; } fyp_gen_result;
FYP_API int32_t fyp_engine_generate(fyp_engine * e, const fyp_gen_request * req, fyp_gen_result * out);
FYP_API char * fyp_engine_apply_template(fyp_engine * e, const char * request_json); // parity check of the prompt
FYP_API char * fyp_engine_props(fyp_engine * e);   // build_info, n_ctx, caps
FYP_API void   fyp_engine_cancel(fyp_engine * e);
FYP_API void   fyp_result_free(fyp_gen_result * r);
FYP_API void   fyp_string_free(char * s);
FYP_API void   fyp_engine_free(fyp_engine * e);
#ifdef __cplusplus
}
#endif
```
```cpp
// engine.cpp (sketch) — includes: server-context.h server-common.h server-http.h server-stream.h arg.h common.h log.h llama.h
struct fyp_engine {
  common_params params; server_context ctx_server; std::unique_ptr<server_routes> routes;
  std::thread loop; std::mutex mu; std::atomic<bool> cancel{false};
  std::function<bool()> should_stop = [this]{ return cancel.load(); };
};
fyp_engine * fyp_engine_load(int32_t argc, const char ** argv, char ** err) {
  static std::once_flag once;
  std::call_once(once, []{ std::setlocale(LC_ALL, "C");   // server does LC_NUMERIC; also pins %b in date_string
                           common_init(); server_stream_session_manager_start(); llama_backend_init(); });
  auto * e = new fyp_engine();
  if (!common_params_parse(argc, (char **) argv, e->params, LLAMA_EXAMPLE_SERVER)) { /* err */ }
  llama_numa_init(e->params.numa);
  // replicate llama_server() post-parse (server.cpp:168-196)
  if (e->params.n_parallel < 0) { e->params.n_parallel = 4; e->params.kv_unified = true; }
  if (e->params.kv_unified_per_slot > 0 && e->params.n_ctx == 0 && (uint32_t) e->params.fit_params_min_ctx != UINT32_MAX)
      e->params.n_ctx = e->params.n_parallel * e->params.kv_unified_per_slot;
  if (e->params.model_alias.empty()) e->params.model_alias.insert(e->params.model.get_name());
  e->routes = std::make_unique<server_routes>(e->params, e->ctx_server); // before load_model (as server.cpp)
  if (!e->ctx_server.load_model(e->params)) { /* err */ }
  e->routes->update_meta(e->ctx_server);
  e->loop = std::thread([e]{ e->ctx_server.start_loop(); });     // dedicated thread, never the Dart isolate
  return e;
}
static std::string call(fyp_engine * e, const server_http_context::handler_t & h, const char * path, std::string body, int32_t * st) {
  std::lock_guard<std::mutex> lk(e->mu); e->cancel = false;
  server_http_req req{ {}, {}, path, "", std::move(body), {}, e->should_stop };
  try { auto res = h(req); *st = res->status; std::string out = std::move(res->data); res->on_complete(); return out; }
  catch (const std::invalid_argument & x) { *st = 400; return safe_json_to_str({{"error", format_error_response(x.what(), ERROR_TYPE_INVALID_REQUEST)}}); }
  catch (const std::exception & x)        { *st = 500; return safe_json_to_str({{"error", format_error_response(x.what(), ERROR_TYPE_SERVER)}}); }
}
// fyp_engine_chat -> call(e, e->routes->post_chat_completions, "/v1/chat/completions", req, &st)
// fyp_engine_generate builds {messages,max_tokens,temperature,seed,cache_prompt:false,grammar?,chat_template_kwargs?}
//   then maps: text=choices[0].message.content, reasoning=message.reasoning_content, finish_reason,
//   prompt_tokens=timings.prompt_n, output_tokens=timings.predicted_n, prompt_ms=timings.prompt_ms, gen_ms=timings.predicted_ms
// fyp_engine_free: ctx_server.terminate(); loop.join(); routes.reset(); delete e;  (once at exit: server_stream_session_manager_stop(); llama_backend_free())
```
- **Linking on iOS:** link `build-ios/{tools/server/libserver-context.a, tools/mtmd/libmtmd.a, common/libllama-common.a, common/libllama-common-base.a, vendor/hash/libvendor-hash.a, src/libllama.a, ggml/src/libggml*.a, ggml-metal, ggml-blas}` plus the Metal, MetalKit, Accelerate and Foundation frameworks, `-lc++`, and the increased-memory-limit entitlement. httplib and llama-ui are not needed. Load it from Dart with `DynamicLibrary.process()`.
- **Linking on Android:** the existing `build-android/bin/*.so` each embed a static libc++ (`c++_static`, no `libc++_shared` dependency). Exceptions thrown by `oaicompat_chat_params_parse` inside `libllama-server-impl.so` would not be catchable in a separate `libfyp_engine.so`. Instead, build one `libfyp_engine.so` via `add_subdirectory(vendor/llama.cpp)` with the **identical** cache flags from `scripts/build_llamacpp.sh` and `BUILD_SHARED_LIBS=OFF` (or rebuild everything with `ANDROID_STL=c++_shared`), using the same NDK.
- **Calling from Dart:** run `fyp_engine_generate` inside `Isolate.run`, because it blocks. Cancellation works through `should_stop`, which is polled every 1 s (`HTTP_POLLING_SECONDS`).

## Option B (thin loop) — the exact calls to copy if Option A is rejected
1. **Load:**
   - Call `common_params_parse` with the same argv and apply the `n_parallel`/`kv_unified` adjustments above.
   - Set `params.n_outputs_max` / `n_outputs_max_per_seq` from `common_speculative_get_output_limits(n_batch, n_parallel, common_speculative_n_max(&params.speculative))`, each clamped to at least 1.
   - `auto init = common_init_from_params(params)`. This handles fitting, loading, `common_init_sampler_from_model`, threadpools and warmup. Afterwards `params.sampling` holds the GGUF-adjusted base settings.
   - `common_context_can_seq_rm(ctx)` (a probe decode, then a clear).
   - `tmpls = common_chat_templates_init(model, params.chat_template)`.
   - Build `server_chat_params` exactly as server-context.cpp:1608 does, or simply call `oaicompat_chat_params_parse` and `server_schema::eval_llama_cmpl_schema` from `libserver-context`.
2. **Per request:**
   - `chat = common_chat_templates_apply(tmpls, inputs)`.
   - `toks = common_tokenize(vocab, chat.prompt, true, true)`.
   - `sp = params.sampling`, then set `sp.temp=0`, `sp.seed=0`, `sp.grammar={COMMON_GRAMMAR_TYPE_USER, gbnf}`, `sp.generation_prompt=chat.generation_prompt`, `sp.preserved_tokens` = the single-token entries of `chat.preserved_tokens`.
   - `antiprompt = chat.additional_stops`.
   - `smpl = common_sampler_init(model, sp)`.
   - `llama_memory_clear(llama_get_memory(ctx), false)`.
   - Use a `common_batch b(ctx)`: add each token with `b.add(tok, i, seq, false)`, then `b.set_output(n-1, true)`, then `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get_sub_batch(off, ≤n_batch))`. **For SWA or hybrid models, add the checkpoint split points.**
   - Prime the sampler: `common_sampler_reset` + `common_sampler_accept(smpl, t, false)` for each prompt token.
3. **Loop:**
   - `id = common_sampler_sample(smpl, ctx, idx)`, then `common_sampler_accept(smpl, id, true)`.
   - `n_gen++`; at `n_gen==1` set `t_prompt_last=ggml_time_us()`; always set `t_gen_last`.
   - Get the piece with `common_token_to_piece(ctx, id, preserved.count(id))` and apply the `process_token` rules from §4.
   - If not stopping, decode `{id, pos_next}` with output=true and use idx=0.
4. **Result:**
   - `msg = common_chat_parse(text, false, pp)`, where `pp.format=chat.format`, `pp.reasoning_format=DEEPSEEK`, `pp.generation_prompt=chat.generation_prompt`, `pp.parser.load(chat.parser)`.

## Places where exact parity is at risk
1. **Date in the prompt (Llama 3.x).** The date comes from the device's local date and timezone. Pin it with `chat_template_kwargs:{"date_string":"…"}` on both the server and the app, or run both on the same day.
2. **Thread count on Android CPU.** Flash-attention split-KV makes results depend on `-t`, so use the reference value exactly (4 or 8).
3. **Build flags, NDK/clang version, static vs shared linking** (low risk, but must be verified).
4. **Server settings must not change.** `n_parallel=4` / `kv_unified=true` / `cache_ram=8192` / `cache_idle_slots`: changing `--cache-ram` or `-np` changes the KV layout and can flip tokens. Keep them identical on both sides.
5. **Prompt chunking for SWA and hybrid models** (Gemma, Qwen3.5) — Option B only.
6. **GGUF sampling metadata** — penalties or a sampler sequence in the GGUF.
7. **Locale.** Set `setlocale(LC_ALL,"C")`; this affects `strtof` for GGUF floats and `%b` in dates.
8. **Prompt construction in Dart vs Python.** Better: have the Mac emit `requests.jsonl` with the exact bodies and have the app replay them.
9. **The same `seed`/`temperature` and `cache_prompt:false` must be sent.**
10. **Cross-device outputs (Mac, iPhone, Android) are not expected to match.** Parity means server vs engine on the same device.
11. **Tied max logits** are broken by first position after top_k's partial sort (same code, so same result).
12. **The model-reload path** (FYPBench restarts the app per model): test load→free→load, or keep one model per session.

## Parity test plan
- **Same request set on both sides:** generate `requests.jsonl` from `bench/prompts.py`. Use a stratified subset of about 120 items: MC from every benchmark plus GSM8K and all six MGSM languages, including max_tokens-truncated items, and at least one thinking model.
- **Prompt check:** `POST /apply-template` on the server vs `fyp_engine_apply_template` must be byte-identical, and token ids must match `/tokenize`.
- **Mac golden run:** an `engine_cli` built from the build-mac config vs `scripts/mac_server.sh`. Compare `content`, `finish_reason`, `prompt_n`, `predicted_n`. In diagnostic runs only, set `logprobs:true, top_logprobs:5` on **both** sides to compare token ids and the logprob margin at the first divergence.
- **Device runs:** iPhone FYPBench (HTTP) vs the Flutter engine on the same iPhone; Android `adb llama-server -t N` vs the app engine with the same `-t N`. Use the same model hash, same date (or pinned date), and plugged-in state. Target 100% identical outputs.
- **Order-independence check:** run the set twice in shuffled order inside the engine; results must be identical.
- **Timing check:** `prompt_n` must match exactly, and `predicted_n` must include EOG. `prompt_ms`/`gen_ms` should agree within noise (TTFT excludes template rendering in both).
- **Report:** % token-identical, first divergence index, and logprob gap at that index.

## Key rules
- Recommend Option A: link llama.cpp's server-context static lib in-process and call server_routes::post_chat_completions with the exact runner body. This matches llama-server by construction, with no HTTP listener.
- Load the model through common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER) using the exact reference CLI (-c 4096 --jinja, plus -ngl 99 on iOS or -t N on Android). Then copy llama_server's post-parse step: n_parallel<0 becomes 4 with kv_unified=true, and set model_alias.
- Keep server defaults identical on both sides: n_parallel 4, kv_unified, cache_ram 8192, cache_idle_slots, n_batch 2048, n_ubatch 512, flash-attn auto, f16 KV. Changing them alters KV cache layout and can flip greedy tokens.
- On Android the thread count must equal the reference -t exactly. CPU flash-attention decode splits the KV cache across threads once n_kv>=512, so results depend on thread count.
- Compile llama.cpp for the app with identical flags, NDK and compiler: armv8.2-a+dotprod+fp16, LLAMAFILE off, OPENMP off, REPACK on (Android); the build-ios config (Metal embed, Accelerate) on iOS.
- Avoid catching C++ exceptions across separately c++_static-linked .so files. Build one engine .so (static libs) or rebuild everything with c++_shared.
- Llama-3.x prompts contain the device-local date (date_string from localtime). Pin it via chat_template_kwargs on both server and app, or compare runs made on the same day.
- Call setlocale(LC_ALL, "C") once at engine init. Run inference on a dedicated native thread and call the blocking FFI from a background isolate.
- Under greedy decoding, output_tokens (predicted_n) includes the EOG token. prompt_ms runs from prompt start to first token sampled and excludes template rendering and tokenisation.
- message.content is common_chat_parse output: reasoning is moved to reasoning_content and invalid UTF-8 becomes U+FFFD; content is otherwise untrimmed.
- The user GBNF grammar is a USER-type grammar: no generation-prompt prefill, not lazy. Temperature 0 means argmax over grammar-allowed tokens via the full default sampler chain.
- Prefer having the Mac emit requests.jsonl with exact request bodies for the app to replay, instead of re-implementing prompts.py in Dart.

## Open questions
- Which Android thread count did the reference runs use (android_deploy.sh defaults to -t 4; the task says -t 8)? The engine must use the identical value.
- Should date_string be pinned (e.g. via chat_template_kwargs) for Llama-3.x in both runner.py and the app? This changes prompts relative to the already collected smoke runs.
- Is Option A acceptable, i.e. linking llama.cpp's server-context/mtmd libs in-process (larger binary, no HTTP listener), or is a hand-written thin loop (Option B) required despite its parity risks?
- Which models are in the final study? If Qwen3.5 (hybrid) or Gemma (SWA) are included, Option B must copy the server's checkpoint-based prompt chunking.
- Should the app replay request bodies exported from Python (requests.jsonl), or must the prompt templates be ported to Dart?
- Should the server's 8 GiB RAM prompt cache stay at its default? Peak memory metrics include its growth, and turning it off would change KV layout on both sides.
- Is in-app model switching required, or is one model per app launch acceptable (as with FYPBench)?
