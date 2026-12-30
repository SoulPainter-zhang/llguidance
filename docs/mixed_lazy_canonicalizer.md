# Mixed Exact 模型级 Lazy Canonicalizer

> 状态：核心实现已完成。本文描述实际代码、格式和验证范围；LWD V1/V2、MTP 与完整边云联调仍需在目标环境验收。

## 1. 目标

Scheme-3 exact v1 为部署侧补充 canonical tokenization 时，会在每个 grammar 的编译阶段枚举 `(last_token_id, forced_bytes)`，生成 `forced_state_map`。有限长度 JSON string 会让少量语法状态扫描大量候选 token，造成编译时间和产物体积爆炸。

本实现把这项能力改为模型级 lazy canonicalizer：

```text
实际 mixed forced bytes
    -> mixed normalizer / pre-tokenizer 程序
    -> MixedArtifact::encode_segment()
    -> canonical mixed token IDs
```

因此，编译器只处理实际 grammar 和 direct mask，不再为所有潜在 suffix 预建请求级大表。部署侧仍不需要原 tokenizer、原词表明文、byte permutation 或逆置换。

## 2. 核心不变量

- `MixedCanonicalizer(π(x)) == native_tokenize_bytes(x)`，比较完整 token ID 序列。
- 在相同 token history 下，可信 native 与部署 lazy matcher 的 allowed set、`compute_ff_tokens()`、accept/reject 和 accepting 状态一致。
- 保留原生 canonical fast-forward/token healing；不退化为 mask-only、greedy、suffix-only 或 relaxed。
- direct/special token 事件继续走现有 direct-event 路径，不作为普通 UTF-8 文本交给 canonicalizer。
- BPE 只复用 `MixedArtifact::encode_segment()`，canonicalizer 不复制原词表或第二套 merge 数据。
- 本改动不涉及 vLLM 线协议、allowed-ordinal replay、model runner V1/V2 或“边云不传 token ID”约束。

## 3. 模型级程序

实现位于 `scheme3/src/canonicalizer.rs`，格式为 `mixed-lazy-canonicalizer-v1`。顶层字段为：

```text
format
compiler_abi
binding { profile_id, artifact_sha256, permutation_commitment }
program_sha256
program {
  kind,
  utf8_byte_classes,
  normalizer,
  regex_builder,
  split_roots,
  split_modes
}
```

文件使用 canonical JSON；`canonicalizer_sha256` 是文件字节的 SHA-256。加载时严格校验字段、program digest、artifact binding、compiler ABI、UTF-8 分类表、NFC 表和 regex root。未知组件、重复 NFC 映射、越界 root 或摘要不符均 fail-closed。

当前认证的程序：

- `bytelevel-bpe-v1`：无 normalizer 的 plain HF ByteLevel BPE。
- `qwen3-nfc-split-bytelevel-bpe-v1`：Qwen3/Qwen3.6 的 NFC、七分支 Split regex 和最终 plain ByteLevel。Qwen3.6 变体在字母与符号分支额外覆盖 `\p{M}` 组合符，两种完整 pattern 分别严格匹配。
- `glm-split-bytelevel-bpe-v1`：GLM5.2/GLM5.3（包括使用同一 tokenizer 的 Flash 变体）的无 normalizer、七分支 Split regex 和最终 ByteLevel。数字分支为 `\p{N}{1,3}`，ByteLevel 使用 `trim_offsets=true`；BPE `ignore_merges=true` 沿用 `MixedArtifact::encode_segment()` 的整词优先、未命中时回退 merges 语义。

Qwen3 与 GLM regex 均在原字节域构造后按可信 permutation 共轭。`\s+(?!\S)` 由版本化 `TrailingWhitespace` 模式执行，避免把 Unicode lookahead 直接施加到 mixed bytes。NFC 使用 mixed UTF-8 分解/组合表；部署程序不包含原 Unicode 字符串或置换表。编译时严格校验 native tokenizer 与 artifact 的 `ignore_merges` 标志一致，避免两侧采用不同 BPE 语义。

mixed 输入先按共轭 UTF-8 分类表切分合法与非法序列。合法序列执行 NFC、Split 和 BPE；非法 UTF-8 使用 mixed trie 的 greedy fallback，与现有 native byte tokenizer 的非法字节行为做差分验证。

## 4. MixedTokenizerEnv 接线

`scheme3/src/artifact.rs` 新增：

```rust
MixedCanonicalizer::from_native_tokenizer_json(...)
MixedCanonicalizer::from_json_slice(...)
MixedArtifact::into_env_with_canonicalizer_json(...)
MixedTokenizerEnv::with_lazy_canonicalizer[_json](...)
MixedTokenizerEnv::prepare_lazy_grammar(...)
```

`tokenize_bytes()` 的优先级为：

1. 可信 native oracle；
2. 已验证的 lazy canonicalizer；
3. legacy 非 canonical `encode_segment()` 路径。

可信 native binding 安装 canonicalizer 时，同一个 `Arc` 也安装到 `CanonicalNative.probe`。因此 trusted probe 和部署 matcher 使用同一程序，而 native oracle 仍可用于 grammar lowering 与差分验证。`tokenize_is_canonical()` 对可信 native 或 lazy canonicalizer 返回 true；`restore_native_rollback_captures()` 仍只由可信 native capture 能力决定。

## 5. Exact lgram v2

`prepare_lazy_grammar()` 保留：

- `prepare_byte_conjugated_grammar_with_shared_slicer()`；
- direct mask map 的发现、安装和收敛校验；
- 现有 EOS/terminal policy 和 direct/special token 语义。

它不调用 `compile_forced_token_map_with_stats()`，不运行 forced-map 固定点循环，也不合并 `direct_forced`。第二阶段若仍产生 `direct_forced` 会直接报错。

新格式：

```text
llguidance-mixed-prepared-grammar-v2
```

`PreparedGrammarBinding` 在 v2 中必须包含 `canonicalizer_sha256`，payload digest 使用独立 v2 domain。v2 wire 省略空 `forced_state_map` 和零 collector counters；加载器拒绝任何 forced-map/collector 内容。`PreparedMixedGrammar::import_for_env()` 同时校验 artifact 与 canonicalizer 绑定。

旧 `import_deployment_json()` 明确拒绝 v2，防止调用方绕过环境摘要校验。exact v1 和 relaxed envelope 的导入/API 保留，二者不会自动升级为 v2。

## 6. Python ABI

`python_ext/src/scheme3.rs` 导出：

- `LLMixedCanonicalizer.trusted_native(...)`：可信编译；
- `LLMixedCanonicalizer(mixed_artifact, canonicalizer)`：部署加载；
- `to_json()`、`sha256`、`tokenize_bytes_marker()`；
- `LLScheme3Env(..., canonicalizer=...)`；
- `LLScheme3Env.trusted_native(..., canonicalizer=...)`；
- `LLScheme3Env.prepare_lazy_grammar()`；
- `prepare_scheme3_grammar_lazy()`。

runtime template 共享不可变模型环境和 prepared factory，每个请求仍创建独立 matcher。`LLMatcher.from_scheme3()` 没有 canonicalizer 参数，不能加载 exact v2；v2 调用方必须使用绑定了 canonicalizer 的 `LLScheme3Env`。

TikToken 继续使用 `trusted_tiktoken()`、`prepare_scheme3_grammar_tiktoken()` 和 exact v1。

## 7. 复杂度

| 项目 | exact v1 | lazy exact v2 |
| --- | --- | --- |
| forced 编译 | 多轮语法状态 × 候选词表推进 | 不执行 |
| forced 产物 | 请求级 forced entries | 0 条 |
| 运行时 | 查询请求级大表 | 只对实际 forced bytes 分段和 BPE |
| 模型成本 | 每个 grammar 重复支付 | 每模型一份不可变程序 |

普通 grammar lowering、native slicer 和 direct map 仍有自身成本。本方案消除的是有限长度字符串引发的 forced-map 爆炸，不承诺所有 schema 都为毫秒级。

## 8. 本地验证范围

已执行：

- toy simple ByteLevel BPE：identity/reverse permutation 下 native/lazy token IDs 一致；
- toy Qwen3.6 NFC + Split + ByteLevel：identity/reverse permutation 下，contraction、组合符、NFC、Hangul、JSON 和空白文本的 native/lazy 完整 token IDs 一致；
- toy GLM Split + ByteLevel + `ignore_merges`：identity/reverse permutation 下，连续数字、contraction、JSON、空白、中文、组合符和非法 UTF-8 的 native/lazy 完整 token IDs 一致，并覆盖 canonicalizer JSON round-trip；
- exact v2：无 native、无 forced map 部署成功，trusted/deployed 逐步 mask 和 fast-forward 一致；
- direct/special 回归：`<[261]> "ab"` 保留 direct mask、不产生 forced map，special ID 与普通正文逐 token 回放并最终 accepting；
- 真实 Qwen3 structural-tag：`` direct trigger 后接 JSON schema，direct map 为 1 条，回放 IDs 为 `[151644, 4913, 957, 788, 16, 92]`，与原生 HF 一致并最终 accepting；
- 真实 Qwen3-0.6B 资产：普通文本、contraction、JSON、空白、中文、NFC、Hangul、Unicode whitespace 和非法 UTF-8 差分一致；
- 黄区 v20 `name.maxLength=12`：lgram v2 为 `670,227 B`，本机 Rust 测试约 `1.0449 s`；
- v21 `minLength=1,maxLength=3`：lgram v2 为 `670,227 B`，同进程后续编译约 `36.429 ms`；
- 完整 `json_nested`：lgram v2 为 `701,786 B`，同进程后续编译约 `48.982 ms`；
- 三者均无 `forced_state_map`。

这些数字来自本机 Qwen3-0.6B 资产，不是 Qwen3.6-27B 或 NPU 结果。真实 GLM5.2/5.3 资产已有 `glm_native_segments` 差分入口，覆盖完整 lazy tokenization，但仍需在目标资产环境执行。27B 资产、完整 vLLM 集中式服务、LWD V1/V2、MTP、边云 replay 和黄区请求矩阵仍需目标环境验证。
