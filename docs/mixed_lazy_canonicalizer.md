# Mixed Exact 模型级 Lazy Canonicalizer 设计

> 状态：设计待实现。本文描述 `llguidance-mixed-prepared-grammar-v2`，不是对当前 v1 已实现行为的说明。
>
> 配套产物生成设计：`mixed-tokenizer/docs/mixed_lazy_canonicalizer.md`。

## 1. 目标

为 Scheme-3 mixed exact 增加模型级、部署侧可执行的 lazy canonicalizer：

```text
mixed forced bytes
    -> mixed normalizer / pre-tokenizer 程序
    -> 现有 MixedArtifact::encode_segment()
    -> 与原生 HF tokenizer 一致的 token IDs
```

目标是同时满足：

- 请求级 lgram 不再枚举和保存 `(last_token_id, forced_bytes)` 全量映射。
- 有限长度 JSON string 不再触发“语法状态 × 全词表 successor”的 forced-map 编译爆炸。
- 保留原生 llguidance 的 canonical fast-forward/token-healing 行为。
- 部署侧不需要原生 tokenizer、原词表明文、byte permutation 或逆置换。
- 集中式 mixed guidance 与 LWD 云端 guidance 使用同一份模型级能力和运行时实现。
- xgrammar、relaxed prototype、direct/special token 事件和 LWD 线协议保持各自现有语义。

## 2. 当前问题与根因

### 2.1 当前 exact 为什么需要 forced map

原生 fast-forward 会对“前一个 token 的字节 + 当前 forced suffix”重新分词。上一个 token 不同，BPE 合并结果可能不同，因此当前表键是：

```text
(last_token_id, forced_bytes)
```

当前部署侧 `MixedTokenizerEnv` 没有完整 canonical tokenizer，只能查请求级 `forced_state_map`。可信侧 `prepare_grammar()` 因而预先枚举所有可能影响 parser 的 last token。

主要路径：

- `scheme3/src/artifact.rs:1295`：构造 probe、反复收集 forced map、再收集 direct map。
- `parser/src/scheme3.rs:733`：遍历候选 token，clone/consume stock 与 mixed matcher。
- `parser/src/scheme3.rs:452`：为候选物化原生 tokenization。
- `parser/src/tokenparser.rs:1165`：部署时优先查询 `forced_suffix_tokens()`；只有 canonical tokenizer 才能绕过该表。

### 2.2 有限长度字符串为什么放大问题

`minLength/maxLength` 会使大量 token 都可能成为字符串收尾 token。不同收尾位置暴露的 forced suffix 又可能不同，于是少量语法状态也会扫描大范围词表。

黄区对单个 `maxLength=12` 属性的实测：

- `visited_states = 742`；
- `clone_pairs = 17,962,348`；
- forced entry 为 `480,293` 条；
- `forced_state_map` JSON 字段约 24 MB；
- prepare 约 227 秒。

根因是编译期把可延迟执行的 tokenization 展开成了请求级全词表表，不是单纯序列化效率低或 cache 容量不足。

### 2.3 不采用的替代方案

- 只扩大 tokenization cache：不能消除 successor 枚举、matcher clone 和表项生成。
- 只压缩 FSM 或改列式存储：不能消除编译期枚举。
- 减少代表 token：破坏 last-token exact 覆盖。
- 完全 mask-only：改变原生 tokenization、fast-forward 和模型质量语义。
- 把 relaxed prototype 作为默认降级：放松 token 级约束，且不支持当前完整 gen/direct 语义。

## 3. 总体架构

```mermaid
flowchart LR
    subgraph Trusted[可信侧：每个模型一次]
        N[原生 tokenizer] --> G[生成并验证 mixed canonicalizer]
        P[byte permutation] --> G
        A[mixed_tokenizer.json] --> G
        G --> C[mixed_canonicalizer.json]
    end

    subgraph Prepare[可信侧：每个 grammar]
        S[schema / grammar] --> L[现有 grammar lowering 与 byte conjugation]
        C --> L
        L --> D[direct mask map 编译]
        D --> V2[lgram v2：无 forced_state_map]
    end

    subgraph Runtime[部署侧：实际 forced suffix]
        V2 --> M[request-local matcher]
        C --> E[MixedCanonicalizer]
        A --> E
        M --> F[实际 mixed forced bytes]
        F --> E
        E --> B[现有 encode_segment BPE]
        B --> T[canonical native token IDs]
        T --> M
    end
```

核心变化是：

> 从“为所有可能的未来预先算表”改为“模型具备精确计算能力，只为实际发生的 forced bytes 计算”。

## 4. 模型级 Canonicalizer 契约

### 4.1 语义定义

设原生字节为 `x`，字节置换为 `π`，原生 forced-tokenization oracle 为 `N`。canonicalizer 必须满足：

```text
MixedCanonicalizer(π(x)) == N(x)
```

比较的是完整 token ID 序列和固定 token 数，不只是解码后的文本。

这里的 `N` 是当前 `TokEnv::tokenize_bytes/tokenize_bytes_marker` 在 forced suffix 路径上的语义，不是用户 prompt 的 chat-template 编码；不能自行增加 BOS/EOS 或执行 prompt post-processor。

必须覆盖两类调用：

```text
N(decode(last_token) + suffix)
N(suffix)
```

前者用于 token healing，后者用于完整结果不能以原 last token 为前缀时的现有回退分支。

### 4.2 输入与输出

新增 Rust 组件建议位于 `scheme3/src/canonicalizer.rs`：

```rust
pub struct MixedCanonicalizer { /* immutable model-level program */ }

pub struct CanonicalTokenization {
    pub token_ids: Vec<TokenId>,
    pub num_fixed: usize,
}

impl MixedCanonicalizer {
    pub fn from_json_slice(raw: &[u8], artifact: &MixedArtifact) -> Result<Self>;
    pub fn tokenize_bytes_marker(&self, mixed: &[u8]) -> Result<CanonicalTokenization>;
}
```

要求：

- 输入是 mixed ordinary bytes。
- direct/special token 事件继续由现有 direct-event 路径处理，不把 direct frame 当普通 UTF-8 文本送入 canonicalizer。
- 输出沿用现有 mixed token IDs；字节混淆不改变 ID 空间。
- BPE 继续调用 `MixedArtifact::encode_segment()`，不复制第二套 merge 实现。
- 模型环境内共享的 canonicalizer 不可携带 parser、grammar、rollback 或请求状态。
- 第一版不依赖共享结果 cache 保证正确性；后续若加 cache，只以实际 mixed tokenization 输入为键，必须有界且线程安全。

### 4.3 normalizer / pre-tokenizer 的执行边界

不能直接在 mixed bytes 上运行原 HF Unicode regex。任意字节置换后，mixed bytes 通常不是合法 UTF-8，Unicode 字符类和空白类也不能直接沿用。

可信侧必须先把原生组件转换成原始字节域语义，再对其输入、输出、分类表和转移做共轭。部署侧执行的是转换后的字节自动机或有界字节码程序。

第一版只认证 Qwen3 当前使用的 HF ByteLevel BPE normalizer/pre-tokenizer 组合。每个组件必须有结构化、语义保持的转换规则；差分测试只能补充验证，不能替代对未支持组件的拒绝。

遇到未知 normalizer、pre-tokenizer、pattern behavior、delimiter 语义或版本 opcode 时，必须在产物生成或加载阶段失败，禁止：

- 忽略该组件；
- 用 greedy tokenization 代替；
- 退回 suffix-only tokenization；
- 自动切换 relaxed；
- 仍将 `tokenize_is_canonical()` 返回为 true。

### 4.4 产物绑定

模型级文件名固定为：

```text
mixed_canonicalizer.json
```

格式为 `mixed-lazy-canonicalizer-v1`，至少绑定：

- `profile_id`；
- `artifact_sha256`；
- `permutation_commitment`；
- canonicalizer compiler ABI；
- 支持的 native tokenizer 组件类型；
- 程序版本与完整性摘要。

`canonicalizer_sha256` 是 canonical JSON 文件字节的 SHA-256。exact lgram v2 必须额外携带并校验这个摘要，防止同一 mixed artifact 搭配不同 canonicalizer 时静默复用旧 grammar。

部署文档不得包含原生词表明文、原始 tokenizer JSON、置换表或逆置换表。

## 5. llguidance 改动

### 5.1 `MixedTokenizerEnv`

修改 `scheme3/src/artifact.rs`：

- 增加 `lazy_canonicalizer: Option<Arc<MixedCanonicalizer>>`。
- 部署构造函数接收并校验 `mixed_canonicalizer.json`。
- 可信 native binding 同时绑定同一份 lazy canonicalizer，使编译 probe 与部署 matcher 使用完全相同的 tokenization 语义。
- `tokenize_bytes()` 的优先级调整为：
  1. 可信 native binding：仅用于可信侧原生 oracle；
  2. lazy canonicalizer：可信 probe 与部署侧共同使用；
  3. 无 canonicalizer 的旧非 canonical 环境：仅保留给明确 legacy/relaxed API，不能创建 exact v2。
- `tokenize_bytes_marker()` 在 lazy 路径返回 canonicalizer 的完整结果。
- `tokenize_is_canonical()` 仅在可信 native 或已验证 lazy canonicalizer 存在时为 true。
- `restore_native_rollback_captures()` 继续只表示可信 native capture 恢复能力；加载 lazy canonicalizer 不应自动改变 capture/rollback 字节表示。
- direct mask、EOS/terminal policy、capture decoding 和 out-of-band special token 逻辑保持不变。

`parser/src/tokenparser.rs` 的现有分支可以直接复用：

```text
tokenize_is_canonical() == true
    -> tokenize_bytes_marker()
    -> 现有 prefix 检查、chop、token healing 与 fast-forward
```

该路径不应再查询 `forced_suffix_tokens()`。

### 5.2 exact `prepare_grammar()`

对 exact v2：

1. 保留 `prepare_byte_conjugated_grammar_with_shared_slicer()`。
2. 删除 `compile_forced_token_map_with_stats()` 的生产调用。
3. 删除 forced-map lookup-miss 固定点循环。
4. 不再构造 `ForcedStateOverride`。
5. 保留 direct mask map 的发现、安装和收敛校验。
6. direct map 编译不得再通过 `record_suffix()` 产生 `direct_forced`；direct token 事件与普通 forced bytes 的 tokenization 由 lazy canonicalizer 负责。
7. v2 wire 不包含 `forced_state_map`、forced lookup miss 或 forced collector clone 统计。

需要特别检查 `compile_direct_mask_map()` 的两个阶段。只删除 `artifact.rs:1325` 的循环而保留 direct 阶段 suffix 收集，会在 structural tag/direct grammar 上保留同类问题。

旧 collector 可以暂时为历史测试或 v1 读取工具隔离保留，但验收必须证明 exact v2 生产路径调用次数为零。relaxed prototype 继续走独立格式和 API。

### 5.3 lgram v2 与加载校验

修改 `scheme3/src/deployment.rs`：

```text
llguidance-mixed-prepared-grammar-v1
    -> llguidance-mixed-prepared-grammar-v2
```

v2 要求：

- prepared binding 包含必填 `canonicalizer_sha256`；
- `compiler_abi` 与当前运行时一致；
- profile/artifact/permutation commitment 与模型环境一致；
- canonicalizer 摘要与当前模型环境一致；
- payload digest 覆盖新增 binding；
- exact v2 wire 不包含 forced map 字段，也不依赖 legacy map 补齐缺失结果。

建议使用独立的 prepared-grammar binding 类型，而不是给所有 mixed artifact 增加一个可省略字段。v2 的必填约束不能依赖调用方自觉。

digest domain 随格式升级为 v2，避免把 v1/v2 的相同字段序列化成相同 payload 身份。

### 5.4 Python ABI

修改 `python_ext/src/scheme3.rs`、`python/llguidance/_lib.pyi` 和必要导出：

- `LLScheme3Env` 部署构造接收 canonicalizer bytes。
- `trusted_native()` / `trusted_tiktoken()` 接收同一 canonicalizer bytes。
- one-shot prepare/import API 接收同一 canonicalizer bytes。
- 新增只读 `LLMixedCanonicalizer(mixed_artifact, canonicalizer).tokenize_bytes_marker()` binding，供可信构建做 token ID 差分验证；该接口不持有原生 oracle。
- runtime template 持有不可变模型环境和 prepared grammar，但每个请求仍创建独立 matcher。
- exact v2 缺少 canonicalizer 时立即报错。
- 所有 JSON 输入继续使用有界读取；canonicalizer 也使用现有 64 MiB 上限，不新增配置项。

Python ABI 的变化由 `mixed-tokenizer` 统一调用，vLLM 不直接构造这些 Rust 对象。

## 6. Exact 语义与不变量

### 6.1 必须保持

在相同 token history 下：

```text
原生集中式 allowed set == mixed exact allowed set
```

并对 forced/fast-forward 路径保持：

- 相同 canonical token IDs；
- 相同单 token forced mask；
- 相同 `num_fixed` 与 suffix-only 回退结果；
- 相同 accept/reject、completed 和 error 状态；
- 相同 rollback/reset 后状态；
- direct/special token 事件不被普通字节 canonicalizer 重解释。

### 6.2 本设计不改变

- grammar 接受的 byte language；
- sampled token 的概率计算和采样参数；
- xgrammar 的编译与 mask；
- LWD `mixed-grammar-handle-v1`、artifact chunk/status、allowed-ordinal replay code；
- model runner V1/V2 的 bitmask 和 DOWN 处理；
- 生产路径“边云不传 token ID”的约束。

### 6.3 可证明范围

canonicalizer 保证相同 logits 和采样决策下，约束系统不会引入不同 token。它不承诺不同硬件、不同 LM head 数值路径在非约束 raw-rank 情况下得到相同采样结果；该问题仍由现有 LWD replay 契约分别处理。

## 7. 复杂度与预期结果

设语法状态数为 `S`、词表大小为 `V`、forced suffix 种类数为 `F`、实际 forced bytes 长度为 `B`：

| 项目 | 当前 exact v1 | lazy exact v2 |
| --- | --- | --- |
| forced 编译 | 多轮 `S × V` 候选推进 | 不执行 |
| forced 产物 | 约 `V × F` 条潜在表项 | 0 条 |
| 运行时 | 查询请求级大表 | 只对实际输入执行分段和 BPE |
| 模型成本 | 每个 grammar 重复支付 | canonicalizer 每模型一次 |
| BPE | 离线表内预计算 | 现有 `encode_segment()`，约 `O(B log B)` |

普通 grammar lowering、原生 slicer 和 direct map 仍有自身成本。本方案针对有限长度字符串引入的额外爆炸，不宣称所有 schema 编译都降到毫秒级。

黄区 v20 的约 24 MB forced map 应完全消失；完整 `json_nested` 不应再因该表超过 64 MiB。

## 8. 测试与验收

### 8.1 Canonicalizer 等价性

在真实 Qwen3 资产上比较完整 token ID 序列：

- 全部单字节与关键双字节组合；
- 合法/非法 UTF-8、NFC 边界、组合字符、Unicode 空白；
- JSON 引号、冒号、逗号、括号、反斜杠、转义、数字；
- 不同 last token 与 suffix 的拼接；
- pre-tokenizer segment 边界和空 segment；
- full tokenization 与 suffix-only tokenization；
- direct/special 事件仍走原路径。

结构等价转换是支持组件的前提；随机差分测试通过不能使未知组件变成受支持组件。

### 8.2 与当前 exact v1 的差分回归

对能够在合理时间内编译 v1 的 grammar，逐步比较：

- token mask；
- fast-forward token IDs；
- accept/reject；
- rollback/reset；
- direct map 和 capture；
- forced suffix miss 不错误 fail-open。

完整超大 schema 使用原生 oracle 和功能/性能验收，不要求先生成已经不可行的 v1 对照产物。

### 8.3 问题 B 基准

固定真实模型、进程和编译选项，分别测试：

- v20：单个 `maxLength=12` string；
- v21：`minLength=1,maxLength=3` string；
- 完整 `json_nested`。

必须满足：

- exact v2 forced collector 调用次数为 0；
- forced entry 数为 0；
- 无 `S × V` forced clone；
- 产物无 forced map，且不触发 64 MiB 失败；
- 三个 schema 均成功编译、导入并完成生成；
- 报告 prepare、export、部署 import、首个 matcher 和每步 tokenization 耗时。

### 8.4 功能与故障回归

覆盖 literal、choice、regex、EBNF、JSON、structural tag、direct/special、rollback、reset、MTP/speculative decoding，以及：

- canonicalizer 缺失、摘要错误、ABI 错误；
- 未知 opcode、越界 ID、截断程序和超限输入；
- v1 exact lgram 与新环境混用；
- 多请求共享模型环境时 matcher 状态隔离；
- 失败不得自动回退 relaxed 或 xgrammar。

### 8.5 LWD 端到端

在不改 vLLM 代码的前提下，由黄区验证：

- 云只部署 mixed runtime/canonicalizer/lgram，无原 tokenizer 和逆置换；
- xgrammar/guidance auto 与 per-DP 锁行为不变；
- 边云生产 DOWN 仍只传 rank/allowed ordinal；
- V1/V2、MTP accepted 前缀、流式和多边请求级建链正常；
- 云 sampled 与边 replayed 逐 seqno 一致。

## 9. 实施顺序

1. 实现 `MixedCanonicalizer` 解析、执行和最小 Qwen3 组件集，先用独立差分测试证明 token IDs 等价。
2. 将 lazy canonicalizer 接入 `MixedTokenizerEnv`，在不改 grammar 编译的情况下验证运行时 canonical fast-forward。
3. 切换 exact prepare v2，删除 forced-map 生产调用及 direct 阶段 suffix 收集。
4. 升级 lgram binding、digest 和 Python ABI。
5. 由 mixed-tokenizer 生成、绑定并发布 canonicalizer，重建真实模型资产。
6. 跑完整集中式、LWD V1/V2 和性能验收后，再删除无调用方的 legacy forced-map 生产代码。

每一步都必须保持 fail-closed；不能把“编译更快”作为跳过等价性验证的理由。
