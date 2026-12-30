use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap},
    path::Path,
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    earley::{SlicedBiasComputer, SlicedBiasComputerWire},
    scheme3::{prepare_byte_conjugated_grammar_with_shared_slicer, BytePermutation},
    toktrie::{
        InferenceCapabilities, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv, INVALID_TOKEN,
    },
    Constraint, Matcher, ParserFactory,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use toktrie_hf_tokenizers::{ByteTokenizer, ByteTokenizerEnv};
use toktrie_tiktoken::TikTokenBPE;

use crate::{
    canonicalizer::MixedCanonicalizer,
    json::{
        canonical_digest, parse_json_slice, read_json, require_array, require_digest, require_keys,
        require_u32,
    },
    sha256::sha256_hex,
};

const ARTIFACT_FORMAT: &str = "mixed-byte-bpe-v1";
const INPUT_CONTRACT: &str = "canonical-presegmented-bytes-v1";
const CONTROL_ROLES: [&str; 5] = [
    "tokenizer_eos",
    "model_eos",
    "generation_eos",
    "generation_bos",
    "generation_pad",
];
const ADDED_FLAGS: [&str; 5] = ["special", "normalized", "single_word", "lstrip", "rstrip"];

type ForcedLookupMisses = Arc<Mutex<BTreeSet<(TokenId, Vec<u8>)>>>;
type NativeMaskMaps = (
    llguidance::scheme3::ForcedSuffixMap,
    BTreeMap<(TokenId, u32), Vec<TokenId>>,
);

/// Deployed-matcher EOS policy. The canonical direct oracle retains the full
/// control-role union; the stock-HF adapter uses only tokenizer EOS IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme3TerminalPolicy {
    CanonicalUnion,
    StockHf,
}

pub fn canonical_payload_digest(payload: &Value) -> Result<String> {
    canonical_digest(payload)
}

pub fn permutation_commitment(profile_id: &str, permutation: &BytePermutation) -> Result<String> {
    let (_, uuid) = parse_uuid4(&Value::String(profile_id.to_string()))?;
    Ok(sha256_hex(&[
        b"mixed-byte-permutation-v1\0",
        &uuid,
        permutation.forward(),
    ]))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactBinding {
    pub profile_id: String,
    pub artifact_sha256: String,
    pub permutation_commitment: String,
}

#[derive(Clone)]
struct SourceBinding {
    model_id: String,
    revision: String,
    files_sha256: BTreeMap<String, String>,
}

#[derive(Clone)]
struct ArtifactInner {
    binding: ArtifactBinding,
    profile_uuid: [u8; 16],
    source: SourceBinding,
    model_vocab_size: u32,
    token_bytes: Vec<Vec<u8>>,
    ordinary_ids: BTreeSet<TokenId>,
    added_ids: BTreeSet<TokenId>,
    special_ids: BTreeSet<TokenId>,
    control_ids: BTreeMap<String, Vec<TokenId>>,
    initial_ids: [TokenId; 256],
    merges: HashMap<(TokenId, TokenId), (u32, TokenId)>,
    ordinary_by_bytes: HashMap<Vec<u8>, TokenId>,
    bpe_ignore_merges: bool,
}

#[derive(Clone)]
pub struct MixedArtifact {
    inner: Arc<ArtifactInner>,
}

#[derive(Clone)]
struct CanonicalNative {
    env: TokEnv,
    permutation: BytePermutation,
    guidance_trie: Arc<TokTrie>,
    guidance_env: TokEnv,
    guidance_special_ids: Vec<TokenId>,
    /// Canonical-free deployed model state shared by all constraints prepared
    /// through this trusted binding. Forced/direct maps remain grammar-local.
    probe: Arc<MixedTokenizerEnv>,
    /// Original-domain general slicer depends only on this trusted binding.
    /// Construction is lazy and failed construction is never cached.
    general_slicer: OnceLock<Arc<SlicedBiasComputer>>,
}

#[derive(Clone)]
struct CachedRuntimeSlicer {
    semantics: PreparedGrammarSemantics,
    terminal_policy: Scheme3TerminalPolicy,
    special_ids: Vec<TokenId>,
    wire: SlicedBiasComputerWire,
    trie: Arc<TokTrie>,
    slicer: SlicedBiasComputer,
}

#[derive(Clone)]
pub struct MixedTokenizerEnv {
    artifact: MixedArtifact,
    trie: Arc<TokTrie>,
    canonical: Option<Arc<CanonicalNative>>,
    lazy_canonicalizer: Option<Arc<MixedCanonicalizer>>,
    terminal_policy: Scheme3TerminalPolicy,
    forced_suffix: Option<llguidance::scheme3::ForcedSuffixMap>,
    suffix_fail_closed: bool,
    direct_mask: Option<BTreeMap<(TokenId, u32), Vec<TokenId>>>,
    /// Trusted-collector-only lookup evidence used to prove fixed-point
    /// convergence. It is always None in deployed matcher environments.
    forced_lookup_misses: Option<ForcedLookupMisses>,
    /// One bounded model-level slicer entry. A changed wire/special policy
    /// replaces the cached value; existing factories retain their own Arcs.
    /// Parser/forced/direct state is never stored here. Exact and relaxed
    /// entries are deliberately distinguished even when their wires match.
    runtime_slicer_cache: Arc<Mutex<Option<CachedRuntimeSlicer>>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreparedGrammarSemantics {
    Exact,
    RelaxedMixedTokenV1,
}

#[derive(Clone)]
pub struct PreparedMixedGrammar {
    pub(crate) semantics: PreparedGrammarSemantics,
    pub(crate) binding: ArtifactBinding,
    pub(crate) canonicalizer_sha256: Option<String>,
    pub(crate) grammar: GrammarInit,
    pub(crate) limits: ParserLimits,
    pub(crate) guidance: GuidanceNativeSemantics,
}

mod forced_state_map_wire {
    use super::{ForcedStateOverride, BASE64};
    use base64::Engine as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(
        entries: &Vec<ForcedStateOverride>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::Error as _;
        let mut out = b"FSM3".to_vec();
        out.extend_from_slice(
            &u32::try_from(entries.len())
                .map_err(|_| S::Error::custom("too many forced suffix entries"))?
                .to_le_bytes(),
        );
        for entry in entries {
            let lengths = [
                entry.forced_bytes.len(),
                entry.token_ids.len(),
                entry.suffix_token_ids.len(),
                entry.num_fixed,
                entry.suffix_num_fixed,
            ]
            .map(|value| {
                u32::try_from(value).map_err(|_| S::Error::custom("forced suffix entry too large"))
            });
            let [forced_len, full_len, suffix_len, full_fixed, suffix_fixed] = lengths;
            out.extend_from_slice(&entry.last_token_id.to_le_bytes());
            for value in [
                forced_len?,
                full_len?,
                full_fixed?,
                suffix_len?,
                suffix_fixed?,
            ] {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out.extend_from_slice(&entry.forced_bytes);
            for id in &entry.token_ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
            for id in &entry.suffix_token_ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
        serializer.serialize_str(&BASE64.encode(out))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<ForcedStateOverride>, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::de::Error as _;
        let encoded = String::deserialize(deserializer)?;
        let raw = BASE64
            .decode(&encoded)
            .map_err(|error| D::Error::custom(format!("invalid forced suffix base64: {error}")))?;
        if raw.get(..4) != Some(b"FSM3") {
            return Err(D::Error::custom("invalid forced suffix binary format"));
        }
        if BASE64.encode(&raw) != encoded {
            return Err(D::Error::custom("non-canonical forced suffix base64"));
        }
        fn word(raw: &[u8], offset: &mut usize) -> Option<u32> {
            let bytes: [u8; 4] = raw.get(*offset..*offset + 4)?.try_into().ok()?;
            *offset += 4;
            Some(u32::from_le_bytes(bytes))
        }
        let mut offset = 4;
        let count =
            word(&raw, &mut offset).ok_or_else(|| D::Error::custom("truncated count"))? as usize;
        if count > (raw.len().saturating_sub(offset)) / 24 {
            return Err(D::Error::custom("forced suffix count exceeds input"));
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            let last_token_id =
                word(&raw, &mut offset).ok_or_else(|| D::Error::custom("truncated last token"))?;
            let forced_len = word(&raw, &mut offset)
                .ok_or_else(|| D::Error::custom("truncated forced length"))?
                as usize;
            let full_len = word(&raw, &mut offset)
                .ok_or_else(|| D::Error::custom("truncated full length"))?
                as usize;
            let num_fixed = word(&raw, &mut offset)
                .ok_or_else(|| D::Error::custom("truncated fixed count"))?
                as usize;
            let suffix_len = word(&raw, &mut offset)
                .ok_or_else(|| D::Error::custom("truncated suffix length"))?
                as usize;
            let suffix_num_fixed = word(&raw, &mut offset)
                .ok_or_else(|| D::Error::custom("truncated suffix fixed count"))?
                as usize;
            let forced_end = offset
                .checked_add(forced_len)
                .ok_or_else(|| D::Error::custom("forced length overflow"))?;
            let forced_bytes = raw
                .get(offset..forced_end)
                .ok_or_else(|| D::Error::custom("truncated forced bytes"))?
                .to_vec();
            offset = forced_end;
            let full_bytes = full_len
                .checked_mul(4)
                .ok_or_else(|| D::Error::custom("full length overflow"))?;
            let full_end = offset
                .checked_add(full_bytes)
                .ok_or_else(|| D::Error::custom("full length overflow"))?;
            if full_end > raw.len() {
                return Err(D::Error::custom("truncated full tokenization"));
            }
            let mut token_ids = Vec::with_capacity(full_len);
            for _ in 0..full_len {
                token_ids.push(
                    word(&raw, &mut offset)
                        .ok_or_else(|| D::Error::custom("truncated full tokenization"))?,
                );
            }
            if offset != full_end {
                return Err(D::Error::custom("invalid full tokenization length"));
            }
            let suffix_bytes = suffix_len
                .checked_mul(4)
                .ok_or_else(|| D::Error::custom("suffix length overflow"))?;
            let suffix_end = offset
                .checked_add(suffix_bytes)
                .ok_or_else(|| D::Error::custom("suffix length overflow"))?;
            if suffix_end > raw.len() {
                return Err(D::Error::custom("truncated suffix tokenization"));
            }
            let mut suffix_token_ids = Vec::with_capacity(suffix_len);
            for _ in 0..suffix_len {
                suffix_token_ids.push(
                    word(&raw, &mut offset)
                        .ok_or_else(|| D::Error::custom("truncated suffix tokenization"))?,
                );
            }
            if offset != suffix_end {
                return Err(D::Error::custom("invalid suffix tokenization length"));
            }
            entries.push(ForcedStateOverride {
                last_token_id,
                forced_bytes,
                token_ids,
                num_fixed,
                suffix_token_ids,
                suffix_num_fixed,
            });
        }
        if offset != raw.len() {
            return Err(D::Error::custom("trailing forced suffix bytes"));
        }
        Ok(entries)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GuidanceNativeSemantics {
    pub special_ids: Vec<TokenId>,
    #[serde(
        default,
        with = "forced_state_map_wire",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub forced_state_map: Vec<ForcedStateOverride>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub direct_state_map: Vec<DirectStateOverride>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub collector_visited_states: u64,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub collector_clone_pairs: u64,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForcedStateOverride {
    pub last_token_id: TokenId,
    pub forced_bytes: Vec<u8>,
    pub token_ids: Vec<TokenId>,
    pub num_fixed: usize,
    pub suffix_token_ids: Vec<TokenId>,
    pub suffix_num_fixed: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DirectStateOverride {
    pub direct_token_id: TokenId,
    pub forced_lexeme_idx: u32,
    pub allowed_token_ids: Vec<TokenId>,
}

impl GuidanceNativeSemantics {
    fn validate(&self, vocab_size: usize) -> Result<NativeMaskMaps> {
        let unique = self.special_ids.iter().copied().collect::<BTreeSet<_>>();
        ensure!(
            unique.len() == self.special_ids.len(),
            "native special IDs must be unique"
        );
        ensure!(
            self.special_ids.windows(2).all(|w| w[0] < w[1]),
            "native special IDs must be sorted"
        );
        ensure!(
            self.special_ids
                .iter()
                .all(|&id| (id as usize) < vocab_size),
            "native special ID outside model vocabulary"
        );
        let mut forced = BTreeMap::new();
        for entry in &self.forced_state_map {
            for ids in [&entry.token_ids, &entry.suffix_token_ids] {
                ensure!(
                    ids.iter().all(|&id| (id as usize) < vocab_size),
                    "forced token ID outside model vocabulary"
                );
            }
            ensure!(
                entry.num_fixed <= entry.token_ids.len()
                    && entry.suffix_num_fixed <= entry.suffix_token_ids.len(),
                "invalid forced fixed-token count"
            );
            ensure!(
                forced
                    .insert(
                        (entry.last_token_id, entry.forced_bytes.clone()),
                        (
                            entry.token_ids.clone(),
                            entry.num_fixed,
                            entry.suffix_token_ids.clone(),
                            entry.suffix_num_fixed
                        )
                    )
                    .is_none(),
                "duplicate forced suffix override"
            );
        }
        let mut direct = BTreeMap::new();
        for entry in &self.direct_state_map {
            ensure!(
                entry.allowed_token_ids.windows(2).all(|w| w[0] < w[1]),
                "direct mask token IDs must be sorted"
            );
            ensure!(
                entry
                    .allowed_token_ids
                    .iter()
                    .all(|&id| (id as usize) < vocab_size),
                "direct mask token ID outside model vocabulary"
            );
            let key = (entry.direct_token_id, entry.forced_lexeme_idx);
            ensure!(
                direct
                    .insert(key, entry.allowed_token_ids.clone())
                    .is_none(),
                "duplicate direct state override"
            );
        }
        Ok((forced, direct))
    }
}

type Candidate = Reverse<(u32, usize, usize, u64, u64, TokenId)>;

impl ArtifactInner {
    fn queue_pair(
        &self,
        left: isize,
        token_ids: &[TokenId],
        following: &[isize],
        versions: &[u64],
        heap: &mut BinaryHeap<Candidate>,
    ) {
        if left < 0 {
            return;
        }
        let left = left as usize;
        let right = following[left];
        if right < 0 {
            return;
        }
        let right = right as usize;
        if let Some(&(rank, result_id)) = self.merges.get(&(token_ids[left], token_ids[right])) {
            heap.push(Reverse((
                rank,
                left,
                right,
                versions[left],
                versions[right],
                result_id,
            )));
        }
    }

    fn encode_segment(&self, data: &[u8]) -> Vec<TokenId> {
        if data.is_empty() {
            return vec![];
        }
        if self.bpe_ignore_merges {
            if let Some(token_id) = self.ordinary_by_bytes.get(data) {
                return vec![*token_id];
            }
        }
        let token_ids: Vec<_> = data
            .iter()
            .map(|&byte| self.initial_ids[byte as usize])
            .collect();
        let length = token_ids.len();
        let mut token_ids = token_ids;
        let mut previous: Vec<_> = (0..length).map(|idx| idx as isize - 1).collect();
        let mut following: Vec<_> = (0..length).map(|idx| idx as isize + 1).collect();
        following[length - 1] = -1;
        let mut alive = vec![true; length];
        let mut versions = vec![0u64; length];
        let mut heap = BinaryHeap::new();
        for left in 0..length - 1 {
            self.queue_pair(left as isize, &token_ids, &following, &versions, &mut heap);
        }

        while let Some(Reverse((_, left, right, left_version, right_version, result_id))) =
            heap.pop()
        {
            if !alive[left]
                || !alive[right]
                || following[left] != right as isize
                || versions[left] != left_version
                || versions[right] != right_version
            {
                continue;
            }
            let successor = following[right];
            token_ids[left] = result_id;
            versions[left] += 1;
            alive[right] = false;
            versions[right] += 1;
            following[left] = successor;
            if successor >= 0 {
                previous[successor as usize] = left as isize;
            }
            previous[right] = -1;
            following[right] = -1;
            self.queue_pair(previous[left], &token_ids, &following, &versions, &mut heap);
            self.queue_pair(left as isize, &token_ids, &following, &versions, &mut heap);
        }

        let mut result = Vec::new();
        let mut current = 0isize;
        while current >= 0 {
            result.push(token_ids[current as usize]);
            current = following[current as usize];
        }
        result
    }
}

fn decode_bytes(value: &Value, label: &str) -> Result<Vec<u8>> {
    let text = value
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("{label} must use base64"))?;
    let bytes = BASE64.decode(text)?;
    ensure!(
        BASE64.encode(&bytes) == text,
        "{label} is not canonical base64"
    );
    Ok(bytes)
}

fn parse_tiktoken_model(raw: &[u8]) -> Result<Vec<(Vec<u8>, TokenId)>> {
    let text = std::str::from_utf8(raw).context("tiktoken.model must be UTF-8 ASCII")?;
    let mut encoder = Vec::new();
    let mut seen_bytes = HashMap::new();
    let mut seen_ranks = BTreeSet::new();
    for (index, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split_whitespace();
        let encoded = fields
            .next()
            .ok_or_else(|| anyhow::anyhow!("invalid tiktoken.model row {}", index + 1))?;
        let rank_text = fields
            .next()
            .ok_or_else(|| anyhow::anyhow!("invalid tiktoken.model row {}", index + 1))?;
        ensure!(
            fields.next().is_none(),
            "invalid tiktoken.model row {}",
            index + 1
        );
        let bytes = BASE64.decode(encoded)?;
        ensure!(
            !bytes.is_empty() && BASE64.encode(&bytes) == encoded,
            "noncanonical token bytes at tiktoken.model row {}",
            index + 1
        );
        let rank = rank_text.parse::<TokenId>()?;
        ensure!(
            rank.to_string() == rank_text,
            "noncanonical rank at tiktoken.model row {}",
            index + 1
        );
        ensure!(
            seen_bytes.insert(bytes.clone(), rank).is_none() && seen_ranks.insert(rank),
            "duplicate token or rank at tiktoken.model row {}",
            index + 1
        );
        encoder.push((bytes, rank));
    }
    Ok(encoder)
}

fn parse_uuid4(value: &Value) -> Result<(String, [u8; 16])> {
    let text = value
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("invalid profile identifier"))?;
    ensure!(text.len() == 36, "invalid profile identifier");
    for (idx, byte) in text.bytes().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            ensure!(byte == b'-', "invalid profile identifier");
        } else {
            ensure!(
                byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase(),
                "invalid profile identifier"
            );
        }
    }
    ensure!(
        text.as_bytes()[14] == b'4',
        "profile identifier must be UUID4"
    );
    ensure!(
        matches!(text.as_bytes()[19], b'8' | b'9' | b'a' | b'b'),
        "profile identifier must use the RFC 4122 variant"
    );
    let hex: String = text.chars().filter(|&character| character != '-').collect();
    let mut uuid = [0u8; 16];
    for (idx, byte) in uuid.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[idx * 2..idx * 2 + 2], 16)?;
    }
    Ok((text.to_string(), uuid))
}

fn validate_digest_string(value: &str, label: &str) -> Result<()> {
    require_digest(&Value::String(value.to_string()), label).map(|_| ())
}

impl MixedArtifact {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_path_with_expected(path, None)
    }

    pub fn from_path_with_expected(
        path: impl AsRef<Path>,
        expected_digest: Option<&str>,
    ) -> Result<Self> {
        let value = read_json(path.as_ref())?;
        Self::from_value_inner(value, expected_digest)
    }

    pub fn from_json_slice(raw: &[u8]) -> Result<Self> {
        Self::from_value(parse_json_slice(raw)?)
    }

    pub fn from_value(value: Value) -> Result<Self> {
        Self::from_value_inner(value, None)
    }

    pub fn from_value_with_expected(value: Value, expected_digest: Option<&str>) -> Result<Self> {
        Self::from_value_inner(value, expected_digest)
    }

    fn from_value_inner(value: Value, expected_digest: Option<&str>) -> Result<Self> {
        let envelope = require_keys(&value, &["payload", "sha256"], "artifact envelope")?;
        let supplied_digest = require_digest(&envelope["sha256"], "artifact checksum")?;
        let payload = &envelope["payload"];
        let computed_digest = canonical_digest(payload)?;
        ensure!(
            supplied_digest == computed_digest,
            "artifact checksum mismatch"
        );
        if let Some(expected) = expected_digest {
            validate_digest_string(expected, "expected artifact digest")?;
            ensure!(
                expected == computed_digest,
                "artifact does not match expected digest"
            );
        }
        let mut payload_keys = vec![
            "format",
            "profile_id",
            "source",
            "model_vocab_size",
            "ordinary_vocab",
            "merges",
            "added_tokens",
            "control_ids",
            "input_contract",
            "permutation_commitment",
        ];
        if payload.get("bpe_ignore_merges").is_some() {
            payload_keys.push("bpe_ignore_merges");
        }
        let payload = require_keys(payload, &payload_keys, "artifact payload")?;
        ensure!(
            payload["format"].as_str() == Some(ARTIFACT_FORMAT)
                && payload["input_contract"].as_str() == Some(INPUT_CONTRACT),
            "unsupported artifact format or input contract"
        );
        let bpe_ignore_merges = match payload.get("bpe_ignore_merges") {
            Some(value) => value
                .as_bool()
                .ok_or_else(|| anyhow::anyhow!("bpe_ignore_merges must be a boolean"))?,
            None => false,
        };
        let (profile_id, profile_uuid) = parse_uuid4(&payload["profile_id"])?;
        let permutation_commitment =
            require_digest(&payload["permutation_commitment"], "permutation commitment")?;
        let binding = ArtifactBinding {
            profile_id,
            artifact_sha256: computed_digest,
            permutation_commitment,
        };

        let source = require_keys(
            &payload["source"],
            &["model_id", "revision", "files_sha256"],
            "source binding",
        )?;
        let model_id = source["model_id"]
            .as_str()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| anyhow::anyhow!("invalid source identifier"))?
            .to_string();
        let revision = source["revision"]
            .as_str()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| anyhow::anyhow!("invalid source revision"))?
            .to_string();
        let files = source["files_sha256"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("invalid source file binding"))?;
        ensure!(!files.is_empty(), "source file binding cannot be empty");
        let mut files_sha256 = BTreeMap::new();
        for (name, digest) in files {
            ensure!(!name.is_empty(), "invalid source file name");
            files_sha256.insert(name.clone(), require_digest(digest, "source file digest")?);
        }
        let source = SourceBinding {
            model_id,
            revision,
            files_sha256,
        };

        let width = require_u32(
            &payload["model_vocab_size"],
            "model vocabulary size",
            1 << 24,
        )?;
        ensure!(width > 0, "model vocabulary size must be positive");
        let mut token_bytes = vec![Vec::new(); width as usize];
        let mut ordinary_ids = BTreeSet::new();
        let mut ordinary_by_bytes = HashMap::new();
        let mut initial_ids = [TokenId::MAX; 256];
        for row in require_array(&payload["ordinary_vocab"], "ordinary vocabulary")? {
            let row = require_array(row, "ordinary vocabulary row")?;
            ensure!(
                row.len() == 2,
                "ordinary vocabulary row must have two entries"
            );
            let id = require_u32(&row[0], "ordinary token ID", width)?;
            let bytes = decode_bytes(&row[1], "ordinary token bytes")?;
            ensure!(!bytes.is_empty(), "ordinary token bytes cannot be empty");
            ensure!(ordinary_ids.insert(id), "duplicate ordinary token ID");
            ensure!(
                ordinary_by_bytes.insert(bytes.clone(), id).is_none(),
                "duplicate ordinary token bytes"
            );
            if bytes.len() == 1 {
                let slot = &mut initial_ids[bytes[0] as usize];
                ensure!(*slot == TokenId::MAX, "duplicate initial byte token");
                *slot = id;
            }
            token_bytes[id as usize] = bytes;
        }
        ensure!(
            initial_ids.iter().all(|&id| id != TokenId::MAX),
            "ordinary vocabulary must contain every initial byte"
        );

        let mut merges = HashMap::new();
        for (index, row) in require_array(&payload["merges"], "merge list")?
            .iter()
            .enumerate()
        {
            let row = require_array(row, "merge row")?;
            ensure!(row.len() == 4, "merge row must have four entries");
            let left = require_u32(&row[0], "merge left ID", width)?;
            let right = require_u32(&row[1], "merge right ID", width)?;
            let result = require_u32(&row[2], "merge result ID", width)?;
            let rank = require_u32(&row[3], "merge rank", u32::MAX)?;
            ensure!(rank as usize == index, "merge ranks must be consecutive");
            ensure!(
                ordinary_ids.contains(&left)
                    && ordinary_ids.contains(&right)
                    && ordinary_ids.contains(&result),
                "merge references a non-ordinary ID"
            );
            let mut concatenated = token_bytes[left as usize].clone();
            concatenated.extend_from_slice(&token_bytes[right as usize]);
            ensure!(
                concatenated == token_bytes[result as usize],
                "merge result does not match operand bytes"
            );
            ensure!(
                merges.insert((left, right), (rank, result)).is_none(),
                "duplicate merge pair"
            );
        }

        let mut added_ids = BTreeSet::new();
        let mut special_ids = BTreeSet::new();
        for entry in require_array(&payload["added_tokens"], "added token list")? {
            let entry = require_keys(entry, &["id", "bytes", "flags"], "added token")?;
            let id = require_u32(&entry["id"], "added token ID", width)?;
            ensure!(
                !ordinary_ids.contains(&id),
                "added token ID duplicates ordinary vocabulary"
            );
            ensure!(added_ids.insert(id), "duplicate added token ID");
            let bytes = decode_bytes(&entry["bytes"], "added token bytes")?;
            ensure!(!bytes.is_empty(), "added token bytes cannot be empty");
            token_bytes[id as usize] = bytes;
            let flags = require_keys(&entry["flags"], &ADDED_FLAGS, "added token flags")?;
            for flag in ADDED_FLAGS {
                ensure!(flags[flag].is_boolean(), "added token flag must be boolean");
            }
            if flags["special"].as_bool() == Some(true) {
                special_ids.insert(id);
            }
        }

        let controls = require_keys(&payload["control_ids"], &CONTROL_ROLES, "control IDs")?;
        let mut control_ids = BTreeMap::new();
        for role in CONTROL_ROLES {
            let mut seen = BTreeSet::new();
            let mut ids = Vec::new();
            for value in require_array(&controls[role], "control ID role")? {
                let id = require_u32(value, "control ID", width)?;
                ensure!(
                    ordinary_ids.contains(&id) || added_ids.contains(&id),
                    "control ID references missing vocabulary"
                );
                ensure!(seen.insert(id), "duplicate control ID in one role");
                ids.push(id);
            }
            control_ids.insert(role.to_string(), ids);
        }
        for id in 0..width {
            if token_bytes[id as usize].is_empty() {
                special_ids.insert(id);
            }
        }

        Ok(Self {
            inner: Arc::new(ArtifactInner {
                binding,
                profile_uuid,
                source,
                model_vocab_size: width,
                token_bytes,
                ordinary_ids,
                added_ids,
                special_ids,
                control_ids,
                initial_ids,
                merges,
                ordinary_by_bytes,
                bpe_ignore_merges,
            }),
        })
    }

    pub fn binding(&self) -> &ArtifactBinding {
        &self.inner.binding
    }

    pub(crate) fn native_tokenizer_source_name(&self) -> &'static str {
        if self
            .inner
            .source
            .files_sha256
            .contains_key("effective_tokenizer.json")
        {
            "effective_tokenizer.json"
        } else {
            "tokenizer.json"
        }
    }

    pub(crate) fn bpe_ignore_merges(&self) -> bool {
        self.inner.bpe_ignore_merges
    }

    pub(crate) fn mixed_trie(&self) -> Result<Arc<TokTrie>> {
        Ok(self.clone().into_env()?.trie)
    }

    pub fn model_vocab_size(&self) -> u32 {
        self.inner.model_vocab_size
    }

    pub fn source_model(&self) -> (&str, &str) {
        (&self.inner.source.model_id, &self.inner.source.revision)
    }

    pub fn control_ids(&self, role: &str) -> Option<&[TokenId]> {
        self.inner.control_ids.get(role).map(Vec::as_slice)
    }

    pub fn is_special_id(&self, id: TokenId) -> bool {
        self.inner.special_ids.contains(&id)
    }

    pub fn special_ids(&self) -> Vec<TokenId> {
        self.inner.special_ids.iter().copied().collect()
    }

    pub fn is_added_id(&self, id: TokenId) -> bool {
        self.inner.added_ids.contains(&id)
    }

    pub fn added_ids(&self) -> Vec<TokenId> {
        self.inner.added_ids.iter().copied().collect()
    }

    pub fn token_bytes(&self, id: TokenId) -> Result<&[u8]> {
        let bytes = self
            .inner
            .token_bytes
            .get(id as usize)
            .ok_or_else(|| anyhow::anyhow!("token ID outside model vocabulary"))?;
        ensure!(!bytes.is_empty(), "token ID is padding");
        Ok(bytes)
    }

    pub fn verify_source_file(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let expected = self
            .inner
            .source
            .files_sha256
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("source file is not bound by artifact"))?;
        ensure!(
            sha256_hex(&[bytes]) == *expected,
            "source file digest mismatch"
        );
        Ok(())
    }

    pub fn verify_permutation(&self, permutation: &BytePermutation) -> Result<()> {
        let computed = sha256_hex(&[
            b"mixed-byte-permutation-v1\0",
            &self.inner.profile_uuid,
            permutation.forward(),
        ]);
        ensure!(
            computed == self.inner.binding.permutation_commitment,
            "trusted permutation does not match artifact commitment"
        );
        Ok(())
    }

    pub fn verify_native_trie(
        &self,
        native: &TokTrie,
        permutation: &BytePermutation,
    ) -> Result<()> {
        self.verify_permutation(permutation)?;
        ensure!(
            native.vocab_size() >= self.model_vocab_size() as usize,
            "native vocabulary is smaller than artifact"
        );
        for &id in &self.inner.ordinary_ids {
            ensure!(
                self.token_bytes(id)? == permutation.map_bytes(native.token(id)),
                "native/mixed ordinary token mismatch at ID {id}"
            );
        }
        for &id in &self.inner.added_ids {
            let native_bytes = native.token(id);
            let native_bytes = if native_bytes.first() == Some(&0xff) {
                &native_bytes[1..]
            } else {
                native_bytes
            };
            ensure!(
                self.token_bytes(id)? == permutation.map_bytes(native_bytes),
                "native/mixed added token mismatch at ID {id}"
            );
        }
        Ok(())
    }

    pub fn encode_segment(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.inner.encode_segment(bytes)
    }

    pub fn encode_segments(&self, segments: &[&[u8]]) -> Vec<TokenId> {
        let mut result = Vec::new();
        for segment in segments {
            result.extend(self.encode_segment(segment));
        }
        result
    }

    pub fn accept_added_id(&self, id: TokenId) -> Result<TokenId> {
        ensure!(
            self.inner.added_ids.contains(&id),
            "ID is not an explicit added token"
        );
        Ok(id)
    }

    /// Bind the exact source tokenizer on the trusted side.
    ///
    /// The artifact checks the source bytes against its bound digest. The resulting
    /// canonical environment uses the artifact's out-of-band special-token set
    /// and control IDs rather than the legacy display-token classification.
    pub fn bind_native_tokenizer_json(
        &self,
        native_tokenizer_json: &[u8],
        permutation: &BytePermutation,
    ) -> Result<MixedTokenizerEnv> {
        let source_name = if self
            .inner
            .source
            .files_sha256
            .contains_key("effective_tokenizer.json")
        {
            "effective_tokenizer.json"
        } else {
            "tokenizer.json"
        };
        self.verify_source_file(source_name, native_tokenizer_json)?;
        let mut tokenizer = ByteTokenizer::from_json_bytes(native_tokenizer_json)?;
        let mut canonical_eos = self.control_ids("tokenizer_eos").unwrap_or(&[]).to_vec();
        for &id in self.control_ids("generation_eos").unwrap_or(&[]) {
            if !canonical_eos.contains(&id) {
                canonical_eos.push(id);
            }
        }
        ensure!(!canonical_eos.is_empty(), "artifact has no EOS ID");
        tokenizer.set_eos_tokens(&canonical_eos);
        let eos_tokens = tokenizer.eos_tokens();
        let mut info = tokenizer.tokrx_info();
        let mut token_bytes = tokenizer.token_bytes();
        ensure!(
            token_bytes.len() <= self.model_vocab_size() as usize,
            "native tokenizer exceeds the artifact model vocabulary"
        );
        while token_bytes.len() < self.model_vocab_size() as usize {
            let mut name = format!(".<[{}]>", token_bytes.len()).into_bytes();
            name[0] = 0xff;
            token_bytes.push(name);
        }
        info.vocab_size = self.model_vocab_size();
        // Preserve stock LLGuidance's complete special classification and
        // original token bytes for slicer construction before moving to OOB IDs.
        let guidance_trie =
            Arc::new(TokTrie::from(&info, &token_bytes).with_eos_tokens(&eos_tokens));
        let guidance_special_ids = (0..guidance_trie.vocab_size() as TokenId)
            .filter(|&id| guidance_trie.is_special_token(id))
            .collect::<Vec<_>>();
        let mut guidance_tokenizer = ByteTokenizer::from_json_bytes(native_tokenizer_json)?;
        guidance_tokenizer.set_eos_tokens(&eos_tokens);
        let guidance_env =
            guidance_tokenizer.into_tok_env(Some(self.model_vocab_size() as usize))?;
        for id in self.added_ids() {
            let bytes = token_bytes.get_mut(id as usize).ok_or_else(|| {
                anyhow::anyhow!("native tokenizer is missing added token ID {id}")
            })?;
            if bytes.first() == Some(&0xff) {
                bytes.remove(0);
            }
        }
        let trie = TokTrie::from(&info, &token_bytes)
            .with_out_of_band_special_tokens(&guidance_special_ids)
            .with_eos_tokens(&eos_tokens);
        let native: TokEnv = Arc::new(ByteTokenizerEnv {
            tokenizer,
            tok_trie: trie,
        });
        self.clone().into_env()?.bind_native_with_guidance(
            native,
            permutation,
            guidance_trie,
            guidance_env,
            guidance_special_ids,
        )
    }

    /// Bind Kimi's native TikToken model and reviewed pattern/special-token spec.
    pub fn bind_native_tiktoken(
        &self,
        native_spec_json: &[u8],
        tiktoken_model: &[u8],
        permutation: &BytePermutation,
    ) -> Result<MixedTokenizerEnv> {
        self.verify_source_file("effective_tiktoken.json", native_spec_json)?;
        self.verify_source_file("tiktoken.model", tiktoken_model)?;
        let spec = parse_json_slice(native_spec_json)?;
        let spec = require_keys(
            &spec,
            &[
                "format",
                "pat_str",
                "mergeable_token_count",
                "model_vocab_size",
                "special_tokens",
            ],
            "TikToken native spec",
        )?;
        ensure!(
            spec["format"].as_str() == Some("kimi-tiktoken-native-v1"),
            "unsupported TikToken native spec"
        );
        let pattern = spec["pat_str"]
            .as_str()
            .filter(|value| !value.is_empty())
            .ok_or_else(|| anyhow::anyhow!("invalid TikToken pattern"))?;
        let mergeable_count = require_u32(
            &spec["mergeable_token_count"],
            "TikToken mergeable token count",
            1 << 24,
        )? as usize;
        let width = require_u32(
            &spec["model_vocab_size"],
            "TikToken model vocabulary size",
            1 << 24,
        )?;
        ensure!(
            width == self.model_vocab_size(),
            "TikToken/model vocabulary width mismatch"
        );
        let encoder = parse_tiktoken_model(tiktoken_model)?;
        ensure!(
            encoder.len() == mergeable_count,
            "TikToken mergeable token count mismatch"
        );
        let special_object = spec["special_tokens"]
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("TikToken special tokens must be an object"))?;
        let mut special_tokens = Vec::new();
        let mut special_token_ids = BTreeSet::new();
        for (spelling, id) in special_object {
            ensure!(!spelling.is_empty(), "empty TikToken special token");
            let id = require_u32(id, "TikToken special token ID", width)?;
            ensure!(
                special_token_ids.insert(id),
                "duplicate TikToken special token ID"
            );
            special_tokens.push((spelling.clone(), id));
        }
        ensure!(
            special_tokens.len() == self.inner.added_ids.len(),
            "TikToken special-token count differs from artifact added tokens"
        );
        let mut canonical_eos = self.control_ids("tokenizer_eos").unwrap_or(&[]).to_vec();
        for &id in self.control_ids("generation_eos").unwrap_or(&[]) {
            if !canonical_eos.contains(&id) {
                canonical_eos.push(id);
            }
        }
        ensure!(!canonical_eos.is_empty(), "artifact has no EOS ID");
        let stock_encoder = encoder.clone();
        let stock_special_tokens = special_tokens.clone();
        let stock_pattern = pattern.to_string();
        let stock_eos = canonical_eos.clone();
        let mut tokenizer = TikTokenBPE::new(
            encoder,
            special_tokens,
            pattern,
            Some(width as usize),
            canonical_eos[0],
        )?;
        tokenizer.set_eos_tokens(&canonical_eos);
        let guidance_trie = Arc::new(tokenizer.trie().clone());
        let guidance_special_ids = (0..guidance_trie.vocab_size() as TokenId)
            .filter(|&id| guidance_trie.is_special_token(id))
            .collect::<Vec<_>>();
        let mut stock = TikTokenBPE::new(
            stock_encoder,
            stock_special_tokens,
            &stock_pattern,
            Some(width as usize),
            stock_eos[0],
        )?;
        stock.set_eos_tokens(&stock_eos);
        let guidance_env = stock.to_env();
        tokenizer.set_out_of_band_special_tokens(&guidance_special_ids);
        self.clone().into_env()?.bind_native_with_guidance(
            tokenizer.to_env(),
            permutation,
            guidance_trie,
            guidance_env,
            guidance_special_ids,
        )
    }

    pub fn into_env(self) -> Result<MixedTokenizerEnv> {
        self.into_env_with_policy(Scheme3TerminalPolicy::CanonicalUnion)
    }

    pub fn into_env_with_canonicalizer_json(
        self,
        canonicalizer_json: &[u8],
    ) -> Result<MixedTokenizerEnv> {
        let canonicalizer = MixedCanonicalizer::from_json_slice(canonicalizer_json, &self)?;
        self.into_env()?.with_lazy_canonicalizer(canonicalizer)
    }

    pub fn into_env_with_policy(
        self,
        terminal_policy: Scheme3TerminalPolicy,
    ) -> Result<MixedTokenizerEnv> {
        let generation_eos = self.control_ids("generation_eos").unwrap_or(&[]);
        let tokenizer_eos = self.control_ids("tokenizer_eos").unwrap_or(&[]);
        let mut eos = tokenizer_eos.to_vec();
        if terminal_policy == Scheme3TerminalPolicy::CanonicalUnion {
            for &id in generation_eos {
                if !eos.contains(&id) {
                    eos.push(id);
                }
            }
        } else {
            ensure!(
                !eos.is_empty(),
                "stock-HF terminal policy requires a tokenizer EOS ID"
            );
        }
        let primary = eos.first().copied().unwrap_or(INVALID_TOKEN);
        let mut info = TokRxInfo::new(self.model_vocab_size(), primary);
        info.tok_end_of_turn = tokenizer_eos.first().copied();
        info.tok_pad = self
            .control_ids("generation_pad")
            .and_then(|ids| ids.first())
            .copied();
        let mut trie = TokTrie::from(&info, &self.inner.token_bytes)
            .with_out_of_band_special_tokens(
                &self.inner.special_ids.iter().copied().collect::<Vec<_>>(),
            );
        if !eos.is_empty() {
            trie = trie.with_eos_tokens(&eos);
        }
        Ok(MixedTokenizerEnv {
            artifact: self,
            trie: Arc::new(trie),
            canonical: None,
            lazy_canonicalizer: None,
            terminal_policy,
            forced_suffix: None,
            suffix_fail_closed: false,
            direct_mask: None,
            forced_lookup_misses: None,
            runtime_slicer_cache: Arc::new(Mutex::new(None)),
        })
    }
}

impl MixedTokenizerEnv {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        MixedArtifact::from_path(path)?.into_env()
    }

    pub fn artifact(&self) -> &MixedArtifact {
        &self.artifact
    }

    pub fn binding(&self) -> &ArtifactBinding {
        self.artifact.binding()
    }

    pub fn with_lazy_canonicalizer_json(self, raw: &[u8]) -> Result<Self> {
        let canonicalizer = MixedCanonicalizer::from_json_slice(raw, &self.artifact)?;
        self.with_lazy_canonicalizer(canonicalizer)
    }

    pub fn with_lazy_canonicalizer(mut self, canonicalizer: MixedCanonicalizer) -> Result<Self> {
        ensure!(
            canonicalizer.binding() == self.binding(),
            "mixed canonicalizer/tokenizer binding mismatch"
        );
        let canonicalizer = Arc::new(canonicalizer);
        if let Some(canonical) = self.canonical.take() {
            let probe = canonical
                .probe
                .as_ref()
                .clone()
                .with_lazy_canonicalizer_arc(canonicalizer.clone());
            self.canonical = Some(Arc::new(CanonicalNative {
                env: canonical.env.clone(),
                permutation: canonical.permutation.clone(),
                guidance_trie: canonical.guidance_trie.clone(),
                guidance_env: canonical.guidance_env.clone(),
                guidance_special_ids: canonical.guidance_special_ids.clone(),
                probe: Arc::new(probe),
                general_slicer: canonical.general_slicer.clone(),
            }));
        }
        self.lazy_canonicalizer = Some(canonicalizer);
        Ok(self)
    }

    fn with_lazy_canonicalizer_arc(mut self, canonicalizer: Arc<MixedCanonicalizer>) -> Self {
        self.lazy_canonicalizer = Some(canonicalizer);
        self
    }

    pub fn canonicalizer_sha256(&self) -> Option<&str> {
        self.lazy_canonicalizer.as_ref().map(|value| value.sha256())
    }

    pub fn with_terminal_policy(mut self, policy: Scheme3TerminalPolicy) -> Self {
        self.terminal_policy = policy;
        self
    }

    pub fn is_canonical(&self) -> bool {
        self.canonical.is_some() || self.lazy_canonicalizer.is_some()
    }

    pub fn bind_native(&self, native: TokEnv, permutation: &BytePermutation) -> Result<Self> {
        let guidance_trie = Arc::new(native.tok_trie().clone());
        let guidance_special_ids = (0..guidance_trie.vocab_size() as TokenId)
            .filter(|&id| guidance_trie.is_special_token(id))
            .collect::<Vec<_>>();
        self.bind_native_with_guidance(
            native.clone(),
            permutation,
            guidance_trie,
            native,
            guidance_special_ids,
        )
    }

    fn bind_native_with_guidance(
        &self,
        native: TokEnv,
        permutation: &BytePermutation,
        guidance_trie: Arc<TokTrie>,
        guidance_env: TokEnv,
        guidance_special_ids: Vec<TokenId>,
    ) -> Result<Self> {
        let mut guidance_special_ids = guidance_special_ids;
        guidance_special_ids.sort_unstable();
        guidance_special_ids.dedup();
        self.artifact
            .verify_native_trie(native.tok_trie(), permutation)
            .context("binding native tokenizer to mixed artifact")?;
        let probe = self
            .artifact
            .clone()
            .into_env_with_policy(Scheme3TerminalPolicy::StockHf)?;
        let mut result = self.clone();
        result.canonical = Some(Arc::new(CanonicalNative {
            env: native,
            permutation: permutation.clone(),
            guidance_trie,
            guidance_env,
            guidance_special_ids,
            probe: Arc::new(probe),
            general_slicer: OnceLock::new(),
        }));
        Ok(result)
    }

    fn trusted_general_slicer(canonical: &CanonicalNative) -> Result<Arc<SlicedBiasComputer>> {
        if let Some(slicer) = canonical.general_slicer.get() {
            return Ok(slicer.clone());
        }
        let candidate = Arc::new(SlicedBiasComputer::new_with_trie(
            canonical.guidance_trie.clone(),
            &SlicedBiasComputer::general_slices(),
        )?);
        // A concurrent caller may publish first. Either value has identical
        // immutable model state; failed construction is not negative-cached.
        let _ = canonical.general_slicer.set(candidate);
        Ok(canonical
            .general_slicer
            .get()
            .expect("general slicer published")
            .clone())
    }

    pub fn canonical_native_env(&self) -> Result<TokEnv> {
        Ok(self
            .canonical
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("native canonicalizer is not bound"))?
            .env
            .clone())
    }

    pub fn prepare_grammar(
        &self,
        input: TopLevelGrammar,
        limits: ParserLimits,
    ) -> Result<PreparedMixedGrammar> {
        let canonical = self
            .canonical
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("bind native canonicalizer before preparing grammar"))?;
        let general_slicer = Self::trusted_general_slicer(canonical)?;
        let grammar = prepare_byte_conjugated_grammar_with_shared_slicer(
            input.clone(),
            Some(canonical.env.clone()),
            limits.clone(),
            &canonical.permutation,
            Some(general_slicer),
        )?;
        let mut probe = PreparedMixedGrammar {
            semantics: PreparedGrammarSemantics::Exact,
            binding: self.binding().clone(),
            canonicalizer_sha256: None,
            limits: limits.clone(),
            guidance: GuidanceNativeSemantics {
                special_ids: canonical.guidance_special_ids.clone(),
                forced_state_map: Vec::new(),
                direct_state_map: Vec::new(),
                collector_visited_states: 0,
                collector_clone_pairs: 0,
            },
            grammar: grammar.clone(),
        };
        let mut forced = llguidance::scheme3::ForcedSuffixMap::new();
        loop {
            let lookup_misses = Arc::new(Mutex::new(BTreeSet::new()));
            let mut collector_env = canonical.probe.as_ref().clone();
            collector_env.forced_lookup_misses = Some(lookup_misses.clone());
            let factory = collector_env.parser_factory(&probe, InferenceCapabilities::default())?;
            let (discovered, stats) = llguidance::scheme3::compile_forced_token_map_with_stats(
                &input,
                canonical.guidance_env.clone(),
                &factory,
                grammar.clone(),
            )?;
            probe.guidance.collector_visited_states += stats.visited_states;
            probe.guidance.collector_clone_pairs += stats.clone_pairs;
            let mut added = 0;
            let mut added_keys = Vec::new();
            for (key, value) in discovered {
                if let Some(previous) = forced.get(&key) {
                    anyhow::ensure!(previous == &value, "conflicting forced suffix tokenization");
                } else {
                    added_keys.push(key.clone());
                    forced.insert(key, value);
                    added += 1;
                }
            }
            probe.guidance.forced_state_map = forced
                .iter()
                .map(
                    |(
                        (last_token_id, forced_bytes),
                        (token_ids, num_fixed, suffix_token_ids, suffix_num_fixed),
                    )| ForcedStateOverride {
                        last_token_id: *last_token_id,
                        forced_bytes: forced_bytes.clone(),
                        token_ids: token_ids.clone(),
                        num_fixed: *num_fixed,
                        suffix_token_ids: suffix_token_ids.clone(),
                        suffix_num_fixed: *suffix_num_fixed,
                    },
                )
                .collect();
            if added == 0 {
                break;
            }
            let misses = lookup_misses
                .lock()
                .expect("forced lookup evidence lock poisoned");
            let replay_required = added_keys.iter().any(|key| misses.contains(key));
            drop(misses);
            if !replay_required {
                // No new entry was observable by any parser lookup. A replay
                // would therefore be identical, including collector counters.
                // Account for that deterministic no-op round without paying
                // for another full native/mixed traversal.
                probe.guidance.collector_visited_states += stats.visited_states;
                probe.guidance.collector_clone_pairs += stats.clone_pairs;
                break;
            }
        }
        let deployed = canonical.probe.as_ref();
        let factory = deployed.parser_factory(&probe, InferenceCapabilities::default())?;
        let (direct, _) = llguidance::scheme3::compile_direct_mask_map(
            &input,
            canonical.env.clone(),
            canonical.guidance_env.clone(),
            &factory,
            grammar.clone(),
            &limits,
            false,
        )?;
        probe.guidance.direct_state_map = direct
            .into_iter()
            .map(
                |((direct_token_id, forced_lexeme_idx), allowed_token_ids)| DirectStateOverride {
                    direct_token_id,
                    forced_lexeme_idx,
                    allowed_token_ids,
                },
            )
            .collect();
        // Replay with the discovered direct overrides installed. The mixed
        // mask evaluation now follows the deployed direct-event path, so its
        // lazy/forced state is the state whose suffix tokenization we record.
        let factory =
            deployed.parser_factory_mode(&probe, InferenceCapabilities::default(), true)?;
        let (direct_check, direct_forced) = llguidance::scheme3::compile_direct_mask_map(
            &input,
            canonical.env.clone(),
            canonical.guidance_env.clone(),
            &factory,
            grammar,
            &limits,
            true,
        )?;
        let direct_check: Vec<_> = direct_check
            .into_iter()
            .map(
                |((direct_token_id, forced_lexeme_idx), allowed_token_ids)| DirectStateOverride {
                    direct_token_id,
                    forced_lexeme_idx,
                    allowed_token_ids,
                },
            )
            .collect();
        anyhow::ensure!(
            direct_check == probe.guidance.direct_state_map,
            "direct mask changed after installing overrides"
        );
        for (key, value) in direct_forced {
            if let Some(previous) = forced.insert(key, value.clone()) {
                anyhow::ensure!(previous == value, "conflicting direct suffix tokenization");
            }
        }
        probe.guidance.forced_state_map = forced
            .into_iter()
            .map(
                |(
                    (last_token_id, forced_bytes),
                    (token_ids, num_fixed, suffix_token_ids, suffix_num_fixed),
                )| ForcedStateOverride {
                    last_token_id,
                    forced_bytes,
                    token_ids,
                    num_fixed,
                    suffix_token_ids,
                    suffix_num_fixed,
                },
            )
            .collect();
        Ok(probe)
    }

    /// Prepare an exact v2 grammar whose deployed matcher canonicalizes lazily.
    /// No request-wide forced-suffix enumeration or fixed-point replay is run.
    pub fn prepare_lazy_grammar(
        &self,
        input: TopLevelGrammar,
        limits: ParserLimits,
    ) -> Result<PreparedMixedGrammar> {
        let canonical = self
            .canonical
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("bind native canonicalizer before preparing grammar"))?;
        let canonicalizer_sha256 = self
            .canonicalizer_sha256()
            .ok_or_else(|| {
                anyhow::anyhow!("bind lazy canonicalizer before preparing exact v2 grammar")
            })?
            .to_string();
        ensure!(
            canonical.probe.lazy_canonicalizer.is_some(),
            "trusted probe and deployed canonicalizer differ"
        );
        let general_slicer = Self::trusted_general_slicer(canonical)?;
        let grammar = prepare_byte_conjugated_grammar_with_shared_slicer(
            input.clone(),
            Some(canonical.env.clone()),
            limits.clone(),
            &canonical.permutation,
            Some(general_slicer),
        )?;
        let mut probe = PreparedMixedGrammar {
            semantics: PreparedGrammarSemantics::Exact,
            binding: self.binding().clone(),
            canonicalizer_sha256: Some(canonicalizer_sha256),
            limits: limits.clone(),
            guidance: GuidanceNativeSemantics {
                special_ids: canonical.guidance_special_ids.clone(),
                forced_state_map: Vec::new(),
                direct_state_map: Vec::new(),
                collector_visited_states: 0,
                collector_clone_pairs: 0,
            },
            grammar: grammar.clone(),
        };
        let deployed = canonical.probe.as_ref();
        let factory = deployed.parser_factory(&probe, InferenceCapabilities::default())?;
        let (direct, _) = llguidance::scheme3::compile_direct_mask_map(
            &input,
            canonical.env.clone(),
            canonical.guidance_env.clone(),
            &factory,
            grammar.clone(),
            &limits,
            false,
        )?;
        probe.guidance.direct_state_map = direct
            .into_iter()
            .map(
                |((direct_token_id, forced_lexeme_idx), allowed_token_ids)| DirectStateOverride {
                    direct_token_id,
                    forced_lexeme_idx,
                    allowed_token_ids,
                },
            )
            .collect();
        let factory =
            deployed.parser_factory_mode(&probe, InferenceCapabilities::default(), true)?;
        let (direct_check, direct_forced) = llguidance::scheme3::compile_direct_mask_map(
            &input,
            canonical.env.clone(),
            canonical.guidance_env.clone(),
            &factory,
            grammar,
            &limits,
            true,
        )?;
        let direct_check: Vec<_> = direct_check
            .into_iter()
            .map(
                |((direct_token_id, forced_lexeme_idx), allowed_token_ids)| DirectStateOverride {
                    direct_token_id,
                    forced_lexeme_idx,
                    allowed_token_ids,
                },
            )
            .collect();
        ensure!(
            direct_check == probe.guidance.direct_state_map,
            "direct mask changed after installing overrides"
        );
        ensure!(
            direct_forced.is_empty(),
            "lazy canonicalizer unexpectedly required forced suffix overrides"
        );
        Ok(probe)
    }

    /// Restricted relaxed-mask prototype. This never uses the exact LE7/LE8
    /// native-token overrides. The versioned relaxed envelope and explicit
    /// relaxed matcher APIs prevent accidental exact/relaxed interchange.
    pub fn prepare_relaxed_grammar(
        &self,
        input: TopLevelGrammar,
        limits: ParserLimits,
    ) -> Result<PreparedMixedGrammar> {
        let canonical = self
            .canonical
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("bind native canonicalizer before preparing grammar"))?;
        let general_slicer = Self::trusted_general_slicer(canonical)?;
        let grammar = prepare_byte_conjugated_grammar_with_shared_slicer(
            input,
            Some(canonical.env.clone()),
            limits.clone(),
            &canonical.permutation,
            Some(general_slicer),
        )?;
        let GrammarInit::Prepared(internal) = &grammar else {
            anyhow::bail!("relaxed prototype requires a prepared internal grammar")
        };
        anyhow::ensure!(
            !llguidance::scheme3::prepared_grammar_has_gen(internal),
            "relaxed prototype excludes lazy/gen grammars"
        );
        anyhow::ensure!(
            !llguidance::scheme3::prepared_grammar_has_direct_tokens(internal),
            "relaxed prototype excludes direct/special tokens"
        );
        Ok(PreparedMixedGrammar {
            semantics: PreparedGrammarSemantics::RelaxedMixedTokenV1,
            binding: self.binding().clone(),
            canonicalizer_sha256: None,
            limits,
            guidance: GuidanceNativeSemantics {
                special_ids: canonical.guidance_special_ids.clone(),
                forced_state_map: Vec::new(),
                direct_state_map: Vec::new(),
                collector_visited_states: 0,
                collector_clone_pairs: 0,
            },
            grammar,
        })
    }

    fn parser_factory(
        &self,
        prepared: &PreparedMixedGrammar,
        capabilities: InferenceCapabilities,
    ) -> Result<ParserFactory> {
        self.parser_factory_mode(prepared, capabilities, false)
    }

    fn parser_factory_mode(
        &self,
        prepared: &PreparedMixedGrammar,
        capabilities: InferenceCapabilities,
        suffix_fail_closed: bool,
    ) -> Result<ParserFactory> {
        if let Some(expected) = &prepared.canonicalizer_sha256 {
            ensure!(
                self.canonicalizer_sha256() == Some(expected.as_str()),
                "prepared grammar/canonicalizer binding mismatch"
            );
        }
        let (forced_suffix, direct_mask) = prepared.guidance.validate(self.trie.vocab_size())?;
        let GrammarInit::Prepared(internal) = &prepared.grammar else {
            anyhow::bail!("Scheme-3 requires a prepared internal grammar")
        };
        let slicer_wire = internal.slicer.as_ref().ok_or_else(|| {
            anyhow::anyhow!("legacy prepared grammar has no native slicer; recompile required")
        })?;
        let mut runtime = self.clone();
        let (runtime_trie, slicer) = {
            let mut cache = self
                .runtime_slicer_cache
                .lock()
                .expect("runtime slicer cache lock poisoned");
            let hit = cache.as_ref().and_then(|entry| {
                (entry.semantics == prepared.semantics
                    && entry.terminal_policy == self.terminal_policy
                    && entry.special_ids == prepared.guidance.special_ids
                    && &entry.wire == slicer_wire)
                    .then(|| (entry.trie.clone(), entry.slicer.clone()))
            });
            match hit {
                Some(hit) => hit,
                None => {
                    let runtime_trie = Arc::new(
                        self.trie
                            .as_ref()
                            .clone()
                            .with_out_of_band_special_tokens(&prepared.guidance.special_ids),
                    );
                    let slicer = SlicedBiasComputer::from_wire(runtime_trie.clone(), slicer_wire)?;
                    *cache = Some(CachedRuntimeSlicer {
                        semantics: prepared.semantics,
                        terminal_policy: self.terminal_policy,
                        special_ids: prepared.guidance.special_ids.clone(),
                        wire: slicer_wire.clone(),
                        trie: runtime_trie.clone(),
                        slicer: slicer.clone(),
                    });
                    (runtime_trie, slicer)
                }
            }
        };
        runtime.trie = runtime_trie;
        runtime.forced_suffix = Some(forced_suffix);
        runtime.suffix_fail_closed = suffix_fail_closed;
        runtime.direct_mask = Some(direct_mask);
        let env: TokEnv = Arc::new(runtime);
        let mut factory = ParserFactory::new_with_slicer(&env, capabilities, slicer);
        *factory.limits_mut() = prepared.limits.clone();
        factory.quiet();
        Ok(factory)
    }

    /// Build the immutable deployed parser/factory state once per grammar.
    /// The returned factory shares tokenizer and slicer state but no parser state.
    pub fn create_deployed_parser_factory(
        &self,
        prepared: &PreparedMixedGrammar,
    ) -> Result<ParserFactory> {
        ensure!(
            prepared.semantics == PreparedGrammarSemantics::Exact,
            "exact matcher API rejects relaxed prepared grammar"
        );
        ensure!(
            self.binding() == &prepared.binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        self.parser_factory_mode(prepared, InferenceCapabilities::default(), true)
    }

    /// Build a relaxed factory only through this explicit prototype API.
    pub fn create_relaxed_parser_factory(
        &self,
        prepared: &PreparedMixedGrammar,
    ) -> Result<ParserFactory> {
        ensure!(
            prepared.semantics == PreparedGrammarSemantics::RelaxedMixedTokenV1,
            "relaxed matcher API requires relaxed prepared grammar"
        );
        ensure!(
            self.binding() == &prepared.binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        self.parser_factory_mode(prepared, InferenceCapabilities::default(), false)
    }

    /// Create request-local parser state from an already validated template.
    pub fn create_deployed_matcher_from_factory(
        &self,
        prepared: &PreparedMixedGrammar,
        factory: &ParserFactory,
    ) -> Result<Matcher> {
        ensure!(
            prepared.semantics == PreparedGrammarSemantics::Exact,
            "exact matcher API rejects relaxed prepared grammar"
        );
        ensure!(
            self.binding() == &prepared.binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        Ok(Matcher::new(
            factory.create_parser_from_init_default(prepared.grammar.clone()),
        ))
    }

    pub fn create_relaxed_matcher_from_factory(
        &self,
        prepared: &PreparedMixedGrammar,
        factory: &ParserFactory,
    ) -> Result<Matcher> {
        ensure!(
            prepared.semantics == PreparedGrammarSemantics::RelaxedMixedTokenV1,
            "relaxed matcher API requires relaxed prepared grammar"
        );
        ensure!(
            self.binding() == &prepared.binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        Ok(Matcher::new(
            factory.create_parser_from_init_default(prepared.grammar.clone()),
        ))
    }

    pub fn create_relaxed_matcher(&self, prepared: PreparedMixedGrammar) -> Result<Matcher> {
        ensure!(
            prepared.semantics == PreparedGrammarSemantics::RelaxedMixedTokenV1,
            "relaxed matcher API requires relaxed prepared grammar"
        );
        ensure!(
            self.binding() == &prepared.binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        let factory =
            self.parser_factory_mode(&prepared, InferenceCapabilities::default(), false)?;
        Ok(Matcher::new(
            factory.create_parser_from_init_default(prepared.grammar),
        ))
    }

    pub fn create_matcher(&self, prepared: PreparedMixedGrammar) -> Result<Matcher> {
        ensure!(
            prepared.semantics == PreparedGrammarSemantics::Exact,
            "exact matcher API rejects relaxed prepared grammar"
        );
        ensure!(
            self.binding() == &prepared.binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        let factory =
            self.parser_factory_mode(&prepared, InferenceCapabilities::default(), true)?;
        Ok(Matcher::new(
            factory.create_parser_from_init_default(prepared.grammar),
        ))
    }

    pub fn create_constraint(
        &self,
        prepared: PreparedMixedGrammar,
        capabilities: InferenceCapabilities,
    ) -> Result<Constraint> {
        ensure!(
            prepared.semantics == PreparedGrammarSemantics::Exact,
            "exact constraint API rejects relaxed prepared grammar"
        );
        ensure!(
            self.binding() == &prepared.binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        let factory = self.parser_factory_mode(&prepared, capabilities, true)?;
        Ok(Constraint::new(
            factory.create_parser_from_init_default(prepared.grammar)?,
        ))
    }
}

impl TokenizerEnv for MixedTokenizerEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        if let Some(canonical) = &self.canonical {
            canonical
                .env
                .tokenize_bytes(&canonical.permutation.unmap_bytes(bytes))
        } else if let Some(canonicalizer) = &self.lazy_canonicalizer {
            canonicalizer
                .tokenize_bytes_marker(bytes)
                .expect("validated lazy canonicalizer failed during tokenization")
                .token_ids
        } else {
            self.artifact.encode_segment(bytes)
        }
    }

    fn tokenize_bytes_special(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.tokenize_bytes(bytes)
    }

    fn tokenize_bytes_marker(&self, bytes: &[u8]) -> (Vec<TokenId>, usize) {
        (self.tokenize_bytes(bytes), 0)
    }

    fn tokenize_is_canonical(&self) -> bool {
        self.is_canonical()
    }

    fn missing_forced_suffix_is_error(&self) -> bool {
        self.suffix_fail_closed
    }

    fn forced_suffix_tokens(
        &self,
        last_token_id: TokenId,
        forced_bytes: &[u8],
    ) -> Option<(Vec<TokenId>, usize, Vec<TokenId>, usize)> {
        let map = self.forced_suffix.as_ref()?;
        if let Some(exact) = map.get(&(last_token_id, forced_bytes.to_vec())) {
            return Some(exact.clone());
        }
        if let Some(misses) = &self.forced_lookup_misses {
            misses
                .lock()
                .expect("forced lookup evidence lock poisoned")
                .insert((last_token_id, forced_bytes.to_vec()));
        }
        if !self.suffix_fail_closed {
            return None;
        }
        let mut candidates = map
            .iter()
            .filter(|((last, bytes), (full, _, _, _))| {
                bytes.as_slice() == forced_bytes && full.first() == Some(last)
            })
            .map(|((last, _), (full, fixed, suffix, suffix_fixed))| {
                (
                    full[1..].to_vec(),
                    (*fixed).max(1),
                    suffix.clone(),
                    *suffix_fixed,
                    *last,
                )
            });
        let (tail, fixed, suffix, suffix_fixed, _) = candidates.next()?;
        if !candidates.all(
            |(other_tail, other_fixed, other_suffix, other_suffix_fixed, _)| {
                other_tail == tail
                    && other_fixed == fixed
                    && other_suffix == suffix
                    && other_suffix_fixed == suffix_fixed
            },
        ) {
            return None;
        }
        let mut full = vec![last_token_id];
        full.extend(tail);
        Some((full, fixed, suffix, suffix_fixed))
    }

    fn restore_native_rollback_captures(&self) -> bool {
        self.canonical.is_some()
    }

    fn direct_mask_tokens(
        &self,
        direct_token: TokenId,
        forced_lexeme_idx: u32,
    ) -> Option<Vec<TokenId>> {
        self.direct_mask
            .as_ref()?
            .get(&(direct_token, forced_lexeme_idx))
            .cloned()
    }
    fn missing_direct_mask_is_error(&self, direct_token: TokenId) -> bool {
        self.suffix_fail_closed
            && self
                .direct_mask
                .as_ref()
                .is_some_and(|map| map.keys().any(|(id, _)| *id == direct_token))
    }

    fn decode_capture_bytes(&self, bytes: &[u8], direct_token: Option<TokenId>) -> Vec<u8> {
        let Some(canonical) = &self.canonical else {
            // Deployed captures are opaque mixed-domain bytes. Restoration is a
            // trusted-side operation and never uses serialized permutation data.
            return bytes.to_vec();
        };
        if let Some(token_id) = direct_token {
            let mut restored = canonical.env.tok_trie().token(token_id).to_vec();
            if restored.first() == Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
                restored.remove(0);
            }
            restored
        } else {
            canonical.permutation.unmap_bytes(bytes)
        }
    }
}

pub fn load_trusted_permutation(
    path: impl AsRef<Path>,
    artifact: &MixedArtifact,
) -> Result<BytePermutation> {
    let value = read_json(path.as_ref())?;
    let mapping = require_keys(
        &value,
        &["format", "profile_id", "artifact_sha256", "table_base64"],
        "trusted permutation",
    )?;
    ensure!(
        mapping["format"].as_str() == Some("trusted-byte-permutation-v1"),
        "unsupported trusted permutation format"
    );
    ensure!(
        mapping["profile_id"].as_str() == Some(&artifact.binding().profile_id)
            && mapping["artifact_sha256"].as_str() == Some(&artifact.binding().artifact_sha256),
        "trusted permutation/profile binding mismatch"
    );
    let table = decode_bytes(&mapping["table_base64"], "trusted permutation table")?;
    ensure!(
        table.len() == 256,
        "trusted permutation table must have 256 bytes"
    );
    let permutation = BytePermutation::new(table.try_into().unwrap())?;
    artifact.verify_permutation(&permutation)?;
    Ok(permutation)
}
