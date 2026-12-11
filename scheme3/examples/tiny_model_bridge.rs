//! JSON-lines bridge between a Python HF sampler and the Scheme-3 matchers.
//!
//! The mixed matcher supplies the mask used by the caller. The native matcher
//! is retained only as a test oracle; it is not part of the mixed data path.

use std::{
    env, fs,
    io::{self, BufRead, Write},
    path::PathBuf,
};

use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use llguidance::{
    api::{GrammarInit, ParserLimits, TopLevelGrammar},
    toktrie::{InferenceCapabilities, TokEnv, TokenId, TokenizerEnv},
    Matcher, ParserFactory,
};
use llguidance_scheme3::{
    load_trusted_permutation, BytePermutation, MixedArtifact, MixedTokenizerEnv,
    PreparedMixedGrammar,
};
use serde_json::{json, Value};

struct Args {
    artifact: PathBuf,
    mapping: PathBuf,
    source: PathBuf,
    tiktoken_model: Option<PathBuf>,
    prepared: Option<PathBuf>,
    grammar_file: PathBuf,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut artifact = None;
        let mut mapping = None;
        let mut source = None;
        let mut tiktoken_model = None;
        let mut prepared = None;
        let mut grammar_file = None;
        let mut args = env::args().skip(1);
        while let Some(name) = args.next() {
            let slot = match name.as_str() {
                "--artifact" => &mut artifact,
                "--mapping" => &mut mapping,
                "--source" => &mut source,
                "--tiktoken-model" => &mut tiktoken_model,
                "--prepared" => &mut prepared,
                "--grammar-file" => &mut grammar_file,
                _ => bail!("unknown argument: {name}"),
            };
            ensure!(slot.is_none(), "duplicate argument: {name}");
            let value = args
                .next()
                .ok_or_else(|| anyhow::anyhow!("missing value for {name}"))?;
            *slot = Some(PathBuf::from(value));
        }
        Ok(Self {
            artifact: artifact.context("missing --artifact")?,
            mapping: mapping.context("missing --mapping")?,
            source: source.context("missing --source")?,
            tiktoken_model,
            prepared,
            grammar_file: grammar_file.context("missing --grammar-file")?,
        })
    }
}

struct Bridge {
    native: TokEnv,
    env: MixedTokenizerEnv,
    permutation: BytePermutation,
    tiktoken_pattern: Option<fancy_regex::Regex>,
    native_matcher: Matcher,
    mixed_matcher: Matcher,
}

impl Bridge {
    fn new(args: &Args) -> Result<Self> {
        let artifact = MixedArtifact::from_path(&args.artifact)
            .with_context(|| format!("load artifact {}", args.artifact.display()))?;
        let source_bytes = fs::read(&args.source)
            .with_context(|| format!("read source {}", args.source.display()))?;
        let permutation = load_trusted_permutation(&args.mapping, &artifact)
            .with_context(|| format!("load mapping {}", args.mapping.display()))?;
        let (env, tiktoken_pattern) = if let Some(model_path) = &args.tiktoken_model {
            let model_bytes = fs::read(model_path)
                .with_context(|| format!("read TikToken model {}", model_path.display()))?;
            let spec: Value =
                serde_json::from_slice(&source_bytes).context("parse TikToken native spec")?;
            let pattern = spec
                .get("pat_str")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("TikToken native spec has no pat_str"))?;
            let regex = fancy_regex::Regex::new(pattern)
                .with_context(|| "compile TikToken pat_str".to_string())?;
            (
                artifact
                    .clone()
                    .bind_native_tiktoken(&source_bytes, &model_bytes, &permutation)?,
                Some(regex),
            )
        } else {
            (
                artifact
                    .clone()
                    .bind_native_tokenizer_json(&source_bytes, &permutation)?,
                None,
            )
        };
        let native = env.canonical_native_env()?;
        let service_env = artifact.into_env()?;
        ensure!(!service_env.tokenize_is_canonical());

        let grammar_bytes = fs::read(&args.grammar_file)
            .with_context(|| format!("read grammar {}", args.grammar_file.display()))?;
        let grammar_text = std::str::from_utf8(&grammar_bytes)
            .with_context(|| format!("grammar is not UTF-8: {}", args.grammar_file.display()))?;
        let grammar = TopLevelGrammar::from_lark_or_grammar_list(grammar_text)
            .with_context(|| format!("parse grammar {}", args.grammar_file.display()))?;

        let mut native_factory =
            ParserFactory::new(&native, InferenceCapabilities::default(), &[])?;
        native_factory.quiet();
        let (native_grammar, mut native_lexer) = GrammarInit::Serialized(grammar.clone())
            .to_internal(Some(native.clone()), ParserLimits::default())?;
        // The deployed Scheme-3 path has no canonical native binding and never
        // fast-forwards. Compare full language masks, not native's canonical
        // singleton forced-token shortcut.
        native_lexer.no_forcing = true;
        let native_matcher = Matcher::new(
            native_factory.create_parser_from_init_default(GrammarInit::Internal(
                native_grammar,
                native_lexer,
            )),
        );
        ensure!(
            !native_matcher.is_error(),
            "native matcher initialization: {}",
            native_matcher.get_error().unwrap_or_default()
        );

        let imported = if let Some(path) = &args.prepared {
            let encoded = fs::read(path)
                .with_context(|| format!("read prepared grammar {}", path.display()))?;
            PreparedMixedGrammar::import_deployment_json(&encoded, service_env.binding())?
        } else {
            let prepared = env.prepare_grammar(grammar, ParserLimits::default())?;
            let encoded = prepared.export_deployment_json()?;
            PreparedMixedGrammar::import_deployment_json(&encoded, service_env.binding())?
        };
        let mixed_matcher = service_env.create_deployed_matcher(imported)?;
        ensure!(
            !mixed_matcher.is_error(),
            "mixed matcher initialization: {}",
            mixed_matcher.get_error().unwrap_or_default()
        );

        Ok(Self {
            native,
            env,
            permutation,
            tiktoken_pattern,
            native_matcher,
            mixed_matcher,
        })
    }

    fn mask(&mut self) -> Result<Value> {
        let native_mask = self
            .native_matcher
            .compute_mask_or_eos()
            .context("native compute_mask_or_eos")?;
        let mixed_mask = self
            .mixed_matcher
            .compute_mask_or_eos()
            .context("mixed compute_mask_or_eos")?;
        let masks_equal = native_mask.len() == mixed_mask.len()
            && native_mask.as_slice() == mixed_mask.as_slice();
        let mut native_bytes = Vec::with_capacity(native_mask.as_slice().len() * 4);
        for word in native_mask.as_slice() {
            native_bytes.extend_from_slice(&word.to_le_bytes());
        }
        let mut bytes = Vec::with_capacity(mixed_mask.as_slice().len() * 4);
        for word in mixed_mask.as_slice() {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Ok(json!({
            "ok": true,
            "masks_equal": masks_equal,
            "native_mask_base64": BASE64.encode(native_bytes),
            "mask_base64": BASE64.encode(bytes),
            "num_set": mixed_mask.num_set(),
        }))
    }

    fn consume(&mut self, request: &Value) -> Result<Value> {
        let raw_id = request
            .get("id")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("consume requires a nonnegative integer id"))?;
        let id = TokenId::try_from(raw_id).context("consume id exceeds u32")?;
        self.native_matcher
            .consume_token(id)
            .with_context(|| format!("native consume_token({id})"))?;
        self.mixed_matcher
            .consume_token(id)
            .with_context(|| format!("mixed consume_token({id})"))?;
        Ok(json!({
            "ok": true,
            "consumed": true,
            "native_consumed": true,
            "mixed_consumed": true,
            "native": matcher_state(&mut self.native_matcher)?,
            "mixed": matcher_state(&mut self.mixed_matcher)?,
        }))
    }

    fn accepting(&mut self) -> Result<Value> {
        let native_accepting = self
            .native_matcher
            .is_accepting()
            .context("native is_accepting")?;
        let mixed_accepting = self
            .mixed_matcher
            .is_accepting()
            .context("mixed is_accepting")?;
        Ok(json!({
            "ok": true,
            "accepting": mixed_accepting,
            "native_accepting": native_accepting,
        }))
    }

    fn tokenize(&self, request: &Value) -> Result<Value> {
        let text = request
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tokenize requires text"))?;
        let pattern = self
            .tiktoken_pattern
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("tokenize currently requires --tiktoken-model"))?;
        let native_ids = self.native.tokenize(text);
        let mut mixed_ids = Vec::new();
        let mut cursor = 0;
        let mut segments = 0;
        for matched in pattern.find_iter(text) {
            let matched = matched?;
            ensure!(
                matched.start() == cursor,
                "TikToken pattern left an unmatched text span"
            );
            let mixed = self.permutation.map_bytes(matched.as_str().as_bytes());
            mixed_ids.extend(self.env.artifact().encode_segment(&mixed));
            cursor = matched.end();
            segments += 1;
        }
        ensure!(
            cursor == text.len(),
            "TikToken pattern did not cover the complete text"
        );
        let mixed_bytes = self.env.tok_trie().decode(&mixed_ids);
        let trusted = self.permutation.unmap_bytes(&mixed_bytes);
        let native_bytes = self.native.tok_trie().decode(&native_ids);
        Ok(json!({
            "ok": true,
            "native_ids": native_ids,
            "mixed_ids": mixed_ids,
            "ids_equal": native_ids == mixed_ids,
            "segments": segments,
            "trusted_base64": BASE64.encode(&trusted),
            "native_base64": BASE64.encode(&native_bytes),
            "restored_equal": trusted == native_bytes,
        }))
    }

    fn encode_segment(&self, request: &Value) -> Result<Value> {
        let mixed = BASE64.decode(
            request
                .get("mixed_base64")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("encode_segment requires mixed_base64"))?,
        )?;
        let ids = self.env.artifact().encode_segment(&mixed);
        Ok(json!({"ok": true, "ids": ids}))
    }

    fn decode(&self, request: &Value) -> Result<Value> {
        let ids: Vec<TokenId> = serde_json::from_value(
            request
                .get("ids")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("decode requires ids"))?,
        )
        .context("decode ids must be an array of u32 token IDs")?;
        let mixed = self.env.tok_trie().decode(&ids);
        let trusted = self.permutation.unmap_bytes(&mixed);
        let native = self.native.tok_trie().decode(&ids);
        Ok(json!({
            "ok": true,
            "mixed_base64": BASE64.encode(&mixed),
            "trusted_base64": BASE64.encode(&trusted),
            "native_base64": BASE64.encode(&native),
            "trusted_equals_native": trusted == native,
        }))
    }

    /// Returns a response and whether the event loop should exit normally.
    fn handle(&mut self, request: &Value) -> Result<(Value, bool)> {
        let op = request
            .get("op")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("request requires string op"))?;
        match op {
            "mask" => Ok((self.mask()?, false)),
            "consume" => Ok((self.consume(request)?, false)),
            "accepting" => Ok((self.accepting()?, false)),
            "state" => Ok((
                json!({
                    "ok": true,
                    "native": matcher_state(&mut self.native_matcher)?,
                    "mixed": matcher_state(&mut self.mixed_matcher)?,
                }),
                false,
            )),
            "tokenize" => Ok((self.tokenize(request)?, false)),
            "encode_segment" => Ok((self.encode_segment(request)?, false)),
            "decode" => Ok((self.decode(request)?, false)),
            "stop" => Ok((json!({"ok": true, "stopped": true}), true)),
            _ => bail!("unknown op: {op}"),
        }
    }
}

fn matcher_state(matcher: &mut Matcher) -> Result<Value> {
    Ok(json!({
        "accepting": matcher.is_accepting()?,
        "stopped": matcher.is_stopped(),
        "stop_reason": matcher.stop_reason(),
        "error": matcher.get_error(),
    }))
}

fn write_response(output: &mut impl Write, response: &Value) -> Result<()> {
    serde_json::to_writer(&mut *output, response)?;
    output.write_all(b"\n")?;
    output.flush()?;
    Ok(())
}

fn error_response(error: &anyhow::Error) -> Value {
    json!({"ok": false, "error": format!("{error:#}")})
}

fn run(output: &mut impl Write) -> Result<()> {
    let args = Args::parse()?;
    let mut bridge = Bridge::new(&args)?;
    let vocab_size = bridge.env.tok_trie().vocab_size();
    write_response(
        output,
        &json!({"ok": true, "ready": true, "vocab_size": vocab_size, "prepared": args.prepared.is_some()}),
    )?;

    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok(());
        }
        if line.trim().is_empty() {
            write_response(
                output,
                &json!({"ok": false, "error": "empty JSON-lines request"}),
            )?;
            continue;
        }
        let request: Value = match serde_json::from_str(&line) {
            Ok(request) => request,
            Err(error) => {
                write_response(
                    output,
                    &json!({"ok": false, "error": format!("invalid request JSON: {error}")}),
                )?;
                continue;
            }
        };
        match bridge.handle(&request) {
            Ok((response, stop)) => {
                write_response(output, &response)?;
                if stop {
                    return Ok(());
                }
            }
            Err(error) => write_response(output, &error_response(&error))?,
        }
    }
}

fn main() {
    let stdout = io::stdout();
    let mut output = stdout.lock();
    if let Err(error) = run(&mut output) {
        let _ = write_response(&mut output, &error_response(&error));
        eprintln!("tiny_model_bridge: {error:#}");
        std::process::exit(1);
    }
}
