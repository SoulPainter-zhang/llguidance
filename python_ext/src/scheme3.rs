//! Python bindings for trusted Scheme-3 preparation and deployed import.
//!
//! Trusted entry points are the only Python APIs here that accept a native
//! tokenizer or byte permutation. Deployed APIs receive only the public mixed
//! artifact, optional model canonicalizer, and prepared grammar envelope.

use std::sync::Arc;

use anyhow::Result;
use llguidance::{toktrie::TokEnv, Matcher, ParserFactory};
use llguidance_scheme3::{
    BytePermutation, MixedArtifact, MixedCanonicalizer, MixedTokenizerEnv, PreparedMixedGrammar,
    Scheme3TerminalPolicy, MAX_JSON_BYTES,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

use crate::{
    llmatcher::{extract_grammar, LLMatcher},
    parserlimits::LLParserLimits,
    py::val_error,
};

pub(crate) fn copy_bounded_json(raw: &Bound<'_, PyBytes>, label: &str) -> PyResult<Vec<u8>> {
    let raw = raw.as_bytes();
    if raw.len() as u64 > MAX_JSON_BYTES {
        return Err(PyValueError::new_err(format!(
            "{label} exceeds the 64 MiB JSON limit"
        )));
    }
    Ok(raw.to_vec())
}

fn parse_permutation(raw: &[u8]) -> Result<BytePermutation> {
    let forward: [u8; 256] = raw
        .try_into()
        .map_err(|_| anyhow::anyhow!("byte permutation must contain exactly 256 bytes"))?;
    BytePermutation::new(forward)
}

fn import_deployed_env(mixed_artifact: &[u8]) -> Result<MixedTokenizerEnv> {
    MixedArtifact::from_json_slice(mixed_artifact)?.into_env()
}

fn matcher_from_env(env: &MixedTokenizerEnv, prepared_grammar: &[u8]) -> Result<(Matcher, TokEnv)> {
    let prepared = PreparedMixedGrammar::import_for_env(prepared_grammar, env)?;
    let matcher = env.create_deployed_matcher(prepared)?;
    let tok_env: TokEnv = Arc::new(env.clone());
    Ok((matcher, tok_env))
}

fn relaxed_matcher_from_env(
    env: &MixedTokenizerEnv,
    prepared_grammar: &[u8],
) -> Result<(Matcher, TokEnv)> {
    let prepared = PreparedMixedGrammar::import_deployment_json(prepared_grammar, env.binding())?;
    let matcher = env.create_relaxed_matcher(prepared)?;
    let tok_env: TokEnv = Arc::new(env.clone());
    Ok((matcher, tok_env))
}

/// One-shot deployed import. Use LLScheme3Env to reuse the parsed artifact.
pub(crate) fn import_deployed_matcher(
    mixed_artifact: &[u8],
    prepared_grammar: &[u8],
) -> Result<(Matcher, TokEnv)> {
    let env = import_deployed_env(mixed_artifact)?;
    matcher_from_env(&env, prepared_grammar)
}

/// Immutable model-level mixed-domain canonicalizer. Trusted compilation is
/// explicit; deployment import accepts only the canonicalizer and mixed artifact.
#[pyclass(frozen, skip_from_py_object)]
pub(crate) struct LLMixedCanonicalizer {
    inner: MixedCanonicalizer,
}

#[pymethods]
impl LLMixedCanonicalizer {
    #[new]
    fn py_new(
        py: Python<'_>,
        mixed_artifact: &Bound<'_, PyBytes>,
        canonicalizer: &Bound<'_, PyBytes>,
    ) -> PyResult<Self> {
        let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
        let canonicalizer = copy_bounded_json(canonicalizer, "mixed canonicalizer")?;
        py.detach(move || {
            let artifact = MixedArtifact::from_json_slice(&mixed_artifact)?;
            Ok::<_, anyhow::Error>(Self {
                inner: MixedCanonicalizer::from_json_slice(&canonicalizer, &artifact)?,
            })
        })
        .map_err(val_error)
    }

    #[staticmethod]
    fn trusted_native(
        py: Python<'_>,
        mixed_artifact: &Bound<'_, PyBytes>,
        native_tokenizer_json: &Bound<'_, PyBytes>,
        permutation: &Bound<'_, PyBytes>,
    ) -> PyResult<Self> {
        let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
        let native_tokenizer_json = copy_bounded_json(native_tokenizer_json, "native tokenizer")?;
        let permutation = parse_permutation(permutation.as_bytes()).map_err(val_error)?;
        py.detach(move || {
            let artifact = MixedArtifact::from_json_slice(&mixed_artifact)?;
            Ok::<_, anyhow::Error>(Self {
                inner: MixedCanonicalizer::from_native_tokenizer_json(
                    &native_tokenizer_json,
                    &artifact,
                    &permutation,
                )?,
            })
        })
        .map_err(val_error)
    }

    fn to_json(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let raw = self.inner.to_json().map_err(val_error)?;
        Ok(PyBytes::new(py, &raw).into())
    }

    #[getter]
    fn sha256(&self) -> &str {
        self.inner.sha256()
    }

    fn tokenize_bytes_marker(&self, bytes: &Bound<'_, PyBytes>) -> PyResult<(Vec<u32>, usize)> {
        let result = self
            .inner
            .tokenize_bytes_marker(bytes.as_bytes())
            .map_err(val_error)?;
        Ok((result.token_ids, result.num_fixed))
    }
}

/// A deployed tokenizer environment reusable across requests. An optional
/// model canonicalizer enables exact lazy tokenization without native assets.
///
/// SHA-256 validates integrity and bindings, not artifact provenance. Deploy
/// the mixed artifact and prepared grammars through a trusted channel.
#[pyclass(frozen, skip_from_py_object)]
pub(crate) struct LLScheme3Env {
    env: MixedTokenizerEnv,
}

/// Immutable per-lgram deployed state. Every create_matcher call still creates
/// a fresh TokenParser and Matcher; no rollback/speculative state is shared.
#[pyclass(skip_from_py_object)]
pub(crate) struct LLScheme3RuntimeTemplate {
    env: MixedTokenizerEnv,
    prepared: Arc<PreparedMixedGrammar>,
    factory: Arc<ParserFactory>,
    relaxed: bool,
}

#[pymethods]
impl LLScheme3Env {
    #[new]
    #[pyo3(signature = (mixed_artifact, *, canonicalizer=None, terminal_policy="canonical"))]
    fn py_new(
        py: Python<'_>,
        mixed_artifact: &Bound<'_, PyBytes>,
        canonicalizer: Option<&Bound<'_, PyBytes>>,
        terminal_policy: &str,
    ) -> PyResult<Self> {
        let terminal_policy = match terminal_policy {
            "canonical" => Scheme3TerminalPolicy::CanonicalUnion,
            "stock-hf" => Scheme3TerminalPolicy::StockHf,
            _ => return Err(PyValueError::new_err("unknown Scheme-3 terminal policy")),
        };
        let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
        let canonicalizer = canonicalizer
            .map(|raw| copy_bounded_json(raw, "mixed canonicalizer"))
            .transpose()?;
        let env = py
            .detach(move || {
                let env = MixedArtifact::from_json_slice(&mixed_artifact)?
                    .into_env_with_policy(terminal_policy)?;
                match canonicalizer {
                    Some(raw) => env.with_lazy_canonicalizer_json(&raw),
                    None => Ok(env),
                }
            })
            .map_err(val_error)?;
        Ok(Self { env })
    }

    /// Explicit trusted-side native binding for canonical capture restoration.
    #[staticmethod]
    #[pyo3(signature = (mixed_artifact, native_tokenizer_json, permutation, *, canonicalizer=None, terminal_policy="canonical"))]
    fn trusted_native(
        py: Python<'_>,
        mixed_artifact: &Bound<'_, PyBytes>,
        native_tokenizer_json: &Bound<'_, PyBytes>,
        permutation: &Bound<'_, PyBytes>,
        canonicalizer: Option<&Bound<'_, PyBytes>>,
        terminal_policy: &str,
    ) -> PyResult<Self> {
        let terminal_policy = match terminal_policy {
            "canonical" => Scheme3TerminalPolicy::CanonicalUnion,
            "stock-hf" => Scheme3TerminalPolicy::StockHf,
            _ => return Err(PyValueError::new_err("unknown Scheme-3 terminal policy")),
        };
        let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
        let native_tokenizer_json = copy_bounded_json(native_tokenizer_json, "native tokenizer")?;
        let permutation = parse_permutation(permutation.as_bytes()).map_err(val_error)?;
        let canonicalizer = canonicalizer
            .map(|raw| copy_bounded_json(raw, "mixed canonicalizer"))
            .transpose()?;
        let env = py
            .detach(move || {
                let env = MixedArtifact::from_json_slice(&mixed_artifact)?
                    .bind_native_tokenizer_json(&native_tokenizer_json, &permutation)?;
                let env = match canonicalizer {
                    Some(raw) => env.with_lazy_canonicalizer_json(&raw)?,
                    None => env,
                };
                Ok::<_, anyhow::Error>(env.with_terminal_policy(terminal_policy))
            })
            .map_err(val_error)?;
        Ok(Self { env })
    }

    /// Bind a directly loaded native TikToken tokenizer once on the trusted side.
    #[staticmethod]
    #[pyo3(signature = (mixed_artifact, native_spec_json, tiktoken_model, permutation, *, terminal_policy="canonical"))]
    fn trusted_tiktoken(
        py: Python<'_>,
        mixed_artifact: &Bound<'_, PyBytes>,
        native_spec_json: &Bound<'_, PyBytes>,
        tiktoken_model: &Bound<'_, PyBytes>,
        permutation: &Bound<'_, PyBytes>,
        terminal_policy: &str,
    ) -> PyResult<Self> {
        let terminal_policy = match terminal_policy {
            "canonical" => Scheme3TerminalPolicy::CanonicalUnion,
            "stock-hf" => Scheme3TerminalPolicy::StockHf,
            _ => return Err(PyValueError::new_err("unknown Scheme-3 terminal policy")),
        };
        let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
        let native_spec_json = copy_bounded_json(native_spec_json, "TikToken native spec")?;
        let tiktoken_model = copy_bounded_json(tiktoken_model, "TikToken model")?;
        let permutation = parse_permutation(permutation.as_bytes()).map_err(val_error)?;
        let env = py
            .detach(move || {
                let env = MixedArtifact::from_json_slice(&mixed_artifact)?
                    .bind_native_tiktoken(&native_spec_json, &tiktoken_model, &permutation)?
                    .with_terminal_policy(terminal_policy);
                Ok::<_, anyhow::Error>(env)
            })
            .map_err(val_error)?;
        Ok(Self { env })
    }

    /// Prepare a new constraint while retaining this trusted model binding.
    #[pyo3(signature = (grammar, *, limits=None))]
    fn prepare_grammar(
        &self,
        py: Python<'_>,
        grammar: Bound<'_, PyAny>,
        limits: Option<&LLParserLimits>,
    ) -> PyResult<Py<PyBytes>> {
        let (_, grammar) = extract_grammar(grammar).map_err(val_error)?;
        let limits = LLParserLimits::from_option(limits);
        let env = self.env.clone();
        let raw = py
            .detach(move || {
                env.prepare_grammar(grammar, limits)?
                    .export_deployment_json()
            })
            .map_err(val_error)?;
        Ok(PyBytes::new(py, &raw).into())
    }

    /// Prepare exact v2 with the model-level lazy canonicalizer installed.
    #[pyo3(signature = (grammar, *, limits=None))]
    fn prepare_lazy_grammar(
        &self,
        py: Python<'_>,
        grammar: Bound<'_, PyAny>,
        limits: Option<&LLParserLimits>,
    ) -> PyResult<Py<PyBytes>> {
        let (_, grammar) = extract_grammar(grammar).map_err(val_error)?;
        let limits = LLParserLimits::from_option(limits);
        let env = self.env.clone();
        let raw = py
            .detach(move || {
                env.prepare_lazy_grammar(grammar, limits)?
                    .export_deployment_json()
            })
            .map_err(val_error)?;
        Ok(PyBytes::new(py, &raw).into())
    }

    /// Explicit restricted relaxed-mask preparation; no exact LE7/LE8 maps.
    #[pyo3(signature = (grammar, *, limits=None))]
    fn prepare_relaxed_grammar(
        &self,
        py: Python<'_>,
        grammar: Bound<'_, PyAny>,
        limits: Option<&LLParserLimits>,
    ) -> PyResult<Py<PyBytes>> {
        let (_, grammar) = extract_grammar(grammar).map_err(val_error)?;
        let limits = LLParserLimits::from_option(limits);
        let env = self.env.clone();
        let raw = py
            .detach(move || {
                env.prepare_relaxed_grammar(grammar, limits)?
                    .export_deployment_json()
            })
            .map_err(val_error)?;
        Ok(PyBytes::new(py, &raw).into())
    }

    /// Import a prepared grammar and build its immutable factory once.
    fn create_runtime_template(
        &self,
        py: Python<'_>,
        prepared_grammar: &Bound<'_, PyBytes>,
    ) -> PyResult<LLScheme3RuntimeTemplate> {
        let prepared_grammar = copy_bounded_json(prepared_grammar, "prepared grammar")?;
        let env = self.env.clone();
        let build_env = env.clone();
        let (prepared, factory) = py
            .detach(move || {
                let prepared = PreparedMixedGrammar::import_for_env(&prepared_grammar, &build_env)?;
                let factory = build_env.create_deployed_parser_factory(&prepared)?;
                Ok::<_, anyhow::Error>((prepared, factory))
            })
            .map_err(val_error)?;
        Ok(LLScheme3RuntimeTemplate {
            env,
            prepared: Arc::new(prepared),
            factory: Arc::new(factory),
            relaxed: false,
        })
    }

    /// Import only a versioned relaxed grammar through the explicit prototype API.
    fn create_relaxed_runtime_template(
        &self,
        py: Python<'_>,
        prepared_grammar: &Bound<'_, PyBytes>,
    ) -> PyResult<LLScheme3RuntimeTemplate> {
        let prepared_grammar = copy_bounded_json(prepared_grammar, "prepared grammar")?;
        let env = self.env.clone();
        let build_env = env.clone();
        let (prepared, factory) = py
            .detach(move || {
                let prepared = PreparedMixedGrammar::import_for_env(&prepared_grammar, &build_env)?;
                let factory = build_env.create_relaxed_parser_factory(&prepared)?;
                Ok::<_, anyhow::Error>((prepared, factory))
            })
            .map_err(val_error)?;
        Ok(LLScheme3RuntimeTemplate {
            env,
            prepared: Arc::new(prepared),
            factory: Arc::new(factory),
            relaxed: true,
        })
    }

    /// Create an independent matcher without reparsing the mixed artifact.
    fn create_matcher(
        &self,
        py: Python<'_>,
        prepared_grammar: &Bound<'_, PyBytes>,
    ) -> PyResult<LLMatcher> {
        let prepared_grammar = copy_bounded_json(prepared_grammar, "prepared grammar")?;
        let env = self.env.clone();
        let (inner, tok_env) = py
            .detach(move || matcher_from_env(&env, &prepared_grammar))
            .map_err(val_error)?;
        Ok(LLMatcher::from_parts(inner, tok_env))
    }

    /// Explicit one-shot relaxed prototype import. Exact bytes are rejected.
    fn create_relaxed_matcher(
        &self,
        py: Python<'_>,
        prepared_grammar: &Bound<'_, PyBytes>,
    ) -> PyResult<LLMatcher> {
        let prepared_grammar = copy_bounded_json(prepared_grammar, "prepared grammar")?;
        let env = self.env.clone();
        let (inner, tok_env) = py
            .detach(move || relaxed_matcher_from_env(&env, &prepared_grammar))
            .map_err(val_error)?;
        Ok(LLMatcher::from_parts(inner, tok_env))
    }

    /// Whether trusted native or deployed lazy canonical tokenization is active.
    #[getter]
    fn is_canonical(&self) -> bool {
        self.env.is_canonical()
    }
}

#[pymethods]
impl LLScheme3RuntimeTemplate {
    fn create_matcher(&self, py: Python<'_>) -> PyResult<LLMatcher> {
        let env = self.env.clone();
        let prepared = self.prepared.clone();
        let factory = self.factory.clone();
        let tok_env: TokEnv = Arc::new(env.clone());
        let relaxed = self.relaxed;
        let inner = py
            .detach(move || {
                if relaxed {
                    env.create_relaxed_matcher_from_factory(&prepared, &factory)
                } else {
                    env.create_deployed_matcher_from_factory(&prepared, &factory)
                }
            })
            .map_err(val_error)?;
        Ok(LLMatcher::from_parts(inner, tok_env))
    }
}

/// Compile and conjugate a grammar on the trusted side, returning prepared JSON.
///
/// `grammar` accepts the same serialized grammar/dictionary inputs as
/// `LLMatcher`. The native source tokenizer, mixed artifact, and returned value
/// are JSON bytes. The source must match the artifact binding. The permutation
/// must be exactly 256 bytes and form a complete bijection.
#[pyfunction]
#[pyo3(signature = (grammar, native_tokenizer_json, mixed_artifact, permutation, *, limits=None))]
fn prepare_scheme3_grammar(
    py: Python<'_>,
    grammar: Bound<'_, PyAny>,
    native_tokenizer_json: &Bound<'_, PyBytes>,
    mixed_artifact: &Bound<'_, PyBytes>,
    permutation: &Bound<'_, PyBytes>,
    limits: Option<&LLParserLimits>,
) -> PyResult<Py<PyBytes>> {
    let (_, grammar) = extract_grammar(grammar).map_err(val_error)?;
    let native_tokenizer_json = copy_bounded_json(native_tokenizer_json, "native tokenizer")?;
    let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
    let permutation = parse_permutation(permutation.as_bytes()).map_err(val_error)?;
    let limits = LLParserLimits::from_option(limits);
    let raw = py
        .detach(move || {
            MixedArtifact::from_json_slice(&mixed_artifact)?
                .bind_native_tokenizer_json(&native_tokenizer_json, &permutation)?
                .prepare_grammar(grammar, limits)?
                .export_deployment_json()
        })
        .map_err(val_error)?;
    Ok(PyBytes::new(py, &raw).into())
}

/// Compile exact v2 using a previously exported model-level canonicalizer.
#[pyfunction]
#[pyo3(signature = (grammar, native_tokenizer_json, mixed_artifact, permutation, canonicalizer, *, limits=None))]
fn prepare_scheme3_grammar_lazy(
    py: Python<'_>,
    grammar: Bound<'_, PyAny>,
    native_tokenizer_json: &Bound<'_, PyBytes>,
    mixed_artifact: &Bound<'_, PyBytes>,
    permutation: &Bound<'_, PyBytes>,
    canonicalizer: &Bound<'_, PyBytes>,
    limits: Option<&LLParserLimits>,
) -> PyResult<Py<PyBytes>> {
    let (_, grammar) = extract_grammar(grammar).map_err(val_error)?;
    let native_tokenizer_json = copy_bounded_json(native_tokenizer_json, "native tokenizer")?;
    let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
    let canonicalizer = copy_bounded_json(canonicalizer, "mixed canonicalizer")?;
    let permutation = parse_permutation(permutation.as_bytes()).map_err(val_error)?;
    let limits = LLParserLimits::from_option(limits);
    let raw = py
        .detach(move || {
            MixedArtifact::from_json_slice(&mixed_artifact)?
                .bind_native_tokenizer_json(&native_tokenizer_json, &permutation)?
                .with_lazy_canonicalizer_json(&canonicalizer)?
                .prepare_lazy_grammar(grammar, limits)?
                .export_deployment_json()
        })
        .map_err(val_error)?;
    Ok(PyBytes::new(py, &raw).into())
}

/// Compile with Kimi's directly loaded native TikToken tokenizer.
#[pyfunction]
#[pyo3(signature = (grammar, native_spec_json, tiktoken_model, mixed_artifact, permutation, *, limits=None))]
fn prepare_scheme3_grammar_tiktoken(
    py: Python<'_>,
    grammar: Bound<'_, PyAny>,
    native_spec_json: &Bound<'_, PyBytes>,
    tiktoken_model: &Bound<'_, PyBytes>,
    mixed_artifact: &Bound<'_, PyBytes>,
    permutation: &Bound<'_, PyBytes>,
    limits: Option<&LLParserLimits>,
) -> PyResult<Py<PyBytes>> {
    let (_, grammar) = extract_grammar(grammar).map_err(val_error)?;
    let native_spec_json = copy_bounded_json(native_spec_json, "TikToken native spec")?;
    let tiktoken_model = copy_bounded_json(tiktoken_model, "TikToken model")?;
    let mixed_artifact = copy_bounded_json(mixed_artifact, "mixed artifact")?;
    let permutation = parse_permutation(permutation.as_bytes()).map_err(val_error)?;
    let limits = LLParserLimits::from_option(limits);
    let raw = py
        .detach(move || {
            MixedArtifact::from_json_slice(&mixed_artifact)?
                .bind_native_tiktoken(&native_spec_json, &tiktoken_model, &permutation)?
                .prepare_grammar(grammar, limits)?
                .export_deployment_json()
        })
        .map_err(val_error)?;
    Ok(PyBytes::new(py, &raw).into())
}

pub(crate) fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LLMixedCanonicalizer>()?;
    m.add_class::<LLScheme3Env>()?;
    m.add_class::<LLScheme3RuntimeTemplate>()?;
    m.add_function(wrap_pyfunction!(prepare_scheme3_grammar, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_scheme3_grammar_lazy, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_scheme3_grammar_tiktoken, m)?)?;
    Ok(())
}
