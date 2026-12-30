//! Service-only serialization for prepared byte-conjugated grammars.
//!
//! Exact v2 envelopes bind both the mixed artifact and the model-level lazy
//! canonicalizer. Native tokenizers, source grammars, and byte permutations
//! never enter this representation.

use anyhow::{ensure, Context, Result};
use llguidance::{
    scheme3::{export_prepared_grammar, import_prepared_grammar, PreparedGrammarWire},
    toktrie::InferenceCapabilities,
    Constraint, Matcher,
};
use serde::{Deserialize, Serialize};

use crate::{
    artifact::{
        ArtifactBinding, GuidanceNativeSemantics, MixedTokenizerEnv, PreparedGrammarSemantics,
        PreparedMixedGrammar,
    },
    json::parse_json_slice,
    sha256::sha256_hex,
};

pub const MIXED_PREPARED_GRAMMAR_FORMAT: &str = "llguidance-mixed-prepared-grammar-v1";
pub const MIXED_LAZY_PREPARED_GRAMMAR_FORMAT: &str = "llguidance-mixed-prepared-grammar-v2";
pub const MIXED_RELAXED_PREPARED_GRAMMAR_FORMAT: &str =
    "llguidance-mixed-relaxed-prepared-grammar-v1";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedGrammarBinding {
    pub profile_id: String,
    pub artifact_sha256: String,
    pub permutation_commitment: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonicalizer_sha256: Option<String>,
}

impl PreparedGrammarBinding {
    fn new(binding: &ArtifactBinding, canonicalizer_sha256: Option<String>) -> Self {
        Self {
            profile_id: binding.profile_id.clone(),
            artifact_sha256: binding.artifact_sha256.clone(),
            permutation_commitment: binding.permutation_commitment.clone(),
            canonicalizer_sha256,
        }
    }

    fn matches_artifact(&self, expected: &ArtifactBinding) -> bool {
        self.profile_id == expected.profile_id
            && self.artifact_sha256 == expected.artifact_sha256
            && self.permutation_commitment == expected.permutation_commitment
    }
}

/// Versioned, service-safe envelope around the parser's internal grammar wire.
/// All fields are integrity-protected by `payload_sha256`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeploymentGrammarArtifact {
    pub format: String,
    pub compiler_abi: String,
    pub binding: PreparedGrammarBinding,
    pub grammar: PreparedGrammarWire,
    pub guidance: GuidanceNativeSemantics,
    pub payload_sha256: String,
}

#[derive(Serialize)]
struct DeploymentPayload<'a> {
    format: &'a str,
    compiler_abi: &'a str,
    binding: &'a PreparedGrammarBinding,
    grammar: &'a PreparedGrammarWire,
    guidance: &'a GuidanceNativeSemantics,
}

fn payload_digest(
    format: &str,
    compiler_abi: &str,
    binding: &PreparedGrammarBinding,
    grammar: &PreparedGrammarWire,
    guidance: &GuidanceNativeSemantics,
) -> Result<String> {
    let payload = serde_json::to_vec(&DeploymentPayload {
        format,
        compiler_abi,
        binding,
        grammar,
        guidance,
    })?;
    let domain: &[u8] = if format == MIXED_LAZY_PREPARED_GRAMMAR_FORMAT {
        b"llguidance-mixed-prepared-grammar-digest-v2\0"
    } else {
        b"llguidance-mixed-prepared-grammar-digest-v1\0"
    };
    Ok(sha256_hex(&[domain, &payload]))
}

fn validate_digest_encoding(digest: &str, label: &str) -> Result<()> {
    ensure!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "{label} must be lowercase SHA-256"
    );
    Ok(())
}

impl PreparedMixedGrammar {
    pub fn binding(&self) -> &ArtifactBinding {
        &self.binding
    }

    /// Export a compiled grammar with digest-protected native semantics for deployed parity.
    pub fn export_deployment_artifact(&self) -> Result<DeploymentGrammarArtifact> {
        let grammar = export_prepared_grammar(&self.grammar, &self.limits)
            .context("exporting prepared internal grammar")?;
        let compiler_abi = crate::compiler_abi();
        let format = match self.semantics {
            PreparedGrammarSemantics::Exact if self.canonicalizer_sha256.is_some() => {
                MIXED_LAZY_PREPARED_GRAMMAR_FORMAT
            }
            PreparedGrammarSemantics::Exact => MIXED_PREPARED_GRAMMAR_FORMAT,
            PreparedGrammarSemantics::RelaxedMixedTokenV1 => {
                ensure!(
                    self.canonicalizer_sha256.is_none(),
                    "relaxed grammar cannot bind an exact canonicalizer"
                );
                MIXED_RELAXED_PREPARED_GRAMMAR_FORMAT
            }
        };
        let binding = PreparedGrammarBinding::new(&self.binding, self.canonicalizer_sha256.clone());
        let payload_sha256 =
            payload_digest(format, &compiler_abi, &binding, &grammar, &self.guidance)?;
        Ok(DeploymentGrammarArtifact {
            format: format.to_string(),
            compiler_abi,
            binding,
            grammar,
            guidance: self.guidance.clone(),
            payload_sha256,
        })
    }

    pub fn export_deployment_json(&self) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec_pretty(
            &self.export_deployment_artifact()?,
        )?)
    }

    /// Validate and reconstruct a service-only prepared grammar.
    pub fn import_deployment_artifact(
        artifact: DeploymentGrammarArtifact,
        expected_binding: &ArtifactBinding,
    ) -> Result<Self> {
        let semantics = match artifact.format.as_str() {
            MIXED_PREPARED_GRAMMAR_FORMAT | MIXED_LAZY_PREPARED_GRAMMAR_FORMAT => {
                PreparedGrammarSemantics::Exact
            }
            MIXED_RELAXED_PREPARED_GRAMMAR_FORMAT => PreparedGrammarSemantics::RelaxedMixedTokenV1,
            _ => anyhow::bail!("unsupported prepared grammar format"),
        };
        ensure!(
            artifact.compiler_abi == crate::compiler_abi(),
            "prepared grammar compiler ABI mismatch"
        );
        ensure!(
            artifact.binding.matches_artifact(expected_binding),
            "prepared grammar/tokenizer binding mismatch"
        );
        if artifact.format == MIXED_LAZY_PREPARED_GRAMMAR_FORMAT {
            let digest = artifact
                .binding
                .canonicalizer_sha256
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("exact v2 grammar has no canonicalizer binding"))?;
            validate_digest_encoding(digest, "canonicalizer digest")?;
            ensure!(
                artifact.guidance.forced_state_map.is_empty()
                    && artifact.guidance.collector_visited_states == 0
                    && artifact.guidance.collector_clone_pairs == 0,
                "exact v2 grammar cannot contain forced-map collector state"
            );
        } else {
            ensure!(
                artifact.binding.canonicalizer_sha256.is_none(),
                "legacy prepared grammar cannot bind a lazy canonicalizer"
            );
        }
        validate_digest_encoding(&artifact.payload_sha256, "prepared grammar payload digest")?;
        let actual = payload_digest(
            &artifact.format,
            &artifact.compiler_abi,
            &artifact.binding,
            &artifact.grammar,
            &artifact.guidance,
        )?;
        ensure!(
            actual == artifact.payload_sha256,
            "prepared grammar payload digest mismatch"
        );
        let (grammar, limits) = import_prepared_grammar(artifact.grammar)
            .context("importing prepared internal grammar")?;
        Ok(Self {
            semantics,
            binding: expected_binding.clone(),
            canonicalizer_sha256: artifact.binding.canonicalizer_sha256,
            grammar,
            limits,
            guidance: artifact.guidance,
        })
    }

    /// Legacy import for exact v1 and relaxed envelopes. Exact v2 requires the
    /// environment-aware importer so its canonicalizer digest cannot be skipped.
    pub fn import_deployment_json(raw: &[u8], expected_binding: &ArtifactBinding) -> Result<Self> {
        let artifact = parse_deployment(raw)?;
        ensure!(
            artifact.format != MIXED_LAZY_PREPARED_GRAMMAR_FORMAT,
            "exact v2 grammar requires import_for_env"
        );
        Self::import_deployment_artifact(artifact, expected_binding)
    }

    pub fn import_for_env(raw: &[u8], env: &MixedTokenizerEnv) -> Result<Self> {
        let artifact = parse_deployment(raw)?;
        let prepared = Self::import_deployment_artifact(artifact, env.binding())?;
        if let Some(expected) = &prepared.canonicalizer_sha256 {
            ensure!(
                env.canonicalizer_sha256() == Some(expected.as_str()),
                "prepared grammar/canonicalizer binding mismatch"
            );
        }
        Ok(prepared)
    }
}

fn parse_deployment(raw: &[u8]) -> Result<DeploymentGrammarArtifact> {
    let value = parse_json_slice(raw)?;
    serde_json::from_value(value).context("invalid prepared grammar deployment envelope")
}

impl MixedTokenizerEnv {
    /// Create a matcher using only the mixed artifact, optional model-level
    /// canonicalizer, and prepared grammar. No native tokenizer or permutation
    /// is consulted.
    pub fn create_deployed_matcher(&self, prepared: PreparedMixedGrammar) -> Result<Matcher> {
        self.create_matcher(prepared)
    }

    pub fn create_deployed_constraint(
        &self,
        prepared: PreparedMixedGrammar,
        capabilities: InferenceCapabilities,
    ) -> Result<Constraint> {
        self.create_constraint(prepared, capabilities)
    }
}
