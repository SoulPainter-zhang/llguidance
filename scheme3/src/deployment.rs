//! Service-only serialization for prepared byte-conjugated grammars.
//!
//! The deployment envelope contains only compiled grammar semantics and public
//! artifact bindings. Native tokenizers, source grammars, and byte permutations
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
pub const MIXED_RELAXED_PREPARED_GRAMMAR_FORMAT: &str =
    "llguidance-mixed-relaxed-prepared-grammar-v1";

/// Versioned, service-safe envelope around the parser's internal grammar wire.
///
/// All fields are integrity-protected by `payload_sha256`. The digest is over
/// deterministic typed serialization, not over insignificant JSON whitespace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeploymentGrammarArtifact {
    pub format: String,
    pub compiler_abi: String,
    pub binding: ArtifactBinding,
    pub grammar: PreparedGrammarWire,
    pub guidance: GuidanceNativeSemantics,
    pub payload_sha256: String,
}

#[derive(Serialize)]
struct DeploymentPayload<'a> {
    format: &'a str,
    compiler_abi: &'a str,
    binding: &'a ArtifactBinding,
    grammar: &'a PreparedGrammarWire,
    guidance: &'a GuidanceNativeSemantics,
}

fn payload_digest(
    format: &str,
    compiler_abi: &str,
    binding: &ArtifactBinding,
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
    Ok(sha256_hex(&[
        b"llguidance-mixed-prepared-grammar-digest-v1\0",
        &payload,
    ]))
}

fn validate_digest_encoding(digest: &str) -> Result<()> {
    ensure!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "prepared grammar payload digest must be lowercase SHA-256"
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
            PreparedGrammarSemantics::Exact => MIXED_PREPARED_GRAMMAR_FORMAT,
            PreparedGrammarSemantics::RelaxedMixedTokenV1 => MIXED_RELAXED_PREPARED_GRAMMAR_FORMAT,
        };
        let payload_sha256 = payload_digest(
            format,
            &compiler_abi,
            &self.binding,
            &grammar,
            &self.guidance,
        )?;
        Ok(DeploymentGrammarArtifact {
            format: format.to_string(),
            compiler_abi,
            binding: self.binding.clone(),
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
            MIXED_PREPARED_GRAMMAR_FORMAT => PreparedGrammarSemantics::Exact,
            MIXED_RELAXED_PREPARED_GRAMMAR_FORMAT => PreparedGrammarSemantics::RelaxedMixedTokenV1,
            _ => anyhow::bail!("unsupported prepared grammar format"),
        };
        ensure!(
            artifact.compiler_abi == crate::compiler_abi(),
            "prepared grammar compiler ABI mismatch"
        );
        ensure!(
            &artifact.binding == expected_binding,
            "prepared grammar/tokenizer binding mismatch"
        );
        validate_digest_encoding(&artifact.payload_sha256)?;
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
            binding: artifact.binding,
            grammar,
            limits,
            guidance: artifact.guidance,
        })
    }

    pub fn import_deployment_json(raw: &[u8], expected_binding: &ArtifactBinding) -> Result<Self> {
        let value = parse_json_slice(raw)?;
        let artifact: DeploymentGrammarArtifact = serde_json::from_value(value)
            .context("invalid prepared grammar deployment envelope")?;
        Self::import_deployment_artifact(artifact, expected_binding)
    }
}

impl MixedTokenizerEnv {
    /// Create a matcher using only the mixed artifact and prepared grammar.
    /// No canonical native tokenizer or permutation is consulted.
    pub fn create_deployed_matcher(&self, prepared: PreparedMixedGrammar) -> Result<Matcher> {
        self.create_matcher(prepared)
    }

    /// Create a service-only constraint. Fast-forward/backtracking capabilities
    /// remain unavailable because deployed mixed tokenization is non-canonical.
    pub fn create_deployed_constraint(
        &self,
        prepared: PreparedMixedGrammar,
        capabilities: InferenceCapabilities,
    ) -> Result<Constraint> {
        self.create_constraint(prepared, capabilities)
    }
}
