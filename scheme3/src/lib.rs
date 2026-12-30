//! Centralized byte-conjugation support and differential verification.

pub mod artifact;
mod canonicalizer;
mod deployment;
mod json;

/// Maximum accepted size of artifact and prepared-grammar JSON documents.
pub const MAX_JSON_BYTES: u64 = 64 * 1024 * 1024;
mod sha256;

pub use artifact::{
    canonical_payload_digest, load_trusted_permutation, permutation_commitment, ArtifactBinding,
    MixedArtifact, MixedTokenizerEnv, PreparedMixedGrammar, Scheme3TerminalPolicy,
};
pub use canonicalizer::{CanonicalTokenization, MixedCanonicalizer, MIXED_CANONICALIZER_FORMAT};
pub use deployment::{
    DeploymentGrammarArtifact, MIXED_PREPARED_GRAMMAR_FORMAT, MIXED_RELAXED_PREPARED_GRAMMAR_FORMAT,
};
pub use llguidance::scheme3::*;

/// Compiler identity required by serialized prepared-grammar artifacts.
///
/// Any semantic wire change must bump the relevant crate version or wire format.
pub fn compiler_abi() -> String {
    format!(
        "scheme3@{} {} {} {}",
        env!("CARGO_PKG_VERSION"),
        llguidance::VERSION,
        llguidance::derivre::VERSION,
        "guidance-native-slicer-captures-v5-bounded-plain",
    )
}
