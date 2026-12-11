use std::sync::OnceLock;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use llguidance_scheme3::MixedArtifact;
use serde_json::Value;

const ROOT: &str = "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/t03/e2e";
static P4: OnceLock<MixedArtifact> = OnceLock::new();
static P6: OnceLock<MixedArtifact> = OnceLock::new();
static VECTORS: OnceLock<Value> = OnceLock::new();

fn artifact(profile: &str) -> &'static MixedArtifact {
    let slot = match profile {
        "P4" => &P4,
        "P6" => &P6,
        _ => panic!("unknown profile"),
    };
    slot.get_or_init(|| {
        MixedArtifact::from_path(format!(
            "{ROOT}/{profile}/service/tokenizer/mixed_tokenizer.json"
        ))
        .unwrap()
    })
}

fn vectors() -> &'static Value {
    VECTORS.get_or_init(|| serde_json::from_slice(include_bytes!("bpe_vectors.json")).unwrap())
}

fn bytes(value: &Value) -> Vec<u8> {
    BASE64.decode(value.as_str().unwrap()).unwrap()
}

fn assert_ids(actual: &[u32], expected: &Value, context: &str) {
    let expected = expected.as_array().unwrap();
    assert_eq!(actual.len(), expected.len(), "{context} length");
    for (idx, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual as u64,
            expected.as_u64().unwrap(),
            "{context} index {idx}"
        );
    }
}

fn assert_profile_vectors(profile: &str, artifact: &MixedArtifact) {
    let vectors = &vectors()["profiles"][profile];
    assert_eq!(
        artifact.binding().artifact_sha256,
        vectors["artifact_sha256"].as_str().unwrap()
    );
    let single_bytes = vectors["single_bytes"].as_array().unwrap();
    let single_ids = vectors["single_ids"].as_array().unwrap();
    assert_eq!(single_bytes.len(), 256);
    assert_eq!(single_ids.len(), 256);
    for byte in 0..256 {
        let input = bytes(&single_bytes[byte]);
        assert_eq!(input, [byte as u8]);
        let actual = artifact.encode_segment(&input);
        assert_eq!(actual, [single_ids[byte].as_u64().unwrap() as u32]);
    }

    let counts = vectors["pair_counts"].as_array().unwrap();
    let flat_ids = vectors["pair_ids"].as_array().unwrap();
    assert_eq!(counts.len(), 65_536);
    let mut cursor = 0;
    for left in 0..256 {
        for right in 0..256 {
            let pair = [left as u8, right as u8];
            let actual = artifact.encode_segment(&pair);
            let index = left * 256 + right;
            let count = counts[index].as_u64().unwrap() as usize;
            assert_eq!(actual.len(), count, "{profile} pair {pair:?} length");
            for (offset, (&actual, expected)) in actual
                .iter()
                .zip(&flat_ids[cursor..cursor + count])
                .enumerate()
            {
                assert_eq!(
                    actual as u64,
                    expected.as_u64().unwrap(),
                    "{profile} pair {pair:?} result {offset}"
                );
            }
            cursor += count;

            let split = artifact.encode_segments(&[&pair[..1], &pair[1..]]);
            assert_eq!(
                split,
                [
                    single_ids[left].as_u64().unwrap() as u32,
                    single_ids[right].as_u64().unwrap() as u32
                ],
                "{profile} segment boundary {pair:?}"
            );
        }
    }
    assert_eq!(cursor, flat_ids.len());

    for (idx, case) in vectors["random_cases"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let actual = artifact.encode_segment(&bytes(&case["bytes"]));
        assert_ids(
            &actual,
            &case["ids"],
            &format!("{profile} random case {idx}"),
        );
    }
    for case in vectors["added_cases"].as_array().unwrap() {
        let id = case["id"].as_u64().unwrap() as u32;
        let actual = artifact.encode_segment(&bytes(&case["bytes"]));
        assert_ids(&actual, &case["ids"], &format!("{profile} added ID {id}"));
        assert!(!actual.contains(&id));
    }
}

#[test]
fn python_runtime_exhaustive_byte_and_pair_vectors_match() {
    for profile in ["P4", "P6"] {
        assert_profile_vectors(profile, artifact(profile));
    }
}

#[test]
#[ignore = "requires generated P7-P10 artifacts and SCHEME3_EXTRA_ARTIFACTS"]
fn generated_p7_p10_python_runtime_vectors_match() {
    let root = std::env::var("SCHEME3_EXTRA_ARTIFACTS")
        .expect("set SCHEME3_EXTRA_ARTIFACTS after generating P7-P10 artifacts");
    for profile in ["P7", "P8", "P9", "P10"] {
        let artifact = MixedArtifact::from_path(format!(
            "{root}/{profile}/trusted-bundle/runtime/mixed_tokenizer.json"
        ))
        .unwrap();
        assert_profile_vectors(profile, &artifact);
    }
}
