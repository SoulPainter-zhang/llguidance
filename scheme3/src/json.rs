use std::{fmt, fs::File, io::Read, path::Path};

use anyhow::{ensure, Result};
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::Deserializer as _;
use serde_json::{Map, Number, Value};

use crate::{sha256::sha256_hex, MAX_JSON_BYTES};

struct StrictJson;

impl<'de> Visitor<'de> for StrictJson {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("strict JSON without duplicate object keys")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Value, E>
    where
        E: serde::de::Error,
    {
        Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_string()))
    }

    fn visit_string<E>(self, value: String) -> Result<Value, E> {
        Ok(Value::String(value))
    }

    fn visit_none<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::with_capacity(sequence.size_hint().unwrap_or(0));
        while let Some(value) = sequence.next_element_seed(StrictJson)? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    fn visit_map<A>(self, mut object: A) -> Result<Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut result = Map::new();
        while let Some(key) = object.next_key::<String>()? {
            let value = object.next_value_seed(StrictJson)?;
            if result.insert(key.clone(), value).is_some() {
                return Err(serde::de::Error::custom(format!(
                    "duplicate JSON object key: {key}"
                )));
            }
        }
        Ok(Value::Object(result))
    }
}

impl<'de> serde::de::DeserializeSeed<'de> for StrictJson {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

pub(crate) fn parse_json_slice(raw: &[u8]) -> Result<Value> {
    ensure!(
        raw.len() as u64 <= MAX_JSON_BYTES,
        "JSON artifact exceeds size limit"
    );
    let mut deserializer = serde_json::Deserializer::from_slice(raw);
    let value = deserializer.deserialize_any(StrictJson)?;
    deserializer.end()?;
    Ok(value)
}

pub(crate) fn read_json(path: &Path) -> Result<Value> {
    let file = File::open(path)?;
    let mut raw = Vec::new();
    file.take(MAX_JSON_BYTES + 1).read_to_end(&mut raw)?;
    parse_json_slice(&raw)
}

fn write_string(output: &mut Vec<u8>, value: &str) {
    output.push(b'"');
    for character in value.chars() {
        match character {
            '"' => output.extend_from_slice(b"\\\""),
            '\\' => output.extend_from_slice(b"\\\\"),
            '\u{08}' => output.extend_from_slice(b"\\b"),
            '\u{0c}' => output.extend_from_slice(b"\\f"),
            '\n' => output.extend_from_slice(b"\\n"),
            '\r' => output.extend_from_slice(b"\\r"),
            '\t' => output.extend_from_slice(b"\\t"),
            '\u{00}'..='\u{1f}' => {
                output.extend_from_slice(format!("\\u{:04x}", character as u32).as_bytes())
            }
            '\u{20}'..='\u{7e}' => output.push(character as u8),
            _ => {
                let mut codepoint = character as u32;
                if codepoint <= 0xffff {
                    output.extend_from_slice(format!("\\u{codepoint:04x}").as_bytes());
                } else {
                    codepoint -= 0x10000;
                    let high = 0xd800 + (codepoint >> 10);
                    let low = 0xdc00 + (codepoint & 0x3ff);
                    output.extend_from_slice(format!("\\u{high:04x}\\u{low:04x}").as_bytes());
                }
            }
        }
    }
    output.push(b'"');
}

fn write_canonical(output: &mut Vec<u8>, value: &Value) -> Result<()> {
    match value {
        Value::Null => output.extend_from_slice(b"null"),
        Value::Bool(value) => output.extend_from_slice(if *value { b"true" } else { b"false" }),
        Value::Number(number) => {
            ensure!(
                number.as_u64().is_some(),
                "artifact numbers must be nonnegative integers"
            );
            output.extend_from_slice(number.to_string().as_bytes());
        }
        Value::String(value) => write_string(output, value),
        Value::Array(values) => {
            output.push(b'[');
            for (idx, value) in values.iter().enumerate() {
                if idx != 0 {
                    output.push(b',');
                }
                write_canonical(output, value)?;
            }
            output.push(b']');
        }
        Value::Object(values) => {
            output.push(b'{');
            let mut keys: Vec<_> = values.keys().collect();
            keys.sort_unstable();
            for (idx, key) in keys.into_iter().enumerate() {
                if idx != 0 {
                    output.push(b',');
                }
                write_string(output, key);
                output.push(b':');
                write_canonical(output, &values[key])?;
            }
            output.push(b'}');
        }
    }
    Ok(())
}

pub(crate) fn canonical_json(value: &Value) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    write_canonical(&mut output, value)?;
    Ok(output)
}

pub(crate) fn canonical_digest(value: &Value) -> Result<String> {
    Ok(sha256_hex(&[&canonical_json(value)?]))
}

pub(crate) fn require_keys<'a>(
    value: &'a Value,
    keys: &[&str],
    label: &str,
) -> Result<&'a Map<String, Value>> {
    let object = value
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("{label} must be an object"))?;
    ensure!(
        object.len() == keys.len() && keys.iter().all(|key| object.contains_key(*key)),
        "unexpected fields in {label}"
    );
    Ok(object)
}

pub(crate) fn require_array<'a>(value: &'a Value, label: &str) -> Result<&'a [Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| anyhow::anyhow!("{label} must be an array"))
}

pub(crate) fn require_u32(value: &Value, label: &str, upper: u32) -> Result<u32> {
    let value = value
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("invalid {label}"))?;
    ensure!(value < upper as u64, "invalid {label}");
    Ok(value as u32)
}

pub(crate) fn require_digest(value: &Value, label: &str) -> Result<String> {
    let value = value
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("invalid {label}"))?;
    ensure!(
        value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
        "invalid {label}"
    );
    Ok(value.to_string())
}

#[cfg(test)]
mod tests {
    use super::{canonical_json, parse_json_slice};

    #[test]
    fn canonical_json_escapes_non_ascii_and_sorts_keys() {
        let value = parse_json_slice(r#"{"z":"é😀","a":"\n"}"#.as_bytes()).unwrap();
        assert_eq!(
            String::from_utf8(canonical_json(&value).unwrap()).unwrap(),
            r#"{"a":"\n","z":"\u00e9\ud83d\ude00"}"#
        );
    }

    #[test]
    fn duplicate_keys_are_rejected() {
        assert!(parse_json_slice(br#"{"a":1,"a":2}"#).is_err());
    }
}
