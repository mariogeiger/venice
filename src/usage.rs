//! What a request cost, and what the cache did.
//!
//! Money is a whole number of picodollars. Every price is one per token, so a
//! computed cost is exact, and the cost Venice reports as a decimal fraction of
//! a dollar rounds to the same integer.

use serde::{Deserialize, Deserializer};

/// Token counts for one request.
///
/// The cached counts are parts of the prompt's, checked when decoded, so what
/// is left of it is never negative.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    input: u64,
    cache_read: u64,
    cache_write: u64,
    output: u64,
    reasoning: Option<u64>,
}

impl Usage {
    /// Prompt tokens, cached ones included. What the model's maker adds to the
    /// prompt is not counted.
    pub const fn input(&self) -> u64 {
        self.input
    }

    /// Prompt tokens read from the cache.
    pub const fn cache_read(&self) -> u64 {
        self.cache_read
    }

    /// Prompt tokens written to the cache, where the model reports them. Aion
    /// does not, and bills them as the rest of the prompt.
    pub const fn cache_write(&self) -> u64 {
        self.cache_write
    }

    /// Prompt tokens not read from the cache.
    pub const fn uncached_input(&self) -> u64 {
        self.input - self.cache_read
    }

    /// Generated tokens, reasoning included.
    pub const fn output(&self) -> u64 {
        self.output
    }

    /// How many of them were reasoning, where the model reports it. Aion does
    /// not.
    pub const fn reasoning(&self) -> Option<u64> {
        self.reasoning
    }
}

impl<'de> Deserialize<'de> for Usage {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            prompt_tokens: u64,
            completion_tokens: u64,
            prompt_tokens_details: Option<Prompt>,
            completion_tokens_details: Option<Completion>,
        }
        #[derive(Default, Deserialize)]
        struct Prompt {
            cached_tokens: Option<u64>,
            cache_creation_input_tokens: Option<u64>,
        }
        #[derive(Deserialize)]
        struct Completion {
            reasoning_tokens: Option<u64>,
        }
        let wire = Wire::deserialize(d)?;
        let prompt = wire.prompt_tokens_details.unwrap_or_default();
        let cache_read = prompt.cached_tokens.unwrap_or(0);
        let cache_write = prompt.cache_creation_input_tokens.unwrap_or(0);
        if cache_read.checked_add(cache_write).is_none_or(|cached| cached > wire.prompt_tokens) {
            return Err(serde::de::Error::custom("more cached tokens than the prompt holds"));
        }
        Ok(Self {
            input: wire.prompt_tokens,
            cache_read,
            cache_write,
            output: wire.completion_tokens,
            reasoning: wire.completion_tokens_details.and_then(|details| details.reasoning_tokens),
        })
    }
}

/// What Venice charged for one request, split by the balance it came from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cost {
    /// Taken in dollars, in picodollars.
    pub picodollars: u64,
    /// Taken in Diem, in millionths of a millionth of one.
    pub picodiem: u64,
}

/// Reads an amount written as a decimal fraction. A double holds 15 digits, so
/// the rounding is exact below a thousand dollars.
fn pico<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let amount = f64::deserialize(d)?;
    if (0.0..1e6).contains(&amount) {
        Ok((amount * 1e12).round() as u64)
    } else {
        Err(serde::de::Error::custom(format!("{amount} is not an amount a request can cost")))
    }
}

impl<'de> Deserialize<'de> for Cost {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(deserialize_with = "pico")]
            usd: u64,
            #[serde(deserialize_with = "pico")]
            diem: u64,
        }
        Wire::deserialize(d).map(|wire| Self { picodollars: wire.usd, picodiem: wire.diem })
    }
}
