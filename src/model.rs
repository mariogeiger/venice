//! The models, and the parameters that act on them.
//!
//! Venice serves many makers' models behind one request shape, and answers 200
//! to parameters the model behind it never sees. So a parameter is a field here
//! only once it was measured to change what the model does. Models that obey the
//! same parameters share one type and differ by a value.

use std::num::NonZeroU32;

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

use crate::tools::Choice;
use crate::usage::Usage;
use crate::values::{SearchProvider, SearchTrigger};

mod aion;
mod deep_seek;

pub use aion::{Aion, AionModel};
pub use deep_seek::{DeepSeek, DeepSeekModel, Reply};

/// Whichever model answers, with the parameters that act on it.
#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    /// One of Aion's.
    Aion(Aion),
    /// One of DeepSeek's.
    DeepSeek(DeepSeek),
}

impl From<Aion> for Model {
    fn from(model: Aion) -> Self {
        Self::Aion(model)
    }
}

impl From<AionModel> for Model {
    fn from(model: AionModel) -> Self {
        Self::Aion(model.into())
    }
}

impl From<DeepSeek> for Model {
    fn from(model: DeepSeek) -> Self {
        Self::DeepSeek(model)
    }
}

impl From<DeepSeekModel> for Model {
    fn from(model: DeepSeekModel) -> Self {
        Self::DeepSeek(model.into())
    }
}

impl Model {
    pub(crate) fn parameters(&self) -> Parameters<'_> {
        match self {
            Model::Aion(model) => model.parameters(),
            Model::DeepSeek(model) => model.parameters(),
        }
    }
}

/// A model in the one shape Venice gives them all. Each type fills in what acts
/// on its models, and what it leaves out is not sent.
pub(crate) struct Parameters<'a> {
    pub(crate) id: &'static str,
    /// The most images one message may show it; none when it does not see.
    pub(crate) images_per_message: usize,
    /// Whether it reads the reasoning of a message in which it called functions.
    pub(crate) reads_reasoning: bool,
    pub(crate) tool_choice: Choice<'a>,
    pub(crate) parallel_tool_calls: Option<bool>,
    pub(crate) temperature: Option<Temperature>,
    pub(crate) max_completion_tokens: Option<NonZeroU32>,
    pub(crate) reasoning_effort: Option<&'static str>,
    pub(crate) answer_schema: Option<&'a Map<String, Value>>,
    pub(crate) web_search: Option<&'a WebSearch>,
}

/// What each kind of token costs, in picodollars.
///
/// A picodollar per token is a microdollar per million tokens, so every price
/// Venice lists is a whole number and so is every sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prices {
    /// One prompt token read afresh.
    pub uncached_input: u64,
    /// One prompt token read from the cache.
    pub cache_read: u64,
    /// One generated token, reasoning included.
    pub output: u64,
}

impl Prices {
    /// What `usage` costs, in picodollars, web search excluded.
    pub const fn picodollars(&self, usage: &Usage) -> u64 {
        usage.uncached_input() * self.uncached_input
            + usage.cache_read() * self.cache_read
            + usage.output() * self.output
    }
}

/// A sampling temperature within what Venice accepts, 0 to 2.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Temperature(f64);

/// A temperature outside 0 to 2, which Venice answers with a 400.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemperatureOutOfRange(pub f64);

impl std::fmt::Display for TemperatureOutOfRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "temperature {} is outside 0..=2", self.0)
    }
}

impl std::error::Error for TemperatureOutOfRange {}

impl Temperature {
    /// A temperature, refused outside 0 to 2.
    pub fn new(value: f64) -> Result<Self, TemperatureOutOfRange> {
        if (0.0..=2.0).contains(&value) { Ok(Self(value)) } else { Err(TemperatureOutOfRange(value)) }
    }

    /// The number.
    pub const fn get(self) -> f64 {
        self.0
    }
}

impl Serialize for Temperature {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(self.0)
    }
}

/// A web search Venice runs before the model answers.
///
/// What it finds joins the prompt, and is billed as input on top of
/// [`Self::PICODOLLARS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebSearch {
    /// When it runs.
    pub trigger: SearchTrigger,
    /// Who searches. Unset, Venice uses Exa and falls back to Brave.
    pub provider: Option<SearchProvider>,
    /// Whether the model marks its sources in the text, as `^1,2^`.
    pub cite: bool,
    /// Whether a streamed answer ends with its sources, which a buffered one
    /// always carries.
    pub sources_in_stream: bool,
}

impl WebSearch {
    /// What a request that searched costs beyond its tokens (measured
    /// 2026-12-24 on three requests).
    pub const PICODOLLARS: u64 = 10_000_000_000;

    /// A search with Venice's documented defaults for the rest: its choice of
    /// provider, no marks in the text, no sources in a stream.
    pub const fn new(trigger: SearchTrigger) -> Self {
        Self { trigger, provider: None, cite: false, sources_in_stream: false }
    }

    pub(crate) fn write<M: SerializeMap>(search: Option<&Self>, map: &mut M) -> Result<(), M::Error> {
        let Some(search) = search else { return map.serialize_entry("enable_web_search", "off") };
        map.serialize_entry("enable_web_search", &search.trigger)?;
        if let Some(provider) = search.provider {
            map.serialize_entry("web_search_provider", &provider)?;
        }
        map.serialize_entry("enable_web_citations", &search.cite)?;
        map.serialize_entry("include_search_results_in_stream", &search.sources_in_stream)
    }
}
