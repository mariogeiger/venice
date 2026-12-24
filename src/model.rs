//! The models, and the parameters that act on them.
//!
//! Venice serves many makers' models behind one request shape, and answers 200
//! to parameters the model behind it never sees. So a parameter is a field here
//! only once it was measured to change what the model does. Models that obey the
//! same parameters share one type and differ by a value.

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

use crate::usage::Usage;
use crate::values::{SearchProvider, SearchTrigger};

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

/// An Aion model Venice serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AionModel {
    /// Aion 3.5.
    Aion3_5,
    /// Aion 3.5 Mini.
    Aion3_5Mini,
}

impl AionModel {
    /// Every model, the largest first.
    pub const ALL: &'static [AionModel] = &[AionModel::Aion3_5, AionModel::Aion3_5Mini];

    /// The id sent as `model`.
    pub const fn id(self) -> &'static str {
        match self {
            AionModel::Aion3_5 => "aion-labs-aion-3-5",
            AionModel::Aion3_5Mini => "aion-labs-aion-3-5-mini",
        }
    }

    /// The tokens a prompt and its answer share.
    pub const fn context_window(self) -> u32 {
        match self {
            AionModel::Aion3_5 | AionModel::Aion3_5Mini => 262_144,
        }
    }

    /// What Venice charges, as its catalogue listed it on 2026-12-24.
    pub const fn prices(self) -> Prices {
        match self {
            AionModel::Aion3_5 => Prices { uncached_input: 1_875_000, cache_read: 468_750, output: 3_750_000 },
            AionModel::Aion3_5Mini => Prices { uncached_input: 437_500, cache_read: 112_500, output: 875_000 },
        }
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

/// An Aion model and the parameters that act on it.
///
/// The rest of Venice's reference is missing on purpose. On 2026-12-24 Venice
/// answered 200 to each of these and the model did as it pleased. Both models
/// were asked, save where one is named:
///
/// | parameter | what came back |
/// | --- | --- |
/// | `max_completion_tokens: 20` | 259 to 1,744 tokens, 6 times out of 6 |
/// | `stop` | generation went past the sequence 8 times out of 11 |
/// | `response_format`, a strict schema | prose, 6 times out of 6 |
/// | `tool_choice` naming a function | no call, 4 times out of 4 |
/// | `parallel_tool_calls: false` | two calls at once, 3 times out of 4 |
/// | `reasoning_effort`, `low` against `high` | no measurable difference in length, over 32 replies of Mini |
/// | `reasoning_effort: none`, `disable_thinking`, `strip_thinking_response` | reasoning hidden and still billed |
/// | `top_k`, `top_p`, `min_p` | no effect on a temperature of 2, 9 times out of 9 |
/// | `n: 2` | one choice, from Aion 3.5 |
///
/// **So nothing bounds what a request costs.** A caller that needs a bound must
/// stream and hang up:
///
/// ```compile_fail
/// use venice::model::{Aion, AionModel};
/// let _ = Aion { max_completion_tokens: Some(20), ..Aion::new(AionModel::Aion3_5) };
/// ```
///
/// Images and `logprobs` are refused with a 400, so neither exists here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aion {
    /// Which one answers.
    pub model: AionModel,
    /// The sampling temperature. Venice documents no default. At 2 the model
    /// writes noise without end: no reply had finished when it was cut, after 18
    /// seconds or more, 15 times out of 15.
    pub temperature: Option<Temperature>,
    /// The web search before the answer, if any.
    pub web_search: Option<WebSearch>,
}

impl Aion {
    /// The model with nothing chosen: its own temperature, no web search.
    pub const fn new(model: AionModel) -> Self {
        Self { model, temperature: None, web_search: None }
    }

    /// The same model at this temperature.
    pub const fn with_temperature(mut self, temperature: Temperature) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// The same model after a web search.
    pub const fn with_web_search(mut self, search: WebSearch) -> Self {
        self.web_search = Some(search);
        self
    }
}

impl From<AionModel> for Aion {
    fn from(model: AionModel) -> Self {
        Self::new(model)
    }
}
