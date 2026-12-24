//! Aion's models, and the few parameters that act on them.

use super::{Parameters, Prices, Temperature, WebSearch};
use crate::tools::{Choice, ToolChoice};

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
/// let _ = Aion { max_completion_tokens: std::num::NonZeroU32::new(20), ..Aion::new(AionModel::Aion3_5) };
/// ```
///
/// `logprobs` are refused with a 400, so they do not exist here. So are images,
/// and a [`Request`](crate::request::Request) refuses to send Aion any.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aion {
    /// Which one answers.
    pub model: AionModel,
    /// The sampling temperature. Venice documents no default. At 2 the model
    /// writes noise without end: no reply had finished when it was cut, after 18
    /// seconds or more, 15 times out of 15.
    pub temperature: Option<Temperature>,
    /// Whether it is offered the functions. Sent when there are any.
    pub tool_choice: ToolChoice,
    /// The web search before the answer, if any.
    pub web_search: Option<WebSearch>,
}

impl Aion {
    /// The model with nothing chosen: its own temperature, the functions offered,
    /// no web search.
    pub const fn new(model: AionModel) -> Self {
        Self { model, temperature: None, tool_choice: ToolChoice::Auto, web_search: None }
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

    pub(super) fn parameters(&self) -> Parameters<'_> {
        Parameters {
            id: self.model.id(),
            images_per_message: 0,
            reads_reasoning: false,
            tool_choice: match self.tool_choice {
                ToolChoice::Auto => Choice::Auto,
                ToolChoice::None => Choice::None,
            },
            parallel_tool_calls: None,
            temperature: self.temperature,
            max_completion_tokens: None,
            reasoning_effort: None,
            answer_schema: None,
            web_search: self.web_search.as_ref(),
        }
    }
}

impl From<AionModel> for Aion {
    fn from(model: AionModel) -> Self {
        Self::new(model)
    }
}
