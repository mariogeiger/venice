//! DeepSeek's models, and the parameters that act on them.

use std::num::NonZeroU32;

use serde_json::{Map, Value};

use super::{Parameters, Prices, Temperature, WebSearch};
use crate::tools::Choice;

/// A DeepSeek model Venice serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeepSeekModel {
    /// DeepSeek V4.1 Flash, with its refusals removed. With a cache key it read a
    /// prefix of 2,300 to 57,000 tokens back 46 times out of 49 (measured
    /// 2026-12-24).
    V4_1FlashUncensored,
    /// DeepSeek V4.1 Flash of 12-14, with its refusals removed. Its cache is less
    /// sure: it read the same prefixes back 27 times out of 49, most often the long
    /// ones, 10 times out of 10 at 57,000 tokens (measured 2026-12-24).
    V4_1Flash1214Unrestricted,
}

impl DeepSeekModel {
    /// Every model.
    pub const ALL: &'static [DeepSeekModel] =
        &[DeepSeekModel::V4_1FlashUncensored, DeepSeekModel::V4_1Flash1214Unrestricted];

    /// The id sent as `model`.
    pub const fn id(self) -> &'static str {
        match self {
            DeepSeekModel::V4_1FlashUncensored => "deepseek-v4-1-flash-uncensored",
            DeepSeekModel::V4_1Flash1214Unrestricted => "deepseek-v4-1-flash-1214-unrestricted",
        }
    }

    /// The tokens a prompt and its answer share.
    pub const fn context_window(self) -> u32 {
        match self {
            DeepSeekModel::V4_1FlashUncensored | DeepSeekModel::V4_1Flash1214Unrestricted => 1_000_000,
        }
    }

    /// What Venice charges, as its catalogue listed it on 2026-12-24.
    pub const fn prices(self) -> Prices {
        match self {
            DeepSeekModel::V4_1FlashUncensored => {
                Prices { uncached_input: 165_000, cache_read: 4_125, output: 660_000 }
            }
            DeepSeekModel::V4_1Flash1214Unrestricted => {
                Prices { uncached_input: 75_000, cache_read: 3_750, output: 300_000 }
            }
        }
    }
}

/// What the model may say next.
///
/// It is one choice, for a schema and the functions exclude each other: given
/// both, the models called a function 9 times out of 9, even to answer 2 + 2. Each
/// count here was measured on 2026-12-24, over both models.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Reply {
    /// An answer, or calls to the functions it is offered, at times for nothing: 3
    /// times out of 8 to answer 2 + 2.
    #[default]
    Free,
    /// An answer. The model does not see the functions; asked for what only one of
    /// them knows, it called none, 10 times out of 10.
    Answer,
    /// An answer in JSON that this schema holds, 13 times out of 13. The model sees
    /// neither the functions nor the schema, for the prompt counts as many tokens
    /// without it: say in words what to answer.
    Json(Map<String, Value>),
    /// A call to some function, whatever the question: 17 times out of 18. The other
    /// was written in the text, where a
    /// [`WrittenCallReader`](crate::written_calls::WrittenCallReader) finds it.
    Call,
    /// A call to this function, whatever the question: 15 times out of 16. So here
    /// too, look whether the turn holds one.
    CallTo(String),
}

/// A DeepSeek model and the parameters that act on it.
///
/// Each was measured on 2026-12-24, over both models. So were these, missing on
/// purpose:
///
/// | parameter | what came back |
/// | --- | --- |
/// | `stop` | it cuts the reasoning too: no answer at all, 7 times out of 8 |
/// | `reasoning_effort`, `low` against `high` | no measurable difference in length, over 22 replies |
/// | `reasoning_effort: max` | from 214 to 1,059 tokens where `high` took from 141 to 485: too few to tell |
///
/// ```compile_fail
/// use venice::model::{DeepSeek, DeepSeekModel};
/// let _ = DeepSeek { stop: vec!["END".into()], ..DeepSeek::new(DeepSeekModel::V4_1Flash1214Unrestricted) };
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeek {
    /// Which one answers.
    pub model: DeepSeekModel,
    /// Whether it reasons before it answers. Without, it wrote no reasoning 18
    /// times out of 18.
    pub reasoning: bool,
    /// The most tokens it generates, reasoning included: a cap the reasoning
    /// reaches leaves no answer. Venice takes a cap of 0 for none.
    pub max_completion_tokens: Option<NonZeroU32>,
    /// The sampling temperature. At 0 it may still answer otherwise: 5 answers out of
    /// 7 differed. At 2 it often writes noise up to its cap.
    pub temperature: Option<Temperature>,
    /// What it may say.
    pub reply: Reply,
    /// Whether one message may hold several calls. Sent when there are functions.
    pub parallel_tool_calls: bool,
    /// The web search before the answer, if any.
    pub web_search: Option<WebSearch>,
}

impl DeepSeek {
    /// The most images one message may show. Venice answers an eleventh with a 400,
    /// and 24 spread over several messages were all seen (measured 2026-12-24).
    pub const IMAGES_PER_MESSAGE: usize = 10;

    /// The model with nothing chosen: it reasons, without a cap, at its own
    /// temperature, and calls the functions it wants.
    pub const fn new(model: DeepSeekModel) -> Self {
        Self {
            model,
            reasoning: true,
            max_completion_tokens: None,
            temperature: None,
            reply: Reply::Free,
            parallel_tool_calls: true,
            web_search: None,
        }
    }

    pub(super) fn parameters(&self) -> Parameters<'_> {
        Parameters {
            id: self.model.id(),
            images_per_message: Self::IMAGES_PER_MESSAGE,
            reads_reasoning: true,
            tool_choice: match &self.reply {
                Reply::Free => Choice::Auto,
                Reply::Answer | Reply::Json(_) => Choice::None,
                Reply::Call => Choice::Required,
                Reply::CallTo(name) => Choice::Function(name),
            },
            parallel_tool_calls: (!self.parallel_tool_calls).then_some(false),
            temperature: self.temperature,
            max_completion_tokens: self.max_completion_tokens,
            reasoning_effort: (!self.reasoning).then_some("none"),
            answer_schema: match &self.reply {
                Reply::Json(schema) => Some(schema),
                _ => None,
            },
            web_search: self.web_search.as_ref(),
        }
    }
}

impl From<DeepSeekModel> for DeepSeek {
    fn from(model: DeepSeekModel) -> Self {
        Self::new(model)
    }
}
