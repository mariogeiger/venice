//! A finished model turn: what both the stream and the buffered body become.

use serde::Deserialize;

use crate::message::ModelMessage;
use crate::usage::{Cost, Usage};
use crate::values::FinishReason;

/// A page a web search found.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Source {
    /// Its title.
    pub title: String,
    /// Its address.
    pub url: String,
    /// What the model read of it.
    #[serde(default)]
    pub content: Option<String>,
    /// When it was published, verbatim; empty when unknown.
    #[serde(default)]
    pub date: Option<String>,
}

/// What Venice says it did around the model.
#[derive(Default, Deserialize)]
pub(crate) struct VeniceReport {
    #[serde(default)]
    pub(crate) web_search_citations: Vec<Source>,
}

/// The model's side of one request.
///
/// Only [`crate::settle::Settling::settle`] and [`Turn::from_body`] make one,
/// and both refuse an answer without its end and its usage, so a `Turn` is
/// never half an answer.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Turn {
    /// What the model said, ready for
    /// [`crate::conversation::Conversation::push_model`]. It may be empty.
    pub message: ModelMessage,
    /// Why it stopped.
    pub finish: FinishReason,
    /// The tokens it took.
    pub usage: Usage,
    /// What Venice charged, when it says.
    pub cost: Option<Cost>,
    /// The id of the model that answered. A retired model's replacement answers
    /// in its place.
    pub model: String,
    /// What a web search found, in the order the text cites them, from 1.
    pub sources: Vec<Source>,
}

/// Why a body did not become a turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BodyError {
    /// It is not a completion.
    Malformed(String),
    /// It holds this many choices where one was asked for.
    Choices(usize),
}

impl std::fmt::Display for BodyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BodyError::Malformed(e) => write!(f, "not a completion: {e}"),
            BodyError::Choices(n) => write!(f, "{n} choices where one was asked for"),
        }
    }
}

impl std::error::Error for BodyError {}

impl Turn {
    /// Decode the body of a successful request that was not streamed.
    pub fn from_body(body: &str) -> Result<Self, BodyError> {
        #[derive(Deserialize)]
        struct Wire {
            model: String,
            #[serde(default)]
            choices: Vec<Choice>,
            usage: Usage,
            cost: Option<Cost>,
            #[serde(default)]
            venice_parameters: VeniceReport,
        }
        #[derive(Deserialize)]
        struct Choice {
            finish_reason: FinishReason,
            message: ModelMessage,
        }
        let wire: Wire = serde_json::from_str(body).map_err(|e| BodyError::Malformed(e.to_string()))?;
        let [choice]: [Choice; 1] = wire.choices.try_into().map_err(|all: Vec<_>| BodyError::Choices(all.len()))?;
        Ok(Self {
            message: choice.message,
            finish: choice.finish_reason,
            usage: wire.usage,
            cost: wire.cost,
            model: wire.model,
            sources: wire.venice_parameters.web_search_citations,
        })
    }
}
