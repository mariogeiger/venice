//! One streamed frame becomes one typed event.
//!
//! Each frame is a `data:` line holding a chunk of the completion: first the
//! reasoning, then the answer, then the calls: Aion's each whole in one frame,
//! DeepSeek's in pieces, of which a frame may hold several. The chunk that states
//! the finish reason is not the last. The sources of a web search follow it when
//! asked for, then the usage, then `[DONE]`.

use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::error::ApiError;
use crate::turn::{Source, VeniceReport};
use crate::usage::{Cost, Usage};
use crate::values::FinishReason;

/// The payload of a `data:` line, or `None` for any other line.
pub fn data_payload(line: &str) -> Option<&str> {
    line.strip_prefix("data:").map(str::trim)
}

/// The payload of the stream's closing sentinel.
pub const DONE: &str = "[DONE]";

/// A frame that contradicts the schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameError(pub String);

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "malformed frame: {}", self.0)
    }
}

impl std::error::Error for FrameError {}

/// How one function call grows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallDelta {
    /// Which call of the message.
    pub index: u32,
    /// Its id, when the frame carries it.
    pub id: Option<String>,
    /// Its function's name, when the frame carries it.
    pub name: Option<String>,
    /// More of its arguments.
    pub arguments: String,
}

/// One chunk of a completion; what a frame leaves out is empty.
///
/// Chunks compose: [`Chunk::append`] is associative and the default chunk
/// changes nothing, so a stream is the sum of its frames however they are cut.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Chunk {
    /// The id of the model that answers.
    pub model: Option<String>,
    /// More of the answer.
    pub content: String,
    /// More of the reasoning.
    pub reasoning: String,
    /// More of the calls.
    pub calls: Vec<CallDelta>,
    /// Why the model stopped, once it has.
    pub finish: Option<FinishReason>,
    /// The tokens it took, near the end.
    pub usage: Option<Usage>,
    /// What Venice charged, with the usage.
    pub cost: Option<Cost>,
    /// What a web search found.
    pub sources: Vec<Source>,
}

impl Chunk {
    /// Add the chunk that follows.
    pub fn append(&mut self, next: Chunk) {
        self.model = next.model.or(self.model.take());
        self.content.push_str(&next.content);
        self.reasoning.push_str(&next.reasoning);
        for more in next.calls {
            match self.calls.iter_mut().find(|call| call.index == more.index) {
                None => self.calls.push(more),
                Some(call) => {
                    call.id = more.id.or(call.id.take());
                    call.name = more.name.or(call.name.take());
                    call.arguments.push_str(&more.arguments);
                }
            }
        }
        self.finish = next.finish.or(self.finish.take());
        self.usage = next.usage.or(self.usage);
        self.cost = next.cost.or(self.cost);
        self.sources.extend(next.sources);
    }
}

/// One frame of a stream.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// The completion grows.
    Chunk(Chunk),
    /// The API failed the request after the stream began.
    Error(ApiError),
    /// The closing `[DONE]` sentinel.
    Done,
}

#[derive(Deserialize)]
struct Wire {
    error: Option<IgnoredAny>,
    model: Option<String>,
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<Usage>,
    cost: Option<Cost>,
    #[serde(default)]
    venice_parameters: VeniceReport,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
    finish_reason: Option<FinishReason>,
}

#[derive(Default, Deserialize)]
struct Delta {
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<Call>>,
}

#[derive(Deserialize)]
struct Call {
    index: u32,
    id: Option<String>,
    #[serde(default)]
    function: CallFunction,
}

#[derive(Default, Deserialize)]
struct CallFunction {
    name: Option<String>,
    arguments: Option<String>,
}

impl StreamEvent {
    /// Decode the payload of one `data:` line.
    pub fn decode(payload: &str) -> Result<Self, FrameError> {
        if payload == DONE {
            return Ok(StreamEvent::Done);
        }
        let malformed = |e: serde_json::Error| FrameError(e.to_string());
        let wire: Wire = serde_json::from_str(payload).map_err(malformed)?;
        if wire.error.is_some() {
            return serde_json::from_str(payload).map(StreamEvent::Error).map_err(malformed);
        }
        if wire.model.is_none() {
            return Err(FrameError("neither a chunk nor an error".into()));
        }
        if wire.choices.len() > 1 {
            return Err(FrameError(format!("{} choices where one was asked for", wire.choices.len())));
        }
        let (delta, finish) = wire
            .choices
            .into_iter()
            .next()
            .map_or_else(Default::default, |choice| (choice.delta, choice.finish_reason));
        let calls = delta.tool_calls.unwrap_or_default().into_iter().map(|call| CallDelta {
            index: call.index,
            id: call.id,
            name: call.function.name,
            arguments: call.function.arguments.unwrap_or_default(),
        });
        // Added to nothing, the pieces of one call in this frame become one.
        let mut chunk = Chunk::default();
        chunk.append(Chunk {
            model: wire.model,
            content: delta.content.unwrap_or_default(),
            reasoning: delta.reasoning_content.unwrap_or_default(),
            calls: calls.collect(),
            finish,
            usage: wire.usage,
            cost: wire.cost,
            sources: wire.venice_parameters.web_search_citations,
        });
        Ok(StreamEvent::Chunk(chunk))
    }
}
