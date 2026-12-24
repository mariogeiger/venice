//! A stream becomes a finished turn, or does not.
//!
//! [`Settling`] accumulates events and cannot yield a turn; [`Turn`] is finished
//! and cannot take more events; [`Settling::settle`] is the only bridge. It fails
//! on a stream that never said why the model stopped or what it took, so an
//! answer cut halfway is not readable as an answer, nor one of unknown cost as
//! a free one.

use crate::error::ApiError;
use crate::message::{FunctionCall, ModelMessage};
use crate::stream::{Chunk, FrameError, StreamEvent, data_payload};
use crate::turn::Turn;

/// Why a stream did not become a turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettleError {
    /// A frame contradicts the schema.
    Frame(FrameError),
    /// The API failed the request.
    Api(ApiError),
    /// This call never got its id or its function's name.
    UnnamedCall(u32),
    /// The stream ended before the finish reason or the usage.
    Truncated,
}

impl std::fmt::Display for SettleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SettleError::Frame(e) => e.fmt(f),
            SettleError::Api(e) => write!(f, "the request failed: {e}"),
            SettleError::UnnamedCall(index) => write!(f, "function call {index} has no id or no name"),
            SettleError::Truncated => f.write_str("the stream ended before its finish reason and usage"),
        }
    }
}

impl std::error::Error for SettleError {}

/// A stream being accumulated: the sum of its chunks so far.
#[derive(Debug, Default)]
pub struct Settling(Chunk);

impl Settling {
    /// An empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// The answer as far as it has come, for showing in flight.
    pub fn content_so_far(&self) -> &str {
        &self.0.content
    }

    /// The reasoning as far as it has come.
    pub fn reasoning_so_far(&self) -> &str {
        &self.0.reasoning
    }

    /// Consume one line of the body; lines other than `data:` are ignored.
    pub fn consume_line(&mut self, line: &str) -> Result<(), SettleError> {
        match data_payload(line) {
            Some(payload) => self.consume(StreamEvent::decode(payload).map_err(SettleError::Frame)?),
            None => Ok(()),
        }
    }

    /// Consume one decoded event.
    pub fn consume(&mut self, event: StreamEvent) -> Result<(), SettleError> {
        match event {
            StreamEvent::Chunk(chunk) => self.0.append(chunk),
            StreamEvent::Error(error) => return Err(SettleError::Api(error)),
            StreamEvent::Done => {}
        }
        Ok(())
    }

    /// The finished turn, or why there is none.
    pub fn settle(self) -> Result<Turn, SettleError> {
        let Chunk { model, content, reasoning, mut calls, finish, usage, cost, sources } = self.0;
        let (Some(model), Some(finish), Some(usage)) = (model, finish, usage) else {
            return Err(SettleError::Truncated);
        };
        calls.sort_by_key(|call| call.index);
        let calls = calls.into_iter().map(|call| match (call.id, call.name) {
            (Some(id), Some(name)) => Ok(FunctionCall { id, name, arguments: call.arguments }),
            _ => Err(SettleError::UnnamedCall(call.index)),
        });
        let message = ModelMessage { content, reasoning, calls: calls.collect::<Result<_, _>>()? };
        Ok(Turn { message, finish, usage, cost, model, sources })
    }
}
