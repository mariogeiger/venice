//! Venice chat completions bindings: the typed wire in both directions.
//!
//! * [`model`] — the models, and the parameters that act on them.
//! * [`tools`] — function declarations, and whether they are offered.
//! * [`message`] — what each side of a conversation says.
//! * [`conversation`] — cache-safe, append-only conversation state.
//! * [`request`] — per-call parameters and the request body.
//! * [`stream`] — one streamed frame becomes one typed event.
//! * [`settle`] — a stream becomes a finished turn, or does not.
//! * [`turn`] — the finished turn, streamed or buffered.
//! * [`written_calls`] — the calls a model wrote in its text, for who wants them.
//! * [`usage`] — what a request cost, and what the cache did.
//! * [`error`] — an error the API reports.
//! * [`values`] — the enums that mirror API vocabularies, re-exported at the root.
#![doc = ""]
#![doc = include_str!("../README.md")]
#![deny(missing_docs)]

pub mod conversation;
pub mod error;
pub mod message;
pub mod model;
pub mod request;
pub mod settle;
pub mod stream;
pub mod tools;
pub mod turn;
pub mod usage;
pub mod values;
pub mod written_calls;

pub use values::*;

/// The API's origin.
pub const API_BASE: &str = "https://api.venice.ai";
/// Path of the endpoint that completes a chat.
pub const CHAT_COMPLETIONS_PATH: &str = "/api/v1/chat/completions";
/// Name of the header that carries `Bearer <key>`.
pub const HEADER_AUTHORIZATION: &str = "authorization";
/// Name of the header that says what to do with a top-level parameter Venice
/// does not know. Without it Venice drops the parameter and answers 200.
pub const HEADER_UNKNOWN_PARAMETERS: &str = "x-venice-unknown-parameters";
/// The value of [`HEADER_UNKNOWN_PARAMETERS`] that answers a 400 instead. It
/// does not reach inside `venice_parameters`, nor report a known parameter the
/// model ignores (measured 2026-12-24).
pub const REJECT_UNKNOWN_PARAMETERS: &str = "reject";
