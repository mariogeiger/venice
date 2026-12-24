//! Cache-safe, append-only conversation state.
//!
//! Venice caches by prefix: the tools, then the system prompt, then the
//! messages. A [`Conversation`] fixes the first two at construction and only
//! ever appends to the third. Nothing edits, removes or reorders history.
//!
//! It also holds the order Venice does not check. A call left unanswered, a
//! result no call asked for and an empty question are all answered with a 200;
//! to the empty question Aion replied with an article it made up (measured
//! 2026-12-24).

use std::collections::BTreeSet;

use crate::message::{FunctionCall, Message, ModelMessage, Part};
use crate::tools::Function;

/// What the model reads ahead of the conversation.
///
/// Venice puts its own system prompt first unless told not to. That prompt
/// counts about 1,500 tokens (measured 2026-12-24) and speaks for Venice, so
/// each conversation says whether it wants it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SystemPrompt {
    /// Venice's own.
    Venice,
    /// Venice's own, then this.
    VeniceThen(String),
    /// This alone.
    Only(String),
    /// Nothing.
    Absent,
}

impl SystemPrompt {
    /// Whether Venice adds its own.
    pub fn includes_venice(&self) -> bool {
        matches!(self, SystemPrompt::Venice | SystemPrompt::VeniceThen(_))
    }

    /// The caller's part.
    pub fn text(&self) -> Option<&str> {
        match self {
            SystemPrompt::VeniceThen(text) | SystemPrompt::Only(text) => Some(text),
            SystemPrompt::Venice | SystemPrompt::Absent => None,
        }
    }
}

/// A refused change to a conversation, returned before anything is appended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConversationError {
    /// Two functions declare the same name.
    DuplicateFunction(String),
    /// A message that says nothing, or a part of one.
    Empty,
    /// The model called functions that have no result yet; their ids.
    UnansweredCalls(Vec<String>),
    /// No pending call has this id.
    UnknownCall(String),
}

impl std::fmt::Display for ConversationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConversationError::DuplicateFunction(name) => write!(f, "function `{name}` is declared twice"),
            ConversationError::Empty => f.write_str("the message is empty"),
            ConversationError::UnansweredCalls(ids) => write!(f, "function calls without a result: {}", ids.join(", ")),
            ConversationError::UnknownCall(id) => write!(f, "no pending function call has id `{id}`"),
        }
    }
}

impl std::error::Error for ConversationError {}

/// System prompt, functions and history: the part of a request that stays put.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversation {
    system: SystemPrompt,
    functions: Vec<Function>,
    messages: Vec<Message>,
    pending: Vec<FunctionCall>,
}

fn spoken(text: String) -> Result<String, ConversationError> {
    if text.is_empty() { Err(ConversationError::Empty) } else { Ok(text) }
}

impl Conversation {
    /// A conversation with its system prompt and its functions, both fixed for
    /// its lifetime.
    pub fn new(system: SystemPrompt, functions: Vec<Function>) -> Result<Self, ConversationError> {
        if system.text() == Some("") {
            return Err(ConversationError::Empty);
        }
        let mut names = BTreeSet::new();
        if let Some(twice) = functions.iter().find(|function| !names.insert(&function.name)) {
            return Err(ConversationError::DuplicateFunction(twice.name.clone()));
        }
        Ok(Self { system, functions, messages: Vec::new(), pending: Vec::new() })
    }

    /// The system prompt.
    pub fn system(&self) -> &SystemPrompt {
        &self.system
    }

    /// The declared functions, in declaration order.
    pub fn functions(&self) -> &[Function] {
        &self.functions
    }

    /// The history, oldest first.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// The model's calls that still need a result, in call order.
    pub fn pending_calls(&self) -> &[FunctionCall] {
        &self.pending
    }

    /// Whether the next message belongs to the model: someone else spoke last,
    /// and no call is waiting.
    pub fn awaits_model(&self) -> bool {
        self.pending.is_empty() && self.messages.last().is_some_and(|last| !matches!(last, Message::Model(_)))
    }

    fn append(&mut self, message: Message) -> Result<(), ConversationError> {
        if !self.pending.is_empty() {
            return Err(ConversationError::UnansweredCalls(self.pending.iter().map(|call| call.id.clone()).collect()));
        }
        self.messages.push(message);
        Ok(())
    }

    /// The most images the user showed in one message.
    pub(crate) fn most_images_in_a_message(&self) -> usize {
        let images = |message: &Message| match message {
            Message::User(parts) => parts.iter().filter(|part| matches!(part, Part::Image(_))).count(),
            _ => 0,
        };
        self.messages.iter().map(images).max().unwrap_or(0)
    }

    /// Append a message, whoever says it.
    pub fn push(&mut self, message: Message) -> Result<(), ConversationError> {
        match message {
            Message::System(text) => self.push_system(text),
            Message::User(parts) if parts.is_empty() || parts.iter().any(Part::is_empty) => {
                Err(ConversationError::Empty)
            }
            Message::User(parts) => self.append(Message::User(parts)),
            Message::Model(said) => self.push_model(said),
            Message::FunctionResult { call_id, content } => self.push_function_result(&call_id, content),
        }
    }

    /// Append what the user says. Images go through [`Self::push`].
    pub fn push_user(&mut self, text: impl Into<String>) -> Result<(), ConversationError> {
        self.push(Message::User(vec![Part::Text(text.into())]))
    }

    /// Append an instruction, which leaves the cached prefix whole where
    /// changing the system prompt would lose it.
    pub fn push_system(&mut self, text: impl Into<String>) -> Result<(), ConversationError> {
        self.append(Message::System(spoken(text.into())?))
    }

    /// Append what the model said. Its calls stay pending until each has a
    /// result.
    pub fn push_model(&mut self, said: ModelMessage) -> Result<(), ConversationError> {
        if said.is_empty() {
            return Err(ConversationError::Empty);
        }
        let calls = said.calls.clone();
        self.append(Message::Model(said))?;
        self.pending = calls;
        Ok(())
    }

    /// Answer one pending call.
    pub fn push_function_result(&mut self, call_id: &str, content: impl Into<String>) -> Result<(), ConversationError> {
        let at = self
            .pending
            .iter()
            .position(|call| call.id == call_id)
            .ok_or_else(|| ConversationError::UnknownCall(call_id.to_owned()))?;
        let call_id = self.pending.remove(at).id;
        self.messages.push(Message::FunctionResult { call_id, content: content.into() });
        Ok(())
    }
}
