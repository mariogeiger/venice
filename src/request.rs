//! Per-call parameters and the `POST /api/v1/chat/completions` body.
//!
//! A [`Request`] borrows a [`Conversation`] and adds what may change from one
//! call to the next: the model and its parameters, whether the functions are
//! offered, the cache key, and whether to stream.

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

use crate::conversation::Conversation;
use crate::message::{Message, plain};
use crate::model::{Aion, WebSearch};
use crate::tools::{ToolChoice, Wire};

/// The history does not end with someone waiting for the model, which Venice
/// answers with a 400 when it is empty or the model spoke last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotAwaitingModel;

impl std::fmt::Display for NotAwaitingModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the conversation is empty, ends with the model, or has a function call without a result")
    }
}

impl std::error::Error for NotAwaitingModel {}

/// One call's body.
#[derive(Debug, Clone)]
pub struct Request<'a> {
    conversation: &'a Conversation,
    /// The model and its parameters.
    pub model: Aion,
    /// Whether the model is offered the functions. Sent when there are any.
    pub tool_choice: ToolChoice,
    /// Keeps requests that share it on the servers that cached their prefix.
    pub prompt_cache_key: Option<String>,
    /// Whether the response is Server-Sent Events. Usage closes a stream
    /// whether or not `stream_options` asks, so that is not modeled.
    pub stream: bool,
}

impl<'a> Request<'a> {
    /// A request for the model's next message, refused unless the conversation
    /// is waiting for one.
    pub fn new(conversation: &'a Conversation, model: impl Into<Aion>) -> Result<Self, NotAwaitingModel> {
        if !conversation.awaits_model() {
            return Err(NotAwaitingModel);
        }
        let model = model.into();
        Ok(Self { conversation, model, tool_choice: ToolChoice::Auto, prompt_cache_key: None, stream: false })
    }

    /// The same request, streamed.
    pub fn streaming(mut self) -> Self {
        self.stream = true;
        self
    }

    /// The same request with this tool choice.
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    /// The same request with this cache key.
    pub fn with_prompt_cache_key(mut self, key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(key.into());
        self
    }

    /// The conversation it sends.
    pub fn conversation(&self) -> &Conversation {
        self.conversation
    }
}

/// The caller's system prompt.
struct System<'a>(&'a str);

impl Serialize for System<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        plain(s, "system", self.0)
    }
}

/// The caller's system prompt, if any, then the history.
struct Messages<'a>(Option<&'a str>, &'a [Message]);

impl Serialize for Messages<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(untagged)]
        enum Entry<'a> {
            System(System<'a>),
            Message(&'a Message),
        }
        let system = self.0.map(|text| Entry::System(System(text)));
        s.collect_seq(system.into_iter().chain(self.1.iter().map(Entry::Message)))
    }
}

struct VeniceParameters<'a>(&'a Request<'a>);

impl Serialize for VeniceParameters<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(None)?;
        map.serialize_entry("include_venice_system_prompt", &self.0.conversation.system().includes_venice())?;
        WebSearch::write(self.0.model.web_search.as_ref(), &mut map)?;
        map.end()
    }
}

impl Serialize for Request<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let conversation = self.conversation;
        let mut map = s.serialize_map(None)?;
        map.serialize_entry("model", self.model.model.id())?;
        if !conversation.functions().is_empty() {
            let tools: Vec<_> = conversation.functions().iter().map(|function| Wire { function }).collect();
            map.serialize_entry("tools", &tools)?;
            map.serialize_entry("tool_choice", &self.tool_choice)?;
        }
        map.serialize_entry("messages", &Messages(conversation.system().text(), conversation.messages()))?;
        if let Some(temperature) = self.model.temperature {
            map.serialize_entry("temperature", &temperature)?;
        }
        if let Some(key) = &self.prompt_cache_key {
            map.serialize_entry("prompt_cache_key", key)?;
        }
        map.serialize_entry("stream", &self.stream)?;
        map.serialize_entry("venice_parameters", &VeniceParameters(self))?;
        map.end()
    }
}
