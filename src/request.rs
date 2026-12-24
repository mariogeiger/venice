//! Per-call parameters and the `POST /api/v1/chat/completions` body.
//!
//! A [`Request`] borrows a [`Conversation`] and adds what may change from one
//! call to the next: the model and its parameters, the cache key, and whether to
//! stream. A model is sent only a conversation it can read.

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

use crate::conversation::Conversation;
use crate::message::{Message, Sent, plain};
use crate::model::{Model, WebSearch};
use crate::tools::{Choice, Wire};

/// Why a conversation cannot be sent to a model. Venice answers each with a 400,
/// save a call without its result, to which the model makes something up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestError {
    /// The history does not end with someone waiting for the model.
    NotAwaitingModel,
    /// The user shows an image to a model that sees none.
    UnseenImage,
    /// The user shows more images in one message than the model takes.
    TooManyImages,
    /// The model must call a function the conversation does not declare.
    UndeclaredFunction,
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RequestError::NotAwaitingModel => {
                "the conversation is empty, ends with the model, or has a function call without a result"
            }
            RequestError::UnseenImage => "the conversation shows an image, and the model sees none",
            RequestError::TooManyImages => "a message shows more images than the model takes in one",
            RequestError::UndeclaredFunction => "the model must call a function the conversation does not declare",
        })
    }
}

impl std::error::Error for RequestError {}

/// One call's body.
#[derive(Debug, Clone)]
pub struct Request<'a> {
    conversation: &'a Conversation,
    model: Model,
    /// Keeps requests that share it on the servers that cached their prefix.
    pub prompt_cache_key: Option<String>,
    /// Whether the response is Server-Sent Events. Usage closes a stream
    /// whether or not `stream_options` asks, so that is not modeled.
    pub stream: bool,
}

impl<'a> Request<'a> {
    /// A request for the model's next message, refused unless the conversation
    /// is waiting for one and the model can read it.
    pub fn new(conversation: &'a Conversation, model: impl Into<Model>) -> Result<Self, RequestError> {
        if !conversation.awaits_model() {
            return Err(RequestError::NotAwaitingModel);
        }
        let model = model.into();
        let parameters = model.parameters();
        match (conversation.most_images_in_a_message(), parameters.images_per_message) {
            (shown, most) if shown <= most => {}
            (_, 0) => return Err(RequestError::UnseenImage),
            _ => return Err(RequestError::TooManyImages),
        }
        let functions = conversation.functions();
        let declared = match parameters.tool_choice {
            Choice::Auto | Choice::None => true,
            Choice::Required => !functions.is_empty(),
            Choice::Function(name) => functions.iter().any(|function| function.name == name),
        };
        if !declared {
            return Err(RequestError::UndeclaredFunction);
        }
        Ok(Self { conversation, model, prompt_cache_key: None, stream: false })
    }

    /// The same request, streamed.
    pub fn streaming(mut self) -> Self {
        self.stream = true;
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

    /// The model it asks, and its parameters.
    pub fn model(&self) -> &Model {
        &self.model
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
struct Messages<'a> {
    system: Option<&'a str>,
    history: &'a [Message],
    with_reasoning: bool,
}

impl Serialize for Messages<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        #[serde(untagged)]
        enum Entry<'a> {
            System(System<'a>),
            Message(Sent<'a>),
        }
        let system = self.system.map(|text| Entry::System(System(text)));
        let sent = |message| Entry::Message(Sent { message, with_reasoning: self.with_reasoning });
        s.collect_seq(system.into_iter().chain(self.history.iter().map(sent)))
    }
}

struct VeniceParameters<'a> {
    include_venice_system_prompt: bool,
    web_search: Option<&'a WebSearch>,
}

impl Serialize for VeniceParameters<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(None)?;
        map.serialize_entry("include_venice_system_prompt", &self.include_venice_system_prompt)?;
        WebSearch::write(self.web_search, &mut map)?;
        map.end()
    }
}

/// A JSON Schema as `response_format` spells it. The name it demands never
/// reaches the model.
struct ResponseFormat<'a>(&'a Map<String, Value>);

impl Serialize for ResponseFormat<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct JsonSchema<'a> {
            name: &'static str,
            strict: bool,
            schema: &'a Map<String, Value>,
        }
        let mut map = s.serialize_map(Some(2))?;
        map.serialize_entry("type", "json_schema")?;
        map.serialize_entry("json_schema", &JsonSchema { name: "answer", strict: true, schema: self.0 })?;
        map.end()
    }
}

/// Writes a parameter that has a value.
fn set<M: SerializeMap>(map: &mut M, name: &'static str, value: Option<impl Serialize>) -> Result<(), M::Error> {
    value.map_or(Ok(()), |value| map.serialize_entry(name, &value))
}

impl Serialize for Request<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let conversation = self.conversation;
        let model = self.model.parameters();
        let mut map = s.serialize_map(None)?;
        map.serialize_entry("model", model.id)?;
        if !conversation.functions().is_empty() {
            let tools: Vec<_> = conversation.functions().iter().map(|function| Wire { function }).collect();
            map.serialize_entry("tools", &tools)?;
            map.serialize_entry("tool_choice", &model.tool_choice)?;
            set(&mut map, "parallel_tool_calls", model.parallel_tool_calls)?;
        }
        let messages = Messages {
            system: conversation.system().text(),
            history: conversation.messages(),
            with_reasoning: model.reads_reasoning,
        };
        map.serialize_entry("messages", &messages)?;
        set(&mut map, "temperature", model.temperature)?;
        set(&mut map, "max_completion_tokens", model.max_completion_tokens)?;
        set(&mut map, "reasoning_effort", model.reasoning_effort)?;
        set(&mut map, "response_format", model.answer_schema.map(ResponseFormat))?;
        set(&mut map, "prompt_cache_key", self.prompt_cache_key.as_ref())?;
        map.serialize_entry("stream", &self.stream)?;
        let venice = VeniceParameters {
            include_venice_system_prompt: conversation.system().includes_venice(),
            web_search: model.web_search,
        };
        map.serialize_entry("venice_parameters", &venice)?;
        map.end()
    }
}
