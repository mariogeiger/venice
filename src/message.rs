//! What each side of a conversation says.
//!
//! The model's reasoning is for the caller to read. It is never sent back:
//! Venice accepts it and Aion does not see it. A word given only in an earlier
//! turn's `reasoning_content` was never recalled, 8 times out of 8 (measured
//! 2026-12-24), so sending it would weigh on the request and change nothing.

use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

/// A function call the model made and the caller must answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionCall {
    /// What its result answers with. It names the call within its message only:
    /// Aion numbers its calls from `call_0` again in each one.
    pub id: String,
    /// Which function. Nothing holds the model to a declared one.
    pub name: String,
    /// The arguments as the model wrote them, which may not be JSON.
    pub arguments: String,
}

impl FunctionCall {
    /// The arguments as the object every function takes; none written, or
    /// `null`, is the empty object.
    pub fn decode_arguments(&self) -> Result<Map<String, Value>, serde_json::Error> {
        if self.arguments.trim().is_empty() {
            return Ok(Map::new());
        }
        serde_json::from_str::<Option<_>>(&self.arguments).map(Option::unwrap_or_default)
    }
}

#[derive(Serialize, Deserialize)]
struct CallWire<S> {
    id: S,
    #[serde(rename = "type", default)]
    kind: Option<S>,
    function: CallFunctionWire<S>,
}

#[derive(Serialize, Deserialize)]
struct CallFunctionWire<S> {
    name: S,
    arguments: S,
}

impl Serialize for FunctionCall {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let function = CallFunctionWire { name: self.name.as_str(), arguments: self.arguments.as_str() };
        CallWire { id: self.id.as_str(), kind: Some("function"), function }.serialize(s)
    }
}

impl<'de> Deserialize<'de> for FunctionCall {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let CallWire { id, kind: _, function } = CallWire::<String>::deserialize(d)?;
        Ok(Self { id, name: function.name, arguments: function.arguments })
    }
}

/// What the model says in one turn.
///
/// Its parts are public: Venice seals nothing in them, so a turn another
/// provider's model wrote can stand in a conversation too.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModelMessage {
    /// The answer; empty when there is none.
    pub content: String,
    /// The reasoning before it, which stays with the caller.
    pub reasoning: String,
    /// The functions it calls, in order.
    pub calls: Vec<FunctionCall>,
}

impl ModelMessage {
    /// Whether it neither answers nor calls anything, whatever it reasoned.
    pub fn is_empty(&self) -> bool {
        self.content.is_empty() && self.calls.is_empty()
    }
}

/// Text, whole or in the parts the reference also allows.
#[derive(Deserialize)]
#[serde(untagged)]
enum TextWire {
    Whole(String),
    Parts(Vec<TextPart>),
}

#[derive(Deserialize)]
struct TextPart {
    text: String,
}

impl<'de> Deserialize<'de> for ModelMessage {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            content: Option<TextWire>,
            reasoning_content: Option<String>,
            tool_calls: Option<Vec<FunctionCall>>,
        }
        let wire = Wire::deserialize(d)?;
        Ok(Self {
            content: match wire.content {
                None => String::new(),
                Some(TextWire::Whole(text)) => text,
                Some(TextWire::Parts(parts)) => parts.into_iter().map(|part| part.text).collect(),
            },
            reasoning: wire.reasoning_content.unwrap_or_default(),
            calls: wire.tool_calls.unwrap_or_default(),
        })
    }
}

/// One entry of a conversation's history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// An instruction given along the way.
    System(String),
    /// The user speaks.
    User(String),
    /// The model speaks, or calls functions.
    Model(ModelMessage),
    /// The caller answers a function call.
    FunctionResult {
        /// The id of the call it answers.
        call_id: String,
        /// What the function returned. The wire has no mark for a failure, so
        /// the text must say it.
        content: String,
    },
}

/// A message that is its role and one text.
pub(crate) fn plain<S: Serializer>(s: S, role: &str, content: &str) -> Result<S::Ok, S::Error> {
    let mut map = s.serialize_map(Some(2))?;
    map.serialize_entry("role", role)?;
    map.serialize_entry("content", content)?;
    map.end()
}

impl Serialize for Message {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Message::System(text) => plain(s, "system", text),
            Message::User(text) => plain(s, "user", text),
            Message::Model(said) if said.calls.is_empty() => plain(s, "assistant", &said.content),
            Message::Model(said) => {
                let mut map = s.serialize_map(Some(3))?;
                map.serialize_entry("role", "assistant")?;
                map.serialize_entry("content", &said.content)?;
                map.serialize_entry("tool_calls", &said.calls)?;
                map.end()
            }
            Message::FunctionResult { call_id, content } => {
                let mut map = s.serialize_map(Some(3))?;
                map.serialize_entry("role", "tool")?;
                map.serialize_entry("tool_call_id", call_id)?;
                map.serialize_entry("content", content)?;
                map.end()
            }
        }
    }
}
