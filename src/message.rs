//! What each side of a conversation says.
//!
//! The model's reasoning goes back only where the model sees it. A word given in
//! an earlier turn's `reasoning_content` and nowhere else tells (measured
//! 2026-12-24):
//!
//! * Aion never recalled it, 8 times out of 8, so it is not sent any.
//! * DeepSeek recalled it from a turn that called functions, 8 times out of 10,
//!   and from one that did not, never in 8. So it is sent that of its calling turns.

use std::collections::BTreeMap;

use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::values::api_enum;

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
    /// The reasoning before it, which goes back only to a model that reads it.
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

api_enum! { closed
    /// A format of image DeepSeek saw (each measured 2026-12-24).
    ImageFormat {
        /// PNG.
        Png => "image/png",
        /// JPEG.
        Jpeg => "image/jpeg",
        /// WebP.
        Webp => "image/webp",
        /// GIF, of which one still was tried.
        Gif => "image/gif",
    }
}

/// An image, sent whole in the request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// How its bytes are encoded.
    pub format: ImageFormat,
    /// Its bytes in base64.
    pub base64: String,
}

/// A piece of what the user says or shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    /// Words.
    Text(String),
    /// An image, for a model that sees.
    Image(Image),
}

impl Part {
    /// Whether it holds nothing.
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Part::Text(text) => text.is_empty(),
            Part::Image(image) => image.base64.is_empty(),
        }
    }
}

impl Serialize for Part {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(2))?;
        match self {
            Part::Text(text) => {
                map.serialize_entry("type", "text")?;
                map.serialize_entry("text", text)?;
            }
            Part::Image(Image { format, base64 }) => {
                let url = format!("data:{};base64,{base64}", format.as_str());
                map.serialize_entry("type", "image_url")?;
                map.serialize_entry("image_url", &BTreeMap::from([("url", url)]))?;
            }
        }
        map.end()
    }
}

/// One entry of a conversation's history.
///
/// Only the user shows images. In a function's result Venice accepts one and the
/// model reads its base64 as text: DeepSeek never saw it, 5 times out of 5, and once
/// paid 11,800 tokens for it (measured 2026-12-24). Show it in a user message after
/// the result, where it was seen 4 times out of 4:
///
/// ```compile_fail
/// use venice::message::{Image, ImageFormat, Message, Part};
/// let photo = Part::Image(Image { format: ImageFormat::Png, base64: "iVBORw0KGgo=".into() });
/// let _ = Message::FunctionResult { call_id: "call_0".into(), content: vec![photo] };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Message {
    /// An instruction given along the way.
    System(String),
    /// The user speaks, and shows images, in this order.
    User(Vec<Part>),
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

/// A message as a model is sent it, which may read the reasoning of its calls.
pub(crate) struct Sent<'a> {
    pub(crate) message: &'a Message,
    pub(crate) with_reasoning: bool,
}

/// A message as every model reads it, without reasoning.
impl Serialize for Message {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        Sent { message: self, with_reasoning: false }.serialize(s)
    }
}

impl Serialize for Sent<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self.message {
            Message::System(text) => plain(s, "system", text),
            Message::User(parts) => match &parts[..] {
                [Part::Text(text)] => plain(s, "user", text),
                parts => {
                    let mut map = s.serialize_map(Some(2))?;
                    map.serialize_entry("role", "user")?;
                    map.serialize_entry("content", parts)?;
                    map.end()
                }
            },
            Message::Model(said) if said.calls.is_empty() => plain(s, "assistant", &said.content),
            Message::Model(said) => {
                let mut map = s.serialize_map(None)?;
                map.serialize_entry("role", "assistant")?;
                map.serialize_entry("content", &said.content)?;
                if self.with_reasoning && !said.reasoning.is_empty() {
                    map.serialize_entry("reasoning_content", &said.reasoning)?;
                }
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
