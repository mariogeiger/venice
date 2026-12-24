//! Function declarations, and whether a request offers them.
//!
//! Venice renders the tools ahead of everything else, so they open the cached
//! prefix and are fixed when a [`crate::conversation::Conversation`] is built.

use std::collections::BTreeMap;

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

use crate::values::api_enum;

/// A function the caller runs when the model calls it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Function {
    /// The name the model calls it by; unique within a conversation.
    pub name: String,
    /// What it does, for the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The JSON Schema of its arguments object. Nothing holds the model to it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Map<String, Value>>,
}

impl Function {
    /// A function with a description and a JSON Schema for its arguments.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Map<String, Value>) -> Self {
        Self { name: name.into(), description: Some(description.into()), parameters: Some(parameters) }
    }
}

/// A function as the `tools` array spells it.
#[derive(Serialize)]
#[serde(tag = "type", rename = "function")]
pub(crate) struct Wire<'a> {
    pub(crate) function: &'a Function,
}

/// What a request says of the functions, whichever model reads it.
pub(crate) enum Choice<'a> {
    Auto,
    None,
    Required,
    Function(&'a str),
}

impl Serialize for Choice<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let name = match self {
            Choice::Auto => return s.serialize_str("auto"),
            Choice::None => return s.serialize_str("none"),
            Choice::Required => return s.serialize_str("required"),
            Choice::Function(name) => name,
        };
        let mut map = s.serialize_map(Some(2))?;
        map.serialize_entry("type", "function")?;
        map.serialize_entry("function", &BTreeMap::from([("name", name)]))?;
        map.end()
    }
}

api_enum! { closed
    /// Whether Aion is offered the conversation's functions.
    ///
    /// There is no way to make Aion call one: `required` and a named function
    /// are accepted and ignored, so neither is a value here.
    ///
    /// ```compile_fail
    /// let _ = venice::tools::ToolChoice::Required;
    /// ```
    ToolChoice {
        /// The model sees them and decides.
        Auto => "auto",
        /// The model does not see them: Venice leaves them out of the prompt,
        /// so the cached prefix goes unread. Asked for a tool all the same,
        /// Aion invented its result 4 times out of 4 (measured 2026-12-24).
        None => "none",
    }
}
