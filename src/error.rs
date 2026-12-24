//! An error the API reports, in a response body or in a stream.
//!
//! Venice answers most failures with `error` as a sentence, and some with the
//! object OpenAI uses. Its reference says to branch on the HTTP status rather
//! than on the text, so the text is kept for people.

use serde::{Deserialize, Deserializer};
use serde_json::Value;

/// One field of a request that Venice refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Issue {
    /// Where it is in the body, dotted; empty for the body itself.
    pub path: String,
    /// What is wrong with it, verbatim.
    pub message: String,
}

/// What the API said went wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// The explanation, verbatim.
    pub message: String,
    /// A code, on the few errors that carry one.
    pub code: Option<String>,
    /// The fields at fault, when the request was malformed.
    pub issues: Vec<Issue>,
    /// What Venice's support asks for.
    pub request_id: Option<String>,
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)?;
        for issue in &self.issues {
            write!(f, "; {}{}{}", issue.path, if issue.path.is_empty() { "" } else { ": " }, issue.message)?;
        }
        Ok(())
    }
}

impl std::error::Error for ApiError {}

impl<'de> Deserialize<'de> for Issue {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(default)]
            path: Vec<Value>,
            message: String,
        }
        let wire = Wire::deserialize(d)?;
        let step = |part: &Value| part.as_str().map_or_else(|| part.to_string(), str::to_owned);
        Ok(Self { path: wire.path.iter().map(step).collect::<Vec<_>>().join("."), message: wire.message })
    }
}

impl<'de> Deserialize<'de> for ApiError {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Said {
            Sentence(String),
            Object { message: String, code: Option<String> },
        }
        #[derive(Deserialize)]
        struct Wire {
            error: Said,
            code: Option<String>,
            #[serde(default)]
            issues: Vec<Issue>,
            venice_request_id: Option<String>,
        }
        let wire = Wire::deserialize(d)?;
        let (message, code) = match wire.error {
            Said::Sentence(message) => (message, None),
            Said::Object { message, code } => (message, code),
        };
        Ok(Self { message, code: code.or(wire.code), issues: wire.issues, request_id: wire.venice_request_id })
    }
}

/// A non-success body that does not hold an error, as from a proxy on the way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotAnErrorBody(pub String);

impl std::fmt::Display for NotAnErrorBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "body holds no error: {}", self.0)
    }
}

impl std::error::Error for NotAnErrorBody {}

impl ApiError {
    /// Decode the body of a non-success response.
    pub fn from_body(body: &str) -> Result<Self, NotAnErrorBody> {
        serde_json::from_str(body).map_err(|e| NotAnErrorBody(e.to_string()))
    }
}
