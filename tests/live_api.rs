//! Live round trips, and whether the ignored parameters are still ignored.
//!
//! Gated on a key file: `VENICE_API_KEY_FILE` names it, or `.key` in the crate
//! root (git-ignored). With neither, each test prints `[skip]` and passes, so
//! `cargo test` stays offline. A full run sends some twenty requests, for about
//! two cents, of which two go to DeepSeek:
//!
//! ```text
//! VENICE_API_KEY_FILE=~/path/to/key cargo test --test live_api -- --nocapture --test-threads=2
//! ```

use std::io::{BufRead, BufReader};

use serde_json::{Value, json};
use venice::conversation::{Conversation, SystemPrompt};
use venice::error::ApiError;
use venice::model::{Aion, AionModel, DeepSeek, DeepSeekModel, Reply, WebSearch};
use venice::request::Request;
use venice::settle::Settling;
use venice::tools::Function;
use venice::turn::Turn;
use venice::{
    API_BASE, CHAT_COMPLETIONS_PATH, HEADER_AUTHORIZATION, HEADER_UNKNOWN_PARAMETERS, REJECT_UNKNOWN_PARAMETERS,
    SearchTrigger,
};

fn key() -> Option<String> {
    let path = std::env::var("VENICE_API_KEY_FILE").unwrap_or_else(|_| format!("{}/.key", env!("CARGO_MANIFEST_DIR")));
    let path = path.strip_prefix("~/").map(|rest| format!("{}/{rest}", std::env::var("HOME").unwrap())).unwrap_or(path);
    // Read once: the file may be a pipe.
    static KEY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let read = || std::fs::read_to_string(path).ok().map(|key| key.trim().to_owned()).filter(|key| !key.is_empty());
    let key = KEY.get_or_init(read).clone();
    if key.is_none() {
        println!("[skip] no key file");
    }
    key
}

/// The turn that answers `body`, or the status and what Venice said.
fn send(key: &str, body: &Value) -> Result<Turn, (u16, ApiError)> {
    let sent = ureq::post(&format!("{API_BASE}{CHAT_COMPLETIONS_PATH}"))
        .set(HEADER_AUTHORIZATION, &format!("Bearer {key}"))
        .set(HEADER_UNKNOWN_PARAMETERS, REJECT_UNKNOWN_PARAMETERS)
        .set("content-type", "application/json")
        .send_string(&body.to_string());
    let response = match sent {
        Ok(response) => response,
        Err(ureq::Error::Status(status, response)) => {
            return Err((status, ApiError::from_body(&response.into_string().unwrap()).unwrap()));
        }
        Err(error) => panic!("{error}"),
    };
    if body["stream"] == false {
        return Ok(Turn::from_body(&response.into_string().unwrap()).unwrap());
    }
    let mut settling = Settling::new();
    for line in BufReader::new(response.into_reader()).lines() {
        settling.consume_line(&line.unwrap()).unwrap();
    }
    Ok(settling.settle().unwrap())
}

fn asked(question: &str, functions: Vec<Function>) -> Conversation {
    let mut conversation = Conversation::new(SystemPrompt::Absent, functions).unwrap();
    conversation.push_user(question).unwrap();
    conversation
}

fn body(request: Request) -> Value {
    serde_json::to_value(request).unwrap()
}

fn look_in_bag() -> Function {
    let schema = json!({"type": "object", "properties": {"bag": {"type": "string"}}, "required": ["bag"]});
    Function::new("look_in_bag", "Look at what a named bag holds.", schema.as_object().unwrap().clone())
}

/// Aion makes the call it announces about every other time, so it is asked
/// until it does.
fn round_trip(model: AionModel) {
    let Some(key) = key() else { return };
    let mut conversation = asked("What does the red bag hold? Call look_in_bag.", vec![look_in_bag()]);
    let first = body(Request::new(&conversation, model).unwrap().streaming());
    let turn = (0..6).map(|_| send(&key, &first).unwrap()).find(|turn| !turn.message.calls.is_empty());
    conversation.push_model(turn.expect("a call within six replies").message).unwrap();
    for call in conversation.pending_calls().to_vec() {
        assert_eq!(call.name, "look_in_bag");
        assert!(call.decode_arguments().unwrap()["bag"].as_str().unwrap().contains("red"));
        conversation.push_function_result(&call.id, "A brass compass.").unwrap();
    }
    let turn = send(&key, &body(Request::new(&conversation, model).unwrap())).unwrap();
    println!("{}: {:?} {:?}", model.id(), turn.message.content, turn.usage);
    assert_eq!(turn.model, model.id());
    assert_eq!(model.prices().picodollars(&turn.usage), turn.cost.unwrap().picodollars);
}

#[test]
fn aion_3_5_uses_a_function() {
    round_trip(AionModel::Aion3_5);
}

#[test]
fn aion_3_5_mini_uses_a_function() {
    round_trip(AionModel::Aion3_5Mini);
}

/// Asked what needs no function, then what the schema has no room for. A forced
/// call is missing from about one reply in eight, so it is asked again.
fn calls_when_it_must_and_answers_as_the_schema_says(model: DeepSeekModel) {
    let Some(key) = key() else { return };
    let mut conversation = asked("Say hi.", vec![look_in_bag()]);
    let must_call = DeepSeek { reply: Reply::CallTo("look_in_bag".into()), ..model.into() };
    let first = body(Request::new(&conversation, must_call).unwrap().streaming());
    let mut replies = (0..4).map(|_| send(&key, &first).unwrap()).inspect(|turn| println!("{:?}", turn.message));
    let called = replies.find(|turn| !turn.message.calls.is_empty());
    conversation.push_model(called.expect("a call within four replies").message).unwrap();
    for call in conversation.pending_calls().to_vec() {
        assert!(call.decode_arguments().unwrap()["bag"].is_string());
        conversation.push_function_result(&call.id, "A brass compass.").unwrap();
    }

    let schema = json!({"type": "object", "properties": {"legs": {"type": "integer"}}, "required": ["legs"], "additionalProperties": false});
    let max_completion_tokens = std::num::NonZeroU32::new(60);
    let reply = Reply::Json(schema.as_object().unwrap().clone());
    let held = DeepSeek { reasoning: false, max_completion_tokens, reply, ..model.into() };
    let answer = send(&key, &body(Request::new(&conversation, held).unwrap())).unwrap();
    println!("{:?} {:?}", answer.message.content, answer.usage);
    let content: Value = serde_json::from_str(&answer.message.content).unwrap();
    assert!(content["legs"].is_i64() && content.as_object().unwrap().len() == 1);
    assert_eq!(answer.model, model.id());
    assert_eq!(answer.usage.reasoning(), Some(0));
    assert_eq!(model.prices().picodollars(&answer.usage), answer.cost.unwrap().picodollars);
}

#[test]
fn deepseek_uncensored_obeys() {
    calls_when_it_must_and_answers_as_the_schema_says(DeepSeekModel::V4_1FlashUncensored);
}

#[test]
fn deepseek_1214_unrestricted_obeys() {
    calls_when_it_must_and_answers_as_the_schema_says(DeepSeekModel::V4_1Flash1214Unrestricted);
}

#[test]
fn a_web_search_brings_its_sources_and_its_price() {
    let Some(key) = key() else { return };
    let conversation = asked("Who won the last Tour de France? One short sentence.", vec![]);
    let search = WebSearch { sources_in_stream: true, ..WebSearch::new(SearchTrigger::On) };
    let model = AionModel::Aion3_5Mini;
    let request = Request::new(&conversation, Aion::new(model).with_web_search(search)).unwrap().streaming();
    let turn = send(&key, &body(request)).unwrap();
    println!("{:?} from {} sources", turn.message.content, turn.sources.len());
    assert!(!turn.sources.is_empty());
    let tokens = model.prices().picodollars(&turn.usage);
    assert_eq!(tokens + WebSearch::PICODOLLARS, turn.cost.unwrap().picodollars);
}

/// Sends a parameter the types leave out. A failure here is good news: it has
/// begun to act, and can be modeled.
fn still_ignored(question: &str, functions: Vec<Function>, extra: Value, ignored: impl Fn(&Turn) -> bool) {
    let Some(key) = key() else { return };
    let conversation = asked(question, functions);
    for model in AionModel::ALL {
        let mut body = body(Request::new(&conversation, *model).unwrap());
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let turn = send(&key, &body).unwrap();
        assert!(ignored(&turn), "{} obeyed {extra}: {turn:?}", model.id());
    }
}

#[test]
fn a_token_cap_is_still_ignored() {
    let cap = json!({"max_completion_tokens": 20});
    still_ignored("Tell me a story of about 100 words.", vec![], cap, |turn| turn.usage.output() > 20);
}

#[test]
fn a_schema_is_still_ignored() {
    let schema = json!({"type": "object", "properties": {"legs": {"type": "integer"}}, "required": ["legs"], "additionalProperties": false});
    let format = json!({"type": "json_schema", "json_schema": {"name": "cat", "strict": true, "schema": schema}});
    still_ignored("Describe a cat in one sentence.", vec![], json!({"response_format": format}), |turn| {
        serde_json::from_str::<Value>(&turn.message.content).is_err()
    });
}

#[test]
fn a_forced_function_is_still_ignored() {
    let choice = json!({"tool_choice": {"type": "function", "function": {"name": "look_in_bag"}}});
    still_ignored("Say hi.", vec![look_in_bag()], choice, |turn| turn.message.calls.is_empty());
}

#[test]
fn a_bad_key_is_refused_with_a_reason() {
    if key().is_none() {
        return;
    }
    let conversation = asked("Say hi.", vec![]);
    let (status, error) = send("nothing", &body(Request::new(&conversation, AionModel::Aion3_5).unwrap())).unwrap_err();
    assert_eq!(status, 401);
    assert!(error.message.starts_with("Authentication failed"));
}
