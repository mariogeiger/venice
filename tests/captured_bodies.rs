//! Decoding bodies captured from the live endpoint, and frames cut from them.
//!
//! Every `NAME.response.*` in `tests/captured/` is what Venice answered on
//! 2026-12-24 to the `NAME.request.json` beside it, byte for byte. The crate
//! wrote the requests of the answers; those of the refusals are ones it cannot
//! write.

use serde_json::json;
use venice::conversation::{Conversation, SystemPrompt};
use venice::error::ApiError;
use venice::message::{FunctionCall, Image, ImageFormat, Message, Part};
use venice::model::{AionModel, DeepSeek, DeepSeekModel};
use venice::request::Request;
use venice::settle::{SettleError, Settling};
use venice::stream::{Chunk, StreamEvent, data_payload};
use venice::tools::Function;
use venice::turn::{BodyError, Turn};
use venice::usage::Usage;
use venice::{FinishReason, KnownFinishReason};

fn captured(name: &str) -> String {
    std::fs::read_to_string(format!("{}/tests/captured/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn settle<'a>(lines: impl IntoIterator<Item = &'a str>) -> Result<Turn, SettleError> {
    let mut settling = Settling::new();
    lines.into_iter().try_for_each(|line| settling.consume_line(line))?;
    settling.settle()
}

fn streamed(name: &str) -> Turn {
    settle(captured(&format!("{name}.response.sse")).lines()).unwrap()
}

fn bags() -> Conversation {
    let schema = json!({
        "type": "object",
        "properties": {"bag": {"type": "string", "description": "Which bag."}},
        "required": ["bag"],
    });
    let look = Function::new("look_in_bag", "Look at what a named bag holds.", schema.as_object().unwrap().clone());
    let mut conversation =
        Conversation::new(SystemPrompt::Only("Use the tools; never guess.".into()), vec![look]).unwrap();
    conversation.push_user("Call look_in_bag for the red bag and for the blue bag, both at once.").unwrap();
    conversation
}

fn called(bag: &str, index: u32) -> FunctionCall {
    let arguments = format!(r#"{{"bag": "{bag}"}}"#);
    FunctionCall { id: format!("call_{index}"), name: "look_in_bag".into(), arguments }
}

#[test]
fn a_text_stream_settles_into_its_answer() {
    let turn = streamed("text-stream");
    assert_eq!(turn.message.content, "At dawn, before the winds pick up.");
    assert!(turn.message.reasoning.starts_with("The user wants me to answer in one short sentence as Mira"));
    assert!(turn.message.calls.is_empty());
    assert_eq!(turn.finish, KnownFinishReason::Stop);
    assert_eq!(turn.model, AionModel::Aion3_5Mini.id());
    assert_eq!((turn.usage.input(), turn.usage.cache_read(), turn.usage.output()), (26, 0, 132));
    assert!(turn.sources.is_empty());
}

#[test]
fn a_tool_round_trip_writes_the_request_venice_accepted() {
    let mut conversation = bags();
    let request = Request::new(&conversation, AionModel::Aion3_5Mini).unwrap().streaming();
    assert_eq!(serde_json::to_string(&request).unwrap(), captured("calls-stream.request.json"));

    let turn = streamed("calls-stream");
    assert_eq!(turn.finish, KnownFinishReason::ToolCalls);
    assert_eq!(turn.message.calls, [called("red", 0), called("blue", 1)]);
    assert_eq!(turn.message.calls[0].decode_arguments().unwrap()["bag"], "red");

    conversation.push_model(turn.message).unwrap();
    conversation.push_function_result("call_0", "A brass compass.").unwrap();
    conversation.push_function_result("call_1", "Three figs.").unwrap();
    let request = Request::new(&conversation, AionModel::Aion3_5Mini).unwrap().streaming();
    assert_eq!(serde_json::to_string(&request).unwrap(), captured("results-stream.request.json"));
    let answer = streamed("results-stream").message.content;
    assert_eq!(answer, "The red bag holds a brass compass. The blue bag contains three figs.\n");
}

/// A purple square, which the model is shown once it has called the function.
const PHOTO: &str = "iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAIAAADYYG7QAAAAO0lEQVR42u3OAQ0AIAwDsIHyS7lUbCykVdAz2TS5KSMkJCQkJCQkJCQkJCQkJCQkJCQkJCQkJCT0c+gByd0BgLVtsfkAAAAASUVORK5CYII=";

#[test]
fn deepseek_calls_in_pieces_then_sees_the_image_after_the_result() {
    let schema = json!({
        "type": "object",
        "properties": {"room": {"type": "string", "pattern": "^\\p{Ll}", "description": "Which room."}},
        "required": ["room"],
    });
    let take = Function::new("take_photo", "Take a photo of a room and show it.", schema.as_object().unwrap().clone());
    let mut conversation =
        Conversation::new(SystemPrompt::Only("Use the tools; never guess.".into()), vec![take]).unwrap();
    conversation.push_user("Which colour is the wall of the hall? Take a photo.").unwrap();
    let flash = DeepSeek::new(DeepSeekModel::V4_1Flash1214Unrestricted);
    let request = Request::new(&conversation, flash.clone()).unwrap().streaming();
    assert_eq!(serde_json::to_string(&request).unwrap(), captured("deepseek-calls-stream.request.json"));

    let turn = streamed("deepseek-calls-stream");
    assert_eq!(turn.finish, KnownFinishReason::ToolCalls);
    assert_eq!((turn.usage.output(), turn.usage.reasoning()), (61, Some(21)));
    let [call] = &turn.message.calls[..] else { panic!("{:?}", turn.message.calls) };
    assert_eq!((&*call.name, &*call.arguments), ("take_photo", r#"{"room": "hall"}"#));

    let id = call.id.clone();
    conversation.push_model(turn.message).unwrap();
    conversation.push_function_result(&id, "Taken. The photo follows.").unwrap();
    let question = "Here is the photo you took. Which colour is the wall?";
    let photo = Image { format: ImageFormat::Png, base64: PHOTO.into() };
    conversation.push(Message::User(vec![Part::Text(question.into()), Part::Image(photo)])).unwrap();
    let capped = DeepSeek { max_completion_tokens: std::num::NonZeroU32::new(400), ..flash };
    let request = Request::new(&conversation, capped).unwrap();
    assert_eq!(serde_json::to_string(&request).unwrap(), captured("deepseek-image-buffered.request.json"));
    let answer = Turn::from_body(&captured("deepseek-image-buffered.response.json")).unwrap();
    assert_eq!(answer.message.content, "The wall is purple.");
}

#[test]
fn a_buffered_body_is_the_same_kind_of_turn() {
    let request = serde_json::to_string(&Request::new(&bags(), AionModel::Aion3_5).unwrap()).unwrap();
    assert_eq!(request, captured("calls-buffered.request.json"));
    let turn = Turn::from_body(&captured("calls-buffered.response.json")).unwrap();
    assert_eq!(turn.message.calls, [called("red bag", 0), called("blue bag", 1)]);
    assert_eq!(turn.finish, KnownFinishReason::ToolCalls);
    assert_eq!(turn.model, AionModel::Aion3_5.id());
    assert_eq!((turn.usage.cache_read(), turn.usage.uncached_input()), (206, 0));
}

#[test]
fn the_cost_of_the_tokens_is_the_cost_venice_reports() {
    let buffered = |name: &str| Turn::from_body(&captured(&format!("{name}.response.json"))).unwrap();
    let aion = ["text-stream", "calls-stream", "results-stream"].map(streamed);
    let deepseek = [streamed("deepseek-calls-stream"), buffered("deepseek-image-buffered")];
    let prices: Vec<_> = AionModel::ALL.iter().map(|model| (model.id(), model.prices())).collect();
    let prices = [prices, DeepSeekModel::ALL.iter().map(|model| (model.id(), model.prices())).collect()].concat();
    for turn in aion.into_iter().chain([buffered("calls-buffered")]).chain(deepseek) {
        let (_, prices) = prices.iter().find(|(id, _)| *id == turn.model).unwrap();
        let cost = turn.cost.unwrap();
        assert_eq!((prices.picodollars(&turn.usage), 0), (cost.picodollars, cost.picodiem));
    }
}

#[test]
fn a_stream_cut_before_its_usage_is_not_a_turn() {
    let stream = captured("calls-stream.response.sse");
    let lines: Vec<_> = stream.lines().collect();
    let usage = lines.iter().position(|line| line.contains(r#""usage""#)).unwrap();
    for end in 0..=lines.len() {
        match settle(lines[..end].iter().copied()) {
            Ok(_) => assert!(end > usage, "a turn after {end} lines"),
            Err(error) => assert!(end <= usage && error == SettleError::Truncated, "{error} after {end} lines"),
        }
    }
}

#[test]
fn chunks_add_up_however_they_are_grouped() {
    for name in ["results-stream", "deepseek-calls-stream"] {
        chunks_of_add_up(&captured(&format!("{name}.response.sse")));
    }
}

fn chunks_of_add_up(stream: &str) {
    let chunks: Vec<Chunk> = stream
        .lines()
        .filter_map(data_payload)
        .filter_map(|payload| match StreamEvent::decode(payload).unwrap() {
            StreamEvent::Chunk(chunk) => Some(chunk),
            _ => None,
        })
        .collect();
    let sum = |chunks: &[Chunk]| {
        chunks.iter().cloned().fold(Chunk::default(), |mut sum, next| {
            sum.append(next);
            sum
        })
    };
    for chunk in &chunks {
        assert_eq!(sum(std::slice::from_ref(chunk)), *chunk);
    }
    for at in 0..=chunks.len() {
        assert_eq!(sum(&[sum(&chunks[..at]), sum(&chunks[at..])]), sum(&chunks));
    }
}

#[test]
fn a_call_in_pieces_is_put_together_by_its_index() {
    let turn = settle([
        r#"data: {"model":"m","choices":[{"delta":{"tool_calls":[{"index":1,"id":"b","function":{"name":"g"}}]}}]}"#,
        r#"data: {"model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{\"x\""}}]}}]}"#,
        r#"data: {"model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":":1}"}}]}}]}"#,
        r#"data: {"model":"m","choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#,
    ])
    .unwrap();
    let [first, second] = &turn.message.calls[..] else { panic!("{:?}", turn.message.calls) };
    assert_eq!((&*first.id, &*first.name, &*first.arguments), ("a", "f", r#"{"x":1}"#));
    assert_eq!((&*second.id, second.decode_arguments().unwrap().len()), ("b", 0));
    let broken = FunctionCall { arguments: r#"{"x":"#.into(), ..first.clone() };
    assert!(broken.decode_arguments().is_err());
}

#[test]
fn a_call_that_is_never_named_is_refused() {
    let unnamed = settle([
        r#"data: {"model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
        r#"data: {"model":"m","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#,
    ]);
    assert_eq!(unnamed, Err(SettleError::UnnamedCall(0)));
}

/// The frame a searching stream sent between its finish reason and its usage,
/// with one source of the seven and its text shortened.
#[test]
fn a_searching_stream_ends_with_its_sources() {
    let turn = settle([
        r#"data: {"model":"m","choices":[{"index":0,"delta":{"content":"1.101.0^1^"},"finish_reason":"stop"}]}"#,
        r#"data: {"model":"m","choices":[],"venice_parameters":{"enable_web_search":"on","web_search_citations":[{"content":"Rust Release Notes","date":"","title":"Rust Release Notes","url":"https://doc.rust-lang.org/stable/releases.html"}]}}"#,
        r#"data: {"model":"m","choices":[],"usage":{"prompt_tokens":2153,"completion_tokens":744}}"#,
    ])
    .unwrap();
    assert_eq!(turn.sources[0].url, "https://doc.rust-lang.org/stable/releases.html");
    assert_eq!(turn.sources[0].content.as_deref(), Some("Rust Release Notes"));
}

#[test]
fn a_refusal_names_the_field_at_fault() {
    let refusal = |name: &str| ApiError::from_body(&captured(&format!("refused-{name}.response.json"))).unwrap();
    let image = refusal("image");
    assert_eq!(image.message, "Invalid request parameters");
    assert_eq!(image.issues[0].path, "messages");
    assert!(image.issues[0].message.starts_with("Image content is not supported by this model."));
    assert!(image.request_id.is_some());
    assert_eq!(refusal("unknown-parameter").issues[0].path, "");
    assert_eq!(refusal("model-last").message, "Last message cannot be from the assistant for this model.");
    assert!(refusal("model-id").to_string().starts_with("Specified model not found: aion-labs-aion-9."));
    assert!(ApiError::from_body("<html>").is_err());
}

/// The object shape is the reference's own example.
#[test]
fn an_error_ends_a_stream_in_either_shape() {
    for (frame, code) in [
        (r#"data: {"error":"Too long.","venice_request_id":"r"}"#, None),
        (
            r#"data: {"error":{"message":"Too long.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}"#,
            Some("context_length_exceeded"),
        ),
    ] {
        let Err(SettleError::Api(error)) = settle([frame]) else { panic!("no error from {frame}") };
        assert_eq!((&*error.message, error.code.as_deref()), ("Too long.", code));
    }
}

#[test]
fn what_contradicts_the_schema_is_an_error_and_what_is_new_is_kept() {
    for payload in ["{}", "[]", "nonsense", r#"{"model":"m","choices":[{"delta":{}},{"delta":{}}]}"#] {
        assert!(StreamEvent::decode(payload).is_err(), "{payload}");
    }
    let two = r#"{"model":"m","choices":[{"message":{},"finish_reason":"stop"},{"message":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
    assert_eq!(Turn::from_body(two), Err(BodyError::Choices(2)));
    let usage = r#"{"prompt_tokens":3,"completion_tokens":0,"prompt_tokens_details":{"cached_tokens":4}}"#;
    assert!(serde_json::from_str::<Usage>(usage).is_err());

    let parts = r#"{"model":"m","new":1,"choices":[{"message":{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},"finish_reason":"tired"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
    let turn = Turn::from_body(parts).unwrap();
    assert_eq!(turn.message.content, "ab");
    assert_eq!(turn.finish, FinishReason::Unrecognized("tired".into()));
}
