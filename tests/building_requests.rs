//! The request body the crate writes, and the conversations it refuses.

use serde_json::{Value, json};
use venice::conversation::{Conversation, ConversationError, SystemPrompt};
use venice::message::{FunctionCall, Image, ImageFormat, Message, ModelMessage, Part};
use venice::model::{Aion, AionModel, DeepSeek, DeepSeekModel, Model, Reply, Temperature, WebSearch};
use venice::request::{Request, RequestError};
use venice::tools::{Function, ToolChoice};
use venice::{SearchProvider, SearchTrigger};

fn function(name: &str) -> Function {
    Function::new(name, "Does a thing.", json!({"type": "object"}).as_object().unwrap().clone())
}

fn asked(system: SystemPrompt, functions: Vec<Function>) -> Conversation {
    let mut conversation = Conversation::new(system, functions).unwrap();
    conversation.push_user("hi").unwrap();
    conversation
}

fn body(request: Request) -> Value {
    serde_json::to_value(request).unwrap()
}

fn calling(ids: &[&str]) -> ModelMessage {
    let call = |id: &&str| FunctionCall { id: (*id).into(), name: "f".into(), arguments: "{}".into() };
    ModelMessage { calls: ids.iter().map(call).collect(), ..Default::default() }
}

const FLASH: DeepSeekModel = DeepSeekModel::V4_1Flash1214Unrestricted;

fn text(text: &str) -> Part {
    Part::Text(text.into())
}

fn image() -> Part {
    Part::Image(Image { format: ImageFormat::Jpeg, base64: "/9j/".into() })
}

#[test]
fn the_body_is_complete_and_in_prefix_order() {
    let conversation = asked(SystemPrompt::Only("Be brief.".into()), vec![function("f")]);
    let model = Aion::new(AionModel::Aion3_5).with_temperature(Temperature::new(0.7).unwrap());
    let request = Request::new(&conversation, model).unwrap().with_prompt_cache_key("k").streaming();
    assert_eq!(
        serde_json::to_string(&request).unwrap(),
        concat!(
            r#"{"model":"aion-labs-aion-3-5","#,
            r#""tools":[{"type":"function","function":{"name":"f","description":"Does a thing.","parameters":{"type":"object"}}}],"#,
            r#""tool_choice":"auto","#,
            r#""messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}],"#,
            r#""temperature":0.7,"prompt_cache_key":"k","stream":true,"#,
            r#""venice_parameters":{"include_venice_system_prompt":false,"enable_web_search":"off"}}"#,
        )
    );
}

#[test]
fn each_system_prompt_says_whether_venice_adds_its_own() {
    for (system, venice, first) in [
        (SystemPrompt::Venice, true, "user"),
        (SystemPrompt::VeniceThen("x".into()), true, "system"),
        (SystemPrompt::Only("x".into()), false, "system"),
        (SystemPrompt::Absent, false, "user"),
    ] {
        let body = body(Request::new(&asked(system, vec![]), AionModel::Aion3_5Mini).unwrap());
        assert_eq!(body["venice_parameters"]["include_venice_system_prompt"], venice);
        assert_eq!(body["messages"][0]["role"], first);
    }
}

#[test]
fn a_web_search_states_every_choice() {
    let conversation = asked(SystemPrompt::Absent, vec![]);
    let search = WebSearch { provider: Some(SearchProvider::Brave), cite: true, ..WebSearch::new(SearchTrigger::Auto) };
    let model = Aion::new(AionModel::Aion3_5Mini).with_web_search(search);
    assert_eq!(
        body(Request::new(&conversation, model).unwrap())["venice_parameters"],
        json!({
            "include_venice_system_prompt": false,
            "enable_web_search": "auto",
            "web_search_provider": "brave",
            "enable_web_citations": true,
            "include_search_results_in_stream": false,
        })
    );
}

#[test]
fn a_tool_choice_is_sent_only_with_functions() {
    let without = asked(SystemPrompt::Absent, vec![]);
    let hidden = Aion { tool_choice: ToolChoice::None, ..AionModel::Aion3_5.into() };
    assert_eq!(body(Request::new(&without, hidden).unwrap()).get("tool_choice"), None);
    let with = asked(SystemPrompt::Absent, vec![function("f")]);
    assert_eq!(body(Request::new(&with, hidden).unwrap())["tool_choice"], "none");
}

#[test]
fn deepseek_is_sent_all_that_acts_on_it() {
    let conversation = asked(SystemPrompt::Absent, vec![function("f")]);
    let model = DeepSeek {
        reasoning: false,
        max_completion_tokens: std::num::NonZeroU32::new(20),
        temperature: Some(Temperature::new(0.5).unwrap()),
        reply: Reply::CallTo("f".into()),
        parallel_tool_calls: false,
        ..DeepSeek::new(FLASH)
    };
    assert_eq!(
        serde_json::to_string(&Request::new(&conversation, model).unwrap()).unwrap(),
        concat!(
            r#"{"model":"deepseek-v4-1-flash-1214-unrestricted","#,
            r#""tools":[{"type":"function","function":{"name":"f","description":"Does a thing.","parameters":{"type":"object"}}}],"#,
            r#""tool_choice":{"type":"function","function":{"name":"f"}},"parallel_tool_calls":false,"#,
            r#""messages":[{"role":"user","content":"hi"}],"#,
            r#""temperature":0.5,"max_completion_tokens":20,"reasoning_effort":"none","#,
            r#""stream":false,"venice_parameters":{"include_venice_system_prompt":false,"enable_web_search":"off"}}"#,
        )
    );
}

#[test]
fn an_answer_held_to_a_schema_hides_the_functions() {
    let schema = json!({"type": "object"});
    let model = DeepSeek { reply: Reply::Json(schema.as_object().unwrap().clone()), ..FLASH.into() };
    for (functions, choice) in [(vec![], None), (vec![function("f")], Some(&json!("none")))] {
        let body = body(Request::new(&asked(SystemPrompt::Absent, functions), model.clone()).unwrap());
        assert_eq!(body.get("tool_choice"), choice);
        assert_eq!(
            body["response_format"],
            json!({"type": "json_schema", "json_schema": {"name": "answer", "strict": true, "schema": schema}})
        );
    }
}

#[test]
fn deepseek_with_nothing_chosen_is_asked_as_aion_is() {
    let conversation = asked(SystemPrompt::Only("x".into()), vec![function("f")]);
    let mut deepseek = body(Request::new(&conversation, FLASH).unwrap());
    deepseek["model"] = AionModel::Aion3_5.id().into();
    assert_eq!(deepseek, body(Request::new(&conversation, AionModel::Aion3_5).unwrap()));
}

#[test]
fn a_function_the_model_must_call_is_a_declared_one() {
    let must = |reply: Reply| DeepSeek { reply, ..FLASH.into() };
    let without = asked(SystemPrompt::Absent, vec![]);
    let with = asked(SystemPrompt::Absent, vec![function("f")]);
    let named = |name: &str| must(Reply::CallTo(name.into()));
    for (conversation, model) in [(&without, must(Reply::Call)), (&without, named("f")), (&with, named("g"))] {
        assert_eq!(Request::new(conversation, model).unwrap_err(), RequestError::UndeclaredFunction);
    }
    let required = Request::new(&with, must(Reply::Call)).unwrap();
    assert_eq!(body(required)["tool_choice"], "required");
}

#[test]
fn a_message_shows_as_many_images_as_the_model_takes() {
    let most = DeepSeek::IMAGES_PER_MESSAGE;
    let shown = |counts: &[usize]| {
        let mut conversation = Conversation::new(SystemPrompt::Absent, vec![]).unwrap();
        for count in counts {
            conversation.push(Message::User(vec![image(); *count])).unwrap();
        }
        Request::new(&conversation, FLASH).map(|_| ())
    };
    assert_eq!(shown(&[most, most]), Ok(()));
    assert_eq!(shown(&[1, most + 1]), Err(RequestError::TooManyImages));
}

#[test]
fn images_go_in_their_place_and_only_to_a_model_that_sees() {
    let mut conversation = Conversation::new(SystemPrompt::Absent, vec![]).unwrap();
    conversation.push(Message::User(vec![text("One:"), image(), text("What is it?")])).unwrap();
    assert_eq!(Request::new(&conversation, AionModel::Aion3_5).unwrap_err(), RequestError::UnseenImage);
    assert_eq!(
        body(Request::new(&conversation, FLASH).unwrap())["messages"],
        json!([{"role": "user", "content": [
            {"type": "text", "text": "One:"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/"}},
            {"type": "text", "text": "What is it?"},
        ]}])
    );
}

#[test]
fn reasoning_goes_back_only_to_a_model_that_reads_it_and_with_the_calls_it_led_to() {
    let mut conversation = asked(SystemPrompt::Absent, vec![function("f")]);
    conversation.push_model(ModelMessage { reasoning: "Look.".into(), ..calling(&["a"]) }).unwrap();
    conversation.push_function_result("a", "seen").unwrap();
    let answer = ModelMessage { content: "Seen.".into(), reasoning: "Say it.".into(), ..Default::default() };
    conversation.push_model(answer).unwrap();
    conversation.push_user("Well?").unwrap();
    let sent = |model: Model| {
        let body = body(Request::new(&conversation, model).unwrap());
        [1, 3].map(|at| body["messages"][at].get("reasoning_content").cloned())
    };
    assert_eq!(sent(FLASH.into()), [Some("Look.".into()), None]);
    assert_eq!(sent(AionModel::Aion3_5.into()), [None, None]);
}

#[test]
fn a_temperature_venice_refuses_does_not_exist() {
    for good in [0.0, 1.0, 2.0] {
        assert_eq!(Temperature::new(good).unwrap().get(), good);
    }
    for bad in [-0.1, 2.1, f64::NAN, f64::INFINITY] {
        assert!(Temperature::new(bad).is_err());
    }
}

#[test]
fn an_empty_message_is_refused() {
    let mut conversation = Conversation::new(SystemPrompt::Absent, vec![]).unwrap();
    assert_eq!(conversation.push_user(""), Err(ConversationError::Empty));
    assert_eq!(conversation.push_system(""), Err(ConversationError::Empty));
    let only_reasoned = ModelMessage { reasoning: "Hm.".into(), ..Default::default() };
    assert_eq!(conversation.push_model(only_reasoned), Err(ConversationError::Empty));
    let unseen = Part::Image(Image { format: ImageFormat::Png, base64: String::new() });
    for parts in [vec![], vec![image(), text("")], vec![text("Look."), unseen]] {
        assert_eq!(conversation.push(Message::User(parts)), Err(ConversationError::Empty));
    }
    assert!(conversation.messages().is_empty());
    assert_eq!(Conversation::new(SystemPrompt::Only(String::new()), vec![]), Err(ConversationError::Empty));
}

#[test]
fn two_functions_of_one_name_are_refused() {
    let twice = Conversation::new(SystemPrompt::Absent, vec![function("f"), function("g"), function("f")]);
    assert_eq!(twice, Err(ConversationError::DuplicateFunction("f".into())));
}

#[test]
fn the_model_is_asked_only_when_it_is_its_turn() {
    let model = AionModel::Aion3_5;
    let mut conversation = Conversation::new(SystemPrompt::Only("x".into()), vec![function("f")]).unwrap();
    assert_eq!(Request::new(&conversation, model).unwrap_err(), RequestError::NotAwaitingModel);
    conversation.push_user("hi").unwrap();
    conversation.push_model(ModelMessage { content: "Hello.".into(), ..Default::default() }).unwrap();
    assert_eq!(Request::new(&conversation, model).unwrap_err(), RequestError::NotAwaitingModel);
    conversation.push_system("Be kind.").unwrap();
    assert!(Request::new(&conversation, model).is_ok());
}

#[test]
fn every_call_is_answered_before_anyone_speaks() {
    let model = AionModel::Aion3_5;
    let mut conversation = asked(SystemPrompt::Absent, vec![function("f")]);
    conversation.push_model(calling(&["call_0", "call_1"])).unwrap();
    let before = conversation.clone();
    let waiting = Err(ConversationError::UnansweredCalls(vec!["call_0".into(), "call_1".into()]));
    assert_eq!(conversation.push_user("well?"), waiting);
    assert_eq!(conversation.push_system("well?"), waiting);
    assert_eq!(conversation.push_model(calling(&["call_0"])), waiting);
    assert_eq!(conversation.push_function_result("call_9", "x"), Err(ConversationError::UnknownCall("call_9".into())));
    assert_eq!(conversation, before);

    conversation.push_function_result("call_1", "one").unwrap();
    assert!(Request::new(&conversation, model).is_err());
    conversation.push_function_result("call_0", "zero").unwrap();
    assert!(Request::new(&conversation, model).is_ok());
    assert!(conversation.push_function_result("call_0", "again").is_err());
}

#[test]
fn a_call_id_serves_again_in_the_next_message() {
    let mut conversation = asked(SystemPrompt::Absent, vec![function("f")]);
    for round in ["first", "second"] {
        conversation.push_model(calling(&["call_0"])).unwrap();
        conversation.push_function_result("call_0", round).unwrap();
    }
    assert!(conversation.awaits_model());
}

#[test]
fn a_longer_conversation_extends_the_bytes_of_the_shorter() {
    for model in [Model::from(AionModel::Aion3_5), FLASH.into()] {
        let mut conversation = asked(SystemPrompt::Only("Be brief.".into()), vec![function("f")]);
        let prefix = |conversation: &Conversation| {
            let body = serde_json::to_string(&Request::new(conversation, model.clone()).unwrap()).unwrap();
            body[..body.find("],\"stream\"").unwrap()].to_owned()
        };
        let mut last = prefix(&conversation);
        let reasoned = |said| ModelMessage { reasoning: "Hm.".into(), ..said };
        conversation.push_model(reasoned(ModelMessage { content: "Hello.".into(), ..Default::default() })).unwrap();
        conversation.push_user("Look.").unwrap();
        for _ in 0..3 {
            let next = prefix(&conversation);
            assert!(next.starts_with(&last), "{next} does not extend {last}");
            last = next;
            conversation.push_model(reasoned(calling(&["call_0"]))).unwrap();
            conversation.push_function_result("call_0", "seen").unwrap();
        }
    }
}

#[test]
fn a_history_pushed_entry_by_entry_is_held_to_the_same_order() {
    let result = |id: &str| Message::FunctionResult { call_id: id.into(), content: "done".into() };
    let history = [
        Message::System("Be brief.".into()),
        Message::User(vec![text("hi")]),
        Message::Model(calling(&["a"])),
        result("a"),
    ];
    let mut conversation = Conversation::new(SystemPrompt::Absent, vec![function("f")]).unwrap();
    for message in history.clone() {
        conversation.push(message).unwrap();
    }
    assert_eq!(conversation.messages(), history);
    assert_eq!(conversation.push(result("a")), Err(ConversationError::UnknownCall("a".into())));
    assert_eq!(conversation.push(Message::User(vec![])), Err(ConversationError::Empty));
}
