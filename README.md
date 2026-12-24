# venice

Strictly typed, cache-safe Rust bindings for Venice's chat completions
(`POST /api/v1/chat/completions`), for Aion 3.5, Aion 3.5 Mini, DeepSeek V4.1
Flash Uncensored and DeepSeek V4.1 Flash 1214 Unrestricted.

The crate builds a `Serialize` request body and decodes what comes back, streamed
or buffered. It has no HTTP client: bring your own.

Venice puts many makers' models behind one request shape, and answers 200 to
parameters the model behind it never sees. From Aion, a token cap of 20 brought
back 1,744 tokens and a strict JSON schema brought back prose; DeepSeek obeys both.
So each maker's models have a type, which admits only what was measured to act:

- **Parameters that do nothing.** `Aion` has a temperature and a web search.
  `DeepSeek` also has a token cap, a switch for its reasoning, and a `Reply` that
  may be held to a schema or to a call. What is missing is named in each type's
  documentation, with what it did.
- **Images nobody sees.** Aion is refused them, DeepSeek is refused an eleventh in
  one message, and a function's result cannot hold any: the model would read it as
  text.
- **Questions nobody asked.** An empty message, a result without its call, a call
  without its result, a request while the model spoke last: Venice answers most of
  them and the model makes something up. A conversation refuses them.
- **Cache drift.** The system prompt and the functions are fixed, and the history
  is append-only.
- **Half answers.** A stream that ends before its finish reason and its usage does
  not become a turn.
- **Rounded money.** Costs are whole picodollars, and the cost computed from the
  tokens equals the one Venice reports.

```rust
use venice::conversation::{Conversation, SystemPrompt};
use venice::model::AionModel;
use venice::request::Request;
use venice::settle::Settling;
use venice::tools::Function;

let schema = serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}});
let read = Function::new("read_file", "Read a file.", schema.as_object().unwrap().clone());
let mut conversation = Conversation::new(SystemPrompt::Only("Be brief.".into()), vec![read])?;
conversation.push_user("What is in notes.txt?")?;
let body = serde_json::to_string(&Request::new(&conversation, AionModel::Aion3_5Mini)?.streaming())?;

// POST `body` to venice::API_BASE + venice::CHAT_COMPLETIONS_PATH with the
// header `authorization: Bearer <key>`, then feed the response line by line:
# let response_lines = [
#     r#"data: {"model":"m","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","function":{"name":"read_file","arguments":"{\"path\":\"notes.txt\"}"}}]},"finish_reason":"tool_calls"}]}"#,
#     r#"data: {"model":"m","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4}}"#,
#     "data: [DONE]",
# ];
let mut settling = Settling::new();
for line in response_lines { // what your HTTP client yields
    settling.consume_line(line)?;
}
let turn = settling.settle()?;

// The model waits for its results, and so does the conversation.
conversation.push_model(turn.message)?;
for call in conversation.pending_calls().to_vec() {
    let path = call.decode_arguments()?["path"].clone();
    conversation.push_function_result(&call.id, format!("{path} says: buy milk"))?;
}
let next = Request::new(&conversation, AionModel::Aion3_5Mini)?;
# assert!(serde_json::to_string(&next)?.contains("buy milk"));
# Ok::<(), Box<dyn std::error::Error>>(())
```

DeepSeek takes images and can be held to a form:

```rust
use venice::message::{Image, ImageFormat, Message, Part};
use venice::model::{DeepSeek, DeepSeekModel, Reply};
# use venice::{conversation::{Conversation, SystemPrompt}, request::Request};
# let mut conversation = Conversation::new(SystemPrompt::Absent, vec![])?;
# let base64 = "iVBORw0KGgo=".to_string();

let photo = Part::Image(Image { format: ImageFormat::Jpeg, base64 });
conversation.push(Message::User(vec![Part::Text("Which colour is the wall?".into()), photo]))?;
let schema = serde_json::json!({"type": "object", "properties": {"colour": {"type": "string"}}, "required": ["colour"]});
let model = DeepSeek {
    reply: Reply::Json(schema.as_object().unwrap().clone()),
    max_completion_tokens: std::num::NonZeroU32::new(500), // its reasoning counts
    ..DeepSeek::new(DeepSeekModel::V4_1FlashUncensored)
};
let request = Request::new(&conversation, model)?;
# assert!(serde_json::to_string(&request)?.contains("json_schema"));
# Ok::<(), Box<dyn std::error::Error>>(())
```

Aion also writes calls in its text, in altered tags or in a code block, and at
times DeepSeek too. Venice then reports none, and nothing reads them unless you
ask:

```rust
use venice::written_calls::WrittenCallReader;
# use venice::{message::ModelMessage, tools::Function};
# let schema = serde_json::json!({"required": ["command"], "properties": {"command": {"type": "string"}}});
# let functions = [Function::new("run", "Run a command.", schema.as_object().unwrap().clone())];
# let content = "Listing.\n```bash\nls\n```".into();
# let mut message = ModelMessage { content, ..Default::default() };
let reader = WrittenCallReader::new(&functions).with_shell("run", "command");
if let Some(made) = reader.read(&message) {
    message = made; // its calls are in `message.calls`, as if the model had made them
}
# assert_eq!(message.calls[0].name, "run");
```

See [`SOUL.md`](https://github.com/mariogeiger/venice/blob/main/SOUL.md) for the
design, and [`AGENTS.md`](https://github.com/mariogeiger/venice/blob/main/AGENTS.md)
for how to work on it.

License: MIT.
