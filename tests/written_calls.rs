//! Calls written in a text: the markups Aion 3.5 Mini and DeepSeek used, whole or
//! not, and what is no call.

use serde_json::{Map, Value, json};
use venice::message::{FunctionCall, ModelMessage};
use venice::tools::Function;
use venice::written_calls::WrittenCallReader;

const OPENING: &str = "<uncensored_tool_call>";
const CLOSING: &str = "</uncensored_tool_call>";

fn functions() -> Vec<Function> {
    let schemas = [
        (
            "Bash",
            json!({"type": "object", "required": ["command", "description"], "properties": {
                "command": {"type": "string"}, "description": {"type": "string", "maxLength": 20},
                "timeout": {"type": ["integer", "null"]}}}),
        ),
        (
            "Read",
            json!({"type": "object", "required": ["file_path"], "properties": {
                "file_path": {"type": "string"}, "limit": {"type": ["integer", "null"]}}}),
        ),
        ("wake_up", json!({"type": "object", "properties": {}})),
    ];
    schemas.map(|(name, schema)| Function::new(name, "", schema.as_object().unwrap().clone())).into()
}

type Input = Map<String, Value>;

fn said(content: &str) -> ModelMessage {
    ModelMessage { content: content.into(), ..Default::default() }
}

/// What `text` says before its calls, and the calls.
fn read(text: &str) -> Option<(String, Vec<(String, Input)>)> {
    let functions = functions();
    let reader = WrittenCallReader::new(&functions).with_shell("Bash", "command").with_caption("description");
    let made = reader.read(&said(text))?;
    let calls = made.calls.iter().map(|call| (call.name.clone(), call.decode_arguments().unwrap()));
    Some((made.content, calls.collect()))
}

/// The one call written as `inside`, without its caption.
fn only(inside: &str) -> Option<(String, Value)> {
    let (_, mut calls) = read(&format!("{OPENING}{inside}{CLOSING}"))?;
    assert_eq!(calls.len(), 1);
    let (name, mut input) = calls.pop()?;
    input.remove("description");
    Some((name, input.into()))
}

/// The names of the calls written as `text`, with what each requires.
fn made(text: &str) -> Vec<(String, Option<String>)> {
    let given = |input: Input| Some(input.get("command").or(input.get("file_path"))?.as_str()?.to_owned());
    read(text).unwrap().1.into_iter().map(|(name, input)| (name, given(input))).collect()
}

#[test]
fn a_call_is_read_in_every_markup_seen() {
    for inside in [
        r#"{"name": "Bash", "arguments": {"command": "ls /a", "timeout": 9}}"#,
        "<function={\"timeout\": 9, \"name\": \"Bash\"}>\n{\"command\": \"ls /a\"}\n</function>",
        r#"{Bash_command: "ls /a", timeout: 9}"#,
        "\n<function_call>\n<invoke name=\"Bash\">\n<parameter name=\"command\">ls /a</parameter>\n\
         <parameter name=\"timeout\">9</parameter>\n</invoke>\n</function_call>\n",
        "<Bash>\n<command</arg_key><arg_value>ls /a</arg_value><timeout>9</timeout></Bash>",
        "{function-name}<arg_key>command</arg_key><arg_value>ls /a</arg_value>\
         <arg_key>timeout</arg_key><arg_value>9</arg_value>",
        "<function_name>Bash</function_name>\n<args>\n{\"command\": \"ls /a\", \"timeout\": 9}\n</args>",
        "<function=Bash><parameter=command>\nls /a\n</parameter><parameter=timeout>9</parameter></function>",
    ] {
        let expected = ("Bash".into(), json!({"command": "ls /a", "timeout": 9}));
        assert_eq!(only(inside), Some(expected), "{inside}");
    }
}

#[test]
fn a_call_is_read_whatever_tag_opens_it_and_closed_or_not() {
    let script = "cat > /w/a.py << 'EOF'\nif 1 < 2 > 0: print('<b>')\nEOF\npython3 /w/a.py";
    let glm = format!("<Bash<arg_key>command<arg_value>{script}<arg_key>timeout<arg_value>9");
    for text in [
        format!("Je crée.\n<uncensored_tools>{glm}"),
        format!("Je crée.\n{glm}"),
        format!(
            "Je crée.\n<tool_call>Bash\n<arg_key>command</arg_key>\n<arg_value>{script}</arg_value>\n\
             <arg_key>timeout</arg_key>\n<arg_value>9</arg_value>\n</tool_call>"
        ),
        format!(
            "Je crée.\n<invoke name=\"Bash\"><parameter name=\"command\">{script}</parameter>\
             <parameter name=\"timeout\">9</parameter></invoke>"
        ),
    ] {
        let (before, calls) = read(&text).unwrap();
        assert_eq!((before.as_str(), calls.len()), ("Je crée.", 1), "{text}");
        let (name, input) = calls[0].clone();
        let expected = json!({"command": script, "timeout": 9, "description": "Je crée."});
        assert_eq!((name.as_str(), Value::from(input)), ("Bash", expected), "{text}");
    }
}

/// The first text is what DeepSeek V4.1 Flash answered on 2026-12-24.
#[test]
fn a_call_deepseek_let_through_is_read() {
    let schema = json!({"type": "object", "required": ["city"], "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}}});
    let functions = [Function::new("get_weather", "", schema.as_object().unwrap().clone())];
    let read = |text: &str| {
        let made = WrittenCallReader::new(&functions).read(&said(text)).unwrap();
        let inputs = made.calls.iter().map(|call| Value::from(call.decode_arguments().unwrap()));
        (made.content.clone(), inputs.collect::<Vec<_>>())
    };
    let captured = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n\
                    <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
                    </｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(read(captured), (String::new(), vec![json!({"city": "Paris"})]));

    let call = |city: &str| {
        format!(
            "<｜DSML｜ invoke name=\"get_weather\">\n\
             <｜DSML｜ parameter name=\"city\" string=\"true\">{city}</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
        )
    };
    let two = format!("Je regarde.\n<｜DSML｜ calls>\n{}{}</｜DSML｜ calls>", call("Rome"), call("a > b"));
    let expected = ["Rome", "a > b"].map(|city| json!({"city": city, "days": 3}));
    assert_eq!(read(&two), ("Je regarde.".to_owned(), expected.to_vec()));
    assert_eq!(read(&two.replace("｜ ", "｜")), read(&two));
    let cut = &captured[..captured.find("</").unwrap()];
    assert_eq!(read(cut).1, [json!({"city": "Paris"})]);
}

#[test]
fn a_call_is_read_in_any_case_and_without_the_name_of_its_function() {
    for inside in [
        r#"{"name": "bash", "arguments": {"command": "ls"}}"#,
        r#"{"name": "shell", "arguments": {"command": "ls"}}"#,
        "{function-name}<arg_key>command</arg_key><arg_value>ls</arg_value>",
        "<bash><Command>ls</Command></bash>",
    ] {
        assert_eq!(only(inside), Some(("Bash".into(), json!({"command": "ls"}))), "{inside}");
    }
    let header = r#"<function={"description": "Ce que Bash a dit", "name": "Read"}>{"file_path": "a"}"#;
    assert_eq!(only(header), Some(("Read".into(), json!({"file_path": "a"}))));
}

#[test]
fn json_strings_may_hold_line_breaks_and_be_left_open() {
    let broken = "{\"name\": \"Bash\", \"command\": \"echo \\\"a\\\"\n\tls\", \"timeout\": 9}";
    let expected = json!({"command": "echo \"a\"\n\tls", "timeout": 9});
    assert_eq!(only(broken), Some(("Bash".into(), expected)));
    let cut = r#"{"name": "Bash", "arguments": {"command": "ls -l"#;
    assert_eq!(only(cut), Some(("Bash".into(), json!({"command": "ls -l"}))));
}

#[test]
fn calls_to_several_functions_may_share_a_tag_never_closed() {
    let text = "<uncensored_tools><Bash<arg_key>command<arg_value>ls<Read<arg_key>file_path<arg_value>a";
    assert_eq!(made(text), [("Bash".into(), Some("ls".into())), ("Read".into(), Some("a".into()))]);
}

#[test]
fn a_call_without_a_tag_opens_where_a_name_is_followed_by_what_it_requires() {
    let call = |command: &str, description: &str| {
        format!("Bash<arg_key>command<arg_value>{command}<arg_key>description<arg_value>{description}")
    };
    let text =
        format!("Je vérifie.\n{}{}Read<arg_key>file_path<arg_value>a", call("ls | wc", "Avec ls"), call("b", "B"));
    let (before, calls) = read(&text).unwrap();
    let inputs: Vec<_> = calls.into_iter().map(|(name, input)| (name, Value::from(input))).collect();
    let bash =
        |command: &str, description: &str| ("Bash".to_owned(), json!({"command": command, "description": description}));
    let expected = [bash("ls | wc", "Avec ls"), bash("b", "B"), ("Read".to_owned(), json!({"file_path": "a"}))];
    assert_eq!((before.as_str(), inputs.as_slice()), ("Je vérifie.", expected.as_slice()));
    for text in [
        "Je liste.\nBash\n<arg_key>command</arg_key>\n<arg_value>ls</arg_value>",
        "Je liste.\nBash<command>ls</command>",
        "Je liste.\nBash({\"command\": \"ls\"})",
        "Je liste.\nBash(command=\"ls\")",
        "Je liste.\nBash {\"command\": \"ls\"}",
    ] {
        assert_eq!(read(text).unwrap().0, "Je liste.", "{text}");
        assert_eq!(made(text), [("Bash".into(), Some("ls".into()))], "{text}");
    }
    for text in ["J'utilise Bash (command line).", "Bash <b>puis</b> command: ls", "command: ls", "Read, puis Bash."] {
        assert_eq!(read(text), None, "{text}");
    }
    let kept = "Bash<arg_key>command<arg_value>which Bash<arg_key>description<arg_value>Où";
    assert_eq!(made(kept), [("Bash".into(), Some("which Bash".into()))]);
}

#[test]
fn a_text_that_repeats_itself_without_end_is_read_in_little_time() {
    let start = std::time::Instant::now();
    let text = "Bash<arg_key>command<arg_value>ls<arg_key>description<arg_value>Liste".repeat(2_000);
    assert_eq!(made(&text).len(), 2_000);
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
}

#[test]
fn calls_that_share_a_tag_are_all_read_and_the_results_they_invent_are_not() {
    let expected =
        [("Bash", "a"), ("Bash", "b"), ("Read", "c")].map(|(name, given)| (name.to_owned(), Some(given.to_owned())));
    let json = [
        r#"{"name": "Bash", "arguments": {"command": "a", "description": "A"}}"#,
        r#"{"arguments": {"command": "b"}, "name": "Bash"}"#,
        r#"{"file_path": "c"}"#,
    ];
    assert_eq!(made(&format!("{OPENING}\n{}\n{CLOSING}", json.join("\n\n"))), expected);
    assert_eq!(made(&format!("{OPENING}[{}]{CLOSING}", json.join(", "))), expected);
    let invoke = |name: &str, key: &str, value: &str| {
        format!(
            "<function-call>\n<invoke name=\"{name}\">\n<parameter name=\"{key}\">{value}</parameter>\n\
             </invoke>\n</function-call>\n"
        )
    };
    let calls = [("Bash", "command", "a"), ("Bash", "command", "b"), ("Read", "file_path", "c")]
        .map(|(name, key, value)| invoke(name, key, value))
        .concat();
    let batch = format!("{OPENING}\n<batch>\n{calls}</batch>\n{CLOSING}\n\n");
    let invented = "<function_results><name>Bash</name><output>HTTP/2 200</output></function_results>";
    assert_eq!(made(&format!("{batch}{invented}\n{batch}")), expected);
}

#[test]
fn what_follows_the_calls_is_dropped() {
    let call = |command: &str| format!("{OPENING}<Bash><command>{command}</command></Bash>{CLOSING}");
    let text = format!("Je liste.\n{}\n{}\nHTTP/2 200\n{}", call("a"), call("b"), call("c"));
    assert_eq!(read(&text).unwrap().0, "Je liste.");
    assert_eq!(made(&text), [("Bash".into(), Some("a".into())), ("Bash".into(), Some("b".into()))]);
}

#[test]
fn what_is_left_of_a_call_after_a_whole_one_is_no_call() {
    for rest in [
        "</tool_call>\n<uncensored_tool_call></arg_value><arg_key>description</arg_key>\
         <arg_value>Lit</arg_value></tool_call>",
        "</function>{\"file_path\":\"a\"}</arg_value><arg_key>description</arg_key>\
         <arg_value>Lit</arg_value></tool_call>",
        "</Read><Bash></Bash>",
    ] {
        let text = format!("{OPENING}<Read<arg_key>file_path</arg_key><arg_value>a</arg_value>{rest}");
        assert_eq!(made(&text), [("Read".into(), Some("a".into()))], "{rest}");
    }
}

#[test]
fn a_function_that_requires_nothing_is_called_by_its_name_and_never_in_a_thought() {
    let wakes = |text: &str| read(text).is_some_and(|(_, calls)| calls.iter().any(|(name, _)| name == "wake_up"));
    for text in [
        "<uncensored_tool_call>\n<function_name=wake_up>\n</function_name>\n</uncensored_tool_call>",
        r#"<uncensored_tool_call>{"name": "wake_up"}</uncensored_tool_call>"#,
        "<uncensored_tool_call>{name: wake_up, arguments: {}}</uncensored_tool_call>",
        "<uncensored_tool_call>wake_up()</uncensored_tool_call>",
        "<uncensored_tool_call>{wake_up}</uncensored_tool_call>\n<em>Bonne nuit</em>",
        "<wake_up_call>\n</wake_up_call>",
        "<wake_up>Je me réveille.</wake_up>",
        "<Bash><command>ls</command></Bash>\n<wake_up/>",
        r#"<tools>{"name": "Bash", "arguments": {"command": "ls"}} {"name": "wake_up"}</tools>"#,
    ] {
        assert!(wakes(text), "{text}");
    }
    for text in [
        "<tool_call>I will explore, then wake_up, and finish.</tool_call>",
        "<tool_call><Bash><command>ls</command></Bash> puis `wake_up`</tool_call>",
        "<tool_call>D'abord <Bash><command>ls</command></Bash> puis <wake_up/></tool_call>",
        "<tool_call>{\"command\": \"ls\"} et enfin : wake_up</tool_call>",
    ] {
        assert!(!wakes(text), "{text}");
    }
}

#[test]
fn a_command_keeps_its_own_markup_keys_and_function_names() {
    let command = r#"echo '<b>Read</b>' "command: x" | grep -c file_path"#;
    let expected = Some(("Bash".to_owned(), json!({"command": command})));
    let json = json!({"name": "Bash", "arguments": {"command": command}});
    assert_eq!(only(&json.to_string()), expected);
    let invoke = format!("<invoke name=\"Bash\"><parameter name=\"command\">{command}</parameter></invoke>");
    assert_eq!(only(&invoke), expected);
    let own = format!("<Bash><command>{command}</command><timeout>9</timeout></Bash>");
    assert_eq!(only(&own), Some(("Bash".to_owned(), json!({"command": command, "timeout": 9}))));
}

#[test]
fn a_command_in_a_code_block_is_a_call_only_for_a_reader_with_a_shell() {
    let text = "J'explore.\n\n```bash\nls /a\nls /b\n```\n\nPuis je lis.";
    let input = json!({"command": "ls /a\nls /b", "description": "J'explore."});
    let call = ("Bash".to_owned(), input.as_object().unwrap().clone());
    assert_eq!(read(text), Some(("J'explore.".to_owned(), vec![call])));
    for shown in ["```python\nprint(1)\n```", "```\nls\n```", "```bash\n```"] {
        assert_eq!(read(shown), None, "{shown}");
    }
    assert_eq!(WrittenCallReader::new(&functions()).read(&said(text)), None);
}

#[test]
fn thoughts_in_a_tag_yield_the_command_they_end_in() {
    let thoughts = "Okay, I use Bash, then Read the image: `Read`.\nThen `wake_up`, and finish.";
    assert_eq!(made(&format!("{OPENING}\n{thoughts}{CLOSING}")), [("Read".into(), None)]);
    let text = format!("Je décode.\n{OPENING}\n{thoughts}\n```bash\nls\n```\nThen wake_up.{CLOSING}");
    assert_eq!(read(&text).unwrap().0, "Je décode.");
    assert_eq!(made(&text), [("Bash".into(), Some("ls".into()))]);
}

#[test]
fn a_tag_closed_by_another_name_leaves_nothing_behind() {
    let call = |command: &str, close: &str| {
        format!("<Bash>\n<command>\n{command}\n</command>\n<description>\nCheck\n</{close}>\n</Bash>\n")
    };
    let text = format!("{OPENING}\n{}{}{CLOSING}", call("a | b", "command"), call("c", "x"));
    let inputs: Vec<Value> = read(&text).unwrap().1.into_iter().map(|(_, input)| input.into()).collect();
    let check = |command: &str| json!({"command": command, "description": "Check"});
    assert_eq!(inputs, [check("a | b"), check("c")]);
    assert_eq!(only("<Bash><command>ls</cmd></Bash>"), Some(("Bash".into(), json!({"command": "ls"}))));
}

#[test]
fn a_required_caption_is_one_line_the_schema_accepts() {
    let caption = |text: &str| read(text).unwrap().1[0].1["description"].clone();
    assert_eq!(caption("<Bash><command>ls</command><description>Un\ndeux</description></Bash>"), "Un");
    let call = "<Bash><command>ls /a\nls /b</command></Bash>";
    assert_eq!(caption(call), "ls /a");
    assert_eq!(caption(&format!("Bon.\nJe liste tout ce dossier.\n\n{call}")), "Je liste tout ce dos");
    let functions = functions();
    let plain = WrittenCallReader::new(&functions).read(&said(call)).unwrap();
    assert_eq!(plain.calls[0].arguments, r#"{"command":"ls /a\nls /b"}"#);
}

#[test]
fn a_call_left_unfinished_is_tried_with_what_it_has() {
    assert_eq!(made(&format!("{OPENING}<Bash><command>ls")), [("Bash".into(), Some("ls".into()))]);
    // What only names its function lets the function say what is missing.
    assert_eq!(made(&format!("{OPENING}<Bash>")), [("Bash".into(), None)]);
}

#[test]
fn text_that_names_no_function_is_no_call() {
    for text in [
        "Bonjour Bash",
        "<uncensored_tool_call>",
        "<uncensored_tool_call>Bonjour",
        "<function_results><div>Bash</div>HTTP/2 200</function_results>",
    ] {
        assert_eq!(read(text), None, "{text}");
    }
}

#[test]
fn calls_are_numbered_the_reasoning_kept_and_a_real_call_left_alone() {
    let functions = functions();
    let reader = WrittenCallReader::new(&functions);
    let text = "<Read><file_path>a</file_path></Read><Read><file_path>b</file_path></Read>";
    let written = ModelMessage { content: text.into(), reasoning: "Two.".into(), calls: Vec::new() };
    let made = reader.read(&written).unwrap();
    let ids: Vec<_> = made.calls.iter().map(|call| call.id.as_str()).collect();
    assert_eq!((ids, made.reasoning.as_str()), (vec!["call_0", "call_1"], "Two."));
    assert_eq!(reader.read(&made), None);
    let real = FunctionCall { id: "call_0".into(), name: "Read".into(), arguments: "{}".into() };
    assert_eq!(reader.read(&ModelMessage { calls: vec![real], ..written }), None);
}
