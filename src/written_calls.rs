//! Reads the calls a model wrote in its text instead of making them.
//!
//! Aion imitates the format its server would have read, GLM's
//! `<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value></tool_call>`,
//! with altered tags, mostly `<uncensored_tool_call>`, or with none around the
//! name, or borrows another model's, or shows the command in a code block. Venice
//! then reports `stop` and no call: 27 replies of Aion 3.5 Mini out of 230.
//! DeepSeek let its own format through, `<｜DSML｜ invoke name="…">`, in 2 replies
//! or more out of 24 that had to call a function (both measured 2026-12-24).
//!
//! So no markup is expected: the declared functions say which names and keys to
//! look for. What follows the calls was written before any result existed. It is
//! where the model invents them, so it is never kept.

use serde_json::{Map, Value};

use crate::message::{FunctionCall, ModelMessage};
use crate::tools::Function;

/// What the name of a tag that opens a call holds, unless it is a function's.
const CALLING: [&str; 4] = ["tool", "function", "invoke", DSML];
/// What DeepSeek puts before the name of each of its tags: `<｜DSML｜ calls>`.
const DSML: &str = "｜DSML｜";
/// What the name of a tag that holds what a call returned has: the model
/// invented it, since nothing has run yet.
const RETURNING: [&str; 3] = ["result", "response", "output"];
/// The languages of a code block that shows a command.
const SHELLS: [&str; 3] = ["bash", "sh", "shell"];

/// Reads written calls, for a caller that wants them run.
///
/// Nothing else in this crate uses it. A text that shows a call may only talk
/// about one, and only the caller knows when it means to run it.
///
/// A call read wrong is a call like any other: its function refuses it, and the
/// model corrects itself. A function that requires no argument refuses nothing,
/// so it is called only where its name is no word of a sentence.
///
/// ```
/// use venice::message::ModelMessage;
/// use venice::tools::Function;
/// use venice::written_calls::WrittenCallReader;
///
/// let schema = serde_json::json!({"type": "object", "required": ["command"],
///     "properties": {"command": {"type": "string"}}});
/// let run = [Function::new("run", "Run a command.", schema.as_object().unwrap().clone())];
/// let content = "I list.\n<uncensored_tool_call><run><command>ls</command></run></uncensored_tool_call>";
/// let said = ModelMessage { content: content.into(), ..Default::default() };
///
/// let made = WrittenCallReader::new(&run).read(&said).unwrap();
/// assert_eq!(made.content, "I list.");
/// assert_eq!(made.calls[0].name, "run");
/// assert_eq!(made.calls[0].decode_arguments()?["command"], "ls");
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct WrittenCallReader<'a> {
    functions: &'a [Function],
    shell: Option<(&'a str, &'a str)>,
    caption: Option<&'a str>,
}

/// What stands together as one call, before anything says that it is one.
struct Candidate<'a> {
    function: Option<&'a Function>,
    given: Map<String, Value>,
    /// Whether only markup comes before it.
    opens: bool,
    /// Whether its function names the tag it stands in: `<wake_up/>`.
    by_tag: bool,
}

/// What a text holds that makes calls, all else being markup or thoughts.
#[derive(Clone, Copy)]
enum Mark<'a> {
    Name(&'a Function),
    Key(&'a str),
    /// A tag that closes a call.
    Closing,
    /// A tag that opens what a call returned.
    Returned,
}

/// Where all that matters stands in a text, found once, in the order it stands.
struct Marks<'a> {
    marks: Vec<(usize, Mark<'a>)>,
    /// Where calls open, by a tag or by a name without one.
    openings: Vec<usize>,
}

/// Where the value of a key starts, and what tells its end.
enum Opened<'t> {
    Json(&'t str),
    Tagged { key_tag: &'t str, tag: &'t str, inside: &'t str },
}

/// A call as read, its arguments not yet written as JSON.
struct Read<'a> {
    function: &'a Function,
    input: Map<String, Value>,
}

impl<'a> WrittenCallReader<'a> {
    /// A reader of calls to these functions, written in tags.
    pub const fn new(functions: &'a [Function]) -> Self {
        Self { functions, shell: None, caption: None }
    }

    /// The same reader, for which a `bash`, `sh` or `shell` code block is a call
    /// of `function` too, with the block as its `argument`.
    pub const fn with_shell(mut self, function: &'a str, argument: &'a str) -> Self {
        self.shell = Some((function, argument));
        self
    }

    /// The same reader, for which `argument` only tells people what a call does.
    /// Where a function requires it, a call always gets one, on a single line of
    /// the length its schema allows: its own, else what the model said just
    /// before, else the first line of what it gives.
    pub const fn with_caption(mut self, argument: &'a str) -> Self {
        self.caption = Some(argument);
        self
    }

    /// What the model said with the calls it wrote made, or `None` when it made
    /// calls already or wrote none.
    ///
    /// The content keeps only what comes before the calls. The calls are
    /// numbered as Aion numbers its own, from `call_0`.
    pub fn read(&self, said: &ModelMessage) -> Option<ModelMessage> {
        if !said.calls.is_empty() {
            return None;
        }
        let text = said.content.as_str();
        let marks = self.marks(text);
        let tag = marks.openings.first().copied().unwrap_or(text.len());
        let tagged = self.tagged_calls(text, tag, &marks);
        // A tag may hold only the model's thoughts, which name functions and end
        // in a block with the command they come to: the block is then the call.
        let gives_something = tagged.iter().any(|call| !call.input.is_empty());
        let block = (!gives_something).then(|| self.shell_block(text)).flatten();
        let (start, calls) = match block {
            Some((block, call)) => (tag.min(block), vec![call]),
            None => (tag, tagged),
        };
        let before = text[..start].trim_end();
        let calls: Vec<_> = calls
            .into_iter()
            .map(|call| self.captioned(call, before))
            .enumerate()
            .map(|(index, call)| FunctionCall {
                id: format!("call_{index}"),
                name: call.function.name.clone(),
                arguments: Value::Object(call.input).to_string(),
            })
            .collect();
        if calls.is_empty() {
            return None;
        }
        Some(ModelMessage { content: before.into(), reasoning: said.reasoning.clone(), calls })
    }

    /// The calls that stand from `from` on, up to anything else than a call, or the
    /// first one refused for want of all its function requires, which then says so.
    fn tagged_calls(&self, text: &str, from: usize, marks: &Marks<'a>) -> Vec<Read<'a>> {
        let (candidates, outside) = self.candidates(text, from, marks);
        let only_markup = holds_no_word(&outside);
        let calls: Vec<_> = candidates
            .iter()
            .filter_map(|candidate| {
                let function = candidate.function.filter(|function| match required(function).next() {
                    Some(_) => self.gives_what_it_requires(&candidate.given, function),
                    None => candidate.opens && (candidate.by_tag || only_markup),
                });
                let function = function.or_else(|| self.fitting(&candidate.given))?;
                let given = candidate.given.clone().into_iter();
                Some(Read { function, input: given.filter(|(key, _)| takes(function, key)).collect() })
            })
            .collect();
        if !calls.is_empty() {
            return calls;
        }
        let mut named = candidates.iter().filter_map(|candidate| candidate.function);
        let refused = named.find(|function| required(function).next().is_some());
        refused.map(|function| Read { function, input: Map::new() }).into_iter().collect()
    }

    /// What may be calls from `from` on, and all that stands outside of what they
    /// give.
    ///
    /// A call starts where a function is named, or a key given again. What a key
    /// is given is never searched: a command may hold any markup.
    fn candidates(&self, text: &str, mut from: usize, marks: &Marks<'a>) -> (Vec<Candidate<'a>>, String) {
        let keys = self.every_key();
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut outside = String::new();
        for &(at, mark) in &marks.marks {
            let Some(before) = text.get(from..at) else { continue };
            let last = candidates.last_mut();
            match mark {
                Mark::Name(function) => {
                    outside.push_str(before);
                    let by_tag = text[..at].ends_with('<');
                    match last {
                        Some(last) if last.function.is_none() && last.given.keys().all(|key| takes(function, key)) => {
                            last.function = Some(function);
                        }
                        Some(last) if last.given.is_empty() && last.function == Some(function) => {
                            last.by_tag |= by_tag;
                        }
                        _ => candidates.push(Candidate {
                            function: Some(function),
                            given: Map::new(),
                            opens: holds_no_word(&outside),
                            by_tag,
                        }),
                    }
                    from = at + function.name.len();
                }
                Mark::Key(key) => {
                    let Some((value, end)) = self.value(text, at, key, &keys, marks) else { continue };
                    // Not the start of the tag or of the string that holds the key.
                    let open = before.rfind('<').filter(|at| !before[*at..].contains('>'));
                    outside.push_str(before[..open.unwrap_or(before.len())].trim_end_matches('"'));
                    outside.push(' ');
                    match last {
                        Some(last) if self.goes_on(last, key) => {
                            last.given.insert(key.into(), value);
                        }
                        _ => candidates.push(Candidate {
                            function: None,
                            given: Map::from_iter([(key.to_owned(), value)]),
                            opens: false,
                            by_tag: false,
                        }),
                    }
                    from = end;
                }
                Mark::Closing => {
                    outside.push_str(before);
                    let next = after_closing_tags(text, at);
                    let tag = text[next..].strip_prefix('<').map_or("", tag_name);
                    let whole = last.is_some_and(|last| last.is_whole());
                    if tag.is_empty() || whole && !self.opens_a_call(tag) {
                        return (candidates, outside);
                    }
                    from = next;
                }
                Mark::Returned => {
                    outside.push_str(before);
                    return (candidates, outside);
                }
            }
        }
        outside.push_str(&text[from..]);
        (candidates, outside)
    }

    /// All the marks of `text`.
    fn marks(&self, text: &str) -> Marks<'a> {
        let in_closing_tag = |at: &usize| text[..*at].ends_with("</");
        let mut keys: Vec<(usize, &'a str)> = Vec::new();
        for (key, _) in self.functions.iter().filter_map(properties).flatten() {
            if !keys.iter().any(|(_, known)| known == key) {
                keys.extend(words(text, key).into_iter().filter(|at| !in_closing_tag(at)).map(|at| (at, key.as_str())));
            }
        }
        keys.sort_unstable();
        let mut marks: Vec<(usize, Mark)> = Vec::new();
        let mut openings: Vec<usize> = Vec::new();
        for function in self.functions {
            let untagged = text.match_indices(function.name.as_str()).map(|(at, _)| at);
            let untagged: Vec<_> = untagged.filter(|at| self.opens_untagged(text, *at, function, &keys)).collect();
            openings.extend(&untagged);
            let alone = words(text, &function.name).into_iter();
            let alone = alone.filter(|at| !in_closing_tag(at) && stands_as_a_name(text, *at));
            marks.extend(alone.chain(untagged).map(|at| (at, Mark::Name(function))));
        }
        marks.extend(keys.into_iter().map(|(at, key)| (at, Mark::Key(key))));
        for (at, tag) in tags(text) {
            if holds_a_return(tag) {
                marks.push((at, Mark::Returned));
            } else if self.opens_a_call(tag) {
                openings.push(at);
            }
        }
        let closing = text.match_indices("</").filter(|(at, _)| self.opens_a_call(tag_name(&text[at + 2..])));
        marks.extend(closing.map(|(at, _)| (at, Mark::Closing)));
        marks.sort_by_key(|(at, _)| *at);
        openings.sort_unstable();
        Marks { marks, openings }
    }

    /// The value of the `key` that stands at `at`, and where it ends.
    fn value(
        &self,
        text: &str,
        at: usize,
        key: &str,
        keys: &Map<String, Value>,
        marks: &Marks,
    ) -> Option<(Value, usize)> {
        let (key_tag, tag, inside) = match opened(text, at, key)? {
            Opened::Json(json) => {
                let (value, rest) = self.json_value(json)?;
                return Some((value, text.len() - rest.len()));
            }
            Opened::Tagged { key_tag, tag, inside } => (key_tag, tag, inside),
        };
        let start = text.len() - inside.len();
        let next_key = next_key(inside, key_tag, key, keys).map(|at| start + at);
        let closing = format!("</{tag}>");
        // Unless the next key opens first, which leaves this value open.
        if let Some(length) = inside[..next_key.unwrap_or(text.len()) - start].find(&closing) {
            let value = typed(inside[..length].trim(), &keys[key]);
            return Some((value, start + length + closing.len()));
        }
        // A value left open runs to the next key or call, or to the end, less
        // the tags that close it by another name.
        let next_call = marks.openings.get(marks.openings.partition_point(|at| *at < start)).copied();
        let end = next_key.into_iter().chain(next_call).min().unwrap_or(text.len());
        let mut value = text[start..end].trim();
        let closes = |tag: &str| tag.strip_suffix('>').is_some_and(|name| tag_name(name) == name);
        while let Some((before, _)) = value.rsplit_once("</").filter(|(_, tag)| closes(tag)) {
            value = before.trim_end();
        }
        Some((typed(value, &keys[key]), end))
    }

    /// The JSON value that opens `text`, and what follows it. A string may hold
    /// raw line breaks, and be left open up to the end of its call.
    fn json_value<'t>(&self, text: &'t str) -> Option<(Value, &'t str)> {
        let mut values = serde_json::Deserializer::from_str(text).into_iter();
        if let Some(Ok(value)) = values.next() {
            return Some((value, &text[values.byte_offset()..]));
        }
        let text = text.strip_prefix('"')?;
        let mut escaped = false;
        let end = text.find(|c| {
            let closes = c == '"' && !escaped;
            escaped = c == '\\' && !escaped;
            closes
        });
        let (string, rest) = match end {
            Some(end) => (&text[..end], &text[end + 1..]),
            None => text.split_at(self.closing_tag(text).unwrap_or(text.len())),
        };
        let one_line = string.replace('\n', "\\n").replace('\r', "\\r").replace('\t', "\\t");
        let read = serde_json::from_str(&format!("\"{one_line}\""));
        Some((read.unwrap_or_else(|_| string.into()), rest))
    }

    /// Where the first code block that shows a command starts, and the call that
    /// runs it.
    fn shell_block(&self, text: &str) -> Option<(usize, Read<'a>)> {
        let (name, argument) = self.shell?;
        let function = self.functions.iter().find(|function| function.name == name)?;
        text.match_indices("```").find_map(|(at, fence)| {
            let after = &text[at + fence.len()..];
            // The block keeps its first line break, which may be its last too.
            let (language, block) = after.split_at(after.find('\n')?);
            let language = language.trim().to_ascii_lowercase();
            let command = block.split("\n```").next()?.trim();
            let input = || Map::from_iter([(argument.to_owned(), command.into())]);
            let shows = SHELLS.contains(&language.as_str()) && !command.is_empty();
            shows.then(|| (at, Read { function, input: input() }))
        })
    }

    /// The call with the caption its function requires, if it gives anything.
    fn captioned(&self, mut call: Read<'a>, before: &str) -> Read<'a> {
        let requires = |caption: &&str| required(call.function).any(|key| key == *caption);
        let Some(caption) = self.caption.filter(requires) else { return call };
        let own = call.input.remove(caption);
        let Some(given) = call.input.values().find_map(Value::as_str) else { return call };
        let lines = |text| str::lines(text).map(str::trim).filter(|line| !line.is_empty());
        let own = own.as_ref().and_then(Value::as_str).unwrap_or_default();
        let line = lines(own).next().or_else(|| lines(before).next_back());
        let line = line.or_else(|| lines(given).next()).unwrap_or_default();
        let longest = properties(call.function).and_then(|keys| keys[caption]["maxLength"].as_u64());
        let longest = longest.map_or(usize::MAX, |longest| longest as usize);
        let line: String = line.chars().filter(|c| !c.is_control()).take(longest).collect();
        call.input.insert(caption.into(), line.into());
        call
    }

    /// The keys of all functions, each with the schema of the first that has it.
    fn every_key(&self) -> Map<String, Value> {
        let mut keys = Map::new();
        for (key, schema) in self.functions.iter().filter_map(properties).flatten() {
            keys.entry(key).or_insert_with(|| schema.clone());
        }
        keys
    }

    fn gives_what_it_requires(&self, given: &Map<String, Value>, function: &Function) -> bool {
        required(function).any(|key| Some(key) != self.caption && given.contains_key(key))
    }

    /// The function that lacks the least of what it requires, among those given
    /// some.
    fn fitting(&self, given: &Map<String, Value>) -> Option<&'a Function> {
        let given_some = self.functions.iter().filter(|function| self.gives_what_it_requires(given, function));
        given_some.min_by_key(|function| required(function).filter(|key| !given.contains_key(*key)).count())
    }

    /// Whether `key` may be one more of what a candidate gives, and not of the
    /// next call.
    fn goes_on(&self, candidate: &Candidate<'a>, key: &str) -> bool {
        let given = &candidate.given;
        let function = candidate.function.or_else(|| self.fitting(given));
        let is_foreign = |function| !takes(function, key) && self.gives_what_it_requires(given, function);
        !given.contains_key(key) && !function.is_some_and(is_foreign)
    }

    /// Whether the function's name that stands at `at` opens a call without a tag:
    /// the first of the `keys` after it is one it requires, given a value, with
    /// nothing but markup between them: `Bash<arg_key>command<arg_value>ls`. The
    /// tags around a call are then missing, so its name may touch what precedes.
    fn opens_untagged(&self, text: &str, at: usize, function: &Function, keys: &[(usize, &str)]) -> bool {
        let named = at + function.name.len();
        let Some((at, key)) = keys.get(keys.partition_point(|(at, _)| *at < named)) else { return false };
        let between = &text[named..*at];
        between.trim_start().starts_with(['<', '{', '('])
            && Some(*key) != self.caption
            && required(function).any(|required| required == *key)
            && holds_no_word(between)
            && opened(text, *at, key).is_some()
    }

    /// Whether a tag is a function's, by its name alone or joined to more words,
    /// or says that it calls one.
    fn opens_a_call(&self, tag: &str) -> bool {
        let names_one = || self.functions.iter().any(|function| !words(tag, &function.name).is_empty());
        !holds_a_return(tag) && (CALLING.iter().any(|word| tag.contains(word)) || names_one())
    }

    /// Where the first tag that closes a call stands.
    fn closing_tag(&self, text: &str) -> Option<usize> {
        let mut closing = text.match_indices("</").map(|(at, _)| at);
        closing.find(|at| self.opens_a_call(tag_name(&text[at + 2..])))
    }
}

impl Candidate<'_> {
    /// Whether nothing more is expected of it.
    fn is_whole(&self) -> bool {
        let requires_nothing = |function| required(function).next().is_none();
        !self.given.is_empty() || self.function.is_some_and(requires_nothing)
    }
}

fn properties(function: &Function) -> Option<&Map<String, Value>> {
    function.parameters.as_ref()?.get("properties")?.as_object()
}

fn takes(function: &Function, key: &str) -> bool {
    properties(function).is_some_and(|keys| keys.contains_key(key))
}

fn required(function: &Function) -> impl Iterator<Item = &str> {
    let keys = function.parameters.as_ref().and_then(|schema| schema.get("required")?.as_array());
    keys.into_iter().flatten().filter_map(Value::as_str)
}

/// Where the value of the `key` that stands at `at` starts: after `:` or `=`, or
/// in `<key>value</key>` and `<tag name="key" more="…">value</tag>`, else in a tag
/// of its own: `<k>key</k><v>value</v>`.
fn opened<'t>(text: &'t str, at: usize, key: &str) -> Option<Opened<'t>> {
    let after = text[at + key.len()..].trim_start_matches(['"', '\'']).trim_start();
    if let Some(json) = after.strip_prefix([':', '=']) {
        return Some(Opened::Json(json.trim_start()));
    }
    let tag = &text[text[..at].rfind('<')? + 1..];
    let key_tag = tag_name(tag);
    let (attributes, inside) = after.split_once('>')?;
    let same_tag =
        || !attributes.contains('<') && tag.split_once('>').is_some_and(|(_, rest)| rest.len() == inside.len());
    if attributes.is_empty() || attributes.contains('=') && same_tag() {
        return Some(Opened::Tagged { key_tag, tag: key_tag, inside });
    }
    let closed = after.strip_prefix("</").and_then(|tag| tag.split_once('>'));
    let value = closed.map_or(after, |(_, value)| value.trim_start());
    let (tag, inside) = value.strip_prefix('<')?.split_once('>')?;
    Some(Opened::Tagged { key_tag, tag: tag_name(tag), inside })
}

/// Every opening tag's place and name.
fn tags(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.match_indices('<').filter_map(|(at, _)| {
        let name = tag_name(&text[at + 1..]);
        (!name.is_empty()).then_some((at, name))
    })
}

/// The name that opens `text`, just after a tag's `<`, with DeepSeek's mark.
fn tag_name(text: &str) -> &str {
    let name = text.strip_prefix(DSML).map_or(text, str::trim_start);
    let end = name.find(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '-')));
    &text[..text.len() - name.len() + end.unwrap_or(name.len())]
}

fn holds_a_return(tag: &str) -> bool {
    RETURNING.iter().any(|word| tag.contains(word))
}

/// Where what follows the closing tags that stand at `at` starts.
fn after_closing_tags(text: &str, mut at: usize) -> usize {
    while text[at..].starts_with("</") {
        let end = text[at..].find('>').map_or(text.len(), |end| at + end + 1);
        at = text.len() - text[end..].trim_start().len();
    }
    at
}

/// Whether `text` is nothing but markup, quoted strings and keys.
fn holds_no_word(text: &str) -> bool {
    let (mut rest, mut bare) = (text, String::new());
    while let Some(at) = rest.find(['<', '"']) {
        bare.push_str(&rest[..at]);
        bare.push(' ');
        let close = if rest[at..].starts_with('<') { '>' } else { '"' };
        rest = rest[at + 1..].split_once(close).map_or("", |(_, rest)| rest);
    }
    bare.push_str(rest);
    // Only the value counts of what is written `key: value`.
    let mut values = bare.split(['{', '}', ',']).map(|part| {
        let pair = part.split_once(':').filter(|(key, _)| !key.trim().contains(char::is_whitespace));
        pair.map_or(part, |(_, value)| value)
    });
    !values.any(|value| value.contains(char::is_alphanumeric))
}

/// Whether what stands at `at` is a name, not a word of a sentence.
fn stands_as_a_name(text: &str, at: usize) -> bool {
    let before = text[..at].trim_end().chars().next_back();
    before.is_none_or(|c| !c.is_alphanumeric() && !matches!(c, '.' | ',' | ')'))
}

/// Where the next key opens, after a `key` that stands in a tag of this name.
fn next_key(text: &str, key_tag: &str, key: &str, keys: &Map<String, Value>) -> Option<usize> {
    let is_key = |tag: &str| tag == key_tag || (key_tag.eq_ignore_ascii_case(key) && keys.contains_key(tag));
    tags(text).find(|(_, tag)| is_key(tag)).map(|(at, _)| at)
}

/// Text as the schema's type, or as it stands when it is not of that type.
fn typed(text: &str, schema: &Value) -> Value {
    let is_text = match &schema["type"] {
        Value::Array(types) => types.iter().any(|t| t == "string"),
        one => one == "string",
    };
    let read = (!is_text).then(|| serde_json::from_str(text).ok());
    read.flatten().unwrap_or_else(|| text.into())
}

/// Every place where `word` stands alone, in any case. An underscore may join it
/// to what comes before a key or after a name: `Bash_command`.
fn words(text: &str, word: &str) -> Vec<usize> {
    let (text, word) = (text.to_ascii_lowercase(), word.to_ascii_lowercase());
    let places = text.match_indices(&word).map(|(at, _)| at);
    let stands_alone = |at: &usize| {
        let before = text[..*at].chars().next_back();
        let after = text[at + word.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    };
    places.filter(stands_alone).collect()
}
