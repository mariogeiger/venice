# Changelog

## 0.3.0 — 2026-12-24

### Added

- DeepSeek V4.1 Flash Uncensored, which obeys the same parameters as DeepSeek V4.1
  Flash 1214 Unrestricted and reads its prefix back from the cache more often.
- `DeepSeek::IMAGES_PER_MESSAGE`, the ten images Venice takes in one message.

### Changed

- `RequestError::TooManyImages`: a message that shows more is refused before Venice
  answers it with a 400.

## 0.2.0 — 2026-12-24

### Added

- `DeepSeek`, for DeepSeek V4.1 Flash 1214 Unrestricted, with what was measured to
  act on it: a token cap, no reasoning, a temperature, one call at a time, a web
  search, and a `Reply` that is free, an answer, JSON a schema holds, or a call.
- Images the user shows, as `Part`s of `Message::User`.
- `WrittenCallReader` reads the format DeepSeek writes its calls in.

### Changed

- `Message::User` holds `Part`s instead of a `String`.
- A `Request` takes any `Model`. `RequestError` replaces `NotAwaitingModel`, and
  also refuses an image Aion cannot see and a forced function nobody declared.
- The tool choice is a field of `Aion`; `Request::with_tool_choice` is gone. The
  model of a request is read with `Request::model`.
- The reasoning of a message that calls functions goes back to DeepSeek, which
  reads it. Aion is still sent none.

### Fixed

- A streamed frame that holds several pieces of one call decodes to one call.

## 0.1.1 — 2026-12-24

### Added

- `WrittenCallReader`, for who wants it: the calls Aion wrote in its text instead
  of making them, whatever the markup, become calls like the others.
- `Conversation::push` takes a message whoever says it.

### Changed

- `FunctionCall::decode_arguments` reads `null` as the empty object.

## 0.1.0 — 2026-12-24

Aion 3.5 and Aion 3.5 Mini through Venice's chat completions.

### Added

- `Aion`, with the parameters measured to act on both models: the temperature and
  the web search.
- `Conversation`, append-only, with functions, instructions along the way, and the
  choice of Venice's own system prompt.
- `Request`, with the tool choices `auto` and `none`, a cache key and streaming.
- `Settling` for streams and `Turn::from_body` for buffered bodies, which give the
  same `Turn`.
- `Usage`, `Cost` and `Prices`, exact to the picodollar.
- `ApiError`, for both shapes of error Venice sends.
