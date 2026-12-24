# Changelog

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
