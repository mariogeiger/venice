# Repository instructions

[`SOUL.md`](SOUL.md) states the mission and the design rules. Read it before
changing a type.

## Checks

Before every commit:

- `cargo fmt --all -- --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo doc --no-deps` with no warnings
- `scripts/check-file-length-and-header`

`pre-commit install` runs the first two and the last.

## Adding a parameter or a model

1. Read its entry in Venice's
   [specification](https://api.venice.ai/doc/api/swagger.yaml) and in
   `GET /api/v1/models`.
2. Send it with a value whose effect cannot be missed: a cap of 20 tokens on a long
   story, a schema nothing in the question suggests. Ask several times: the same
   request can obey once and not the next time.
3. If it acts, it becomes a field. If it does not, it becomes a row in the table of
   the model's type. Date both.

The live tests send the main ignored parameters again. One that fails there has
begun to act and can be modeled.

## Live API

- The live tests read the key from the file `VENICE_API_KEY_FILE` names, or a
  git-ignored `.key`. Never print, log or commit a key.
- An Aion model takes 20 requests a minute per key. Leave room for whatever else
  uses the key.
- A captured body is never edited. It lies in `tests/captured/` next to the request
  that brought it.
- Never raise the temperature to 2 without cutting the stream: nothing else stops
  it.

## Versions

Pre-1.0: a breaking change bumps the minor. `Cargo.toml`, `Cargo.lock`,
`CHANGELOG.md` and `README.md` change in the same commit as the code.

Push only with the owner's authority.
