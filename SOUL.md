# Soul

Represent Venice's chat completions in types that admit what acts on the model,
and nothing else.

## An ignored parameter is worse than a refused one

A refused parameter fails once, loudly. An ignored one succeeds, and the caller
goes on believing in a token cap or a schema that was never there. Venice relays
many makers' models through one shape, so its reference describes the shape and
its catalogue promises for each model things the model does not do.

So neither the reference nor a 200 is evidence here. The reference says what a
parameter would mean; only a changed answer says that it acts. A parameter enters
a model's type with the measurement that let it in, and one that was tried and did
nothing is named in that type's documentation with what came back.

## Models that obey the same parameters are one type

The parameters are the type and the model is a value of it. A model that obeys
others gets a type of its own. None is widened to fit another.

## An invariant is held by the type, or it is not held

A closed vocabulary is an enum. An order between messages is a conversation with
private fields that refuses the wrong one. Each claim that something cannot be
written is a `compile_fail` doctest.

## The prefix only grows

Venice renders the functions, the system prompt, then the messages, and caches the
longest prefix it has seen. A conversation fixes the first two and appends to the
third.

## A stream is a sum

Chunks compose, so accumulating is addition and the cuts between frames mean
nothing. Only a sum that holds its finish reason and its usage is a turn.

## A text is not a call until the caller says so

Aion writes calls it does not make. Reading them is a guess, and only the caller
knows whether a text that shows a command means to run it. So a turn holds what
Venice reported, and the guess is a tool apart that nothing here applies.

## Money is an integer

Every price is a whole number of picodollars per token. A cost is computed
exactly and compared with the reported one by equality.

## Both directions, no transport

The crate writes a body and reads what comes back. The HTTP client, retries, rate
limits and what to do about a poor answer are the caller's.
