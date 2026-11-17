# Moirae transport protocol

How a client talks to a Moirae session: the bytes it writes to the input
frontend, the bytes it reads back, and what the three processes of a session
say to each other. It applies to every model; the frontends are one program
built per model.

```
            prompt bytes                 control frames               control frames
 client ──────────────────▶ input ─────────────────────▶ backend ─────────────────────▶ output ──▶ client
        ◀──────────────────  frontend      (datagram)                 (datagram)        frontend   reply bytes
          ACK / NAK / CAN       │                            │                              │
                                └────── session history (shared file of token IDs) ─────────┘
```

Prompt and reply text travel as bytes framed by ASCII control characters.
Standard input and standard output of the two frontends carry nothing but
this protocol; progress and error messages for a person go to standard error.
Between the processes, tokens are never copied: they live in the session's
shared history, and small datagrams say which part of it to read.

## Control characters

| Byte | Name | Client → input frontend | Input frontend → client | Output frontend → client |
| --- | --- | --- | --- | --- |
| `0x01` | SOH | several messages follow | | |
| `0x02` | STX | a message starts | | a reply starts |
| `0x03` | ETX | the message ends | | the model ended the reply |
| `0x04` | EOT | no more messages | | the reply was cut off |
| `0x06` | ACK | | prompt accepted | |
| `0x15` | NAK | | history busy, retry | |
| `0x18` | CAN | | message rejected | the backend failed |
| `0x1A` | SUB | ends an escape | | a control token or escape ends |
| `0x1D` | GS | reserved (control token) | | a control token starts |
| `0x1E` | RS | an escaped byte follows | | an escaped byte follows |
| `0x1F` | US | reserved (token ID) | | |

The eight bytes in the first column that have a meaning on the way in (SOH,
STX, ETX, EOT, SUB, GS, RS, US) are the **framing bytes**. User text must not
contain them as such.

**Escape.** In both directions a framing byte that is meant as text is
written `RS byte SUB`: after RS, the next byte is text whatever its value,
and SUB must follow. Replies also escape CAN this way.

## Sending prompts

The input frontend takes one user turn at a time. It adds the model's chat
template itself; the client sends only the user's text.

### `--prompt`

```
<model>_input_frontend --session-id <id> --prompt "<text>"
```

One prompt, then exit. The frontend writes one reply byte to standard
output, ACK, NAK or CAN as described below, and exits with status 0 only
after ACK. Text containing an unescaped framing byte gets CAN and an error
message; nothing is appended.

### Standard input

Without `--prompt` the frontend reads messages from standard input:

```
single   = STX text ETX
stream   = SOH { STX text ETX } EOT
```

- Without a leading SOH, the frontend handles the first message and exits:
  status 0 if it was accepted, non-zero otherwise.
- With SOH as the first byte, it keeps reading messages until EOT, then exits
  with status 0. End of input ends the stream the same way.
- Bytes outside a message are ignored, so messages may be separated by
  newlines.
- `text` is UTF-8 with no unescaped framing byte and no NUL. Together with
  the model's chat template it must stay under 16 KB.

Every message is answered with exactly one byte on standard output, in order:

| Reply | Meaning | What the client should do |
| --- | --- | --- |
| ACK | The prompt was appended to the history and the backend was notified. | Read the reply from the output frontend. |
| NAK | The history is in use: the backend is generating, or an earlier prompt is still waiting for it. Nothing was appended. | Send the message again later. |
| CAN | The message was rejected, or could not be delivered. Nothing usable was appended. | Do not retry unchanged; see standard error. |

CAN covers an unescaped framing byte, a malformed escape or a NUL in the
text, a text that is too long, a message cut short by end of input, a prompt that does not fit the context or
the history, a session that is not ready (for example after an error), and a
backend or output frontend that is not running. If standard input holds no
message at all, the frontend writes CAN and exits non-zero.

Started from a terminal without `--prompt`, the frontend prints its usage
instead of waiting.

```bash
printf '\x01\x02Hello\x03\x04' | build/qwen2.5/qwen_input_frontend --session-id "$SESSION_ID"
```

### Why framing bytes are rejected

Inside the frontend, the chat template and the user's text are joined into
one message that uses the reserved bytes:

```
message  = STX { segment } ETX
segment  = GS name SUB        a control token, by name, e.g. <|im_start|>
         | RS text SUB        plain text, tokenized by BPE
         | US digits SUB      a token ID in decimal
```

A framing byte inside user text would be read as part of this structure: it
could insert a real control token, or end the message before the assistant
header. An unescaped one is therefore rejected, never stripped. An escaped
one is placed in the text after the structure has been built and is never
parsed, so it reaches the tokenizer as an ordinary byte. Text that merely
looks like a control token, such as the characters `<|im_end|>`, is safe: it
is tokenized as ordinary text.

This internal form is not accepted from clients. Two of its limits are worth
knowing if that changes: a control-token name the model does not have is
dropped silently, and token ID 0 cannot be written.

## Reading replies

The output frontend writes each reply to standard output as

```
reply = STX { text | GS name SUB | RS byte SUB } ( ETX | EOT | CAN )
```

| End byte | Meaning |
| --- | --- |
| ETX | The model produced its end-of-sequence token. |
| EOT | The reply was cut off: the generation limit was reached, or the context or the history is full. |
| CAN | The backend failed while generating. |

- The end-of-sequence token is not printed.
- A reply with no text is still framed (`STX ETX`).
- Other control tokens the model generates, such as `<think>`, are written as
  `GS name SUB`, the same segment the input side uses, so a program can tell
  them from text that merely looks like one.
- For a person, the output frontend writes those tokens as text in ANSI
  colour escapes (`ESC [ 3x m … ESC [ 0 m`) instead. It does so when standard
  output is a terminal; `--color` and `--no-color` override that. The reply
  delimiters and escapes are the same in both modes.
- A model can generate a reserved byte as ordinary text. Each such byte is
  written as `RS byte SUB`: after RS, take the next byte as text whatever its
  value, then expect SUB. The escaped bytes are the eight framing bytes and
  CAN, so outside these three-byte escapes none of them ever appears in a
  reply with any meaning but the one in the table above.
- CAN is best effort. The usual failure mid-reply is losing the output
  socket, and then no end byte can arrive. Treat a stream that stops without
  an end byte as a failed reply.

### Turn-taking

One turn is: send a message, receive ACK, read the reply up to its end byte.
The backend releases the history just after it sends the end of a reply, so a
message sent the instant the end byte is read can still be answered NAK;
retry it. In 24 such attempts on three models none was.

## Between the processes

Each session has a directory `~/.moirae/session/<id>/` holding the token
history (`history.tokens`, 32-bit token IDs), its metadata (`context.meta`),
and two datagram sockets: `backend.sock` and `output.sock`.

### Control frame

Every datagram is one 24-byte frame, little-endian, packed
(`UDSControlFrame` in `include/shm_ipc_protocol.h`):

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 4 | command |
| 4 | 8 | session ID |
| 12 | 4 | token count, or token ID |
| 16 | 8 | offset into the history, in tokens |

Frames whose session ID is not the receiver's are ignored.

| Command | Value | From → to | Meaning |
| --- | ---: | --- | --- |
| `SUBMIT_PROMPT` | `0x01` | input → backend | `count` tokens were appended at `offset` |
| `ECHO_TOKEN` | `0x02` | backend → output | one generated token is at `offset` |
| `FREE_SESSION` | `0x04` | | defined, not used |
| `SHUTDOWN` | `0x08` | tool → backend, backend → output | stop |
| `ECHO_EOS` | `0x10` | backend → output | reply ended by the model; token ID given (ETX) |
| `ECHO_BEGIN` | `0x20` | backend → output | a reply starts (STX) |
| `ECHO_TRUNCATED` | `0x40` | backend → output | reply cut off (EOT) |
| `ECHO_ERROR` | `0x80` | backend → output | backend failed mid-reply (CAN) |

A reply is `ECHO_BEGIN`, zero or more `ECHO_TOKEN`, then exactly one of
`ECHO_EOS`, `ECHO_TRUNCATED` or `ECHO_ERROR`.

### Who may write the history

The metadata holds an owner (none, input or backend, with a process ID) and a
status. Both are changed with atomic compare-and-swap, which is what makes
ACK and NAK reliable:

1. The input frontend claims the history (owner none → input). If the owner
   is the backend or another input process, the answer is NAK.
2. It requires status `READY`, appends the prompt's tokens, sets
   `PROMPT_READY` and sends `SUBMIT_PROMPT`. The answer is ACK. The owner
   stays "input" until the backend takes over, which is why a second message
   sent before then gets NAK.
3. The backend claims the history (owner input → backend), sets `PROCESSING`,
   and appends generated tokens while it sends the reply frames.
4. The backend sets the final status (`READY`, `CONTEXT_FULL`, `HISTORY_FULL`
   or `ERROR`) and releases the history (owner → none).

### Shutdown

`<model>_shutdown --session-id <id>` sends `SHUTDOWN` to the backend and
waits for both sockets to disappear. The backend finishes, sends `SHUTDOWN`
to the output frontend and removes its socket; the output frontend drains the
frames it has already received, then removes its own. A backend started with
`--shutdown-on-complete` or `--shutdown-on-eos` ends the same way after a
reply.

## Not specified yet

- The reason for a CAN is only on standard error.
- There is no way to cancel a reply that is being generated.
- A client cannot supply its own system prompt or earlier turns; the template
  is fixed per model.
