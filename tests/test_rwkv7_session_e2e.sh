#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <RWKVAOT7> <RWKT>" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
home=$(mktemp -d "/tmp/rwkv4-XXXXXX")
output_pid=
backend_pid=
cleanup() {
    for pid in "$output_pid" "$backend_pid"; do
        if [ -n "$pid" ]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    rm -rf "$home"
}
trap cleanup EXIT
export HOME="$home"
export MOIRAE_PATH="$home/.moirae"
export MOIRAE_RWKV7_WEIGHTS="$1"
export MOIRAE_RWKV7_METALLIB="$root/build/rwkv7/rwkv7_state.metallib"
export MOIRAE_RWKV7_MAX_GEN_TOKENS=2
tokenizer=$2
session=$("$root/build/rwkv7/rwkv7_session_create")

turn() {
    prompt=$1
    output="$home/reply-$2"
    "$root/build/rwkv7/rwkv7_output" \
        --session-id "$session" --tokenizer "$tokenizer" \
        >"$output" 2>"$home/output-$2.log" &
    output_pid=$!
    "$root/build/rwkv7/rwkv7_backend" \
        --session-id "$session" --shutdown-on-complete \
        >"$home/backend-$2.log" 2>&1 &
    backend_pid=$!
    attempts=0
    while [ ! -S "$home/.moirae/session/$session/backend.sock" ] ||
          [ ! -S "$home/.moirae/session/$session/output.sock" ]; do
        if ! kill -0 "$backend_pid" 2>/dev/null ||
           ! kill -0 "$output_pid" 2>/dev/null ||
           [ "$attempts" -ge 120 ]; then
            echo "RWKV-7 backend or output did not become ready" >&2
            return 1
        fi
        attempts=$((attempts + 1))
        sleep 1
    done
    "$root/build/rwkv7/rwkv7_input" \
        --session-id "$session" --tokenizer "$tokenizer" --prompt "$prompt"
    wait "$output_pid"
    output_pid=
    wait "$backend_pid"
    backend_pid=
    test -s "$output"
}

turn "Hello world" 1
test -s "$home/.moirae/session/$session/rwkv.state"
first_size=$(wc -c <"$home/.moirae/session/$session/rwkv.state")
turn "Continue" 2
second_size=$(wc -c <"$home/.moirae/session/$session/rwkv.state")
test "$first_size" -eq "$second_size"
"$root/build/rwkv7/rwkv7_session_status" --session-id "$session"
echo "RWKV-7 two-turn managed session passed; state bytes=$second_size"

# One persistent backend and streaming output serve back-to-back turns, as the
# Moirai coordinator uses them. The second prompt follows immediately and must
# be retried on NAK rather than rejected while the backend saves its state.
persistent=$("$root/build/rwkv7/rwkv7_session_create")
"$root/build/rwkv7/rwkv7_output" --session-id "$persistent" \
    --tokenizer "$tokenizer" --stream >"$home/stream-reply" 2>"$home/stream-output.log" &
output_pid=$!
"$root/build/rwkv7/rwkv7_backend" --session-id "$persistent" \
    >"$home/stream-backend.log" 2>&1 &
backend_pid=$!
attempts=0
while [ ! -S "$home/.moirae/session/$persistent/backend.sock" ] ||
      [ ! -S "$home/.moirae/session/$persistent/output.sock" ]; do
    kill -0 "$backend_pid" 2>/dev/null && kill -0 "$output_pid" 2>/dev/null ||
        { echo "persistent RWKV-7 processes exited early" >&2; exit 1; }
    attempts=$((attempts + 1))
    [ "$attempts" -lt 120 ] || { echo "persistent RWKV-7 start timed out" >&2; exit 1; }
    sleep 1
done
submit() {
    tries=0
    while [ "$tries" -lt 200 ]; do
        reply=$("$root/build/rwkv7/rwkv7_input" --session-id "$persistent" \
            --tokenizer "$tokenizer" --prompt "$1" | od -An -tx1 | tr -d ' \n')
        [ "$reply" = "06" ] && return 0
        [ "$reply" = "15" ] || { echo "prompt rejected ($reply)" >&2; return 1; }
        tries=$((tries + 1))
        sleep 0.05
    done
    echo "session stayed busy" >&2
    return 1
}
submit "Hello again"
submit "Continue again"
attempts=0
while [ "$(tr -cd '\027' <"$home/stream-reply" | wc -c)" -lt 2 ]; do
    kill -0 "$backend_pid" 2>/dev/null && kill -0 "$output_pid" 2>/dev/null ||
        { echo "persistent RWKV-7 processes stopped mid-session" >&2; exit 1; }
    attempts=$((attempts + 1))
    [ "$attempts" -lt 120 ] || { echo "second persistent reply timed out" >&2; exit 1; }
    sleep 1
done
# The model's closing ">" of the official "<think></think" prompt is not output.
if od -An -tx1 "$home/stream-reply" | tr -d ' \n' | grep -q '021e3e'; then
    echo "reply still begins with the template's closing bracket" >&2
    exit 1
fi
"$root/build/rwkv7/rwkv7_shutdown" --session-id "$persistent"
wait "$output_pid"
output_pid=
wait "$backend_pid"
backend_pid=
echo "RWKV-7 persistent back-to-back turns passed"

# A stop request ends a long reply early with a normal end-of-reply frame and
# leaves the session usable for the next turn.
stopped=$("$root/build/rwkv7/rwkv7_session_create")
MOIRAE_RWKV7_MAX_GEN_TOKENS=400 "$root/build/rwkv7/rwkv7_output" \
    --session-id "$stopped" --tokenizer "$tokenizer" --stream \
    >"$home/stop-reply" 2>"$home/stop-output.log" &
output_pid=$!
MOIRAE_RWKV7_MAX_GEN_TOKENS=400 "$root/build/rwkv7/rwkv7_backend" \
    --session-id "$stopped" >"$home/stop-backend.log" 2>&1 &
backend_pid=$!
attempts=0
while [ ! -S "$home/.moirae/session/$stopped/backend.sock" ] ||
      [ ! -S "$home/.moirae/session/$stopped/output.sock" ]; do
    kill -0 "$backend_pid" 2>/dev/null && kill -0 "$output_pid" 2>/dev/null ||
        { echo "stop-test RWKV-7 processes exited early" >&2; exit 1; }
    attempts=$((attempts + 1))
    [ "$attempts" -lt 120 ] || { echo "stop-test start timed out" >&2; exit 1; }
    sleep 1
done
persistent=$stopped
submit "Write a long story about a dragon."
attempts=0
while [ "$(wc -c <"$home/stop-reply")" -lt 40 ]; do
    attempts=$((attempts + 1))
    [ "$attempts" -lt 600 ] || { echo "no streamed reply before stop" >&2; exit 1; }
    sleep 0.05
done
"$root/build/rwkv7/rwkv7_send_stop" --session-id "$stopped"
attempts=0
while [ "$(tr -cd '\003\027' <"$home/stop-reply" | wc -c)" -lt 1 ]; do
    attempts=$((attempts + 1))
    [ "$attempts" -lt 600 ] || { echo "stopped reply never ended" >&2; exit 1; }
    sleep 0.05
done
[ "$(tr -cd '\027' <"$home/stop-reply" | wc -c)" -eq 0 ] ||
    { echo "stopped reply was truncated, not ended" >&2; exit 1; }
[ "$(wc -c <"$home/stop-reply")" -lt 900 ] ||
    { echo "stop request did not shorten the reply" >&2; exit 1; }
submit "Thanks"
attempts=0
while [ "$(tr -cd '\003\027' <"$home/stop-reply" | wc -c)" -lt 2 ]; do
    attempts=$((attempts + 1))
    [ "$attempts" -lt 1200 ] || { echo "turn after stop never ended" >&2; exit 1; }
    sleep 0.1
done
"$root/build/rwkv7/rwkv7_shutdown" --session-id "$stopped"
wait "$output_pid"
output_pid=
wait "$backend_pid"
backend_pid=
echo "RWKV-7 stop request ended a reply early and the session continued"

# The history resets once it holds MOIRAE_RWKV7_HISTORY_RESET_TOKENS tokens at
# the next prompt. The backend's saved state already covers every earlier token,
# so a conversation that resets must answer byte for byte like one that never does.
export MOIRAE_RWKV7_MAX_GEN_TOKENS=12
questions="Name a color.|Name a fruit.|Name an animal.|Name a city.|Name a river.|Name a tree."

history_line() {
    "$root/build/rwkv7/rwkv7_session_status" --session-id "$1" | grep '^History:'
}

# Each turn starts a new backend, so every reset is followed by a state reload.
restarting_conversation() {
    label=$1
    threshold=$2
    session=$("$root/build/rwkv7/rwkv7_session_create")
    eval "$label=\$session"
    export MOIRAE_RWKV7_HISTORY_RESET_TOKENS=$threshold
    n=0
    old_ifs=$IFS
    IFS='|'
    for question in $questions; do
        IFS=$old_ifs
        n=$((n + 1))
        turn "$question" "$label-$n"
    done
    IFS=$old_ifs
    cat "$home"/reply-"$label"-? >"$home/conversation-$label"
}

restarting_conversation never 8192
restarting_conversation reset 40
test "$(wc -c <"$home/conversation-never")" -gt 12
cmp "$home/conversation-never" "$home/conversation-reset" ||
    { echo "a conversation that reset its history answered differently" >&2; exit 1; }
history_line "$never" | grep -q 'reset 0 time' ||
    { echo "the control conversation reset its history" >&2; exit 1; }
history_line "$reset" | grep -Eq 'reset [2-9] time' ||
    { echo "the history was not reset at least twice" >&2; exit 1; }
echo "RWKV-7 restarts after history resets answered like the control: $(history_line "$reset")"

# One backend serves every turn, so it must adopt each reset between replies.
persistent_conversation() {
    label=$1
    threshold=$2
    persistent=$("$root/build/rwkv7/rwkv7_session_create")
    eval "$label=\$persistent"
    export MOIRAE_RWKV7_HISTORY_RESET_TOKENS=$threshold
    "$root/build/rwkv7/rwkv7_output" --session-id "$persistent" \
        --tokenizer "$tokenizer" --stream >"$home/stream-$label" 2>"$home/stream-$label.log" &
    output_pid=$!
    "$root/build/rwkv7/rwkv7_backend" --session-id "$persistent" \
        >"$home/stream-$label-backend.log" 2>&1 &
    backend_pid=$!
    attempts=0
    while [ ! -S "$home/.moirae/session/$persistent/backend.sock" ] ||
          [ ! -S "$home/.moirae/session/$persistent/output.sock" ]; do
        kill -0 "$backend_pid" 2>/dev/null && kill -0 "$output_pid" 2>/dev/null ||
            { echo "persistent RWKV-7 processes exited early" >&2; exit 1; }
        attempts=$((attempts + 1))
        [ "$attempts" -lt 120 ] || { echo "persistent RWKV-7 start timed out" >&2; exit 1; }
        sleep 1
    done
    replies=0
    old_ifs=$IFS
    IFS='|'
    for question in $questions; do
        IFS=$old_ifs
        submit "$question"
        replies=$((replies + 1))
        attempts=0
        while [ "$(tr -cd '\003\027' <"$home/stream-$label" | wc -c)" -lt "$replies" ]; do
            kill -0 "$backend_pid" 2>/dev/null ||
                { echo "persistent RWKV-7 backend stopped mid-conversation" >&2; exit 1; }
            attempts=$((attempts + 1))
            [ "$attempts" -lt 600 ] || { echo "persistent reply timed out" >&2; exit 1; }
            sleep 0.1
        done
    done
    IFS=$old_ifs
    "$root/build/rwkv7/rwkv7_shutdown" --session-id "$persistent" >/dev/null
    wait "$output_pid"
    output_pid=
    wait "$backend_pid"
    backend_pid=
}

persistent_conversation steady 8192
persistent_conversation rewound 40
cmp "$home/stream-steady" "$home/stream-rewound" ||
    { echo "a persistent backend answered differently after resets" >&2; exit 1; }
history_line "$steady" | grep -q 'reset 0 time' ||
    { echo "the persistent control reset its history" >&2; exit 1; }
history_line "$rewound" | grep -Eq 'reset [2-9] time' ||
    { echo "the persistent history was not reset at least twice" >&2; exit 1; }
echo "RWKV-7 persistent backend adopted history resets: $(history_line "$rewound")"
