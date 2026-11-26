#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <RWKVAOT7> <RWKT>" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
home=$(mktemp -d "/tmp/rwkv4-XXXXXX")
trap 'rm -rf "$home"' EXIT
export HOME="$home"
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
    sleep 1
    "$root/build/rwkv7/rwkv7_input" \
        --session-id "$session" --tokenizer "$tokenizer" "$prompt"
    wait "$output_pid"
    wait "$backend_pid"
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
