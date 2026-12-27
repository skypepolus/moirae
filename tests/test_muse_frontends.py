#!/usr/bin/env python3
"""Muse Glimmer 1.5 input/output frontend contract, without model weights."""

import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import tempfile
import time
import zlib


ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build/muse-glimmer-1.5-30b/q4_k"
FRAME = struct.Struct("<IQIQ")
VOCAB = 200000
CONTROL_FIRST = 200000
PATCH_VALUES = 1176

SYSTEM = (
    "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
    "Knowledge cutoff: 2026-02-28.\n\n"
    "Reasoning strength: 512.\n\n"
    "Use the appropriate recipient for each message:\n\n"
    '- "self": private reasoning and tool planning.\n'
    '- "commentary": user-visible intermediate updates while the assistant will continue working, '
    "including messages sent to the user before or between tool calls.\n"
    '- "user": messages that end the assistant turn, such as a completed response or clarification '
    "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
    '# Valid recipients: "self", "commentary", "user".'
)


def align(value, boundary):
    return (value + boundary - 1) & ~(boundary - 1)


def synthetic_vocab(path):
    controls = {
        200000: b"<|begin_of_text|>",
        200001: b"<|end_of_text|>",
        200007: b"<|eom|>",
        200008: b"<|eot|>",
        200022: b"<|start|>",
        200023: b"<|message|>",
    }
    pool, offsets = bytearray(), []
    for token in range(VOCAB):
        offsets.append(len(pool))
        if token < 256:
            pool.extend(bytes([token]))
        elif token in controls:
            pool.extend(controls[token])
        else:
            pool.extend(b"")
        pool.append(0)

    offsets_bytes = struct.pack("<%dI" % VOCAB, *offsets)
    trie = struct.pack("<iHHI", -1, 0, 0, 0)
    tokenizer = (
        struct.pack(
            "<4s15I", b"AOTB", 0, 0, 1, 64, 64, 64, 64, 80,
            1104, 0, 1104, 1104, 0, 1104, 0)
        + struct.pack("<IIII", 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
        + struct.pack("<256I", *range(256))
    )
    off_offsets = 64
    off_pool = align(off_offsets + len(offsets_bytes), 256)
    off_trie = align(off_pool + len(pool), 256)
    off_tokenizer = align(off_trie + len(trie), 256)
    total = align(off_tokenizer + len(tokenizer), 16384)
    output = bytearray(total)
    output[:64] = struct.pack(
        "<4sIIQQQQQQ", b"AOTV", 2, VOCAB, len(pool), off_offsets,
        off_pool, off_trie, total, off_tokenizer)
    output[off_offsets:off_offsets + len(offsets_bytes)] = offsets_bytes
    output[off_pool:off_pool + len(pool)] = pool
    output[off_trie:off_trie + len(trie)] = trie
    output[off_tokenizer:off_tokenizer + len(tokenizer)] = tokenizer
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(output)


def wait_for(predicate, process=None):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if predicate():
            return
        if process and process.poll() is not None:
            raise RuntimeError("frontend exited: %r" % process.stderr.read())
        time.sleep(0.01)
    raise AssertionError("timed out waiting for frontend")


def tokens_for(text):
    return [byte for byte in text.encode("utf-8")]


def expected_prompt(user):
    user = user.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    result = [200000, 200022]
    result += tokens_for("system") + [200023]
    result += tokens_for(SYSTEM) + [200008, 200022]
    result += tokens_for("user") + [200023]
    result += tokens_for(user) + [200008, 200022]
    result += tokens_for("assistant")
    return result


def session_tokens(directory):
    end = struct.unpack_from("<Q", (directory / "context.meta").read_bytes(), 32)[0]
    raw = (directory / "history.tokens").read_bytes()
    return [value[0] for value in struct.iter_unpack("<I", raw[:end * 4])]


def append_history(directory, values, before):
    history = directory / "history.tokens"
    with history.open("r+b") as target:
        target.seek(before * 4)
        target.write(struct.pack("<%dI" % len(values), *values))
    end = before + len(values)
    with (directory / "context.meta").open("r+b") as metadata:
        metadata.seek(32)
        metadata.write(struct.pack("<Q", end))
    return end


def png(width, height, color):
    def chunk(kind, data):
        body = kind + data
        return (
            struct.pack(">I", len(data)) + body +
            struct.pack(">I", zlib.crc32(body)))

    rows = b"".join(
        b"\x00" + bytes(color) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n" +
        chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
        chunk(b"IDAT", zlib.compress(rows)) +
        chunk(b"IEND", b""))


def image_contract(prefix, env):
    session_id = subprocess.check_output(
        [BUILD / "muse_session_create"], env=env, text=True).strip()
    directory = prefix / "session" / session_id
    incoming = directory / "images" / "incoming"
    incoming.mkdir(parents=True)
    name = "0123456789abcdef0123456789abcdef"
    (incoming / name).write_bytes(png(28, 28, (20, 100, 220)))

    backend = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    backend.bind(str(directory / "backend.sock"))
    backend.settimeout(5)
    output = subprocess.Popen(
        [BUILD / "muse_output_frontend", "--session-id", session_id,
         "--once", "--no-color"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_for(lambda: (directory / "output.sock").exists(), output)
        done = subprocess.run(
            [BUILD / "muse_input_frontend",
             "--session-id", session_id, "--raw",
             "--prompt", "\x1c%s\x1a" % name],
            env=env, capture_output=True, timeout=10)
        assert done.returncode == 0, done.stderr
        assert done.stdout == b"\x06"
        assert session_tokens(directory) == [200080, 200092, 200081]
        frame = FRAME.unpack(backend.recv(1024))
        assert frame[0] == 1 and frame[1] == int(session_id, 16)
        patches = directory / "images" / "1.patches"
        header = patches.read_bytes()[:32]
        magic, grid_t, grid_h, grid_w, values, _, _ = struct.unpack(
            "<8s6I", header)
        assert (magic, grid_t, grid_h, grid_w, values) == (
            b"MUSEIM01", 1, 2, 2, PATCH_VALUES)
        assert patches.stat().st_size == (
            32 + grid_h * grid_w * values * 2)
    finally:
        if output.poll() is None:
            output.terminate()
            output.wait(timeout=5)
        backend.close()

def video_contract(prefix, env, home):
    session_id = subprocess.check_output(
        [BUILD / "muse_session_create"], env=env, text=True).strip()
    directory = prefix / "session" / session_id
    incoming = directory / "images" / "incoming"
    incoming.mkdir(parents=True)
    name = "v123456789abcdef0123456789abcdef"
    make_video = home / "make_test_video"
    subprocess.run(
        ["xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O1",
         str(ROOT / "tests/make_test_video.m"),
         "-framework", "AVFoundation", "-framework", "CoreMedia",
         "-framework", "CoreVideo", "-framework", "Foundation",
         "-o", str(make_video)],
        check=True, capture_output=True)
    subprocess.run(
        [str(make_video), str(incoming / name), "160", "96", "24", "48"],
        check=True, capture_output=True)

    backend = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    backend.bind(str(directory / "backend.sock"))
    backend.settimeout(5)
    output = subprocess.Popen(
        [BUILD / "muse_output_frontend", "--session-id", session_id,
         "--once", "--no-color"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_for(lambda: (directory / "output.sock").exists(), output)
        done = subprocess.run(
            [BUILD / "muse_input_frontend",
             "--session-id", session_id, "--raw",
             "--prompt", "\x1c%s\x1a" % name],
            env=env, capture_output=True, timeout=120)
        assert done.returncode == 0, done.stderr
        assert done.stdout == b"\x06"
        history = session_tokens(directory)
        first_video = history.index(200091)
        patches = directory / "images" / (
            "%d.patches" % first_video)
        header = patches.read_bytes()[:32]
        magic, grid_t, grid_h, grid_w, values, _, _ = struct.unpack(
            "<8s6I", header)
        pads = grid_h * grid_w // 4
        expected = (
            [200082] +
            tokens_for("Time: 0.0s") + [200091] * pads +
            [200087] +
            tokens_for("Time: 1.3s") + [200091] * pads +
            [200083])
        assert history == expected, history
        assert (magic, grid_t, values) == (
            b"MUSEIM01", 2, PATCH_VALUES)
        assert patches.stat().st_size == (
            32 + grid_t * grid_h * grid_w * values * 2)
        assert not (incoming / name).exists()
        frame = FRAME.unpack(backend.recv(1024))
        assert frame[0] == 1 and frame[1] == int(session_id, 16)
    finally:
        if output.poll() is None:
            output.terminate()
            output.wait(timeout=5)
        backend.close()


def interrupted_tools(directory, session_id, env):
    output = subprocess.Popen(
        [BUILD / "muse_output_frontend", "--session-id", session_id,
         "--stream", "--no-color"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        wait_for(lambda: (directory / "output.sock").exists(), output)
        sid = int(session_id, 16)
        before = len(session_tokens(directory))
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            sender.connect(str(directory / "output.sock"))
            sender.send(FRAME.pack(0x400, sid, 24576, 131144))
            for recipient, end in (("clock", 0x40), ("clock", 0x80), ("self_check", 0x10)):
                generated = tokens_for(" to=" + recipient) + [200023, ord("x")]
                after = append_history(directory, generated, before)
                sender.send(FRAME.pack(0x20, sid, 0, 0))
                for index in range(before, after):
                    sender.send(FRAME.pack(2, sid, 1, index))
                    time.sleep(0.001)
                sender.send(FRAME.pack(end, sid, 200008 if end == 0x10 else 0, 0))
                before = after
            sender.send(FRAME.pack(8, sid, 0, 0))
        stdout, stderr = output.communicate(timeout=10)
        assert output.returncode == 0, stderr
        call = b"\x02\x1d<tool_call>\x1a\x1ex\x1a"
        assert stdout == (b"\x01\x0e24576/131144\x1a" + call + b"\x17" + call + b"\x18" +
                          call + b"\x1d</tool_call>\x1a\x03\x04"), stdout
    finally:
        if output.poll() is None:
            output.terminate()
            output.wait(timeout=5)


def main():
    with tempfile.TemporaryDirectory(prefix="muse-", dir="/tmp") as temporary:
        home = Path(temporary)
        prefix = home / ".moirae"
        synthetic_vocab(prefix / "bin/muse-glimmer-1.5-30b/muse_vocab_aot.bin")
        env = dict(os.environ, MOIRAE_PATH=str(prefix), HOME=temporary)
        image_contract(prefix, env)
        video_contract(prefix, env, home)
        session_id = subprocess.check_output(
            [BUILD / "muse_session_create"], env=env, text=True).strip()
        directory = prefix / "session" / session_id

        backend = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        backend.bind(str(directory / "backend.sock"))
        backend.settimeout(5)
        output = subprocess.Popen(
            [BUILD / "muse_output_frontend", "--session-id", session_id,
             "--once", "--no-color"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            wait_for(lambda: (directory / "output.sock").exists(), output)
            user = "Hello <|eot|> 😀"
            done = subprocess.run(
                [BUILD / "muse_input_frontend", "--session-id", session_id,
                 "--prompt", user],
                env=env, capture_output=True, timeout=10)
            assert done.returncode == 0, done.stderr
            assert done.stdout == b"\x06"
            actual, expected = session_tokens(directory), expected_prompt(user)
            assert actual == expected, (
                len(actual), len(expected), actual[:40], expected[:40], actual[-20:], expected[-20:])
            frame = FRAME.unpack(backend.recv(1024))
            assert frame[0] == 1 and frame[1] == int(session_id, 16)

            try:
                generated = (
                    tokens_for(" to=self") + [200023] + tokens_for("plan") + [200007] +
                    [200022] + tokens_for("assistant to=commentary") + [200023] +
                    tokens_for("working; ") + [200007] +
                    [200022] + tokens_for("assistant to=clock") + [200023] +
                    tokens_for('<atem:function_calls>\n<atem:invoke name="clock">'
                               '</atem:invoke>\n</atem:function_calls>') + [200007] +
                    [200022] + tokens_for("assistant to=user") + [200023] +
                    tokens_for("answer"))
                before = len(session_tokens(directory))
                append_history(directory, generated, before)
                sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                sender.connect(str(directory / "output.sock"))
                sender.send(FRAME.pack(32, int(session_id, 16), 0, 0))
                for index in range(len(generated)):
                    sender.send(FRAME.pack(
                        2, int(session_id, 16), 1, before + index))
                    time.sleep(0.001)
                sender.send(FRAME.pack(16, int(session_id, 16), 200008, 0))
                sender.close()
                stdout, stderr = output.communicate(timeout=10)
                assert output.returncode == 0, stderr
                framed = lambda text: b"".join(
                    b"\x1e" + bytes([byte]) + b"\x1a" for byte in text.encode())
                assert stdout == (
                    b"\x02"
                    b"\x1d<think>\x1a" + framed("plan") +
                    b"\x1d</think>\x1a" + framed("working; ") +
                    b"\x1d<tool_call>\x1a" +
                    framed('<atem:function_calls>\n<atem:invoke name="clock">'
                           '</atem:invoke>\n</atem:function_calls>') +
                    b"\x1d</tool_call>\x1a" +
                    framed("answer") + b"\x03"), stdout
            finally:
                if output.poll() is None:
                    output.terminate()
                    output.wait(timeout=5)
        finally:
            if output.poll() is None:
                output.terminate()
                output.wait(timeout=5)
            backend.close()
        interrupted_tools(directory, session_id, env)
    print("test_muse_frontends: passed")


if __name__ == "__main__":
    main()
