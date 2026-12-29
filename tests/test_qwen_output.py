#!/usr/bin/env python3
"""Exercise per-session input/output sockets without model weights."""

import os
import pathlib
import select
import socket
import struct
import subprocess
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ROOT / "build/qwen2.5"
FRAME = struct.Struct("<IQIQ")


def wait_for(predicate, process=None):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return
        if process and process.poll() is not None:
            raise RuntimeError(f"frontend exited: {process.stderr.read()!r}")
        time.sleep(0.01)
    raise AssertionError("timed out waiting for frontend")


def main():
    with tempfile.TemporaryDirectory(prefix="mq-", dir="/tmp") as temp:
        home = pathlib.Path(temp)
        env = dict(os.environ, HOME=temp, MOIRAE_PATH=str(home / ".moirae"))
        vocab = home / ".moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin"
        vocab.parent.mkdir(parents=True)
        # Minimal version 2 vocabulary: two tokens ("Z", and one whose text holds
        # the protocol's ETX and GS bytes), an empty trie, and a tokenizer section
        # with no split stages, one empty merge slot and no byte tokens.
        tokenizer = (
            struct.pack("<4s15I", b"AOTB", 0, 0, 1, 64, 64, 64, 64, 80,
                        1104, 0, 1104, 1104, 0, 1104, 0)
            + b"\xff" * 16 + b"\xff" * 1024
        )
        vocab.write_bytes(
            struct.pack("<4sIIQQQQQQ", b"AOTV", 2, 2, 7, 60, 68, 75, 87 + len(tokenizer), 87)
            + struct.pack("<II", 0, 2) + b"Z\0a\x03\x1db\0" + struct.pack("<iHHI", -1, 0, 0, 0)
            + tokenizer
        )
        sessions = []
        outputs = []
        backends = []
        try:
            for color in ([], ["--color"]):
                sid = subprocess.check_output([BUILD / "qwen_session_create"], env=env,
                                              text=True).strip()
                directory = home / ".moirae/session" / sid
                backend = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                backend.bind(str(directory / "backend.sock"))
                backend.settimeout(5)
                backends.append(backend)
                output = subprocess.Popen(
                    [BUILD / "qwen_output_frontend", "--session-id", sid, *color], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                outputs.append(output)
                wait_for(lambda: (directory / "output.sock").exists(), output)
                sessions.append((sid, directory))

            missing_sid = subprocess.check_output(
                [BUILD / "qwen_session_create"], env=env, text=True
            ).strip()
            missing_dir = home / ".moirae/session" / missing_sid
            status = subprocess.check_output(
                [BUILD / "qwen_session_status", "--session-id", missing_sid],
                env=env, text=True,
            )
            assert "Model: qwen2.5-32b\n" in status
            assert "Precision: (unset)\n" in status
            missing = subprocess.run(
                [BUILD / "qwen_input_frontend", "--session-id", missing_sid,
                 "--prompt", "test"], env=env, capture_output=True, timeout=5,
            )
            assert missing.returncode != 0
            metadata = (missing_dir / "context.meta").read_bytes()
            assert struct.unpack_from("<Q", metadata, 32)[0] == 0
            assert struct.unpack_from("<I", metadata, 52)[0] == 0
            assert struct.unpack_from("<Q", metadata, 56)[0] == 0

            with (missing_dir / "context.meta").open("r+b") as metadata_file:
                metadata_file.seek(200)
                metadata_file.write(b"other-model\0")
            for frontend, args in (
                ("qwen_input_frontend", ["--prompt", "test"]),
                ("qwen_output_frontend", []),
            ):
                mismatched = subprocess.run(
                    [BUILD / frontend, "--session-id", missing_sid, *args],
                    env=env, capture_output=True, timeout=5,
                )
                assert mismatched.returncode != 0
                assert b"conversion is required" in mismatched.stderr
            metadata = (missing_dir / "context.meta").read_bytes()
            assert struct.unpack_from("<Q", metadata, 32)[0] == 0
            assert not (missing_dir / "output.sock").exists()

            for (sid, directory), backend in zip(sessions, backends):
                prompt = subprocess.run(
                    [BUILD / "qwen_input_frontend", "--session-id", sid, "--prompt", "test"],
                    env=env, capture_output=True, timeout=5,
                )
                assert prompt.returncode == 0, prompt.stderr
                frame = FRAME.unpack(backend.recv(1024))
                assert frame[0] == 1 and frame[1] == int(sid, 16)
                sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                sender.connect(str(directory / "output.sock"))
                sender.send(FRAME.pack(2, int(sid, 16), 1, 0))
                sender.close()

            # A control token is GS name SUB by default and coloured text with --color.
            for output, expected in zip(outputs, (b"\x1d<|im_start|>\x1a",
                                                  b"\x1b[31m<|im_start|>\x1b[0m")):
                wait_for(lambda: bool(select.select([output.stdout], [], [], 0)[0]), output)
                assert os.read(output.stdout.fileno(), 4096) == expected

            sid, directory = sessions[1]
            with (directory / "history.tokens").open("r+b") as history:
                history.truncate((32768 + 2) * 4)
                history.seek(32768 * 4)
                history.write(struct.pack("<II", 0, 1))
            with (directory / "context.meta").open("r+b") as metadata:
                metadata.seek(32)
                metadata.write(struct.pack("<Q", 32770))
            sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sender.connect(str(directory / "output.sock"))
            # Three replies: ended by the model (ETX), cut off (ETB) and failed (CAN),
            # each opened by STX. A frame for another session is ignored.
            sender.send(FRAME.pack(32, int(sid, 16), 0, 0))
            sender.send(FRAME.pack(2, int(sid, 16), 1, 32768))
            sender.send(FRAME.pack(2, int(sid, 16), 1, 32769))
            sender.send(FRAME.pack(16, int(sid, 16) ^ 1, 151645, 0))
            sender.send(FRAME.pack(16, int(sid, 16), 151645, 0))
            sender.send(FRAME.pack(32, int(sid, 16), 0, 0))
            sender.send(FRAME.pack(64, int(sid, 16), 0, 0))
            sender.send(FRAME.pack(32, int(sid, 16), 0, 0))
            sender.send(FRAME.pack(128, int(sid, 16), 0, 0))
            sender.send(FRAME.pack(8, int(sid, 16), 0, 0))
            sender.close()
            remaining, error = outputs[1].communicate(timeout=5)
            assert outputs[1].returncode == 0, error
            # Bytes that are not text are written US \xXX SUB, also with --color, which
            # writes the text itself bare instead of in RS ... SUB.
            assert remaining == (b"\x02Za\x1f\\x03\x1a\x1f\\x1D\x1ab\x03\x02\x17\x02\x18"), remaining
            assert b"Listening" in error
            assert b"<|im_end|>" not in remaining
            assert struct.unpack_from("<Q", (directory / "context.meta").read_bytes(), 32)[0] == 32770
            assert not (directory / "output.sock").exists()
            assert outputs[0].poll() is None

            def fresh_session():
                """A session whose backend and output sockets exist but are never served."""
                sid = subprocess.check_output([BUILD / "qwen_session_create"], env=env,
                                              text=True).strip()
                directory = home / ".moirae/session" / sid
                sockets = []
                for name in ("backend.sock", "output.sock"):
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                    sock.bind(str(directory / name))
                    sock.settimeout(5)
                    sockets.append(sock)
                backends.extend(sockets)
                return sid, directory, sockets[0]

            def end_offset(directory):
                return struct.unpack_from("<Q", (directory / "context.meta").read_bytes(), 32)[0]

            def input_frontend(sid, data=None, prompt=None, extra=()):
                args = [BUILD / "qwen_input_frontend", "--session-id", sid, *extra]
                return subprocess.run(args + (["--prompt", prompt] if prompt is not None else []),
                                      input=data, env=env, capture_output=True, timeout=5)

            # Framing bytes in --prompt are rejected, not stripped: nothing is appended.
            sid, directory, backend = fresh_session()
            for byte in b"\x01\x02\x03\x04\x1a":
                rejected = input_frontend(sid, prompt="a" + chr(byte) + "<|im_end|>")
                assert rejected.returncode != 0 and b"reserved for framing" in rejected.stderr
                assert rejected.stdout == b"\x18"
            # So are the segment starts when no segment follows, and bytes that are not text
            # or not UTF-8, which must be written US \xXX SUB.
            for prompt in ("a\x1d<|im_end|>", "a\x1e<|im_end|>", "a\x1f<|im_end|>", "a\x1bb", "a\x7fb",
                           "a\x1f\\x1b\x1a\x1f\\xZZ\x1a", "a\x1e\x01b\x1a\x1e\x01\x02\x1a"):
                rejected = input_frontend(sid, prompt=prompt)
                assert rejected.returncode != 0 and rejected.stdout == b"\x18", (prompt, rejected.stderr)
            for data in (b"\x02a\xffb\x03", b"\x02\x1ea\xc3\x1a\x03"):
                rejected = input_frontend(sid, data)
                assert rejected.returncode != 0 and b"UTF-8" in rejected.stderr, (data, rejected.stderr)
            # A control token or a token ID by number needs --raw.
            for data in (b"\x02a\x1d<|im_end|>\x1a\x03", b"\x02\x1f1\x1a\x03"):
                rejected = input_frontend(sid, data)
                assert rejected.returncode != 0 and b"--raw" in rejected.stderr, (data, rejected.stderr)
            assert end_offset(directory) == 0
            plain = input_frontend(sid, prompt="a<|im_end|>")
            assert plain.returncode == 0, plain.stderr
            # Standard output is for the protocol (here ACK); text for a person goes to standard error.
            assert plain.stdout == b"\x06" and b"Tokenized" in plain.stderr
            plain_tokens = end_offset(directory)
            # A second prompt finds the history still claimed: NAK, and a failing exit status.
            busy = input_frontend(sid, prompt="again")
            assert busy.returncode != 0 and busy.stdout == b"\x15"

            # US \xXX SUB, RS text SUB (also multi-byte) and the older RS byte SUB escape are
            # accepted as text, from either source. Escapes produce the same tokens as the byte.
            for data, prompt in ((None, "a\x1f\\x03\x1ab"), (None, "a\x1e\x03\x1ab"),
                                 (b"\x02a\x1e\x03\x1a\x1e\x1e\x1ab\x03", None),
                                 (b"\x02a\x1e\x1a\x1e\x1a\x1a\x1e<\x1a|im_end|>\x03", None),
                                 (b"\x02\x1ea<|im_end|>\x1a\x03", None)):
                sid, directory, backend = fresh_session()
                escaped = input_frontend(sid, data, prompt)
                assert escaped.returncode == 0 and escaped.stdout == b"\x06", (data, prompt, escaped.stderr)
                assert end_offset(directory) == plain_tokens, (data, prompt)
            sid, directory, backend = fresh_session()
            multibyte = input_frontend(sid, "\x02\x1e日本語\x1a 語\x03".encode())
            assert multibyte.returncode == 0 and multibyte.stdout == b"\x06", multibyte.stderr
            sid, directory, backend = fresh_session()
            malformed = input_frontend(sid, b"\x02a\x1e\x03b\x03")
            assert malformed.returncode != 0 and malformed.stdout == b"\x18" and end_offset(directory) == 0

            # --raw: the message is the whole prompt, with no chat template.
            sid, directory, backend = fresh_session()
            raw = input_frontend(sid, b"\x02\x1d<|im_end|>\x1a\x1f1\x1a\x1f\\x00\x1a\x03", None, ["--raw"])
            assert raw.returncode == 0 and raw.stdout == b"\x06", raw.stderr
            history = (directory / "history.tokens").read_bytes()
            assert struct.unpack_from("<II", history)[:2] == (151645, 1), history[:16]
            for data in (b"\x02\x1d<|nope|>\x1a\x03", b"\x02\x1f2\x1a\x03", b"\x02\x1f99999999999\x1a\x03",
                         b"\x02\x1d\x1a\x03", b"\x02\x1f\x1a\x03"):
                sid, directory, backend = fresh_session()
                refused = input_frontend(sid, data, None, ["--raw"])
                assert refused.returncode != 0 and refused.stdout == b"\x18" and end_offset(directory) == 0, \
                    (data, refused.stderr)

            # Standard input, one message: ACK, the same tokens, and a frame for the backend.
            sid, directory, backend = fresh_session()
            single = input_frontend(sid, b"ignored\x02a<|im_end|>\x03\x02never read\x03")
            assert single.returncode == 0 and single.stdout == b"\x06", (single.stdout, single.stderr)
            assert end_offset(directory) == plain_tokens
            frame = FRAME.unpack(backend.recv(1024))
            assert frame[0] == 1 and frame[1] == int(sid, 16) and frame[2] == plain_tokens

            # Without a message, or with one that does not end, the reply is CAN.
            sid, directory, backend = fresh_session()
            for data in (b"", b"no frame", b"\x02unfinished"):
                broken = input_frontend(sid, data)
                assert broken.returncode != 0 and broken.stdout == b"\x18", (data, broken.stdout)
            assert end_offset(directory) == 0

            # SOH: several messages until EOT. The first is accepted; the history then
            # stays claimed (no backend here to take it), so the second gets NAK; a
            # message with a framing byte gets CAN; bytes after EOT are not read.
            many = input_frontend(sid, b"\x01\x02one\x03\n\x02two\x03\x02a\x1d<|im_end|>\x1ab\x03\x04\x02late\x03")
            assert many.returncode == 0 and many.stdout == b"\x06\x15\x18", (many.stdout, many.stderr)
            appended = end_offset(directory)
            assert appended > 0
            frame = FRAME.unpack(backend.recv(1024))
            assert frame[0] == 1 and frame[2] == appended and frame[3] == 0
            # End of input without EOT also ends a SOH stream cleanly.
            assert input_frontend(sid, b"\x01").returncode == 0

            sid, directory = sessions[0]
            sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sender.connect(str(directory / "output.sock"))
            sender.send(FRAME.pack(0x800, int(sid, 16), 32, 512))
            sender.send(FRAME.pack(0x400, int(sid, 16), 256, 512))
            sender.send(FRAME.pack(8, int(sid, 16), 0, 0))
            sender.close()
            remaining, error = outputs[0].communicate(timeout=5)
            assert outputs[0].returncode == 0, error
            assert remaining == b"\x0f32/512\x1a\x0e256/512\x1a", remaining
            assert not (directory / "output.sock").exists()
        finally:
            for output in outputs:
                if output.poll() is None:
                    output.terminate()
                    output.wait(timeout=5)
            for backend in backends:
                backend.close()
        print("test_qwen_output: passed")


if __name__ == "__main__":
    main()
