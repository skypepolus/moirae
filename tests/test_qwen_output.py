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
        env = dict(os.environ, HOME=temp)
        vocab = home / ".moirae/bin/qwen2.5/32b/qwen_vocab_aot.bin"
        vocab.parent.mkdir(parents=True)
        # Minimal version 2 vocabulary: one token, an empty trie, and a tokenizer
        # section with no split stages, one empty merge slot and no byte tokens.
        tokenizer = (
            struct.pack("<4s15I", b"AOTB", 0, 0, 1, 64, 64, 64, 64, 80,
                        1104, 0, 1104, 1104, 0, 1104, 0)
            + b"\xff" * 16 + b"\xff" * 1024
        )
        vocab.write_bytes(
            struct.pack("<4sIIQQQQQQ", b"AOTV", 2, 1, 2, 60, 64, 66, 78 + len(tokenizer), 78)
            + struct.pack("<I", 0) + b"Z\0" + struct.pack("<iHHI", -1, 0, 0, 0)
            + tokenizer
        )
        sessions = []
        outputs = []
        backends = []
        try:
            for _ in range(2):
                sid = subprocess.check_output([BUILD / "qwen_session_create"], env=env,
                                              text=True).strip()
                directory = home / ".moirae/session" / sid
                backend = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                backend.bind(str(directory / "backend.sock"))
                backend.settimeout(5)
                backends.append(backend)
                output = subprocess.Popen(
                    [BUILD / "qwen_output_frontend", "--session-id", sid], env=env,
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

            for output in outputs:
                wait_for(lambda: bool(select.select([output.stdout], [], [], 0)[0]), output)
                assert b"im_start" in os.read(output.stdout.fileno(), 4096)

            sid, directory = sessions[1]
            with (directory / "history.tokens").open("r+b") as history:
                history.truncate((32768 + 1) * 4)
                history.seek(32768 * 4)
                history.write(struct.pack("<I", 0))
            with (directory / "context.meta").open("r+b") as metadata:
                metadata.seek(32)
                metadata.write(struct.pack("<Q", 32769))
            sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sender.connect(str(directory / "output.sock"))
            sender.send(FRAME.pack(2, int(sid, 16), 1, 32768))
            sender.send(FRAME.pack(16, int(sid, 16) ^ 1, 151645, 0))
            sender.send(FRAME.pack(16, int(sid, 16), 151643, 0))
            sender.send(FRAME.pack(16, int(sid, 16), 151645, 0))
            sender.send(FRAME.pack(8, int(sid, 16), 0, 0))
            sender.close()
            remaining, error = outputs[1].communicate(timeout=5)
            assert outputs[1].returncode == 0, error
            assert b"Z\x1b[31m<|endoftext|>\x1b[0m\x1b[31m<|im_end|>\x1b[0m" in remaining
            assert remaining.count(b"<|im_end|>") == 1
            assert struct.unpack_from("<Q", (directory / "context.meta").read_bytes(), 32)[0] == 32769
            assert not (directory / "output.sock").exists()
            assert outputs[0].poll() is None

            sid, directory = sessions[0]
            sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sender.connect(str(directory / "output.sock"))
            sender.send(FRAME.pack(8, int(sid, 16), 0, 0))
            sender.close()
            _, error = outputs[0].communicate(timeout=5)
            assert outputs[0].returncode == 0, error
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
