"""The frontends follow ananke/docs/PROTOCOL.md, every one the same way.

Input: the protocol is implemented once (include/input_protocol.h) and each frontend adds only its
tokenizer, control tokens and template; the same cases run against each model family that is built:
ACK, NAK and CAN, `--prompt`, single and SOH streams, text rules, `--raw` with control tokens and
token IDs, and refusing a prompt (CAN, nothing appended) when no backend is running.
Output: the reply framing, `--stream`, `--once`, the colour modes and the end bytes, driven by
control frames sent to the output frontend's socket.
Dummy datagram sockets stand in for the backend, so no weights are needed.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
REAL = Path.home() / ".moirae"
# RWKV-7 needs its tokenizer file (RWKV7_TOKENIZER); without it that family is skipped.
RWKV_TOKENIZER = Path(os.environ.get(
    "RWKV7_TOKENIZER", REAL / "models/rwkv7-1.5b-20260805/tokenizer.aot"))

ACK, NAK, CAN = b"\x06", b"\x15", b"\x18"
STX, ETX, SOH, EOT, SUB, GS, RS, US = (bytes([b]) for b in (2, 3, 1, 4, 0x1A, 0x1D, 0x1E, 0x1F))

# (name, directory, input binary, session_create binary, extra arguments, a control token and its ID)
# LONG is a text the model must take: its limit is four bytes of text per token of its context window.
FRONTENDS = [
    ("granite-4.2", BUILD / "granite-4.2/8b", "granite_input_frontend", "granite_session_create", [],
     "<|im_end|>", 100257),
    ("mamba-codestral", BUILD / "mamba-codestral-7b", "codestral_input_frontend", "codestral_session_create",
     [], "[INST]", 3),
    ("rwkv7", BUILD / "rwkv7", "rwkv7_input", "rwkv7_session_create",
     ["--tokenizer", str(RWKV_TOKENIZER)], "<|endoftext|>", 0),
]


# frontend name -> (output binary, extra arguments, EOS token ID, raw prompt that makes the reply tokens,
#                    the reply that prints, with controls as GS segments)
OUTPUTS = {
    "granite-4.2": ("granite_output_frontend", [], 100257, (RS + b"Hello" + SUB, GS + b"<think>" + SUB),
                    RS + b"Hello" + SUB + GS + b"<think>" + SUB),
    "mamba-codestral": ("codestral_output_frontend", [], 2, (RS + b"Hello" + SUB, GS + b"[INST]" + SUB),
                        RS + b" Hello" + SUB + GS + b"[INST]" + SUB),  # SentencePiece puts a space first
    "rwkv7": ("rwkv7_output", ["--tokenizer", str(RWKV_TOKENIZER)], 0, (RS + b"Hello" + SUB, RS + b"<tool_call>" + SUB),
              RS + b"Hello" + SUB + GS + b"<tool_call>" + SUB),
}
ECHO_TOKEN, SHUTDOWN, ECHO_EOS, ECHO_BEGIN, ECHO_TRUNCATED, ECHO_ERROR = 0x02, 0x08, 0x10, 0x20, 0x40, 0x80


LONG = {"granite-4.2": 300_000, "mamba-codestral": 300_000, "rwkv7": 60_000}


def message(*segments):
    return STX + b"".join(segments) + ETX


def text(value):
    return RS + value.encode() + SUB


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Unix socket paths are short, and the frontends find their files under HOME.
        cls.home = Path(tempfile.mkdtemp(prefix="ip-", dir="/tmp"))
        (cls.home / ".moirae").mkdir()
        for name in ("bin", "models", "weights"):
            if (REAL / name).exists():
                (cls.home / ".moirae" / name).symlink_to(REAL / name)
        cls.env = dict(os.environ, HOME=str(cls.home), MOIRAE_RWKV7_HISTORY_RESET_TOKENS="100000")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.home, ignore_errors=True)

    def session(self, directory, create, listening=True):
        identifier = subprocess.run([str(directory / create)], env=self.env, check=True,
                                    capture_output=True, text=True).stdout.strip()
        path = self.home / ".moirae" / "session" / identifier
        if listening:
            for name in ("backend.sock", "output.sock"):
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                sock.bind(str(path / name))
                self.addCleanup(sock.close)
        return identifier, path

    def history(self, path):
        meta = (path / "context.meta").read_bytes()
        end = struct.unpack_from("<Q", meta, 32)[0]
        data = (path / "history.tokens").read_bytes()[:4 * end]
        return list(struct.unpack("<%dI" % end, data))

    def frontend(self, spec, identifier, arguments, stdin=b"", expect=None):
        _, directory, binary, _, extra, _, _ = spec
        result = subprocess.run([str(directory / binary), "--session-id", identifier, *extra, *arguments],
                                input=stdin, env=self.env, capture_output=True, timeout=60)
        if expect is not None:
            self.assertEqual(result.stdout, expect, result.stderr.decode())
        return result

    def each(self):
        ran = False
        for spec in FRONTENDS:
            name, directory, binary, create, extra, _, _ = spec
            if not (directory / binary).exists() or not (directory / create).exists():
                continue
            if name == "rwkv7" and not RWKV_TOKENIZER.exists():
                continue
            ran = True
            with self.subTest(frontend=name):
                yield spec
        if not ran:
            self.skipTest("no input frontend is built")

    def test_prompt_is_answered_with_ack_and_appended(self):
        for spec in self.each():
            identifier, path = self.session(spec[1], spec[3])
            result = self.frontend(spec, identifier, ["--prompt", "What is 2 plus 2?"], expect=ACK)
            self.assertEqual(result.returncode, 0)
            self.assertGreater(len(self.history(path)), 3)

    def test_a_second_prompt_is_refused_with_nak_until_the_backend_takes_the_first(self):
        for spec in self.each():
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, ["--prompt", "first"], expect=ACK)
            appended = self.history(path)
            result = self.frontend(spec, identifier, ["--prompt", "second"], expect=NAK)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(self.history(path), appended)  # nothing was appended

    def test_standard_input_single_message_and_stream(self):
        for spec in self.each():
            identifier, _ = self.session(spec[1], spec[3])
            result = self.frontend(spec, identifier, [], message(text("hello")), expect=ACK)
            self.assertEqual(result.returncode, 0)
            identifier, _ = self.session(spec[1], spec[3])
            # Bytes between messages are ignored; the second is NAK because the first is still waiting.
            result = self.frontend(spec, identifier, [], SOH + message(text("one")) + b"\n" +
                                   message(text("two")) + EOT, expect=ACK + NAK)
            self.assertEqual(result.returncode, 0)

    def test_text_rules(self):
        for spec in self.each():
            for label, body in (
                ("a NUL byte", b"a\x00b"),
                ("a control byte that is not text", b"a\x01b"),
                ("an unescaped framing byte", b"a" + SOH + b"b"),
                ("invalid UTF-8", b"a\xffb"),
            ):
                identifier, path = self.session(spec[1], spec[3])
                with self.subTest(case=label):
                    self.frontend(spec, identifier, [], STX + body + ETX, expect=CAN)
                    self.assertEqual(self.history(path), [])
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, [], message(text("a"), US + b"\\x0A" + SUB, text("b")), expect=ACK)
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, [], b"\x02" + b"bare text, no segment" + ETX, expect=ACK)

    def test_a_message_cut_short_is_rejected(self):
        for spec in self.each():
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, [], STX + text("no end"), expect=CAN)
            self.assertEqual(self.history(path), [])

    def test_empty_input_is_rejected(self):
        for spec in self.each():
            identifier, _ = self.session(spec[1], spec[3])
            result = self.frontend(spec, identifier, [], b"", expect=CAN)
            self.assertNotEqual(result.returncode, 0)

    def test_a_prompt_is_refused_when_no_backend_is_running(self):
        for spec in self.each():
            identifier, path = self.session(spec[1], spec[3], listening=False)
            result = self.frontend(spec, identifier, ["--prompt", "hello"], expect=CAN)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(self.history(path), [])  # nothing usable was appended

    def test_control_tokens_and_ids_need_raw(self):
        for spec in self.each():
            name = spec[5]
            for label, body in (("a control token", GS + name.encode() + SUB), ("a token ID", US + b"5" + SUB)):
                identifier, path = self.session(spec[1], spec[3])
                with self.subTest(case=label):
                    self.frontend(spec, identifier, [], message(text("x"), body), expect=CAN)
                    self.assertEqual(self.history(path), [])

    def test_raw_message_is_the_whole_prompt(self):
        for spec in self.each():
            name, token = spec[5], spec[6]
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, ["--raw"],
                          message(GS + name.encode() + SUB, US + b"7" + SUB, US + b"0042" + SUB), expect=ACK)
            self.assertEqual(self.history(path), [token, 7, 42])  # no template, no first token

    def test_raw_rejects_an_unknown_control_token_and_an_id_outside_the_vocabulary(self):
        for spec in self.each():
            for label, body in (("an unknown name", GS + b"<|no_such_token|>" + SUB),
                                ("an ID outside the vocabulary", US + b"4294967295" + SUB),
                                ("a malformed ID", US + b"12x" + SUB)):
                identifier, path = self.session(spec[1], spec[3])
                with self.subTest(case=label):
                    self.frontend(spec, identifier, ["--raw"], message(body), expect=CAN)
                    self.assertEqual(self.history(path), [])

    def test_text_that_looks_like_a_control_token_is_text(self):
        for spec in self.each():
            name, token = spec[5], spec[6]
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, ["--raw"], message(text(name)), expect=ACK)
            history = self.history(path)
            self.assertNotEqual(history, [token])  # tokenized as characters, not as the special token
            self.assertGreater(len(history), 1)

    def test_a_message_may_be_as_long_as_the_model_reads(self):
        for spec in self.each():
            body = ("word " * (LONG[spec[0]] // 5)).encode()
            for label, arguments, framed in (("raw", ["--raw"], message(RS + body + SUB)),
                                             ("template", [], message(RS + body + SUB))):
                identifier, path = self.session(spec[1], spec[3])
                with self.subTest(case=label, bytes=len(body)):
                    self.frontend(spec, identifier, arguments, framed, expect=ACK)
                    self.assertGreater(len(self.history(path)), len(body) // 10)

    def test_a_message_beyond_the_limit_is_refused(self):
        for spec in self.each():
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, ["--raw"], message(RS + b"word " * 500_000 + SUB), expect=CAN)
            self.assertEqual(self.history(path), [])
            identifier, path = self.session(spec[1], spec[3])
            self.frontend(spec, identifier, [], message(RS + b"word " * 500_000 + SUB), expect=CAN)
            self.assertEqual(self.history(path), [])

    # ---- output frontend -------------------------------------------------------------------

    def start_output(self, spec, arguments):
        name, directory, input_binary, create, _, _, _ = spec
        binary, extra, eos, raw, shown = OUTPUTS[name]
        identifier, path = self.session(directory, create, listening=False)
        backend = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        backend.bind(str(path / "backend.sock"))
        self.addCleanup(backend.close)
        process = subprocess.Popen([str(directory / binary), "--session-id", identifier, *extra, *arguments],
                                   env=self.env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        deadline = time.monotonic() + 20
        while not (path / "output.sock").exists():
            self.assertIsNone(process.poll())
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        # The reply's tokens are the history, which --raw fills (the output frontend reads it).
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.addCleanup(sock.close)
        self.frontend(spec, identifier, ["--raw"], message(*raw), expect=ACK)
        return identifier, path, process, sock

    def frame(self, sock, path, identifier, command, token=0, offset=0):
        sock.sendto(struct.pack("<IQIQ", command, int(identifier, 16), token, offset), str(path / "output.sock"))

    def reply(self, spec, sock, path, identifier, end, first=0):
        count = len(self.history(path))
        self.frame(sock, path, identifier, ECHO_BEGIN)
        for offset in range(first, count):
            self.frame(sock, path, identifier, ECHO_TOKEN, offset=offset)
        self.frame(sock, path, identifier, end, token=OUTPUTS[spec[0]][2])

    def test_output_default_serves_replies_until_shutdown(self):
        for spec in self.each():
            identifier, path, process, sock = self.start_output(spec, ["--no-color"])
            shown = OUTPUTS[spec[0]][4]
            for _ in range(2):
                self.reply(spec, sock, path, identifier, ECHO_EOS)
            self.frame(sock, path, identifier, SHUTDOWN)
            output, _ = process.communicate(timeout=30)
            self.assertEqual(output, (STX + shown + ETX) * 2)  # no SOH or EOT without --stream
            self.assertEqual(process.returncode, 0)

    def test_output_stream_is_framed_by_soh_and_eot(self):
        for spec in self.each():
            identifier, path, process, sock = self.start_output(spec, ["--no-color", "--stream"])
            self.reply(spec, sock, path, identifier, ECHO_EOS)
            self.frame(sock, path, identifier, SHUTDOWN)
            output, _ = process.communicate(timeout=30)
            self.assertEqual(output, SOH + STX + OUTPUTS[spec[0]][4] + ETX + EOT)

    def test_output_once_exits_after_the_first_reply(self):
        for spec in self.each():
            identifier, path, process, sock = self.start_output(spec, ["--no-color", "--once"])
            self.reply(spec, sock, path, identifier, ECHO_EOS)
            output, _ = process.communicate(timeout=30)
            self.assertEqual(output, STX + OUTPUTS[spec[0]][4] + ETX)

    def test_output_ends_a_cut_off_reply_with_etb_and_a_failed_one_with_can(self):
        for spec in self.each():
            for command, byte in ((ECHO_TRUNCATED, b"\x17"), (ECHO_ERROR, CAN)):
                identifier, path, process, sock = self.start_output(spec, ["--no-color", "--once"])
                self.reply(spec, sock, path, identifier, command)
                output, _ = process.communicate(timeout=30)
                self.assertEqual(output, STX + OUTPUTS[spec[0]][4] + byte)

    def test_output_colour_mode_writes_controls_as_coloured_text(self):
        for spec in self.each():
            identifier, path, process, sock = self.start_output(spec, ["--color", "--once"])
            self.reply(spec, sock, path, identifier, ECHO_EOS)
            output, _ = process.communicate(timeout=30)
            self.assertNotIn(GS, output)
            self.assertIn(b"\x1b[", output)
            self.assertIn(b"Hello", output)
            self.assertNotIn(RS, output)  # text is bare in colour mode

    def test_output_rejects_conflicting_or_unknown_flags(self):
        for spec in self.each():
            name, directory, _, create, _, _, _ = spec
            binary, extra, *_ = OUTPUTS[name]
            identifier, _ = self.session(directory, create, listening=False)
            for arguments in (["--stream", "--once"], ["--no-such-flag"]):
                result = subprocess.run([str(directory / binary), "--session-id", identifier, *extra, *arguments],
                                        env=self.env, capture_output=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")



if __name__ == "__main__":
    unittest.main()
