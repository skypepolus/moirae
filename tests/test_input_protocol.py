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
REAL = Path(os.environ.get("MOIRAE_PATH") or Path.home() / ".moirae")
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
    ("granite-4.2-512k", BUILD / "granite-4.2/30b-512k", "granite_input_frontend",
     "granite_session_create", [], "<|im_end|>", 100257),
    ("granite-4.2-512k-kivi8-g128", BUILD / "granite-4.2/30b-512k-kivi8-g128",
     "granite_input_frontend", "granite_session_create", [], "<|im_end|>", 100257),
    ("mamba-codestral", BUILD / "mamba-codestral-7b", "codestral_input_frontend", "codestral_session_create",
     [], "[INST]", 3),
    ("rwkv7", BUILD / "rwkv7", "rwkv7_input", "rwkv7_session_create",
     ["--tokenizer", str(RWKV_TOKENIZER)], "<|endoftext|>", 0),
    ("qwen2.5-32b", BUILD / "qwen2.5", "qwen_input_frontend", "qwen_session_create", [], "<tool_call>", 151657),
    ("qwen2.5-72b", BUILD / "qwen2.5/72b", "qwen72_input_frontend", "qwen72_session_create", [],
     "<tool_call>", 151657),
    ("deepseek-r1-qwen", BUILD / "deepseek-r1-distill-qwen-32b", "deepseek_input_frontend",
     "deepseek_session_create", [], "<think>", 151648),
    ("deepseek-r1-llama", BUILD / "deepseek-r1-distill-llama-70b", "r1_llama_input_frontend",
     "r1_llama_session_create", [], "<think>", 128013),
    ("deepseek-v2", BUILD / "deepseek-v2-lite-chat", "deepseek_v2_input_frontend", "deepseek_v2_session_create",
     [], "<\uff5cbegin\u2581of\u2581sentence\uff5c>", 100000),
    ("kanana", BUILD / "kanana-2-30b-a3b", "kanana_input_frontend", "kanana_session_create", [],
     "<|im_end|>", 128010),
    ("bitnet", BUILD / "bitnet-b1.58-2b-4t", "bitnet_input_frontend", "bitnet_session_create", [],
     "<|eot_id|>", 128009),
    ("falcon3", BUILD / "falcon3-10b-instruct-1.58bit", "falcon3_input_frontend", "falcon3_session_create", [],
     ">>SUMMARY<<", 3),
    ("granite-h", BUILD / "granite-4.0-h-small", "granite_h_input_frontend", "granite_h_session_create", [],
     "<think>", 100274),
    ("zamba2", BUILD / "zamba2-7b-instruct", "zamba2_input_frontend", "zamba2_session_create", [],
     "<|im_start|>", 1),
    ("jamba", BUILD / "jamba-v0.1", "jamba_input_frontend", "jamba_session_create", [],
     "<|startoftext|>", 1),
]


# frontend name -> (output binary, extra arguments, EOS token ID, raw prompt that makes the reply tokens,
#                    the reply that prints, with controls as GS segments)
OUTPUTS = {
    "granite-4.2": ("granite_output_frontend", [], 100257, (RS + b"Hello" + SUB, GS + b"<think>" + SUB),
                    RS + b"Hello" + SUB + GS + b"<think>" + SUB),
    "granite-4.2-512k": ("granite_output_frontend", [], 100257,
                         (RS + b"Hello" + SUB, GS + b"<think>" + SUB),
                         RS + b"Hello" + SUB + GS + b"<think>" + SUB),
    "mamba-codestral": ("codestral_output_frontend", [], 2, (RS + b"Hello" + SUB, GS + b"[INST]" + SUB),
                        RS + b" Hello" + SUB + GS + b"[INST]" + SUB),  # SentencePiece puts a space first
    "rwkv7": ("rwkv7_output", ["--tokenizer", str(RWKV_TOKENIZER)], 0, (RS + b"Hello" + SUB, RS + b"<tool_call>" + SUB),
              RS + b"Hello" + SUB + GS + b"<tool_call>" + SUB),
}
def _reply(output, eos, control, shown=b"Hello"):
    """An output frontend's entry: the raw prompt that makes the reply tokens, and what it must print."""
    name = control.encode()
    return (output, [], eos, (RS + b"Hello" + SUB, GS + name + SUB), RS + shown + SUB + GS + name + SUB)


OUTPUTS.update({
    "granite-4.2-512k-kivi8-g128": _reply("granite_output_frontend", 100257, "<think>"),
    "qwen2.5-32b": _reply("qwen_output_frontend", 151643, "<tool_call>"),
    "qwen2.5-72b": _reply("qwen72_output_frontend", 151643, "<tool_call>"),
    "deepseek-r1-qwen": _reply("deepseek_output_frontend", 151643, "<think>"),
    "deepseek-r1-llama": _reply("r1_llama_output_frontend", 128001, "<think>"),
    "deepseek-v2": _reply("deepseek_v2_output_frontend", 100001, "<\uff5cbegin\u2581of\u2581sentence\uff5c>"),
    "kanana": _reply("kanana_output_frontend", 128010, "<|im_end|>"),
    "bitnet": _reply("bitnet_output_frontend", 128009, "<|eot_id|>"),
    "falcon3": _reply("falcon3_output_frontend", 11, ">>SUMMARY<<"),
    "granite-h": _reply("granite_h_output_frontend", 100257, "<think>"),
    "zamba2": _reply("zamba2_output_frontend", 2, "<|im_start|>", b" Hello"),  # SentencePiece puts a space first
    "jamba": _reply("jamba_output_frontend", 2, "<|startoftext|>"),
})
ECHO_TOKEN, SHUTDOWN, ECHO_EOS, ECHO_BEGIN, ECHO_TRUNCATED, ECHO_ERROR = 0x02, 0x08, 0x10, 0x20, 0x40, 0x80


# The other families take at least 16 KB (a 4,096-token context), so 12 KB of text fits all of them.
LONG = {"granite-4.2": 300_000, "granite-4.2-512k": 1_200_000,
        "granite-4.2-512k-kivi8-g128": 1_200_000,
        "mamba-codestral": 300_000, "rwkv7": 60_000}
LONG.update({name: 12_000 for name in ("qwen2.5-32b", "qwen2.5-72b", "deepseek-r1-qwen", "deepseek-r1-llama",
                                      "deepseek-v2", "kanana", "bitnet", "falcon3", "granite-h", "zamba2", "jamba")})


def message(*segments):
    return STX + b"".join(segments) + ETX


def text(value):
    return RS + value.encode() + SUB


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Unix socket paths are short, and the frontends find their files under MOIRAE_PATH.
        cls.home = Path(tempfile.mkdtemp(prefix="ip-", dir="/tmp"))
        (cls.home / ".moirae").mkdir()
        for name in ("bin", "models", "weights"):
            if (REAL / name).exists():
                (cls.home / ".moirae" / name).symlink_to(REAL / name)
        cls.env = dict(os.environ, HOME=str(cls.home), MOIRAE_PATH=str(cls.home / ".moirae"),
                       MOIRAE_RWKV7_HISTORY_RESET_TOKENS="100000")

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

    def test_an_empty_raw_prompt_is_refused_and_the_exit_status_says_so(self):
        for spec in self.each():
            for arguments, stdin in ((["--raw", "--prompt", ""], b""), (["--raw"], message())):
                identifier, path = self.session(spec[1], spec[3])
                result = self.frontend(spec, identifier, arguments, stdin, expect=CAN)
                self.assertNotEqual(result.returncode, 0, (spec[0], arguments))  # 0 only after ACK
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

    def test_granite_kivi_accepts_all_512k_active_slots(self):
        spec = next(spec for spec in FRONTENDS if spec[0] == "granite-4.2-512k-kivi8-g128")
        if not (spec[1] / spec[2]).exists() or not (spec[1] / spec[3]).exists():
            self.skipTest("the Granite KIVI frontend is not built")
        token = US + b"1" + SUB
        for count, expected in ((524288, ACK), (524289, CAN)):
            with self.subTest(tokens=count):
                identifier, path = self.session(spec[1], spec[3])
                self.frontend(spec, identifier, ["--raw"], message(token * count), expect=expected)
                self.assertEqual(len(self.history(path)), count if expected == ACK else 0)

    # What a refusal for size says on standard error. Moirai's gateways read these phrases to answer
    # context_length_exceeded instead of a server error, so they are part of the protocol (PROTOCOL.md).
    SIZE_PHRASES = (b"Prompt exceeds", b"Prompt is too long", b"it is too long")

    def test_a_message_beyond_the_limit_is_refused(self):
        for spec in self.each():
            for arguments in (["--raw"], []):
                identifier, path = self.session(spec[1], spec[3])
                result = self.frontend(spec, identifier, arguments, message(RS + b"word " * 500_000 + SUB),
                                       expect=CAN)
                self.assertEqual(self.history(path), [])
                self.assertTrue(any(phrase in result.stderr for phrase in self.SIZE_PHRASES),
                                (spec[0], arguments, result.stderr))

    def boundary(self, spec, arguments, framed):
        """The largest number of words that a message of that shape takes, and a function that tries one."""
        def attempt(count):
            identifier, _ = self.session(spec[1], spec[3])
            run = self.frontend(spec, identifier, arguments, framed(count))
            tokens = [int(part.split()[0]) for part in run.stderr.decode().split("Tokenized ")[1:]]
            self.assertIn(run.stdout, (ACK, CAN), (spec[0], count, run.returncode))
            self.assertGreaterEqual(run.returncode, 0, "killed by a signal: %s %d" % (spec[0], count))
            return run, tokens[0] if tokens else 0

        low, high = 1, 2
        while attempt(high)[0].stdout == ACK and high < 400_000:
            low, high = high, high * 2
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if attempt(middle)[0].stdout == ACK else (low, middle)
        return low, attempt

    def test_a_message_that_fills_the_context_exactly_never_overruns_the_token_array(self):
        """The template's own tokens follow the user's text; they were written without a bounds check, so a
        message that filled the array to the last token made the frontend write one token past it."""
        for spec in self.each():
            low, attempt = self.boundary(spec, [], lambda count: message(RS + b"x " * count + SUB))
            accepted = attempt(low)[1]
            with self.subTest(frontend=spec[0], limit=accepted):
                for count in range(low - 2, low + 12):
                    tokens = attempt(count)[1]
                    self.assertLessEqual(tokens, accepted, "%s reported %d tokens, more than the %d it accepts"
                                         % (spec[0], tokens, accepted))

    def test_a_raw_prompt_that_does_not_fit_says_so_whatever_follows_the_text(self):
        """A control token after text that fills the context found no room and was reported as unknown."""
        for spec in self.each():
            control = GS + spec[5].encode() + SUB
            low, attempt = self.boundary(spec, ["--raw"], lambda count: message(RS + b"x " * count + SUB, control))
            with self.subTest(frontend=spec[0]):
                for count in range(low - 2, low + 12):
                    run, _ = attempt(count)
                    if run.stdout == CAN:
                        self.assertTrue(any(phrase in run.stderr for phrase in self.SIZE_PHRASES),
                                        (spec[0], count, run.stderr))
                        self.assertNotIn(b"does not have", run.stderr)

    def test_a_session_whose_context_is_full_refuses_with_the_size_phrase(self):
        """After a reply cut off at the end of the context the next prompt used to be refused as "not ready"."""
        for spec in self.each():
            if spec[0] in ("rwkv7", "mamba-codestral"):
                continue  # their saved state covers the history, so a full one is started over instead
            identifier, path = self.session(spec[1], spec[3])
            meta = bytearray((path / "context.meta").read_bytes())
            limit = struct.unpack_from("<I", meta, 48)[0]
            struct.pack_into("<Q", meta, 32, limit)   # end_offset: the history fills the context
            struct.pack_into("<I", meta, 52, 4)       # status: CONTEXT_FULL
            (path / "context.meta").write_bytes(bytes(meta))
            result = self.frontend(spec, identifier, ["--raw"], message(US + b"7" + SUB), expect=CAN)
            self.assertTrue(any(phrase in result.stderr for phrase in self.SIZE_PHRASES),
                            (spec[0], result.stderr))
            self.assertIn(b"is full", result.stderr)

    # ---- output frontend -------------------------------------------------------------------

    def start_output(self, spec, arguments, raw=None):
        name, directory, input_binary, create, _, _, _ = spec
        binary, extra, eos, default_raw, shown = OUTPUTS[name]
        raw = default_raw if raw is None else raw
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

    def test_output_writes_bytes_that_are_not_text_escaped_and_ends_a_split_character_at_a_control_token(self):
        # Granite 4.2's vocabulary: tokens 16275 = E2 82 (the start of a euro sign), 105 = AC (its end),
        # 189 = 0x01, 188 = NUL, 221 = DEL, 9906 = "Hello".
        spec = next(spec for spec in FRONTENDS if spec[0] == "granite-4.2")
        if not (spec[1] / spec[2]).exists() or not (spec[1] / spec[3]).exists():
            self.skipTest("the Granite 4.2 frontends are not built")
        ids = lambda *numbers: tuple(US + str(number).encode() + SUB for number in numbers)
        think = GS + b"<think>" + SUB
        for label, raw, expected in (
                ("a character split across two tokens is one piece of text", ids(16275, 105),
                 RS + "\u20ac".encode() + SUB),
                ("a character that never completes is written as its bytes", ids(16275),
                 US + b"\\xE2" + SUB + US + b"\\x82" + SUB),
                ("a held tail ends where a control token starts", ids(16275) + (think,) + ids(105),
                 US + b"\\xE2" + SUB + US + b"\\x82" + SUB + think + US + b"\\xAC" + SUB),
                ("0x01, NUL and DEL are escaped", ids(189, 188, 221),
                 US + b"\\x01" + SUB + US + b"\\x00" + SUB + US + b"\\x7F" + SUB),
                ("escapes end the text around them", ids(9906, 189, 9906),
                 RS + b"Hello" + SUB + US + b"\\x01" + SUB + RS + b"Hello" + SUB)):
            with self.subTest(case=label):
                identifier, path, process, sock = self.start_output(spec, ["--no-color", "--once"], raw=raw)
                self.reply(spec, sock, path, identifier, ECHO_EOS)
                output, _ = process.communicate(timeout=30)
                self.assertEqual(output, STX + expected + ETX)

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
