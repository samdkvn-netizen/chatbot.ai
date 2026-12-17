#!/usr/bin/env python3
"""Regression tests cho LLM streaming (giai đoạn tối ưu độ trễ cảm nhận).

Chạy:
    python -m unittest tests.test_llm_streaming -v

Không gọi Ollama thật: dùng stream giả lập để kiểm tra handler/parsing/UI.
Các test dùng Ollama thật nằm ở reports/llm_streaming/_bench_streaming.py.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core import config, llm


class FakeStream:
    """Giả lập iterator chunk của Ollama (dict giống ollama.Client.chat)."""

    def __init__(self, chunks, raise_after=None, with_done=True):
        self.chunks = list(chunks)
        self.raise_after = raise_after
        self.with_done = with_done
        self.closed = False

    def __iter__(self):
        for index, content in enumerate(self.chunks):
            if self.raise_after is not None and index == self.raise_after:
                raise ConnectionError("server disconnected")
            yield {"message": {"role": "assistant", "content": content}, "done": False}
        if self.with_done:
            yield {"message": {"role": "assistant", "content": ""}, "done": True,
                   "eval_count": len(self.chunks)}

    def close(self):
        self.closed = True


class _PydMessage:
    def __init__(self, content):
        self.role = "assistant"
        self.content = content


class _PydChunk:
    """Giống ``ollama._types.ChatResponse`` (pydantic), không phải dict."""

    def __init__(self, content, done=False, eval_count=None):
        self.message = _PydMessage(content)
        self.done = done
        self.eval_count = eval_count

    def __getitem__(self, key):
        return getattr(self, key)


class PydanticFakeStream:
    """Trả về object pydantic giống ollama-python >=0.4."""

    def __init__(self, chunks):
        self.chunks = list(chunks)

    def __iter__(self):
        for content in self.chunks:
            yield _PydChunk(content)
        yield _PydChunk("", done=True, eval_count=len(self.chunks))

    def close(self):
        pass


class PydanticFakeClient:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        return PydanticFakeStream(self.chunks)


class FakeClient:
    def __init__(self, chunks, raise_after=None, with_done=True):
        self.chunks = chunks
        self.raise_after = raise_after
        self.with_done = with_done
        self.calls = 0
        self.streams = []

    def chat(self, **kwargs):
        self.calls += 1
        assert kwargs.get("stream") is True, "must use stream=True"
        stream = FakeStream(self.chunks, self.raise_after, self.with_done)
        self.streams.append(stream)
        return stream


class TempHistoryCase(unittest.TestCase):
    def setUp(self):
        self._tmpdir = Path(tempfile.mkdtemp(prefix="berry_stream_test_"))
        self._old_history = config.HISTORY_PATH
        self._old_db = config.DB_PATH
        config.HISTORY_PATH = self._tmpdir / "chat_history.json"
        config.DB_PATH = self._tmpdir / "berry.db"

    def tearDown(self):
        config.HISTORY_PATH = self._old_history
        config.DB_PATH = self._old_db
        for path in self._tmpdir.glob("*"):
            try:
                path.unlink()
            except Exception:
                pass
        try:
            self._tmpdir.rmdir()
        except Exception:
            pass


class TestEmotionStreamFilter(unittest.TestCase):
    def _collect(self, chunks):
        filt = llm.EmotionStreamFilter()
        out = [filt.feed(c) for c in chunks]
        out.append(filt.finish())
        return "".join(out), filt.emotion

    def test_label_split_across_chunks_not_leaked(self):
        text, emotion = self._collect(["[vui", "] Chào ", "bạn!"])
        self.assertEqual(text, "Chào bạn!")
        self.assertEqual(emotion, "vui")

    def test_label_split_three_ways(self):
        text, emotion = self._collect(["[", "to", "_mo", "]", " Mình tò mò"])
        self.assertEqual(text, "Mình tò mò")
        self.assertEqual(emotion, "to_mo")

    def test_no_label_content_passes_through(self):
        text, emotion = self._collect(["Xin chào", ", hôm nay vui quá!"])
        self.assertEqual(text, "Xin chào, hôm nay vui quá!")
        self.assertIsNone(emotion)

    def test_invalid_label_stripped_default_emotion(self):
        text, emotion = self._collect(["[không_hợp_lệ] Nội dung"])
        self.assertEqual(text, "Nội dung")
        self.assertIsNone(emotion)

    def test_non_label_brackets_preserved(self):
        text, _ = self._collect(["Mình thích [ả", "nh] này"])
        self.assertIn("[ảnh]", text)

    def test_matches_parse_response_on_full_text(self):
        full = "[vui]: Chào bạn! Hôm nay thế nào?"
        filt = llm.EmotionStreamFilter()
        streamed = "".join(filt.feed(full[i:i + 3]) for i in range(0, len(full), 3))
        streamed += filt.finish()
        emo, clean = llm.parse_response(full)
        self.assertEqual(streamed.strip(" \t\r\n"), clean)
        self.assertEqual(filt.emotion, emo)


class TestStreamHandler(TempHistoryCase):
    def _run(self, client, user="Chào bạn", history=None, cancel=None):
        received = []
        with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
            result = llm.ask_model_stream(
                user,
                history if history is not None else [],
                on_content=received.append,
                cancel=cancel,
            )
        return result, received

    def test_stream_emits_incremental_content(self):
        client = FakeClient(["[vui] ", "Chào ", "bạn!"])
        (emotion, reply), received = self._run(client)
        self.assertGreater(len(received), 1, "phải phát nhiều lần, không phải chia 1 lần")
        self.assertEqual("".join(received), "Chào bạn!")
        self.assertEqual(reply, "Chào bạn!")
        self.assertNotIn("[", "".join(received))
        self.assertEqual(emotion, "vui")

    def test_user_cue_drives_emotion(self):
        client = FakeClient(["[buồn] ", "Mình hiểu mà."])
        (emotion, reply), _ = self._run(client, user="Mình vui quá")
        self.assertEqual(emotion, "vui")
        self.assertEqual(reply, "Mình hiểu mà.")

    def test_no_label_keeps_incremental_output(self):
        client = FakeClient(["Xin ", "chào ", "bạn."])
        (emotion, reply), received = self._run(client)
        self.assertEqual("".join(received), "Xin chào bạn.")
        self.assertEqual(reply, "Xin chào bạn.")
        self.assertEqual(emotion, "vui")

    def test_last_token_not_lost(self):
        chunks = [f"w{i} " for i in range(20)] + ["END"]
        client = FakeClient(chunks)
        (emotion, reply), received = self._run(client)
        self.assertTrue(reply.endswith("END"))
        self.assertEqual("".join(received), reply)

    def test_empty_response_reports_error(self):
        client = FakeClient([])
        (emotion, reply), received = self._run(client)
        self.assertEqual(emotion, "lo_lang")
        self.assertEqual(reply, llm.EMPTY_REPLY)
        self.assertEqual("".join(received), llm.EMPTY_REPLY)
        self.assertLessEqual(client.calls, 1, "không gọi model lần hai")

    def test_whitespace_only_response_is_error(self):
        client = FakeClient(["   ", "\n"])
        (emotion, reply), _ = self._run(client)
        self.assertEqual(emotion, "lo_lang")

    def test_midstream_error_reports_interrupted(self):
        client = FakeClient(["Chào ", "bạn"], raise_after=1)
        (emotion, reply), received = self._run(client)
        self.assertEqual(emotion, "lo_lang")
        self.assertEqual(reply, llm.STREAM_INTERRUPTED)

    def test_stream_without_done_is_interrupted(self):
        client = FakeClient(["Chào ", "bạn"], with_done=False)
        (emotion, reply), _ = self._run(client)
        self.assertEqual(emotion, "lo_lang")
        self.assertEqual(reply, llm.STREAM_INTERRUPTED)

    def test_cjk_output_rejected(self):
        client = FakeClient(["[vui] ", "你好", " bạn"])
        (emotion, reply), _ = self._run(client)
        self.assertEqual(emotion, "lo_lang")
        self.assertEqual(reply, llm.CJK_REPLACEMENT)

    def test_cancel_stops_and_returns_nothing(self):
        cancel = threading.Event()
        got = {"n": 0}

        def on_content(text):
            got["n"] += 1
            cancel.set()

        client = FakeClient([f"part{i} " for i in range(50)])
        with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
            emotion, reply = llm.ask_model_stream("Chào", [], on_content=on_content, cancel=cancel)
        self.assertEqual(reply, "")
        self.assertEqual(emotion, "binh_thuong")
        self.assertLess(got["n"], 50)

    def test_only_one_model_call_no_retry(self):
        history = [{"role": "assistant", "content": "Chào bạn! Hôm nay thế nào?"}]
        client = FakeClient(["[vui] Chào bạn! Hôm nay thế nào?"])
        self._run(client, history=history)
        self.assertEqual(client.calls, 1, "anti-repeat không được gọi model lần hai")

    def test_metadata_not_forwarded(self):
        client = FakeClient(["Chào!"])
        (emotion, reply), received = self._run(client)
        joined = "".join(received)
        self.assertNotIn("eval_count", joined)
        self.assertNotIn("done", joined)
        self.assertNotIn("assistant", joined)

    def test_pydantic_chunks_supported(self):
        client = PydanticFakeClient(["[vui] ", "Chào ", "bạn!"])
        (emotion, reply), received = self._run(client)
        self.assertEqual(reply, "Chào bạn!")
        self.assertEqual("".join(received), "Chào bạn!")

    def test_emotion_ready_early(self):
        client = FakeClient(["[", "vui", "] Chào ", "bạn"])
        emotions = []
        with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
            llm.ask_model_stream("Chào", [], on_content=lambda t: None,
                                 on_emotion=emotions.append)
        self.assertTrue(emotions)
        self.assertIn(emotions[0], llm.VALID_EMOTIONS)

    def test_memory_command_streams_instant_text(self):
        client = FakeClient(["not used"])
        with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
            received = []
            emotion, reply = llm.ask_model_stream(
                "Nhớ giúp mình: sinh nhật mình 12/3", [], on_content=received.append
            )
        self.assertEqual(client.calls, 0)
        self.assertIn("12/3", reply)
        self.assertEqual("".join(received), reply)

    def test_ollama_unavailable_reports_error(self):
        with patch.object(llm, "OLLAMA_OK", False):
            received = []
            emotion, reply = llm.ask_model_stream("Chào", [], on_content=received.append)
        self.assertEqual(emotion, "lo_lang")
        self.assertIn("Ollama", reply)


class TestChatWorkerSignals(TempHistoryCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def _run_worker(self, client, stream=True, user="Chào bạn"):
        worker = llm.ChatWorker(user, [], stream=stream)
        chunks, finished, quality = [], [], []

        from PySide6.QtCore import Qt

        worker.chunk.connect(lambda t: chunks.append(t), Qt.DirectConnection)
        worker.stream_finished.connect(
            lambda rid, e, r: finished.append((rid, e, r)), Qt.DirectConnection
        )
        worker.reply_ready.connect(lambda e, r: quality.append((e, r)), Qt.DirectConnection)
        with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
            worker.run()
        return chunks, finished, quality

    def test_worker_streams_all_tokens_exactly_once(self):
        client = FakeClient(list("abcdefghij"))
        chunks, finished, _ = self._run_worker(client)
        self.assertEqual("".join(chunks), "abcdefghij")
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0][2], "abcdefghij")

    def test_worker_non_stream_compat(self):
        with patch.object(llm, "ask_model", return_value=("vui", "Chào bạn!")):
            chunks, finished, quality = self._run_worker(FakeClient([]), stream=False)
        self.assertEqual(len(finished), 1)
        self.assertEqual(finished[0][2], "Chào bạn!")
        self.assertIn(("vui", "Chào bạn!"), quality)

    def test_worker_cancelled_emits_no_reply(self):
        worker = llm.ChatWorker("Chào", [], stream=True)
        worker.cancel()
        finished = []

        from PySide6.QtCore import Qt

        worker.stream_finished.connect(lambda *a: finished.append(a), Qt.DirectConnection)
        client = FakeClient(list("abcdefg"))
        with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
            worker.run()
        self.assertEqual(finished, [])


class TestChatWindowStreaming(TempHistoryCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def test_live_stream_not_in_history_until_finished(self):
        from face.chat_window import ChatWindow

        win = ChatWindow()
        history = []
        win.set_history(history)
        win.begin_stream()
        win.append_stream("Chào ")
        win.append_stream("bạn!")
        self.assertEqual(history, [], "token không được lưu thành message")
        self.assertIn("Chào bạn!", win._view.toPlainText())
        win.finish_stream("Chào bạn!")
        history.append({"role": "assistant", "content": "Chào bạn!"})
        win.set_history(history)
        self.assertFalse(win.is_streaming)
        self.assertEqual(win._view.toPlainText().count("Chào bạn!"), 1)
        win.shutdown()

    def test_cancel_stream_removes_live_bubble(self):
        from face.chat_window import ChatWindow

        win = ChatWindow()
        history = []
        win.set_history(history)
        win.begin_stream()
        win.append_stream("dở dang")
        win.cancel_stream()
        self.assertEqual(history, [])
        self.assertNotIn("dở dang", win._view.toPlainText())
        win.shutdown()


class TestAppStreamingIntegration(TempHistoryCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([sys.argv[0]])

    def _make_window(self):
        from berry_app import BerryWindow

        win = BerryWindow(
            {"voice_enabled": False, "idle_actions": False, "auto_listen": False},
            [],
        )
        win._no_persist = True
        win._voice_engine.speak = lambda *a, **k: None
        return win

    def tearDown(self):
        super().tearDown()

    def _run_turn(self, win, chunks):
        worker = llm.ChatWorker("Chào Berry", win._history, stream=True)
        win._start_stream_ui(worker)
        client = FakeClient(chunks)
        with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
            worker.run()
        self.app.processEvents()
        win._flush_stream_chunks()
        return worker

    def test_single_history_entry_per_turn(self):
        win = self._make_window()
        try:
            self._run_turn(win, ["[vui] ", "Chào ", "bạn! ", "Hôm nay thế nào?"])
            self.assertEqual(len(win._history), 2)
            self.assertEqual(win._history[0]["role"], "user")
            self.assertEqual(win._history[1]["role"], "assistant")
            self.assertEqual(win._history[1]["content"], "Chào bạn! Hôm nay thế nào?")
            self.assertNotIn("[vui]", win._history[1]["content"])
        finally:
            win._scheduler.stop()
            win.close()

    def test_no_reply_emitted_after_new_request(self):
        win = self._make_window()
        try:
            old = llm.ChatWorker("Câu cũ", win._history, stream=True)
            win._start_stream_ui(old)
            old.cancel()
            client = FakeClient(["nội dung cũ"])
            with patch.object(llm, "OLLAMA_OK", True), patch.object(llm, "_CLIENT", client):
                old.run()
            self.app.processEvents()
            self.assertEqual(win._history, [])
        finally:
            win._scheduler.stop()
            win.close()

    def test_supersede_does_not_abandon_running_qthread(self):
        """Gửi câu mới giữa stream không được bỏ tham chiếu QThread đang chạy.

        Bỏ tham chiếu QThread đang chạy -> Qt abort cả tiến trình
        ("QThread destroyed while running"). Đây là hồi quy thật đã gặp khi
        supersede nhiều lần.
        """
        win = self._make_window()
        try:
            old = llm.ChatWorker("Câu cũ", win._history, stream=True)
            win._start_stream_ui(old)
            win._worker = old
            old.isRunning = lambda: True
            waited = {"v": False}

            def fake_wait(ms):
                waited["v"] = True
                return True

            old.wait = fake_wait
            win._supersede_worker()
            self.assertTrue(waited["v"], "phải chờ QThread cũ kết thúc")
            self.assertTrue(old.cancelled, "phải cancel worker cũ")
        finally:
            win._scheduler.stop()
            win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
