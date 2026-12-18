#!/usr/bin/env python3
"""Unit tests cho cơ chế tự kiểm tra và khởi chạy ngầm Ollama (ensure_ollama_running)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core import llm


class _DummySocket:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)

    def __iter__(self):
        for content in self._chunks:
            yield {"message": {"role": "assistant", "content": content}, "done": False}
        yield {"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": len(self._chunks)}

    def close(self):
        pass


class TestOllamaAutostart(unittest.TestCase):
    def setUp(self):
        self._old_last_ts = llm._OLLAMA_LAST_START_TS
        llm._OLLAMA_LAST_START_TS = 0.0

    def tearDown(self):
        llm._OLLAMA_LAST_START_TS = self._old_last_ts

    def test_port_already_open_returns_true_without_popen(self):
        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434", "BERRY_AUTOSTART_OLLAMA": "1"}, clear=False),
            patch.object(llm.socket, "create_connection", return_value=_DummySocket()) as mock_conn,
            patch.object(llm.subprocess, "Popen") as mock_popen,
        ):
            ok = llm.ensure_ollama_running(wait=True, timeout=2.0)
        self.assertTrue(ok)
        mock_conn.assert_called()
        mock_popen.assert_not_called()

    def test_remote_ollama_host_returns_false_without_popen(self):
        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "http://192.168.1.50:11434", "BERRY_AUTOSTART_OLLAMA": "1"}, clear=False),
            patch.object(llm.socket, "create_connection", side_effect=OSError("refused")),
            patch.object(llm.subprocess, "Popen") as mock_popen,
        ):
            ok = llm.ensure_ollama_running(wait=True, timeout=2.0)
        self.assertFalse(ok)
        mock_popen.assert_not_called()

    def test_disabled_by_env_returns_false_without_popen(self):
        for val in ("0", "false", "FALSE"):
            with self.subTest(val=val):
                with (
                    patch.dict(os.environ, {"OLLAMA_HOST": "", "BERRY_AUTOSTART_OLLAMA": val}, clear=False),
                    patch.object(llm.socket, "create_connection", side_effect=OSError("refused")),
                    patch.object(llm.subprocess, "Popen") as mock_popen,
                ):
                    ok = llm.ensure_ollama_running(wait=True, timeout=2.0)
                self.assertFalse(ok)
                mock_popen.assert_not_called()

    def test_port_closed_spawns_serve_with_create_no_window_and_waits(self):
        state = {"checks": 0}

        def fake_connect(addr, timeout=0.4):
            state["checks"] += 1
            # 2 lần đầu (trước lock + trong lock) đóng; sau khi spawn thì mở
            if state["checks"] <= 2:
                raise ConnectionRefusedError("closed")
            return _DummySocket()

        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "http://0.0.0.0:11434", "BERRY_AUTOSTART_OLLAMA": "1"}, clear=False),
            patch.object(llm.socket, "create_connection", side_effect=fake_connect) as mock_conn,
            patch.object(llm.shutil, "which", return_value=r"C:\Program Files\Ollama\ollama.exe"),
            patch.object(llm.subprocess, "Popen", return_value=MagicMock()) as mock_popen,
        ):
            ok = llm.ensure_ollama_running(wait=True, timeout=2.0)

        self.assertTrue(ok)
        # 0.0.0.0 phải được chuẩn hóa thành 127.0.0.1 khi kiểm tra cổng
        self.assertEqual(mock_conn.call_args_list[0].args[0], ("127.0.0.1", 11434))
        mock_popen.assert_called_once()
        args, kwargs = mock_popen.call_args
        self.assertEqual(args[0], [r"C:\Program Files\Ollama\ollama.exe", "serve"])
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        self.assertTrue(kwargs["close_fds"])
        if os.name == "nt":
            self.assertTrue(kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW)
            self.assertTrue(kwargs["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP)

    def test_concurrent_calls_spawn_at_most_once_with_lock_and_cooldown(self):
        spawned_event = threading.Event()
        port_open_event = threading.Event()

        def fake_popen(cmd, **kwargs):
            # Giữ nhẹ trong lock để luồng thứ 2 tới kịp, sau đó mở cổng
            spawned_event.set()
            time.sleep(0.05)
            return MagicMock()

        def fake_connect(addr, timeout=0.4):
            if port_open_event.is_set():
                return _DummySocket()
            raise ConnectionRefusedError("closed")

        results: list[bool] = []
        barrier = threading.Barrier(2)

        def worker():
            barrier.wait()
            results.append(llm.ensure_ollama_running(wait=True, timeout=2.0))

        def open_port_soon():
            spawned_event.wait(timeout=1.0)
            time.sleep(0.1)
            port_open_event.set()

        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "", "BERRY_AUTOSTART_OLLAMA": "1"}, clear=False),
            patch.object(llm.socket, "create_connection", side_effect=fake_connect),
            patch.object(llm.shutil, "which", return_value=r"C:\Ollama\ollama.exe"),
            patch.object(llm.subprocess, "Popen", side_effect=fake_popen) as mock_popen,
        ):
            t1 = threading.Thread(target=worker)
            t2 = threading.Thread(target=worker)
            opener = threading.Thread(target=open_port_soon)
            t1.start()
            t2.start()
            opener.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)
            opener.join(timeout=3.0)

        self.assertEqual(results, [True, True])
        self.assertEqual(mock_popen.call_count, 1)

    def test_missing_ollama_binary_returns_false_cleanly(self):
        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "", "BERRY_AUTOSTART_OLLAMA": "1", "LOCALAPPDATA": ""}, clear=False),
            patch.object(llm.socket, "create_connection", side_effect=OSError("closed")),
            patch.object(llm.shutil, "which", return_value=None),
            patch.object(llm.subprocess, "Popen") as mock_popen,
        ):
            ok = llm.ensure_ollama_running(wait=True, timeout=1.0)
        self.assertFalse(ok)
        mock_popen.assert_not_called()

    def test_wait_false_returns_immediately_after_spawn(self):
        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "", "BERRY_AUTOSTART_OLLAMA": "1"}, clear=False),
            patch.object(llm.socket, "create_connection", side_effect=OSError("closed")),
            patch.object(llm.shutil, "which", return_value=r"C:\Ollama\ollama.exe"),
            patch.object(llm.subprocess, "Popen", return_value=MagicMock()) as mock_popen,
        ):
            ok = llm.ensure_ollama_running(wait=False, timeout=8.0)
        self.assertTrue(ok)
        mock_popen.assert_called_once()

    def test_ask_model_stream_retries_once_when_autostart_succeeds(self):
        calls = {"n": 0}

        class RecoveringClient:
            def chat(self, **kwargs):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise ConnectionError("Failed to connect to Ollama")
                return _FakeStream(["[vui] ", "Chào ", "bạn!"])

        received: list[str] = []
        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}, clear=False),
            patch.object(llm, "OLLAMA_OK", True),
            patch.object(llm, "_CLIENT", RecoveringClient()),
            patch.object(llm, "ensure_ollama_running", return_value=True) as mock_ensure,
        ):
            emotion, reply = llm.ask_model_stream(
                "Chào bạn", [], on_content=received.append
            )

        self.assertEqual(calls["n"], 2)
        mock_ensure.assert_called_once()
        self.assertEqual(emotion, "vui")
        self.assertEqual(reply, "Chào bạn!")
        self.assertEqual("".join(received), "Chào bạn!")

    def test_ask_model_stream_no_retry_when_autostart_fails(self):
        calls = {"n": 0}

        class AlwaysDownClient:
            def chat(self, **kwargs):
                calls["n"] += 1
                raise ConnectionError("Failed to connect to Ollama")

        received: list[str] = []
        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}, clear=False),
            patch.object(llm, "OLLAMA_OK", True),
            patch.object(llm, "_CLIENT", AlwaysDownClient()),
            patch.object(llm, "ensure_ollama_running", return_value=False) as mock_ensure,
            patch.object(llm, "_find_ollama_executable", return_value=None),
        ):
            emotion, reply = llm.ask_model_stream(
                "Chào bạn", [], on_content=received.append
            )

        self.assertEqual(calls["n"], 1)
        mock_ensure.assert_called_once()
        self.assertEqual(emotion, "lo_lang")
        self.assertIn("Mình chưa thấy Ollama được cài trên máy", reply)
        self.assertEqual("".join(received), reply)

    def test_ask_model_non_stream_retries_once_when_autostart_succeeds(self):
        calls = {"n": 0}

        def fake_call(messages, temperature, num_predict=None, *, intent="chat"):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("Failed to connect to Ollama")
            return "[vui] Xin chào bạn!"

        with (
            patch.dict(os.environ, {"OLLAMA_HOST": "http://127.0.0.1:11434"}, clear=False),
            patch.object(llm, "OLLAMA_OK", True),
            patch.object(llm, "_call_ollama", side_effect=fake_call),
            patch.object(llm, "ensure_ollama_running", return_value=True) as mock_ensure,
        ):
            emotion, reply = llm.ask_model("Chào bạn", [])

        self.assertEqual(calls["n"], 2)
        mock_ensure.assert_called_once()
        self.assertEqual(emotion, "vui")
        self.assertEqual(reply, "Xin chào bạn!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
