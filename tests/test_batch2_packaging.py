#!/usr/bin/env python3
"""Unit tests cho Đợt 2 — Chuẩn bị đóng gói PyInstaller onedir (Berry.exe)."""

from __future__ import annotations

import ast
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cai_tu_khoi_dong
from core import config, speech_model


class TestFrozenPathsAndDataDir(unittest.TestCase):
    def test_greet_marker_lives_in_data_dir(self):
        self.assertEqual(config.GREET_MARKER, config.DATA / ".berry_last_greet")
        self.assertEqual(config.GREET_MARKER.parent, config.DATA)

    def test_frozen_app_dir_and_resource_dir(self):
        with tempfile.TemporaryDirectory(prefix="berry_frozen_") as td:
            root = Path(td)
            fake_exe = root / "Berry.exe"
            fake_exe.write_bytes(b"")
            fake_meipass = root / "_internal"
            fake_meipass.mkdir()

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "_MEIPASS", str(fake_meipass), create=True),
                patch.object(sys, "executable", str(fake_exe)),
            ):
                self.assertTrue(config.is_frozen())
                self.assertEqual(config.get_app_dir(), root.resolve())
                self.assertEqual(config.get_resource_dir(), fake_meipass.resolve())

    def test_frozen_models_resolution_priority_app_then_data_then_resource(self):
        with tempfile.TemporaryDirectory(prefix="berry_models_prio_") as td:
            base = Path(td)
            app_dir = base / "app"
            data_dir = base / "data"
            res_dir = base / "_internal"
            for d in (app_dir, data_dir, res_dir):
                d.mkdir()

            # 1. Chỉ có trong RESOURCE_DIR (_internal)
            res_tts = res_dir / "models" / "tts"
            res_tts.mkdir(parents=True)
            with patch.object(sys, "frozen", True, create=True):
                found = config.resolve_models_dir(
                    "tts", app_dir=app_dir, data_dir=data_dir, resource_dir=res_dir
                )
                self.assertEqual(found, res_tts)

                # 2. Thêm vào DATA -> DATA thắng RESOURCE_DIR
                data_tts = data_dir / "models" / "tts"
                data_tts.mkdir(parents=True)
                found = config.resolve_models_dir(
                    "tts", app_dir=app_dir, data_dir=data_dir, resource_dir=res_dir
                )
                self.assertEqual(found, data_tts)

                # 3. Thêm vào APP_DIR -> APP_DIR thắng cả DATA lẫn RESOURCE_DIR
                app_tts = app_dir / "models" / "tts"
                app_tts.mkdir(parents=True)
                found = config.resolve_models_dir(
                    "tts", app_dir=app_dir, data_dir=data_dir, resource_dir=res_dir
                )
                self.assertEqual(found, app_tts)

    def test_frozen_data_dir_env_portable_and_readonly_fallback(self):
        with tempfile.TemporaryDirectory(prefix="berry_frozen_data_") as td:
            base = Path(td)
            app_dir = base / "ProgramFilesBerry"
            app_dir.mkdir()
            fake_exe = app_dir / "Berry.exe"
            fake_exe.write_bytes(b"")
            local_app = base / "LocalAppData"
            local_app.mkdir()

            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(sys, "executable", str(fake_exe)),
            ):
                # 1. BERRY_DATA_DIR luôn ưu tiên tuyệt đối
                custom = base / "explicit_override"
                with patch.dict(
                    os.environ,
                    {"BERRY_DATA_DIR": str(custom), "LOCALAPPDATA": str(local_app)},
                    clear=False,
                ):
                    self.assertEqual(config.resolve_data_dir(), custom)

                # 2. APP_DIR ghi được (portable) -> APP_DIR / "data"
                with (
                    patch.dict(
                        os.environ,
                        {"BERRY_DATA_DIR": "", "LOCALAPPDATA": str(local_app)},
                        clear=False,
                    ),
                    patch.object(config, "_is_dir_writable", return_value=True),
                ):
                    self.assertEqual(
                        config.resolve_data_dir(), app_dir.resolve() / "data"
                    )

                # 3. APP_DIR chỉ đọc (vd Program Files) -> %LOCALAPPDATA%\BerryAI\data
                with (
                    patch.dict(
                        os.environ,
                        {"BERRY_DATA_DIR": "", "LOCALAPPDATA": str(local_app)},
                        clear=False,
                    ),
                    patch.object(config, "_is_dir_writable", return_value=False),
                ):
                    self.assertEqual(
                        config.resolve_data_dir(), local_app / "BerryAI" / "data"
                    )


class TestSpeechModelFrozenSafety(unittest.TestCase):
    def test_ensure_vendor_path_noop_when_frozen_and_vendor_missing(self):
        with tempfile.TemporaryDirectory(prefix="berry_no_vendor_") as td:
            missing_vendor = Path(td) / "vendor"
            before = list(sys.path)
            with (
                patch.object(sys, "frozen", True, create=True),
                patch.object(speech_model, "VENDOR_DIR", missing_vendor),
            ):
                speech_model.ensure_vendor_path()
            self.assertEqual(sys.path, before)
            self.assertNotIn(str(missing_vendor), sys.path)


class TestStartupShortcutModes(unittest.TestCase):
    def test_resolve_startup_target_dev_mode(self):
        target, args, workdir = cai_tu_khoi_dong.resolve_startup_target(frozen=False)
        self.assertEqual(workdir, cai_tu_khoi_dong.HERE)
        self.assertIn("berry_app.py", args)
        self.assertIn("--startup", args)
        self.assertTrue(target.name.lower().startswith("python"))

    def test_resolve_startup_target_frozen_and_explicit_exe(self):
        with tempfile.TemporaryDirectory(prefix="berry_exe_test_") as td:
            fake_exe = Path(td) / "Berry.exe"
            fake_exe.write_bytes(b"")

            # Trường hợp frozen=True
            with patch.object(sys, "executable", str(fake_exe)):
                target, args, workdir = cai_tu_khoi_dong.resolve_startup_target(
                    frozen=True
                )
            self.assertEqual(target, fake_exe.resolve())
            self.assertEqual(args, "--startup")
            self.assertEqual(workdir, fake_exe.resolve().parent)

            # Trường hợp truyền exe_path tường minh + kiểm tra check_ready bỏ qua PySide6
            with (
                patch.object(sys, "platform", "win32"),
                patch("importlib.util.find_spec", return_value=None) as mock_spec,
            ):
                cai_tu_khoi_dong.check_ready(exe_path=fake_exe)
                mock_spec.assert_not_called()

            ps = cai_tu_khoi_dong.shortcut_script(
                Path(td) / "Berry.lnk", target, args, workdir
            )
            self.assertIn(str(fake_exe.resolve()), ps)
            self.assertIn("'--startup'", ps)


class TestBerrySpecAndBuildAssets(unittest.TestCase):
    def test_berry_spec_ast_and_required_settings(self):
        spec_path = ROOT / "berry.spec"
        self.assertTrue(spec_path.is_file(), "Thiếu file berry.spec")
        source = spec_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(spec_path))

        # Kiểm tra gọi COLLECT (onedir), EXE với console=False, name="Berry"
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        func_names = {
            node.func.id for node in calls if isinstance(node.func, ast.Name)
        }
        self.assertIn("Analysis", func_names)
        self.assertIn("PYZ", func_names)
        self.assertIn("EXE", func_names)
        self.assertIn("COLLECT", func_names)

        exe_calls = [
            node
            for node in calls
            if isinstance(node.func, ast.Name) and node.func.id == "EXE"
        ]
        self.assertTrue(exe_calls)
        exe_kw = {kw.arg: kw.value for kw in exe_calls[0].keywords if kw.arg}
        self.assertIsInstance(exe_kw.get("console"), ast.Constant)
        self.assertFalse(exe_kw["console"].value)
        self.assertEqual(exe_kw["name"].value, "Berry")

        # Kiểm tra các công tắc môi trường & danh sách excludes bắt buộc
        self.assertIn("BERRY_INCLUDE_OPENCV", source)
        self.assertIn("BERRY_BUNDLE_MODELS", source)
        for excluded in ("sympy", "mpmath", "fitz", "PyMuPDF"):
            self.assertIn(f'"{excluded}"', source)

    def test_license_notices_and_build_script_exist(self):
        notices = ROOT / "THIRD_PARTY_LICENSES.txt"
        build_ps1 = ROOT / "tools" / "build_beta.ps1"
        self.assertTrue(notices.is_file())
        self.assertTrue(build_ps1.is_file())
        notices_txt = notices.read_text(encoding="utf-8")
        for kw in ("GPL-3.0", "LGPL-3.0", "PySide6", "piper-tts", "pypdf", "vosk"):
            self.assertIn(kw, notices_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
