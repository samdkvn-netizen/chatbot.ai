"""
cai_tu_khoi_dong.py - Cho Berry tự hiện và chào mỗi khi bật máy (Windows).

Đặt file này CÙNG THƯ MỤC với berry_app.py (hoặc gọi từ bản đóng gói Berry.exe), rồi chạy:

    python cai_tu_khoi_dong.py            # cài: tạo lối tắt trong thư mục Startup
    python cai_tu_khoi_dong.py --test     # chạy thử Berry ngay (như khi bật máy)
    python cai_tu_khoi_dong.py --remove   # gỡ: xóa lối tắt

Cách hoạt động:
  * Tạo lối tắt Berry.lnk trong thư mục Startup của Windows. Windows chạy mọi lối tắt
    trong thư mục này sau khi bạn đăng nhập.
  * Ở chế độ dev: lối tắt chạy pythonw.exe (không mở cửa sổ đen) cùng ``berry_app.py --startup``.
  * Ở chế độ đóng gói (PyInstaller ``Berry.exe``): lối tắt trỏ thẳng tới ``Berry.exe``
    cùng tham số ``--startup``.
  * Lối tắt tên Berry.lnk sẽ GHI ĐÈ lối tắt Berry.lnk cũ, nên không bị hai khuôn mặt
    cùng hiện. Dù vậy, ứng dụng cũng chỉ cho phép chạy một bản cùng lúc.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
SCRIPT = HERE / "berry_app.py"
LNK_NAME = "Berry.lnk"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def startup_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if not appdata:
        raise RuntimeError("Không tìm thấy biến môi trường APPDATA (đây có phải Windows không?).")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def pythonw_path() -> Path:
    """Ưu tiên pythonw.exe trong .venv của dự án; fallback về Python đang chạy."""
    venv_w = HERE / ".venv" / "Scripts" / "pythonw.exe"
    if venv_w.exists():
        return venv_w
    exe = Path(sys.executable)
    w = exe.with_name("pythonw.exe")
    return w if w.exists() else exe


def resolve_startup_target(
    exe_path: Path | str | None = None,
    *,
    frozen: bool | None = None,
) -> tuple[Path, str, Path]:
    """Trả về ``(target_path, arguments, working_dir)`` cho lối tắt Startup.

    - Khi frozen (``Berry.exe``) hoặc truyền tường minh ``exe_path``:
      trỏ trực tiếp vào ``Berry.exe`` với đối số ``--startup``.
    - Khi dev: trỏ vào ``pythonw.exe`` với đối số ``"<berry_app.py>" --startup``.
    """
    if exe_path is not None:
        target = Path(exe_path).resolve()
        return target, "--startup", target.parent

    use_frozen = is_frozen() if frozen is None else bool(frozen)
    if use_frozen:
        target = Path(sys.executable).resolve()
        return target, "--startup", target.parent

    target = pythonw_path()
    return target, f'"{SCRIPT}" --startup', HERE


def ps_quote(text: str) -> str:
    """Bọc chuỗi trong nháy đơn của PowerShell; nháy đơn bên trong được nhân đôi."""
    return "'" + text.replace("'", "''") + "'"


def shortcut_script(
    lnk: Path,
    target: Path,
    arguments: str | Path,
    workdir: Path,
) -> str:
    """Lệnh PowerShell tạo lối tắt. Đường dẫn có khoảng trắng được bọc cẩn thận."""
    # Tương thích ngược nếu caller cũ truyền Path tới berry_app.py thay vì chuỗi arguments
    args = f'"{arguments}" --startup' if isinstance(arguments, Path) else str(arguments)
    return (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + ps_quote(str(lnk)) + "); "
        "$s.TargetPath = " + ps_quote(str(target)) + "; "
        "$s.Arguments = " + ps_quote(args) + "; "
        "$s.WorkingDirectory = " + ps_quote(str(workdir)) + "; "
        "$s.WindowStyle = 7; "
        "$s.Description = 'Berry AI'; "
        "$s.Save()"
    )


def check_ready(
    exe_path: Path | str | None = None,
    *,
    frozen: bool | None = None,
) -> None:
    if sys.platform != "win32":
        sys.exit("Script này chỉ dành cho Windows.")
    use_frozen = is_frozen() if frozen is None else bool(frozen)
    if exe_path is not None or use_frozen:
        target, _, _ = resolve_startup_target(exe_path, frozen=use_frozen)
        if not target.is_file():
            sys.exit(f"Không thấy file thực thi {target}.")
        return
    if not SCRIPT.exists():
        sys.exit(f"Không thấy {SCRIPT}.\nHãy đặt file này cùng thư mục với berry_app.py.")
    if importlib.util.find_spec("PySide6") is None:
        sys.exit(
            f"Bản Python này ({sys.executable}) chưa có PySide6.\n"
            "Chạy: python -m pip install PySide6-Essentials\n"
            "hoặc chạy script bằng đúng bản Python đã cài PySide6 (ví dụ: py -3.10 ...)."
        )


def install(exe_path: Path | str | None = None) -> Path:
    check_ready(exe_path)
    lnk = startup_dir() / LNK_NAME
    existed = lnk.exists()
    target, args, workdir = resolve_startup_target(exe_path)
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        shortcut_script(lnk, target, args, workdir),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not lnk.exists():
        sys.exit("Không tạo được lối tắt.\n" + (r.stderr or r.stdout))
    print(("Đã GHI ĐÈ" if existed else "Đã tạo") + f" lối tắt: {lnk}")
    print(f"  Chạy: {target}")
    print(f"  Tham số: {args}")
    print("\nXong. Khởi động lại máy (hoặc đăng xuất rồi đăng nhập lại) là Berry hiện lên và chào bạn.")
    print("Muốn thử ngay không cần khởi động lại:  python cai_tu_khoi_dong.py --test")
    return lnk


def remove() -> bool:
    lnk = startup_dir() / LNK_NAME
    if lnk.exists():
        lnk.unlink()
        print(f"Đã xóa {lnk}. Berry sẽ không tự bật cùng máy nữa.")
        return True
    print("Không có lối tắt nào để xóa.")
    return False


def test(exe_path: Path | str | None = None) -> None:
    check_ready(exe_path)
    target, args, workdir = resolve_startup_target(exe_path)
    print("Chạy thử như khi bật máy (chờ vài giây rồi khuôn mặt sẽ hiện và chào)...")
    if exe_path is not None or is_frozen():
        subprocess.Popen([str(target), "--startup"], cwd=str(workdir))
    else:
        subprocess.Popen([str(target), str(SCRIPT), "--startup"], cwd=str(workdir))
    try:
        from core import config as _cfg

        marker = _cfg.GREET_MARKER
    except Exception:
        marker = workdir / "data" / ".berry_last_greet"
    print(f"Nếu Berry không chào vì vừa chào xong (cách chưa tới 20 phút), hãy xóa {marker} rồi thử lại.")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "--remove":
        remove()
    elif arg == "--test":
        test()
    elif arg in ("", "--install"):
        install()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
