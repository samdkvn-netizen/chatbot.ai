"""
cai_tu_khoi_dong.py - Cho Berry tự hiện và chào mỗi khi bật máy (Windows).

Đặt file này CÙNG THƯ MỤC với berry_app.py, rồi chạy:

    python cai_tu_khoi_dong.py            # cài: tạo lối tắt trong thư mục Startup
    python cai_tu_khoi_dong.py --test     # chạy thử Berry ngay (như khi bật máy)
    python cai_tu_khoi_dong.py --remove   # gỡ: xóa lối tắt

Cách hoạt động:
  * Tạo lối tắt Berry.lnk trong thư mục Startup của Windows. Windows chạy mọi lối tắt
    trong thư mục này sau khi bạn đăng nhập.
  * Lối tắt chạy pythonw.exe (bản Python KHÔNG mở cửa sổ đen) cùng tham số --startup.
  * Dùng đúng bản Python đang chạy file này, vì bản đó phải có PySide6. Hãy chạy lệnh
    bằng bản Python bạn đã cài PySide6 (ví dụ: py -3.10 cai_tu_khoi_dong.py).
  * Lối tắt tên Berry.lnk sẽ GHI ĐÈ lối tắt Berry.lnk cũ (nếu bạn đã tạo trước đây cho
    bản khuôn mặt cũ), nên không bị hai khuôn mặt cùng hiện. Dù vậy, khuôn mặt cũng tự
    chỉ cho phép chạy một bản cùng lúc.
  * Thư mục Startup bắt buộc nằm ổ C. Lối tắt chỉ TRỎ tới thư mục dự án, nên dự án
    vẫn nằm ở ổ D bình thường.
  * Nếu Berry không hiện sau khi bật máy, xem file data/logs/berry_app.log:
    lỗi được ghi vào đó.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "berry_app.py"
LNK_NAME = "Berry.lnk"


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


def ps_quote(text: str) -> str:
    """Bọc chuỗi trong nháy đơn của PowerShell; nháy đơn bên trong được nhân đôi."""
    return "'" + text.replace("'", "''") + "'"


def shortcut_script(lnk: Path, target: Path, script: Path, workdir: Path) -> str:
    """Lệnh PowerShell tạo lối tắt. Đường dẫn có khoảng trắng được bọc cẩn thận."""
    args = f'"{script}" --startup'
    return (
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut(" + ps_quote(str(lnk)) + "); "
        "$s.TargetPath = " + ps_quote(str(target)) + "; "
        "$s.Arguments = " + ps_quote(args) + "; "
        "$s.WorkingDirectory = " + ps_quote(str(workdir)) + "; "
        "$s.WindowStyle = 7; "
        "$s.Description = 'Berry AI'; "
        "$s.Save()"
    )


def check_ready() -> None:
    if sys.platform != "win32":
        sys.exit("Script này chỉ dành cho Windows.")
    if not SCRIPT.exists():
        sys.exit(f"Không thấy {SCRIPT}.\nHãy đặt file này cùng thư mục với berry_app.py.")
    if importlib.util.find_spec("PySide6") is None:
        sys.exit(f"Bản Python này ({sys.executable}) chưa có PySide6.\n"
                 "Chạy: python -m pip install PySide6-Essentials\n"
                 "hoặc chạy script bằng đúng bản Python đã cài PySide6 (ví dụ: py -3.10 ...).")


def install() -> None:
    check_ready()
    lnk = startup_dir() / LNK_NAME
    existed = lnk.exists()
    target = pythonw_path()
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
           shortcut_script(lnk, target, SCRIPT, HERE)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not lnk.exists():
        sys.exit("Không tạo được lối tắt.\n" + (r.stderr or r.stdout))
    print(("Đã GHI ĐÈ" if existed else "Đã tạo") + f" lối tắt: {lnk}")
    print(f"  Chạy: {target}")
    print(f'  Tham số: "{SCRIPT}" --startup')
    print("\nXong. Khởi động lại máy (hoặc đăng xuất rồi đăng nhập lại) là Berry hiện lên và chào bạn.")
    print("Muốn thử ngay không cần khởi động lại:  python cai_tu_khoi_dong.py --test")


def remove() -> None:
    lnk = startup_dir() / LNK_NAME
    if lnk.exists():
        lnk.unlink()
        print(f"Đã xóa {lnk}. Berry sẽ không tự bật cùng máy nữa.")
    else:
        print("Không có lối tắt nào để xóa.")


def test() -> None:
    check_ready()
    print("Chạy thử như khi bật máy (chờ vài giây rồi khuôn mặt sẽ hiện và chào)...")
    subprocess.Popen([str(pythonw_path()), str(SCRIPT), "--startup"], cwd=str(HERE))
    marker = HERE / ".berry_last_greet"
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