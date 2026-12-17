"""Nạp lịch từ file Excel vào cơ sở dữ liệu Berry.

Chạy:
    python tools/import_excel.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from core import config, scheduler  # noqa: E402
from core.console import setup_console  # noqa: E402


def main() -> int:
    setup_console()
    config.ensure_dirs()
    scheduler.init_db()
    if not config.EXCEL_PATH.is_file():
        print(
            f"Chưa có file Excel: {config.EXCEL_PATH}\n"
            "Tạo file mẫu bằng: python tao_mau_excel.py"
        )
        return 0
    count = scheduler.load_excel()
    if count:
        print(f"Đã nạp {count} sự kiện từ {config.EXCEL_PATH}.")
    else:
        print(
            "Không nạp được sự kiện nào. Kiểm tra tên sheet/cột và cài openpyxl:\n"
            f"  {config.EXCEL_PATH}\n"
            "  pip install openpyxl"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
