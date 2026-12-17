import sys

import openpyxl
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)
FILE = DATA / "lich_cua_toi.xlsx"

def create():
    if FILE.exists():
        print("File đã tồn tại, không ghi đè.")
        return
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Lich_hoc"
    ws.append(["Tên môn", "Thứ", "Bắt đầu", "Kết thúc", "Phòng", "Nhắc trước"])
    ws.append(["Giải tích", "Thứ 2", "07:30", "09:30", "A1", 15])
    ws.append(["Vật lý", "Thứ 4", "13:00", "15:00", "B2", 30])
    wb.save(FILE)
    print(f"Đã tạo file mẫu: {FILE}. Hãy mở lên và điền lịch thật của bạn.")

if __name__ == "__main__":
    create()