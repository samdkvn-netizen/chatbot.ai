import sys

import openpyxl
from openpyxl.styles import Font, PatternFill
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)
FILE_PATH = DATA / "lich_cua_toi.xlsx"

def create_template():
    if FILE_PATH.exists():
        print(f"File đã tồn tại: {FILE_PATH}. Không ghi đè để tránh mất dữ liệu.")
        return

    wb = openpyxl.Workbook()
    
    ws1 = wb.active
    ws1.title = "Lich_hoc"
    headers1 = ["Tên môn", "Thứ", "Bắt đầu", "Kết thúc", "Phòng", "Nhắc trước (phút)"]
    ws1.append(headers1)
    ws1.append(["Giải tích", "Thứ 2", "07:30", "09:30", "A1-201", 15])
    ws1.append(["Vật lý", "Thứ 4", "13:00", "15:00", "B2-105", 30])

    ws2 = wb.create_sheet("Lich_lam")
    headers2 = ["Công việc", "Thứ", "Bắt đầu", "Kết thúc", "Địa điểm", "Nhắc trước (phút)"]
    ws2.append(headers2)
    ws2.append(["Ca tối", "Thứ 6", "18:00", "22:00", "Quán Cafe", 60])

    for ws in [ws1, ws2]:
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
        for col in ws.columns:
            max_length = max(len(str(cell.value)) for cell in col)
            ws.column_dimensions[col[0].column_letter].width = max_length + 4

    wb.save(FILE_PATH)
    print(f"Đã tạo file mẫu: {FILE_PATH}")
    print("Hãy mở file này, điền lịch thật của bạn vào, rồi lưu lại.")

if __name__ == "__main__":
    create_template()