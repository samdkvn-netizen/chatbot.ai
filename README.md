# Berry — trợ lý ảo khuôn mặt neon

Berry là một nhân vật ảo trên desktop (ưu tiên offline trên Windows 11):
khuôn mặt neon 33 biểu cảm, chat với Ollama cục bộ, nói tiếng Việt bằng
Piper TTS offline, nghe bằng Vosk STT offline, ghi nhớ dài hạn SQLite và nhắc lịch.

## Tính năng

- Khuôn mặt neon vẽ bằng PySide6 với **33 biểu cảm**, **27 hành động** và **4 kiểu mắt**
  (phẳng, long lanh, có đồng tử, lấp lánh).
- **Hệ thống cảm xúc**: Berry phân tích sắc thái tin nhắn (hỗ trợ tiếng Việt có dấu,
  không dấu và tiếng Anh) và thể hiện biểu cảm phù hợp có kèm nhãn cảm xúc do model sinh ra
  (`[vui]`, `[quan_tam]`, `[tinh_nghich]`…). Không gọi thêm LLM riêng để nhận diện cảm xúc.
- Tự thở, chớp mắt, liếc mắt và **hành động ngẫu nhiên** (nhún, nghiêng đầu,
  nháy mắt, ngáp…). Ban đêm các hành động nhẹ và thưa hơn.
- Miệng mấp máy theo nhịp khi đang nói.
- **Cửa sổ chat tách biệt (`ChatWindow`)** mặc định ẩn, mở khi click khuôn mặt hoặc `Ctrl+Space`.
- Chat với LLM local qua Ollama (`qwen3.5:2b-q4_K_M` mặc định, `num_ctx=4096`).
- Nói tiếng Việt (offline-first):
  - `Piper` (offline, model `vi_VN-csa-voice-piper-v3-medium`) — ưu tiên chính.
  - `pyttsx3` / `SAPI` dự phòng cục bộ.
  - `edge-tts` (online) tắt mặc định, chỉ bật khi đặt `BERRY_TTS_ALLOW_ONLINE=1`.
- Nghe bằng micro: **Vosk STT offline** (`models/stt/vosk-model-small-vn-0.4`) + Wake Word (`"Berry ơi"`) + nhận diện giọng chủ nhân cục bộ mã hóa **AES-256-GCM + Windows DPAPI**.
- Nhắc lịch trước giờ và nhắc bù sau khi máy ngủ (60 phút), đọc lịch từ Excel và hỗ trợ thêm lịch qua chat có xác nhận.
- Đọc hiểu tài liệu cục bộ (PDF, DOCX có chống Zip-Bomb, TXT) với SQLite FTS5.
- Kho ký ức dài hạn SQLite WAL (`data/berry.db`) có chống trùng, xử lý mâu thuẫn, ghim ký ức và sao lưu/khôi phục.

## Cài đặt

```powershell
python -m pip install -r requirements.txt
```

Model Piper mặc định cấu hình tại `core/config.py` là `models/tts/vi_VN-csa-voice-piper-v3-medium.onnx` (và file `vi_VN-csa-voice-piper-v3-medium.onnx.json` đi kèm). Đặt 2 file này vào `models/tts/`, hoặc nếu muốn dùng model dự phòng `vi_VN-vais1000-medium`, tải về và đặt `BERRY_TTS_MODEL` / `BERRY_TTS_CONFIG`:

```powershell
New-Item -ItemType Directory -Force models\tts | Out-Null
Invoke-WebRequest `
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx `
  -OutFile models\tts\vi_VN-vais1000-medium.onnx
Invoke-WebRequest `
  https://huggingface.co/rhasspy/piper-voices/resolve/main/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json `
  -OutFile models\tts\vi_VN-vais1000-medium.onnx.json
```

Model Vosk STT tiếng Việt (cho nhận dạng giọng nói offline và Wake Word): tải `vosk-model-small-vn-0.4.zip` từ [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) và giải nén vào `models/stt/vosk-model-small-vn-0.4/`:

```powershell
New-Item -ItemType Directory -Force models\stt | Out-Null
Invoke-WebRequest `
  https://alphacephei.com/vosk/models/vosk-model-small-vn-0.4.zip `
  -OutFile models\stt\vosk-model-small-vn-0.4.zip
Expand-Archive -Path models\stt\vosk-model-small-vn-0.4.zip -DestinationPath models\stt -Force
Remove-Item models\stt\vosk-model-small-vn-0.4.zip
```

Cần Ollama đang chạy và đã tải model:

```powershell
ollama serve
ollama pull qwen3.5:2b-q4_K_M
```

## Chạy

```powershell
python berry_app.py
```

Hoặc nhấp đôi `start_berry.bat`.

Tùy chọn của `berry_app.py`:

| Lệnh | Ý nghĩa |
| --- | --- |
| `--startup` | Chế độ tự khởi động, chờ 5 giây rồi chào |
| `--no-voice` | Tắt giọng nói |
| `--selftest` | Tự kiểm tra giao diện rồi thoát |

## Điều khiển

Giao diện gồm khuôn mặt neon, thanh công cụ nổi (`HoverToolbar`: chat, micro, giọng nói, yên lặng, camera, cài đặt) hiện khi rê chuột và cửa sổ chat tách biệt (`ChatWindow`).

- **Mở ô chat**: `Ctrl+Space`, nhấp đúp vào khuôn mặt, hoặc chuột phải →
  “Nhập tin nhắn…”.
- **Gửi tin**: Enter. **Ẩn ô chat**: `Esc`.
- **Nói bằng micro**: `Ctrl+M` hoặc nút 🎤.
- **Kéo cửa sổ**: giữ chuột trái trên khuôn mặt và kéo.
- **Chuột phải**:
  - 33 biểu cảm;
  - 4 kiểu mắt;
  - làm thử hành động ngẫu nhiên / bật-tắt hành động ngẫu nhiên;
  - nhập tin nhắn, nghe, bật-tắt giọng nói;
  - bật-tắt trò chuyện rảnh tay;
  - xóa lịch sử chat, thoát.
- Khi ô chat **ẩn**, cửa sổ đang được chọn:
  - `1`–`0`, `Q W E R T Y U I O P A F J` → các biểu cảm nhanh (tổng 33 biểu cảm);
  - `S` → đổi kiểu mắt;
  - `G` → làm thử hành động ngẫu nhiên;
  - `H` → bật/tắt hành động ngẫu nhiên;
  - `Space` → thử trạng thái đang nói.
- `Esc`: ẩn ô chat nếu đang hiện, nếu không thì thoát Berry.

## Lịch

Tạo file mẫu:

```powershell
python tao_lich.py
```

Hoặc dùng `tao_mau_excel.py` để có cả sheet `Lich_hoc` và `Lich_lam`.
Sau đó sửa `data/lich_cua_toi.xlsx` và nạp lại:

```powershell
python tools/import_excel.py
```

Cột: `Tên`, `Thứ`, `Bắt đầu`, `Kết thúc`, `Địa điểm`, `Nhắc trước (phút)`.

## Tự khởi động cùng Windows

```powershell
python cai_tu_khoi_dong.py           # cài
python cai_tu_khoi_dong.py --test    # chạy thử
python cai_tu_khoi_dong.py --remove  # gỡ
```

## Cấu trúc

```
berry_app.py             ứng dụng chính (cửa sổ chính, điều phối)
app/                     mixin tách theo chức năng (bootstrap, chat, voice, camera, proactive, document)
face/
  screen_face.py         hình học 33 biểu cảm, 27 hành động + FaceCanvas + demo
core/
  config.py              đường dẫn, model, giọng nói
  llm.py                 Ollama + prompt + lịch sử
  tts.py                 Piper / pyttsx3 / SAPI / edge-tts (tùy chọn)
  stt.py                 micro + Vosk / faster-whisper offline
  scheduler.py           SQLite + Excel + nhắc lịch
tools/import_excel.py    nạp lịch từ Excel
data/                    cấu hình, lịch sử, log, database
```

## Kiểm thử

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python berry_app.py --selftest --no-voice
```

## Ghi chú

- `data/logs/berry_app.log` ghi lỗi và trạng thái khởi động (tự xoay vòng 2 MB × 3 bản).
- `.berry_last_greet` giữ mốc chào gần nhất (20 phút).
- Xem hướng dẫn tối ưu GPU/VRAM khi chạy song song model khác tại [docs/development/GPU_MANAGEMENT.md](docs/development/GPU_MANAGEMENT.md).
- Một số biến môi trường cấu hình chính (`core/config.py`):
  - `BERRY_MODEL` (model Ollama, mặc định `qwen3.5:2b-q4_K_M`)
  - `BERRY_LLM_TIMEOUT` (giây chờ Ollama, mặc định `180`), `BERRY_LLM_NUM_CTX` (mặc định `4096`), `BERRY_LLM_KEEP_ALIVE` (mặc định `-1`)
  - `BERRY_TTS_MODEL` / `BERRY_TTS_CONFIG` (model Piper), `BERRY_TTS_ALLOW_ONLINE` (`1` để bật `edge-tts`), `BERRY_TTS_VOICE`
  - `BERRY_STT_LANGUAGE` (mặc định `vi-VN`), `BERRY_DATA_DIR` (đổi thư mục dữ liệu)
- Nếu micro không nhận tiếng Việt, kiểm tra `PyAudio`, gói `vosk` và model tại `models/stt/vosk-model-small-vn-0.4/`.

## Giấy phép

Dự án được phát hành theo giấy phép **GNU General Public License v3.0 (GPL-3.0-or-later)**. Xem toàn văn tại tệp [LICENSE](LICENSE).
