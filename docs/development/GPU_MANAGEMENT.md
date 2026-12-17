# GPU MANAGEMENT — Hướng dẫn cho người dùng Berry

GPU: RTX 3050 Laptop 6 GB. Model Berry: `qwen3.5:2b-q4_K_M` (~1.9 GB trên đĩa, mặc định `LLM_NUM_CTX=4096` tại `core/config.py`).
Model coding agent (OpenCode): `qwen2.5-coder:7b` (~4.2-8.1 GB).

**Hai model không thể cùng nằm 100% GPU.** Khi cả hai được yêu cầu cùng lúc,
Ollama sẽ half-offload model sau → reload liên tục → Berry chậm 30-70 giây.

## Cách xử lý từ phía người dùng (Berry không tự can thiệp)

### Khi muốn Berry trả lời nhanh

Trước khi dùng chat, nếu không cần OpenCode làm việc nền:

```powershell
# Tạm gỡ model coder khỏi VRAM (không xóa model, chỉ unload)
ollama stop qwen2.5-coder:7b
```

OpenCode sẽ tự nạp lại khi bạn dùng nó tiếp — không mất dữ liệu.

### Khi muốn code với OpenCode, Berry không cần phản hồi nhanh

Không cần làm gì. Berry sẽ chậm hơn (30-70s/câu) nhưng vẫn hoạt động.
Có thể tăng thời gian chờ:

```powershell
$env:BERRY_LLM_TIMEOUT = "300"
.\start_berry.bat
```

### Giảm chi phí reload của Berry (nếu thiếu VRAM trầm trọng)

Đặt Berry unload sau mỗi câu để nhường VRAM (đổi lại là chậm hơn ở lần hỏi sau):

```powershell
$env:BERRY_LLM_KEEP_ALIVE = "60"   # giữ model 60s rồi unload
# hoặc "0" để unload ngay
```

Mặc định `-1` (giữ vĩnh viễn) — tốt nhất khi Berry chạy một mình.

## Những gì Berry KHÔNG làm (theo thiết kế)

- Không tự stop model của ứng dụng khác.
- Không tự đổi model hội thoại.
- Không fallback sang model khác.
- Không can thiệp vào tiến trình OpenCode.

Berry chỉ **tăng timeout mặc định** lên 180s (dựa trên benchmark) và **log
thời gian/phân loại lỗi** để dễ chẩn đoán.
