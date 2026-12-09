# So sánh các model - Step 8

Số trang: 6 | số bảng: 17 | số dòng chữ ngoài bảng: 1100

| Chỉ số | Trước LLM | gpt-oss-120b | qwen-text | qwen-vision |
|---|---|---|---|---|
| Bảng: từ tiếng Việt hợp lệ ↑ | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Bảng: số đúng định dạng ↑ | 0.6460 | 0.6460 | 0.6460 | 0.6460 |
| Bảng: ký tự rác ↓ | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Chữ ngoài: từ tiếng Việt hợp lệ ↑ | 0.9992 | 1.0000 | 1.0000 | 1.0000 |
| Chữ ngoài: ký tự rác ↓ | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| TEDS-Struct vs trước LLM (phải =1) ↑ | - | 1.0000 | 1.0000 | 1.0000 |
| TEDS vs trước LLM | - | 0.9994 | 0.9998 | 0.9997 |
| CER chữ ngoài vs trước LLM | - | 0.0015 | 0.0009 | 0.0010 |
| % ô/trang số giữ nguyên (phải =100) | - | 100.0000 | 100.0000 | 100.0000 |

## Thống kê LLM

| | gpt-oss-120b | qwen-text | qwen-vision |
|---|---|---|---|
| calls | 60 | 56 | 61 |
| cached | 4 | 4 | 0 |
| sent_cells | 197 | 197 | 197 |
| sent_outside | 314 | 314 | 314 |
| verdict_edited | 39 | 24 | 30 |
| verdict_unchanged | 460 | 442 | 440 |
| verdict_digits_changed | 5 | 1 | 0 |
| verdict_too_different | 7 | 4 | 4 |
| verdict_empty | 0 | 0 | 0 |
| verdict_missing | 0 | 0 | 7 |
| verdict_llm_error | 0 | 40 | 30 |
| llm_errors | 0 | 4 | 3 |

Ghi chú: ↑ càng cao càng tốt, ↓ càng thấp càng tốt. Các chỉ số 'vs GT' chỉ có khi cung cấp --gt-tables / --gt-text. Các chỉ số còn lại là chỉ số nội tại (không cần đáp án), chỉ mang tính tương đối; 'TEDS vs trước LLM' đo mức LLM đổi bảng, không đo độ đúng.