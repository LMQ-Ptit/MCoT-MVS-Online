# Benchmark Qwen cho Bảng 4.8 và Bảng 4.10

Lượt đo `qwen-benchmark-20261214-162809-793687` dùng một NVIDIA A40 (49140 MiB, driver 595.112.07). AI service và ngrok đã dừng khi kiểm tra trước benchmark. GPU không có tác vụ CUDA khác trước khi chạy.

Python 3.10.22. Các thư viện đo gồm vllm 0.10.2, torch 2.8.0+cu128, transformers 4.55.2, bitsandbytes 0.46.1, nvidia-ml-py 13.620.70. xFormers 0.0.32.post1, Pillow 12.3.0 và huggingface-hub 0.36.2. vLLM chạy V0 với XFormers, chế độ eager và một yêu cầu đồng thời. Giới hạn đầu ra là 256 token, temperature bằng 0, max model length là 2048. KV cache cố định 160 block × 16 token. Prefix cache và cache bộ xử lý ảnh đều tắt.

## Lượt đo

Benchmark dùng 9 truy vấn FashionIQ validation, chia đều cho dress, shirt và toptee. Mỗi cấu hình chạy một lượt warm-up cho từng truy vấn, rồi 5 lượt kiểm tra định dạng và 3 lượt VRAM riêng cho mỗi truy vấn. Tổng cộng có 360 phản hồi sau warm-up, 216 lượt VRAM và 72 phản hồi ở lượt đầu để chấm ngữ nghĩa.

```bash
MCOT_CASES= MCOT_QWEN_VRAM_REPEATS=3 bash server/run_qwen_evaluation.sh
bash server/run_qwen_evaluation.sh --scores "<RUN_DIR>" "<RUN_DIR>/judge_scores.json"
```

Môi trường benchmark, cache model và thư mục đo dùng ổ cục bộ. Các thiết lập đo và phiên bản thư viện nằm trong [run_config.json](run_config.json). Revision checkpoint và kernel AWQ thực tế được ghi trong [qwen_inference_summary.csv](qwen_inference_summary.csv).

## Bảng 4.8

Đọc JSON trực tiếp yêu cầu toàn bộ chuỗi phản hồi được JSON decoder đọc thành object với các trường `target`, `retained`, `deleted` là chuỗi có nội dung. Trích JSON dùng cùng điều kiện về object nhưng cho phép tìm object bên trong văn bản hoặc khối Markdown. `first_*` dùng 9 lượt đầu và `all_*` dùng toàn bộ 45 lượt của cấu hình. Các lỗi trích JSON được phân theo finish reason và giới hạn token.

Mỗi ID trong [judge/input.json](judge/input.json) gắn với câu chỉnh sửa, ảnh tham chiếu, ảnh đích và phản hồi thô ở lượt đầu. Chấm từng trường theo nội dung Qwen sinh ra. `target` mô tả các thay đổi chính trên trang phục đích, `retained` mô tả thuộc tính còn giữ của trang phục tham chiếu, và `deleted` mô tả thuộc tính gốc đã bị bỏ hoặc thay. Mỗi trường nhận 0 nếu sai hoặc thiếu, 1 nếu đúng một phần, và 2 nếu đúng các thuộc tính chính. Trường còn đọc được trong phản hồi JSON lỗi vẫn được chấm theo nội dung. Khi ảnh đích mâu thuẫn rõ với câu chỉnh sửa, điểm target phản ánh phần đúng đối chiếu được giữa hai nguồn. Ví dụ ở shirt-val-0015, ảnh đích có tay dài và nền xám với hàng khuy ngắn, trong khi câu chỉnh sửa yêu cầu thêm sọc đỏ xám và hàng khuy suốt. Tên cấu hình được ẩn cho đến khi lưu đủ 72 điểm mẫu vào [judge_scores.json](judge_scores.json). Bước tổng hợp dùng ánh xạ cấu hình sau khi điểm đã lưu. Mỗi cấu hình có 9 mẫu, tối đa 18 điểm mỗi trường và 54 điểm tổng.

Số liệu điền bảng nằm trong [table_4_8_qwen_evaluation.csv](table_4_8_qwen_evaluation.csv). Các lượt định dạng và chẩn đoán lỗi nằm trong [table_4_8_format.csv](table_4_8_format.csv).

| Cấu hình | Đọc JSON trực tiếp (45 lượt) | Trích JSON (45 lượt) | Target /18 | Retained /18 | Deleted /18 | Tổng /54 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3b-fp16 | 45/45 (100.0%) | 45/45 (100.0%) | 13 | 9 | 8 | 30 |
| 3b-nf4 | 45/45 (100.0%) | 45/45 (100.0%) | 10 | 9 | 7 | 26 |
| 3b-awq | 45/45 (100.0%) | 45/45 (100.0%) | 13 | 5 | 11 | 29 |
| 3b-gptq | 45/45 (100.0%) | 45/45 (100.0%) | 11 | 9 | 7 | 27 |
| 7b-fp16 | 45/45 (100.0%) | 45/45 (100.0%) | 10 | 10 | 12 | 32 |
| 7b-nf4 | 45/45 (100.0%) | 45/45 (100.0%) | 11 | 6 | 13 | 30 |
| 7b-awq | 45/45 (100.0%) | 45/45 (100.0%) | 11 | 7 | 11 | 29 |
| 7b-gptq | 45/45 (100.0%) | 45/45 (100.0%) | 11 | 9 | 11 | 31 |

## Bảng 4.10

Worker đọc bộ nhớ thiết bị qua NVML ngay trước mỗi lượt suy luận riêng, rồi lấy mẫu trong thời gian chạy yêu cầu với khoảng chờ 20 ms giữa các lần lấy mẫu. Đỉnh là mẫu hoàn tất cao nhất trong cửa sổ suy luận. VRAM tăng thêm tính theo từng lượt bằng `max(0, đỉnh quan sát − mốc trước suy luận)`. Các thống kê trung vị và tối đa của mức tăng dùng các hiệu đã ghép cặp này. Mỗi lượt hợp lệ cần ít nhất hai mẫu NVML hoàn tất trong cửa sổ và không có lỗi NVML.

Các số liệu điền bảng nằm trong [table_4_10_qwen_vram_multi.csv](table_4_10_qwen_vram_multi.csv). Mốc, đỉnh, mức tăng, số mẫu và trạng thái của 216 lượt nằm trong [qwen_vram_query_trials.csv](qwen_vram_query_trials.csv). Các số liệu bộ nhớ dùng MiB. Có 30–166 mẫu NVML mỗi lượt, với 216 lượt hợp lệ và 0 lượt lỗi hoặc thiếu mẫu. Con số đỉnh in trong log benchmark là của truy vấn đầu. Bảng đa truy vấn dùng đỉnh lớn nhất trong 27 lượt của mỗi cấu hình.

| Cấu hình | Lượt hợp lệ | Mẫu NVML ít nhất | Mốc trung vị | Đỉnh cao nhất | Tăng trung vị | Tăng cao nhất |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3b-fp16 | 27/27 | 30 | 8548.50 | 8815.81 | 0.00 | 267.31 |
| 3b-nf4 | 27/27 | 80 | 3842.50 | 3842.50 | 0.00 | 0.00 |
| 3b-awq | 27/27 | 59 | 4620.50 | 4620.50 | 0.00 | 0.00 |
| 3b-gptq | 27/27 | 40 | 4604.50 | 4604.50 | 0.00 | 0.00 |
| 7b-fp16 | 27/27 | 48 | 17296.50 | 17296.50 | 0.00 | 0.00 |
| 7b-nf4 | 27/27 | 43 | 7692.50 | 7959.81 | 0.00 | 267.31 |
| 7b-awq | 27/27 | 41 | 8290.50 | 8290.50 | 0.00 | 0.00 |
| 7b-gptq | 27/27 | 31 | 8294.50 | 8294.50 | 0.00 | 0.00 |

## Nguồn kết quả và kiểm tra

Khởi tạo lần đầu phát hiện môi trường `.venvs/qwen-bench` thiếu vLLM. Bộ cài của repo được chạy trong môi trường cục bộ vì ổ dùng chung chỉ còn 1,8 GiB. Khi thử tải snapshot 3B, thiết lập thừa hưởng `HF_HUB_ENABLE_HF_TRANSFER=1` yêu cầu gói `hf_transfer` đang thiếu. Lượt đo chính đặt `HF_HUB_ENABLE_HF_TRANSFER=0` và chỉ rõ `HF_HOME` trên ổ cục bộ. Các phiên bản vLLM, PyTorch, Transformers, xFormers và bitsandbytes giữ theo thiết lập của script cài đặt.

Tất cả số liệu trong hai bảng đến từ `qwen-benchmark-20261214-162809-793687` trên A40 này. Lượt thử khởi tạo môi trường dừng trước warm-up. Mã nguồn đo chạy ở commit `c1b7496df0ae2b0d6873988c37b1ee2a95a411a1`. Sau khi đo, script xuất bộ chấm được sửa để lấy đuôi tệp từ định dạng ảnh thực tế. Chín ảnh đích trong bản lưu đổi đuôi từ `.png` sang `.jpeg` và giữ nguyên dữ liệu ảnh đã dùng để chấm. Log khởi tạo trong `setup/`, log chính và log của từng worker được lưu để đối chiếu. Cả hai worker AWQ đều dùng Triton ngay ở lượt đầu.

Đã đối chiếu JSON thô với CSV định dạng, kiểm tra đủ cặp truy vấn và lần lặp, tính lại mức tăng và các thống kê Bảng 4.10 từ CSV từng lượt, rồi kiểm tra giới hạn điểm Bảng 4.8. Kết quả đối chiếu nằm trong [verification.log](verification.log). Đủ số lượt đo, mẫu NVML và mẫu chấm ở cả tám cấu hình.
