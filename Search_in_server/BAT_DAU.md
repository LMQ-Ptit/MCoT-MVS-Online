# Triển khai tìm kiếm MCoT-MVS trên một GPU RunPod

 Qwen2.5-VL-3B GPTQ Int4, phân đoạn và CIR dùng chung `cuda:0`. vLLM dùng cổng nội bộ `8001`, FastAPI dùng cổng `8000`. Gallery được nạp vào RAM và xếp hạng trên CPU. 

## Các tệp theo luồng triển khai

| Bước | Tệp sử dụng |
| --- | --- |
| Cài môi trường | [`server/setup.sh`](server/setup.sh) và [`requirements.txt`](requirements.txt) cài backend và vLLM vào các môi trường riêng. |
| Chuẩn bị dữ liệu | [`server/setup_data.py`](server/setup_data.py) và [`server/queries.json`](server/queries.json) tải và kiểm tra dữ liệu, trong đó có ảnh mẫu. [`server/prepare_toptee_gallery.py`](server/prepare_toptee_gallery.py) chuẩn hóa ID gallery Toptee khi khởi động lần đầu. |
| Chạy trên một GPU | [`server/run_section_3.sh`](server/run_section_3.sh) gọi [`server/run.sh`](server/run.sh) ở chế độ `serve`. Launcher chọn GPU 0 và chạy [`server/vllm.sh`](server/vllm.sh) trước FastAPI. |
| Suy luận và xếp hạng | [`server/app.py`](server/app.py) xử lý API đơn, batch và khóa GPU. [`src/vllm_extractor.py`](src/vllm_extractor.py) gọi Qwen. [`src/model.py`](src/model.py) tạo vector CIR. [`segment/`](segment/) chứa pipeline phân đoạn cùng các tệp SAM 2.1 Hiera Large dùng cho suy luận ảnh. |
| Kiểm thử và tích hợp | Launcher kiểm thử cấp JWT, tìm kiếm đơn và batch bằng ảnh FashionIQ thật. Hai tệp chú thích Dress và Toptee trong `data/` cung cấp mô tả truy vấn cho bước kiểm thử. [Hướng dẫn backend](docs/BACKEND_INTEGRATION.md) mô tả cách gọi API qua HTTPS. |

## Chạy trên RunPod

Từ thư mục gói trên Pod Linux, đặt thư mục dữ liệu và cache trên volume `/workspace`. Khi dùng bộ tải mặc định, các tệp ảnh, checkpoint và gallery được tải trong bước `data`.

```bash
export MCOT_DATA_DIR=/workspace/mcot-data
export HF_HOME=/workspace/huggingface
bash server/setup.sh service
bash server/setup.sh data
bash server/setup.sh data --check
bash server/run_section_3.sh start
bash server/run_section_3.sh status
```

Launcher dùng `/workspace/.mcot-env` nếu có. Đặt cấu hình ngrok và thông tin xác thực bên ngoài thư mục gói. Dùng `bash server/run_section_3.sh stop` để dừng dịch vụ.

Các lệnh benchmark và đánh giá Recall thuộc quy trình riêng trong checkout đầy đủ của nhánh. Phiên bàn giao đã kiểm tra tệp và cú pháp trên workspace. Việc chạy GPU và gọi API cần được xác nhận trên Pod.
