# Đánh giá hiệu năng suy luận MCoT-MVS

Thư mục này tập hợp mã đo hiệu năng suy luận trực tuyến và kết quả gốc phục vụ mục 4.5 trên nhánh `huytd`.

| Nội dung | File |
| --- | --- |
| Đo độ trễ đầu cuối, P95, thông lượng và VRAM theo batch trên Kaggle | [benchmark_pipeline_batch_kaggle.ipynb](kaggle/benchmark_pipeline_batch_kaggle.ipynb) |
| Khởi động FastAPI và đo thử sau warm-up trên Kaggle | [run_kaggle.ipynb](kaggle/run_kaggle.ipynb) |
| Benchmark pipeline trên máy chủ GPU | [benchmark_pipeline.py](server/benchmark_pipeline.py) |
| Đo thời gian từng công đoạn trong FastAPI | [app.py](server/app.py) |
| Báo cáo A40, CSV, cấu hình và mẫu VRAM gốc | [BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md), [benchmark-results](docs/benchmark-results/) |

Các notebook lấy từ commit `a777c90785902b37bf79410552f62b6fe61d894e` của `quylm_v3`. Mã máy chủ và kết quả lấy từ commit `0e2e49b65a5e225abb112afdbb570bdc32b33e35` của `quylm_server_gpu`.

## Đọc kết quả cho mục 4.5

- **4.5.1 và 4.5.4. Thời gian từng thành phần và nút thắt.** Sau khi chạy benchmark mới, dùng `table_4_7_stage_timing.csv` để xem cả bảy trường `Server-Timing`, gồm thời gian chờ khóa GPU và tổng thời gian phía FastAPI. Qwen và phân đoạn chạy song song. Dùng `branches` để đọc thời gian hoàn tất cả hai nhánh.
- **4.5.2. Độ trễ đầu cuối.** Dùng `table_4_8_pipeline_latency.csv` để lấy trung vị, P95 và thông lượng ở mỗi batch. Lấy các lượt lỗi và timeout từ `pipeline_batch_trials.csv`. Mốc phía gọi tính quanh HTTP POST. Cột `total` trong bảng thời gian thành phần đo phía FastAPI. Notebook `run_kaggle.ipynb` chỉ kiểm tra nhanh ba lượt sau warm-up.
- **4.5.3. Mức sử dụng tài nguyên.** Dùng `vram_samples.jsonl` để đối chiếu cửa sổ HTTP với mẫu VRAM theo byte và trường `gpu_utilization_samples` theo phần trăm. Chỉ số sử dụng GPU là giá trị NVML cấp thiết bị, lấy theo cửa sổ lấy mẫu của trình điều khiển. Driver thiếu chỉ số sẽ cho giá trị `null` trong mẫu. `pipeline_batch_summary.csv` ghi số lượt có ít nhất hai mẫu sử dụng GPU hợp lệ, trung vị của trung vị theo lượt và đỉnh quan sát của các lượt hợp lệ.

Dữ liệu gốc trong `docs/benchmark-results/` thuộc lần đo A40 một GPU, gồm phép đo VRAM Qwen đối chứng do chính benchmark pipeline tạo và kiểm tra. Notebook Kaggle dùng cấu hình hai GPU. Các trường sử dụng GPU mới chỉ xuất hiện sau khi chạy lại benchmark.

Khi chạy benchmark trên máy chủ GPU, dùng checkout của `quylm_server_gpu` để có đúng `src/`, `segment/`, `data/` và môi trường GPU. Chép bản [benchmark_pipeline.py](server/benchmark_pipeline.py) trong thư mục này vào `server/` của checkout đó rồi chạy `bash server/run.sh bench-pipeline` từ gốc checkout. Notebook Kaggle cần bộ dữ liệu và trọng số được khai báo trong từng notebook. Khi muốn đo mã đã chỉnh sửa trên `huytd`, hãy cập nhật Git ref hoặc đường dẫn checkout trong notebook tương ứng.
