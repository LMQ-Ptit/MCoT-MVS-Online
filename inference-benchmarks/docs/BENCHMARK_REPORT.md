# Báo cáo benchmark FashionIQ Toptee

- Lần đo ngày 2026-12-12 trên commit Git `0f763481f8fa147bcaa79d9c885ee7de59d46c39` với các chỉnh sửa cục bộ cho Toptee và Qwen 3B.
- GPU NVIDIA A40, 46068 MiB, 595.112.07.
- Qwen `hfl/Qwen2.5-VL-3B-Instruct-GPTQ-Int4` qua vLLM 0.9.2. Revision benchmark `34db2be711e3345c422e4880e0c4381dcc218606`.
- CIR dùng `/workspace/mcot-data/mcot-mvs-weights-full/toptee.pt`. Gallery [Toptee từ Kaggle](https://www.kaggle.com/datasets/b22dckh099lngminhqu/mcot-vectors-toptee) gồm 5.373 ID trùng tập ID split `val` trong repo. Bản `gallery_toptee_vectors.runtime.pt` giữ nguyên vector và chuyển kiểu lưu ID cho backend.
- Qwen riêng dùng một truy vấn Toptee, 2 warm-up và 5 lượt đo. Toàn pipeline dùng batch 1, 2, 4, 6, 8 với 2 warm-up và 20 lượt đo mỗi batch.
- Benchmark tắt prefix cache và cache tiền xử lý đa phương thức. NVML lấy mẫu mỗi 20 ms.
- API nhận tối đa 16 cặp ảnh–văn bản mỗi request và mặc định xử lý theo nhóm 2. Batch 8 là mức cao nhất trong kế hoạch benchmark hiện tại. Chưa đo ngưỡng OOM của GPU.

## Kiểm thử backend

Service Toptee đã qua kiểm tra lấy token, tìm kiếm một ảnh và tìm kiếm batch bằng ảnh thật trên HTTPS. Xem cách gọi API trong [hướng dẫn tích hợp backend](https://github.com/LMQ-Ptit/MCoT-MVS-Online/blob/0e2e49b65a5e225abb112afdbb570bdc32b33e35/docs/BACKEND_INTEGRATION.md).

## Benchmark độ trễ và VRAM

`validation_report.json` có `status=ok`. Cả 5 lượt Qwen riêng và 100 lượt pipeline đều hợp lệ, với mẫu VRAM đầy đủ.

Độ trễ tính bằng giây theo từng request. VRAM tính bằng MiB. Giá trị trước suy luận và phần tăng thêm lấy từ cùng lượt với đỉnh lớn nhất quan sát được.

| Phép đo | Batch | Hợp lệ | VRAM hợp lệ | Median | Mean | Min | Max | P95 | Queries/s | VRAM trước | VRAM đỉnh | VRAM tăng | Trạng thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen riêng | 1 | 5/5 | 5/5 | 1.501 | 1.498 | 1.481 | 1.510 | 1.510 | 0.668 | 12978.188 | 12978.188 | 0.000 | ok. |
| Toàn pipeline | 1 | 20/20 | 20/20 | 2.509 | 2.418 | 2.000 | 3.057 | 2.830 | 0.414 | 24883.562 | 24883.562 | 0.000 | ok. |
| Toàn pipeline | 2 | 20/20 | 20/20 | 2.586 | 2.697 | 2.267 | 3.656 | 3.367 | 0.742 | 26643.500 | 26643.500 | 0.000 | ok. |
| Toàn pipeline | 4 | 20/20 | 20/20 | 3.814 | 3.960 | 3.394 | 4.803 | 4.724 | 1.010 | 29917.500 | 29917.500 | 0.000 | ok. |
| Toàn pipeline | 6 | 20/20 | 20/20 | 5.002 | 5.158 | 4.589 | 6.927 | 6.366 | 1.163 | 32711.500 | 32711.500 | 0.000 | ok. |
| Toàn pipeline | 8 | 20/20 | 20/20 | 6.524 | 6.622 | 5.943 | 7.738 | 7.664 | 1.208 | 33957.500 | 33957.562 | 0.062 | ok. |

### Thời gian từng thành phần

Median theo giây trên các lượt đo hợp lệ của toàn pipeline. Hai nhánh chạy song song nên thời gian thành phần có thể chồng lấp.

| Batch | Chờ GPU | Segment | Qwen API | Hai nhánh | CIR | Xếp hạng | Tổng FastAPI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.000 | 0.905 | 2.402 | 2.403 | 0.091 | 0.001 | 2.495 |
| 2 | 0.000 | 1.693 | 2.394 | 2.399 | 0.138 | 0.001 | 2.572 |
| 4 | 0.000 | 3.502 | 3.338 | 3.578 | 0.210 | 0.001 | 3.802 |
| 6 | 0.000 | 4.592 | 3.797 | 4.631 | 0.312 | 0.001 | 4.987 |
| 8 | 0.000 | 5.992 | 4.146 | 6.032 | 0.419 | 0.001 | 6.505 |

## Tệp gốc của lần đo

Mở [thư mục benchmark-results](benchmark-results/) để xem các tệp gốc của lần đo đã xác nhận `ok`.

| Tệp hoặc thư mục | Nội dung |
| --- | --- |
| [benchmark_config.json](benchmark-results/benchmark_config.json) và [validation_report.json](benchmark-results/validation_report.json) | Cấu hình lần đo và kiểm tra số lượt hợp lệ |
| [table_4_6_qwen_vram.csv](benchmark-results/table_4_6_qwen_vram.csv) | VRAM Qwen riêng |
| [table_4_7_stage_timing.csv](benchmark-results/table_4_7_stage_timing.csv) | Thời gian từng thành phần |
| [table_4_8_pipeline_latency.csv](benchmark-results/table_4_8_pipeline_latency.csv) và [pipeline_batch_summary.csv](benchmark-results/pipeline_batch_summary.csv) | Độ trễ tổng, thông lượng và VRAM theo batch |
| [qwen_only_trials.csv](benchmark-results/qwen_only_trials.csv) và [pipeline_batch_trials.csv](benchmark-results/pipeline_batch_trials.csv) | Chi tiết từng lượt warm-up và lượt đo |
| [qwen_query_telemetry.csv](benchmark-results/qwen_query_telemetry.csv) và [vram_samples.jsonl](benchmark-results/vram_samples.jsonl) | Telemetry Qwen và mẫu NVML gốc |
| [benchmark.log](https://github.com/LMQ-Ptit/MCoT-MVS-Online/blob/0e2e49b65a5e225abb112afdbb570bdc32b33e35/docs/benchmark-results/benchmark.log) và [log theo phép đo](https://github.com/LMQ-Ptit/MCoT-MVS-Online/tree/0e2e49b65a5e225abb112afdbb570bdc32b33e35/docs/benchmark-results/3b-gptq-int4) | Log điều phối, log backend, log vLLM và chỉ số Prometheus sau warm-up và sau lượt đo |

Bản trên RunPod nằm trong `/workspace/mcot-results/section-5-20261212-042235-sAlCFm/pipeline-batch-20261212-042239-642174`.

## Nhận xét

- Batch 8 còn ít nhất 12110.4 MiB VRAM trống trong các mẫu NVML của lượt đo.
- Batch 8 có thông lượng cao nhất trong các batch hoàn tất đủ lượt đo, 1.208 truy vấn/giây. Median 6.524 s và P95 7.664 s.
- Batch 8 đạt đỉnh quan sát 33957.6 MiB trên GPU 46068 MiB. Lần chạy này hoàn tất các batch đã lên kế hoạch mà không gặp OOM hoặc timeout.
