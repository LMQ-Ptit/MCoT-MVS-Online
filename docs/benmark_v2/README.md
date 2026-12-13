# Benchmark Qwen2.5-VL trên NVIDIA A40

Lượt chạy UTC `20261213-171831-V39EdR`. vLLM 0.10.2, PyTorch 2.8.0+cu128.
Tám cấu hình dùng chung chín truy vấn FashionIQ validation, mỗi truy vấn có một lượt làm nóng và năm lượt đo. Hai bảng có tám dòng `status=ok`, đối chiếu với 360 lượt đo.

| Cấu hình | Trung vị (s) | P95 (s) | Đỉnh VRAM (MiB) | JSON hợp lệ / lượt đo |
| --- | ---: | ---: | ---: | ---: |
| 3b-fp16 | 1.105 | 1.691 | 8530.19 | 45/45 |
| 3b-nf4 | 2.406 | 3.509 | 3824.19 | 45/45 |
| 3b-awq | 1.420 | 1.774 | 4602.19 | 45/45 |
| 3b-gptq | 1.105 | 1.508 | 4586.19 | 45/45 |
| 7b-fp16 | 1.380 | 1.562 | 17278.19 | 45/45 |
| 7b-nf4 | 1.542 | 1.782 | 7672.19 | 45/45 |
| 7b-awq | 1.119 | 1.407 | 8272.19 | 45/45 |
| 7b-gptq | 0.762 | 0.844 | 8276.19 | 45/45 |

- [Bảng 4.9 về độ trễ](table_4_9_qwen_latency.csv) và [Bảng 4.10 về VRAM](table_4_10_qwen_vram.csv).
- [CSV từng lượt đo](qwen_inference_trials.csv), [CSV tổng hợp](qwen_inference_summary.csv), [phản hồi thô và JSON đã phân tích](qwen_benchmark_results.json).
- [Cấu hình lần chạy](run_config.json), [truy vấn đầu vào](data.json), [kích thước và checksum ảnh đã chuẩn bị](prepared_queries.json), [log điều phối](benchmark.log) và [kết quả theo worker](workers/).

Độ trễ là thời gian sinh toàn bộ câu trả lời cho một truy vấn đã chuẩn bị. Các cấu hình có thể sinh số token khác nhau. Bảng VRAM ghi đỉnh quan sát được qua NVML trong một lượt chạy thêm của `dress-val-0001` sau warm-up. Mỗi cấu hình cấp phát 160 block KV cache.

360/360 lượt trả về JSON có ba trường chuỗi hợp lệ theo bộ phân tích. 0/360 lượt dừng do đạt giới hạn token. Tỷ lệ JSON hợp lệ chỉ phản ánh định dạng.

Ở cả tám cấu hình, đỉnh NVML quan sát được bằng mức VRAM sau warm-up. Bảng vẫn ghi tổng VRAM đang dùng trên thiết bị, gồm bộ nhớ đã cấp phát trước lượt đo.

Khi rà soát nội dung, 3B FP16 mô tả `dress-val-0013` là váy đen chấm trắng, trong khi câu chỉnh sửa yêu cầu váy trắng chấm đen. Với `shirt-val-0015`, yêu cầu có sọc đỏ xám và cài cúc toàn thân, còn ảnh đích trong bộ dữ liệu là áo polo xám với hàng cúc ở cổ. Hai ví dụ cần lưu ý khi dùng tập truy vấn để chấm ngữ nghĩa.

Trong năm lượt đo mỗi truy vấn, 3B GPTQ đổi mô tả độ dài tay áo ở `shirt-val-0015` và 7B GPTQ đổi cách diễn đạt ở `toptee-val-0009` dù dùng `temperature=0`. JSON kết quả lưu đầy đủ từng phản hồi để đối chiếu.
