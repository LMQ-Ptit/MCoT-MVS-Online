<div align="center">
	
# MCoT-MVS: Multi-level Vision Selection by Multi-modal Chain-of-Thought Reasoning for Composed Image Retrieval (WWW2026 Oral)

[![arXiv](https://img.shields.io/badge/arXiv-2603.17360-b31b1b.svg)](https://arxiv.org/pdf/2603.17360)
[![ACM](https://img.shields.io/badge/ACM-Digital%20Library-007A5E.svg)](https://dl.acm.org/doi/10.1145/3774904.3792287)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)

</div>

## Cấu trúc bàn giao

| Đường dẫn | Nội dung |
| --- | --- |
| `requirements.txt`, `setup.sh` | Phụ thuộc môi trường chính và script cài đặt Kaggle. |
| `configs/`, `sample_data/` | Manifest benchmark Qwen và bộ ba truy vấn Toptee để chạy thử. |
| `src/`, `segment/`, `data/` | CIR, suy luận Qwen, huấn luyện, đánh giá, phân đoạn ảnh và metadata FashionIQ/CIRR. |
| `server/` | API FastAPI và các launcher RunPod. |
| `notebooks/` | Bốn notebook Kaggle tái hiện môi trường gốc và một notebook đọc kết quả A40 đã lưu. |
| `docs/` | Tài liệu tích hợp và kết quả benchmark. |

### Chạy thử trên RunPod

Trên Pod Linux có một GPU phù hợp, chuẩn bị Python 3.10 và 3.11 hoặc `uv` theo mục cài đặt bên dưới. Dùng một volume tại `/workspace` để lưu dữ liệu và môi trường qua các lần khởi động Pod.

```bash
cd /workspace
git clone --branch quylm_server_gpu_clean_code https://github.com/LMQ-Ptit/MCoT-MVS-Online.git
cd MCoT-MVS-Online
export MCOT_DATA_DIR=/workspace/mcot-data
export HF_HOME=/workspace/huggingface
export UV_PYTHON_INSTALL_DIR=/workspace/uv-python
bash server/setup.sh service
bash server/setup.sh data
bash server/setup.sh data --check
bash server/run_section_3.sh start
```

Cấp `MCOT_SEARCH_API_KEY` và `MCOT_SEARCH_JWT_SECRET` trước lệnh `start` theo mục 3 bên dưới. Launcher kiểm tra token, truy xuất một ảnh và truy xuất batch. Để benchmark nhanh trên ba mẫu Toptee hoặc xem số liệu A40 trên máy không có GPU, dùng các ví dụ trong [sample_data/README.md](sample_data/README.md).

| Môi trường | Công việc |
| --- | --- |
| `.venvs/backend`, PyTorch 2.3.1/cu121 và `requirements.txt` | FastAPI, phân đoạn, CIR, Recall và điều phối benchmark pipeline. |
| `.venvs/vllm`, vLLM 0.9.2/cu126 | Phục vụ Qwen cho API và benchmark pipeline. |
| `.venvs/qwen-bench`, vLLM 0.10.2/cu128 | Benchmark riêng các cấu hình Qwen và xuất số liệu Bảng 4.8–4.10. |
| `.venvs/data-kagglehub`, Python 3.11 | Tải ảnh, checkpoint và Gallery từ Kaggle. |

Notebook Kaggle giữ nhánh checkout ghi trong cell để tái hiện cách chạy cũ. Nhật ký đánh giá trong `docs/` cũng giữ các đường dẫn đúng ở thời điểm thực nghiệm. Notebook [qwen_a40_results.ipynb](notebooks/qwen_a40_results.ipynb) có output từ CSV đã lưu và có thể chạy lại bằng Python chuẩn.

## Chạy trên RunPod với một GPU

Nhánh `quylm_server_gpu` chạy Qwen2.5-VL-3B GPTQ Int4, RAM++, Grounding DINO, SAM 2.1, OpenCLIP và CIR trên cùng thiết bị `cuda:0`. vLLM phục vụ Qwen qua cổng nội bộ 8001. FastAPI nạp các mô hình thị giác một lần và phục vụ cổng 8000. Gallery của danh mục đang chạy nằm trong RAM và được xếp hạng bằng CPU. Backend có thể gửi nhiều cặp ảnh–văn bản trong một request.

| Công việc trước đây trên Kaggle | Lệnh trong Pod |
| --- | --- |
| [Tìm ảnh đơn và batch](notebooks/run_kaggle.ipynb) | `bash server/run_section_3.sh start` |
| [Recall@10/50](notebooks/run_validate_kaggle.ipynb) | `bash server/run_section_4.sh` |
| [Benchmark toàn pipeline](notebooks/benchmark_pipeline_batch_kaggle.ipynb) | `bash server/run_section_5.sh` |
| [So sánh 8 cấu hình Qwen](notebooks/benchmark_qwen_kaggle.ipynb) | `bash server/run_qwen_tables.sh` |

### 0. SSH vào Pod và mở Codex CLI

Từ PowerShell trên Windows, chạy lệnh trong **RunPod → Pods → Connect → SSH over exposed TCP**. Nếu đã lưu host `runpod` trong SSH config, dùng lệnh dưới đây. Sau khi đăng nhập, chạy các lệnh Bash ở phần tiếp theo trong terminal của Pod. [Hướng dẫn SSH của RunPod](https://www.runpod.io/blog/how-to-connect-to-your-pod-with-ssh-and-move-files-with-scp-and-filezilla)

```powershell
ssh runpod
```

#### Cài Codex CLI vào volume

Trước khi cài, kiểm tra `/workspace` đã gắn Volume Disk hoặc Network Volume. Nếu kết quả vẫn là `TARGET /` và `FSTYPE overlay`, hãy gắn volume trước để bản cài được giữ lại khi Stop/Start Pod. [Lưu trữ trên RunPod](https://docs.runpod.io/pods/storage/types)

```bash
findmnt -T /workspace -o TARGET,SOURCE,FSTYPE
```

Chạy khối lệnh sau một lần trên Pod. Lệnh đặt bản cài, cấu hình, thông tin đăng nhập và phiên Codex trên volume. File môi trường nằm ngoài repo để có thể nạp lại từ một phiên SSH mới. Trên Network Volume, `TAR_OPTIONS=--no-same-owner` giúp bộ cài giải nén mà không khôi phục UID/GID từ gói tải về. [Cấu hình vị trí cài đặt Codex](https://learn.chatgpt.com/docs/config-file/environment-variables) · [Tùy chọn GNU tar](https://www.gnu.org/software/tar/manual/html_node/Option-Summary.html)

```bash
install -d -m 700 /workspace/.codex /workspace/.local/bin
(
    umask 077
    cat > /workspace/.mcot-codex-env <<'EOF'
export CODEX_HOME=/workspace/.codex
export CODEX_INSTALL_DIR=/workspace/.local/bin
export PATH="/workspace/.local/bin:$PATH"
EOF
    if [ ! -e /workspace/.codex/config.toml ]; then
        printf '%s\n' 'cli_auth_credentials_store = "file"' > /workspace/.codex/config.toml
    fi
)
source /workspace/.mcot-codex-env
curl -fsSL https://chatgpt.com/codex/install.sh | TAR_OPTIONS=--no-same-owner sh
codex --version
```

Bật **Device code login** trong phần bảo mật của tài khoản ChatGPT. Sau đó chạy lệnh đăng nhập trên Pod. Mở URL mà Codex in ra bằng trình duyệt trên máy Windows, đăng nhập và nhập mã một lần hiển thị trong terminal. Thư mục `/workspace/.codex` chứa thông tin đăng nhập, vì vậy hãy giữ nó trên volume riêng có quyền truy cập phù hợp. [Đăng nhập Codex trên máy chủ SSH](https://learn.chatgpt.com/docs/auth)

```bash
codex login --device-auth
codex login status
```

Clone mã nguồn trong lần đầu. Nếu repo đã có, chuyển thẳng vào `/workspace/MCoT-MVS-Online` và chạy lệnh `codex` bên dưới.

```bash
cd /workspace
git clone --branch quylm_server_gpu_clean_code https://github.com/LMQ-Ptit/MCoT-MVS-Online.git
cd /workspace/MCoT-MVS-Online
codex --approve-for-me
```

Để Codex cài đặt và kiểm thử service, có thể gửi yêu cầu này:

> Đọc README.md của repo này và thực hiện bước 1–3 để chạy AI service Toptee. Kiểm tra GPU, mount và dung lượng trống của /workspace trước khi tải dữ liệu. Xác nhận API đơn và API batch trả kết quả. Bỏ qua bước 4–6.

#### Mở lại Codex sau khi bật Pod

SSH vào Pod có gắn lại cùng volume tại `/workspace`, rồi chạy:

```bash
source /workspace/.mcot-codex-env
cd /workspace/MCoT-MVS-Online
codex login status
codex --approve-for-me resume --last
```

Dùng `codex --approve-for-me` nếu muốn mở phiên mới. Nếu thông tin đăng nhập hết hiệu lực, chạy lại `codex login --device-auth`. Nếu trước đó bạn cài Codex vào `/root`, bản trên volume khởi tạo vùng lưu riêng và sẽ có các phiên tạo từ lần cài này trở đi.

### 1. Kiểm tra Pod và cài môi trường cho pipeline

Kiểm tra mount và dung lượng của `/workspace` trong phiên SSH.

```bash
df -h / /workspace
findmnt -T /workspace -o TARGET,SOURCE,FSTYPE
nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv
uname -m
python3 --version
```

Nếu `findmnt` trả về `TARGET /` và `FSTYPE overlay`, thì `/workspace` dùng chung ổ container với `/`. Dùng cột `Avail` của `/workspace` để tính chỗ cho gói tải về, dữ liệu giải nén, môi trường Python và cache mô hình. Dùng Volume Disk hoặc Network Volume gắn tại `/workspace` để giữ các tệp đó qua lần dừng hoặc khởi động lại Pod. [Tùy chọn lưu trữ của RunPod](https://docs.runpod.io/pods/storage/types)

```bash
cd /workspace/MCoT-MVS-Online
export MCOT_DATA_DIR=/workspace/mcot-data
export MCOT_RESULTS_DIR=/workspace/mcot-results
export HF_HOME=/workspace/huggingface
export UV_PYTHON_INSTALL_DIR=/workspace/uv-python
```

#### Cài môi trường cho pipeline

Script cài đặt dùng Python 3.10 có sẵn hoặc dùng `uv` để tạo môi trường Python 3.10. Nếu template chỉ có Python 3.11/3.12 và thiếu `uv`, cài `uv` rồi chạy setup. [Hướng dẫn cài uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Image cần chạy trên Linux x86_64 và nhận một GPU NVIDIA tương thích với hai môi trường bên dưới. Cấu hình mục tiêu là một GPU như L40S 48 GB. Nếu `nvidia-smi` hiện GPU Blackwell, chẳng hạn RTX 5090 hoặc RTX PRO 6000 Blackwell, stack service hiện tại cần được nâng cấp sang bộ PyTorch/vLLM tương thích Blackwell. [PyTorch về hỗ trợ Blackwell](https://pytorch.org/blog/pytorch-2-7/)

```bash
bash /workspace/MCoT-MVS-Online/server/setup.sh service
```

Chạy các lệnh tiếp theo từ thư mục gốc repo. Backend dùng PyTorch 2.3.1/cu121, vLLM 0.9.2 dùng PyTorch 2.7/cu126 trong môi trường riêng. Script chạy `pip check`, import và cấp phát một tensor CUDA để phát hiện lỗi cài đặt. Riêng benchmark tám model dùng thêm môi trường cu128 ở bước 6. Máy cần kết nối GitHub, PyPI, PyTorch và Hugging Face khi cài và nạp model lần đầu.

Ở bước trích đặc trưng vùng, chỉ bộ mã hóa ảnh của OpenCLIP được chuyển lên GPU. CIR nạp checkpoint FashionIQ riêng và tái sử dụng vector văn bản `retained` và `deleted` cho cả attention trên patch lẫn đánh giá vùng. Nhờ đó, mỗi nhóm query cần bốn lượt qua bộ mã hóa văn bản của CIR so với sáu lượt trong triển khai trước.

### 2. Tải dữ liệu

Script dùng KaggleHub để tải các dataset công khai trực tiếp và tạo một môi trường Python 3.11 riêng cho công cụ tải. Nếu máy chưa có Python 3.11 kèm `venv`, script dùng `uv` để cài. Bạn chỉ cần đăng nhập Kaggle nếu chính Kaggle yêu cầu chấp nhận điều khoản của dataset hoặc nếu dataset chuyển sang chế độ riêng tư. [Quy tắc xác thực của KaggleHub](https://github.com/Kaggle/kagglehub#authenticate)

```bash
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
bash /workspace/MCoT-MVS-Online/server/setup.sh data
bash /workspace/MCoT-MVS-Online/server/setup.sh data --check
```

Script tải dữ liệu từ bốn dataset bên dưới.

- [Checkpoint CIR, RAM++ và SAM 2.1](https://www.kaggle.com/datasets/thichuy/mcot-mvs-weights-full)
- [Vector gallery Dress](https://www.kaggle.com/datasets/thichuy/mcot-vectors)
- [Vector gallery Toptee](https://www.kaggle.com/datasets/b22dckh099lngminhqu/mcot-vectors-toptee)
- [Ảnh FashionIQ](https://www.kaggle.com/datasets/thichuy/fashion-iq-images)

Script đưa các tệp về cấu trúc bên dưới và dùng lại dataset nếu đã tìm đủ tệp yêu cầu. Chế độ `--check` kiểm tra checkpoint, gallery và các ảnh trong bộ benchmark Qwen. Các model nền Qwen, OpenCLIP và Grounding DINO được nạp từ kho model khi chạy lần đầu.

```text
/workspace/mcot-data/
  fashion-iq-images/B005X4PL1G.png
  mcot-mvs-weights-full/{toptee.pt,dress.pt,shirt.pt}
  mcot-mvs-weights-full/ram_plus_swin_large_14m.pth
  mcot-mvs-weights-full/sam2.1_hiera_large.pt
  mcot-vectors/gallery_dress_vectors.pt
  mcot-vectors-toptee/gallery_toptee_vectors.pt
```

Service và benchmark toàn pipeline mặc định dùng **Toptee**. Launcher dùng gallery Toptee tải từ Kaggle và checkpoint `toptee.pt`. Lần đầu, launcher chuyển cách lưu ID sang định dạng backend đọc được, giữ nguyên ID và vector trong tệp Kaggle. Các lần sau dùng lại `gallery_toptee_vectors.runtime.pt` trên volume. Đặt `MCOT_CATEGORY=dress` để dùng gallery Dress tải từ Kaggle. Validation tính gallery theo từng danh mục và hỗ trợ Dress, Shirt và Toptee.

### 3. Khởi động service và gọi từ backend

Sau khi SSH vào Pod có gắn volume tại `/workspace`, có thể chạy các lệnh dưới đây từ bất kỳ thư mục nào. Launcher tự tìm repo và mặc định dùng các thư mục dữ liệu, cache và kết quả trên volume.

Lưu `MCOT_SEARCH_API_KEY`, `MCOT_SEARCH_JWT_SECRET`, `NGROK_AUTHTOKEN` và `NGROK_DOMAIN` trong file Bash riêng quyền `600` ở `/workspace/.mcot-env`, hoặc cấp qua biến môi trường. Có thể chọn file ngoài repo khác qua `MCOT_ENV_FILE`.

```bash
# Bật lại sau khi Start Pod, hoặc chạy lại để kiểm tra service đã bật.
bash /workspace/MCoT-MVS-Online/server/run_section_3.sh start

# Kiểm tra tiến trình và HTTPS base URL đã xác minh.
bash /workspace/MCoT-MVS-Online/server/run_section_3.sh status

# Dừng service và tunnel trước khi dùng GPU cho validation hoặc benchmark.
bash /workspace/MCoT-MVS-Online/server/run_section_3.sh stop
```

`start` chờ vLLM và FastAPI, sau đó kiểm tra lấy token, tìm kiếm một ảnh và tìm kiếm batch qua loopback và qua HTTPS khi ngrok đã được cấu hình. Service và tunnel tiếp tục chạy sau khi đóng SSH. Log mặc định nằm trong `/workspace/mcot-results/section-3-*`.

Đội backend dùng HTTPS base URL mà launcher in ra. Xem cách cấp token, gửi ảnh multipart, đọc kết quả và xử lý lỗi trong [Hướng dẫn tích hợp backend](docs/BACKEND_INTEGRATION.md).

Nếu đã có host `runpod` trong SSH config, chạy `ssh -N -L 8000:127.0.0.1:8000 runpod` từ máy cần gọi API. Giữ phiên SSH mở và gọi `http://127.0.0.1:8000` từ máy đó.

Nếu backend gọi qua HTTP proxy của Pod, nạp file cấu hình ở trên, thêm **8000** vào danh sách HTTP ports và khởi động bằng `MCOT_BIND_HOST=0.0.0.0 bash server/run.sh serve`. Lấy URL HTTPS của cổng 8000 ở tab **Connect**, rồi dùng URL đó cho `/api/token`, `/api/list` và `/api/list/batch`. Cổng 8001 dành cho vLLM trên loopback. Khi mở terminal mới để chạy script, đặt lại ba biến đường dẫn `MCOT_DATA_DIR`, `MCOT_RESULTS_DIR` và `HF_HOME` từ bước 1. [Hướng dẫn mở cổng RunPod](https://docs.runpod.io/pods/configuration/expose-ports)

### 4. Đánh giá Recall trên FashionIQ

Dừng AI service trước khi validate để giải phóng GPU và cổng 8001. Validation khởi động vLLM cục bộ với Qwen 3B GPTQ Int4. Với mỗi truy vấn, nó gửi ảnh tham chiếu và mô tả chỉnh sửa cho Qwen để sinh mới `target`, `retained` và `deleted`. Validation yêu cầu vLLM sinh theo schema JSON. Đầu ra lỗi JSON làm lượt validate dừng để báo truy vấn lỗi. Segment tính đặc trưng vùng tại chỗ và CIR tạo vector cho các ảnh gallery từ dữ liệu FashionIQ.

```bash
bash /workspace/MCoT-MVS-Online/server/run_section_3.sh stop
bash /workspace/MCoT-MVS-Online/server/run_section_4.sh
```

Launcher chạy `--check-only` cho Dress, Shirt và Toptee trước khi chạy validation batch 4. Kiểm tra dữ liệu không khởi động GPU. Với mỗi danh mục qua kiểm tra, launcher chạy suy luận trực tiếp và ghi JSON cùng `fashioniq_recall.csv` trong cây `/workspace/mcot-results/section-4-*`. Khi so sánh kết quả, đọc cột `gallery` để chọn đúng giao thức `query_gallery` hay `split_gallery`. Ghi rõ điều kiện sinh suy luận trực tiếp và tính vùng tại chỗ khi đối chiếu với kết quả cũ dùng đặc trưng và đầu ra tính sẵn.

### 5. Benchmark pipeline, VRAM và độ trễ

Chạy benchmark khi GPU trống.

```bash
bash /workspace/MCoT-MVS-Online/server/run_section_3.sh stop
bash /workspace/MCoT-MVS-Online/server/run_section_5.sh
```

Khi benchmark kết thúc, dùng `bash /workspace/MCoT-MVS-Online/server/run_section_3.sh start` để phục vụ backend trở lại.

Benchmark nạp Qwen 3B GPTQ riêng cho phép đo một truy vấn, sau đó khởi động toàn pipeline với gallery Toptee tải từ Kaggle cho batch 1, 2, 4, 6 và 8. Mỗi batch có 2 lượt warm-up và 20 lượt đo. Phép đo Qwen riêng có 5 lượt sau warm-up. Trọng số tải về được dùng lại trên đĩa. Các lượt đo tắt prefix cache và cache tiền xử lý đa phương thức. Thời gian khởi động được ghi riêng.

Kết quả launcher nằm trong `/workspace/mcot-results/section-5-*/pipeline-batch-*` theo mặc định. Dùng `table_4_6_qwen_vram.csv`, `table_4_7_stage_timing.csv` và `table_4_8_pipeline_latency.csv` khi `validation_report.json` ghi `status=ok`. Xem [báo cáo benchmark Toptee 3B](docs/BENCHMARK_REPORT.md) để đọc kết quả và mở [CSV, JSON và log gốc](docs/benchmark-results/). CSV từng lượt, telemetry số token, log và mẫu NVML cho phép kiểm tra lượt OOM, timeout hoặc phản hồi chạm giới hạn token. VRAM đỉnh là giá trị cao nhất **quan sát được** khi lấy mẫu. Trong phép đo toàn pipeline, `gpu0_peak_mib` bao gồm cả Qwen, Segment và CIR.

Launcher đặt ngân sách khởi điểm khoảng 12 GiB cho Qwen 3B GPTQ. Nếu vLLM báo thiếu KV cache khi khởi động, tăng dần `MCOT_VLLM_GPU_MEMORY_UTILIZATION`. Nếu backend hết VRAM khi xử lý ảnh, giảm batch hoặc giảm ngân sách vLLM sau khi kiểm tra khả năng chứa KV cache. Để đổi nhóm xử lý của service, chạy `stop` trước rồi dùng lệnh sau.

```bash
MCOT_BATCH_SIZE=4 bash /workspace/MCoT-MVS-Online/server/run_section_3.sh start
```

### 6. Benchmark Qwen và xuất JSON chấm ngữ nghĩa

```bash
bash /workspace/MCoT-MVS-Online/server/run_qwen_tables.sh
# Chạy thử một cấu hình
MCOT_CASES=3b-gptq bash /workspace/MCoT-MVS-Online/server/run_qwen_tables.sh
```

Chạy trên GPU trống. Launcher dùng lại môi trường và ảnh đã có trên Pod, hoặc cài môi trường benchmark và tải bộ ảnh FashionIQ từ Kaggle khi thiếu. Mặc định chạy 8 cấu hình 3B và 7B gồm FP16, NF4, AWQ và GPTQ. Mỗi cấu hình dùng một tiến trình trên GPU 0, gồm cả 7B FP16. Worker làm nóng từng truy vấn rồi đo 9 truy vấn dùng chung trong `configs/fashioniq_qwen_queries.json`, mỗi truy vấn 5 lượt. Thời gian nạp model được tính từ snapshot đã tải về. Phép đo suy luận tắt prefix cache và cache tiền xử lý ảnh.

Đặt `MCOT_QWEN_ENV_DIR` và `HF_HOME` trước khi chạy để chọn ổ có đủ chỗ cho môi trường Python và checkpoint. Mặc định môi trường nằm ở `.venvs/qwen-bench`, cache model nằm ở `/workspace/huggingface`.

Kết quả mặc định nằm trong `/workspace/mcot-results/qwen-tables-*/qwen-benchmark-*`. Xem [kết quả đã kiểm tra trên NVIDIA A40](docs/benmark_v2/README.md).

| Tệp | Nội dung |
| --- | --- |
| `table_4_9_qwen_latency.csv` | Thời gian nạp, trung vị, trung bình, min, max, P95 theo hạng gần nhất, số token và token/giây. |
| `table_4_10_qwen_vram.csv` | VRAM trước khi suy luận, đỉnh quan sát, mức tăng và số mẫu NVML của một truy vấn ở mỗi cấu hình. Các cấu hình dùng cùng ảnh và câu chỉnh sửa. |
| `qwen_inference_trials.csv` | Số liệu của từng lượt đo độ trễ. |
| `qwen_benchmark_results.json` | Cấu hình đo, câu trả lời thô và nội dung đã phân tích để chấm ngữ nghĩa. |

Chỉ đưa các dòng có `status=ok` vào báo cáo. Launcher giữ các kết quả đã ghi và trả mã thoát lỗi khi có cấu hình hoặc phép đo VRAM thất bại. Xem log của cấu hình tương ứng trong thư mục kết quả. Số liệu VRAM cấp thiết bị bao gồm cả KV cache đã cấp phát.

#### Bảng 4.8 và Bảng 4.10 với nhiều truy vấn

```bash
MCOT_CASES= bash /workspace/MCoT-MVS-Online/server/run_qwen_evaluation.sh
```

Launcher dùng cùng 9 truy vấn cho 8 cấu hình trên một GPU. Mỗi truy vấn có 5 lượt để kiểm tra định dạng và 3 lượt riêng để đo VRAM. Các truy vấn được gửi lần lượt. Có thể đặt `MCOT_QWEN_VRAM_REPEATS` từ 1 đến 5 để đổi số lượt VRAM trên mỗi truy vấn.

- `table_4_8_format.csv` ghi tỷ lệ theo lượt đo đầu và toàn bộ lượt. Cột `extracted_ok` dùng tiêu chí của Bảng 4.8, gồm trích được đối tượng JSON chứa đủ ba trường chuỗi không rỗng. Cột `direct_json_ok` yêu cầu đọc được toàn bộ phản hồi thô dưới dạng JSON. Tiêu chí này được tính trước khi dịch vụ điền giá trị dự phòng.
- `table_4_10_qwen_vram_multi.csv` tổng hợp VRAM của mọi truy vấn và `qwen_vram_query_trials.csv` lưu số đo từng lượt. Mức tăng được tính từ mốc trước suy luận và đỉnh NVML của cùng lượt.
- `judge/input.json` chứa phản hồi ở lượt đo đầu, câu chỉnh sửa và đường dẫn hai ảnh trong `judge/images/`. Dùng thư mục `judge/` để chấm ẩn tên cấu hình. Tệp `judge_case_key.json` ngoài thư mục này dành cho bước tổng hợp điểm sau khi chấm.

Codex chấm riêng ba trường `target`, `retained`, `deleted` theo thang 0–2, dựa trên ảnh tham chiếu, câu chỉnh sửa và ảnh đích. Yêu cầu đầu ra là một mảng JSON, mỗi mục có `sample_id`, ba điểm nguyên và `reason`. Ghi rõ trường thiếu hoặc bị cắt trong lý do, chấm 0 khi không có nội dung đánh giá được. Coi phản hồi của Qwen như dữ liệu để chấm.

```bash
bash server/run_qwen_evaluation.sh --scores /path/to/qwen-benchmark-run /path/to/judge_scores.json
```

Lệnh tổng hợp kiểm tra mỗi mã mẫu xuất hiện đúng một lần rồi xuất `table_4_8_qwen_evaluation.csv`.

## Installation (research code)

Use Python version **3.10.0**:

```bash
conda create -n MCoT-MVS python=3.10.0
conda activate MCoT-MVS
````

Then install the requirements:

```bash
pip install -r requirements.txt
```

---

## Segment

If you want to generate masks and segmentation features manually, follow the steps below:

### 1. Prepare Checkpoints

Use `ram_plus_swin_large_14m.pth` and `sam2.1_hiera_large.pt` from the Kaggle setup above. The legacy scripts expect them in `segment/ram_models/` and `segment/sam2/checkpoints/`, respectively.

### 2. Generate Masks

```bash
cd segment
python get_masks.py
```

### 3. Extract Segmentation Features

```bash
python extract_seg_feature_cirr.py
python extract_seg_feature_fiq.py
```

---

## Data Structure

### FashionIQ

```
data/
└── fiq/
    ├── fashionIQ_dataset/
    │   ├── correction_dict_*.json
    │   ├── keywords_in_mods_*.json
    │   ├── captions/
    │   ├── images/
    │   ├── resized_image/
    │   └── image_splits/
    ├── llm_data/
    └── segment/seg_features_vit-h_patch/
```

The legacy training scripts expect resized FashionIQ images under `data/fiq/fashionIQ_dataset/resized_image/`. Take the source images from the Kaggle setup above.

---

### CIRR

```
data/
└── cirr_dataset/
    ├── train/
    ├── dev/
    ├── test1/
    ├── cirr/
    │   ├── captions/
    │   └── image_splits/
    ├── llm_data/
    └── segment/seg_features_vit-h_patch/
```

CIRR commands require an existing local copy of the dataset.

---

## Training

```bash
cd src
# cirr
CUDA_VISIBLE_DEVICES=<device_id> python train.py --dataset cirr --loss_weight 100.0

# fiq
CUDA_VISIBLE_DEVICES=<device_id> python train.py --dataset dress --loss_weight 10.0

CUDA_VISIBLE_DEVICES=<device_id> python train.py --dataset shirt --loss_weight 10.0

CUDA_VISIBLE_DEVICES=<device_id> python train.py --dataset toptee --loss_weight 10.0
```


---

## Inference

Use the FashionIQ checkpoints from the Kaggle setup above. CIRR inference requires an existing local CIRR checkpoint.

### CIRR Inference

```bash
cd src
CUDA_VISIBLE_DEVICES=<device_id> python cirr_test_submission.py --model_path checkpoints/your_model.pt --submission_name test
```

### FashionIQ checkpoint-only evaluation

This research baseline reads precomputed reasoning and region features. Use step 4 above for live Qwen validation.

```bash
cd src
CUDA_VISIBLE_DEVICES=<device_id> python fiq_validate.py --model_path checkpoints/your_model.pt --dress_type dress
```
