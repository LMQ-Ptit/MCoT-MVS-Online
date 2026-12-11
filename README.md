<div align="center">
	
# MCoT-MVS: Multi-level Vision Selection by Multi-modal Chain-of-Thought Reasoning for Composed Image Retrieval (WWW2026 Oral)

[![arXiv](https://img.shields.io/badge/arXiv-2603.17360-b31b1b.svg)](https://arxiv.org/pdf/2603.17360)
[![ACM](https://img.shields.io/badge/ACM-Digital%20Library-007A5E.svg)](https://dl.acm.org/doi/10.1145/3774904.3792287)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-blue.svg)](https://creativecommons.org/licenses/by/4.0/)

</div>

## Chạy trên RunPod với một GPU

Nhánh `quylm_server_gpu` chạy Qwen2.5-VL-3B GPTQ Int4, RAM++, Grounding DINO, SAM 2.1, OpenCLIP và CIR trên cùng thiết bị `cuda:0`. vLLM phục vụ Qwen qua cổng nội bộ 8001. FastAPI nạp các mô hình thị giác một lần và phục vụ cổng 8000. Gallery của danh mục đang chạy nằm trong RAM và được xếp hạng bằng CPU. Backend có thể gửi nhiều cặp ảnh–văn bản trong một request.

| Công việc trước đây trên Kaggle | Lệnh trong Pod |
| --- | --- |
| `run_kaggle.ipynb` — search đơn và batch | `MCOT_CATEGORY=dress bash server/run.sh serve` |
| `run_validate_kaggle.ipynb` — Recall@10/50 | `bash server/run.sh validate dress shirt toptee` |
| `benchmark_pipeline_batch_kaggle.ipynb` — toàn pipeline và bảng 4.6–4.8 | `bash server/run.sh bench-pipeline` |
| `benchmark_qwen_kaggle.ipynb` — so sánh 8 cấu hình Qwen | `bash server/run.sh bench-qwen` |

### 1. Kết nối Pod và cài môi trường

Từ PowerShell trên Windows, chạy lệnh trong **RunPod → Pods → Connect → SSH over exposed TCP**. Nếu đã lưu host `runpod` trong SSH config, dùng lệnh dưới đây. Sau khi đăng nhập, chạy các lệnh Bash ở phần tiếp theo trong terminal của Pod. [Hướng dẫn SSH của RunPod](https://www.runpod.io/blog/how-to-connect-to-your-pod-with-ssh-and-move-files-with-scp-and-filezilla)

```powershell
ssh runpod
```

#### Kiểm tra thư mục và ổ đĩa trên Pod

Nếu prompt kết thúc bằng `:/#`, bạn đang ở thư mục gốc `/`. Dùng `pwd` để xem thư mục hiện tại và `cd /workspace` để vào thư mục làm việc.

```bash
pwd
ls -la /workspace
df -h / /workspace
findmnt -T /workspace -o TARGET,SOURCE,FSTYPE
nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv
uname -m
python3 --version
```

Đọc cột `Avail` của dòng tương ứng với `/workspace`. Nếu `findmnt` trả về `TARGET /` và `FSTYPE overlay`, thì `/workspace` đang dùng chung ổ container với `/`. Ví dụ, với overlay 50 GiB, repo, môi trường Python, dữ liệu và cache sẽ cùng dùng phần dung lượng đó. Các dòng mount riêng của `/usr/bin/nvidia-smi` và `/etc/hosts` chỉ mô tả filesystem chứa phần được gắn vào những đường dẫn đó. Dùng kết quả kiểm tra ngay tại `/workspace` để quyết định dung lượng tải.

Nếu cần giữ dữ liệu qua lần dừng hoặc khởi động lại Pod, dùng Volume Disk hoặc Network Volume gắn tại `/workspace` và xác nhận lại bằng hai lệnh kiểm tra ổ đĩa ở trên. Chừa chỗ cho cả gói tải về lẫn dữ liệu đang giải nén, bên cạnh các môi trường Python và cache mô hình. [Tùy chọn lưu trữ của RunPod](https://docs.runpod.io/pods/storage/types)

Các bước dưới đây dùng `/workspace` làm thư mục làm việc.

```bash
cd /workspace
export MCOT_DATA_DIR=/workspace/mcot-data
export MCOT_RESULTS_DIR=/workspace/mcot-results
export HF_HOME=/workspace/huggingface
```

Trên image Ubuntu/Debian, nếu thiếu công cụ hệ thống, chạy các lệnh sau với quyền root của container.

```bash
apt-get update
apt-get install -y git curl jq unzip openssl build-essential python3 libgl1 libglib2.0-0
```

Clone mã nguồn từ `/workspace` trong lần đầu. Nếu repo đã có, chỉ cần chuyển thẳng vào thư mục `/workspace/MCoT-MVS-Online`.

```bash
cd /workspace
git clone --branch quylm_server_gpu https://github.com/LMQ-Ptit/MCoT-MVS-Online.git
cd MCoT-MVS-Online
```

#### Cài và đăng nhập Codex CLI trong Pod

Chạy trình cài chính thức ngay trong phiên SSH. [Hướng dẫn cài Codex CLI](https://learn.chatgpt.com/docs/codex/cli)

```bash
curl -fsSL https://chatgpt.com/codex/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
codex --version
```

Bật **Device code login** trong phần bảo mật của tài khoản ChatGPT. Sau đó chạy lệnh đăng nhập trên Pod. Mở URL mà Codex in ra bằng trình duyệt trên máy Windows, đăng nhập và nhập mã một lần hiển thị trong terminal. [Đăng nhập Codex trên máy chủ SSH](https://learn.chatgpt.com/docs/auth)

```bash
codex login --device-auth
codex login status
```

Mở Codex từ thư mục repo để làm việc trực tiếp trên Pod.

```bash
cd /workspace/MCoT-MVS-Online
codex
```

Nếu terminal SSH mới báo `codex: command not found`, chạy lại dòng `export PATH="$HOME/.local/bin:$PATH"`.

#### Cài môi trường cho pipeline

Script cài đặt dùng Python 3.10 có sẵn hoặc dùng `uv` để tạo môi trường Python 3.10. Nếu template chỉ có Python 3.11/3.12 và thiếu `uv`, cài `uv` rồi chạy setup. [Hướng dẫn cài uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Image cần chạy trên Linux x86_64 và nhận một GPU NVIDIA tương thích với hai môi trường bên dưới. Cấu hình mục tiêu là một GPU như L40S 48 GB. Nếu `nvidia-smi` hiện GPU Blackwell, chẳng hạn RTX 5090 hoặc RTX PRO 6000 Blackwell, stack service hiện tại cần được nâng cấp sang bộ PyTorch/vLLM tương thích Blackwell. [PyTorch về hỗ trợ Blackwell](https://pytorch.org/blog/pytorch-2-7/)

```bash
bash server/setup.sh service
```

Chạy các lệnh tiếp theo từ thư mục gốc repo. Backend dùng PyTorch 2.3.1/cu121, vLLM 0.9.2 dùng PyTorch 2.7/cu126 trong môi trường riêng. Script chạy `pip check`, import và cấp phát một tensor CUDA để phát hiện lỗi cài đặt. Riêng benchmark tám model dùng thêm môi trường cu128 ở bước 6. Máy cần kết nối GitHub, PyPI, PyTorch và Hugging Face khi cài và nạp model lần đầu.

Ở bước trích đặc trưng vùng, chỉ bộ mã hóa ảnh của OpenCLIP được chuyển lên GPU. CIR nạp checkpoint FashionIQ riêng và tái sử dụng vector văn bản `retained` và `deleted` cho cả attention trên patch lẫn đánh giá vùng. Nhờ đó, mỗi nhóm query cần bốn lượt qua bộ mã hóa văn bản của CIR so với sáu lượt trong triển khai trước.

### 2. Tải dữ liệu

Script dùng KaggleHub để tải các dataset công khai trực tiếp và tạo một môi trường Python 3.11 riêng cho công cụ tải. Nếu máy chưa có Python 3.11 kèm `venv`, script dùng `uv` để cài. Bạn chỉ cần đăng nhập Kaggle nếu chính Kaggle yêu cầu chấp nhận điều khoản của dataset hoặc nếu dataset chuyển sang chế độ riêng tư. [Quy tắc xác thực của KaggleHub](https://github.com/Kaggle/kagglehub#authenticate)

```bash
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
bash server/setup.sh data
bash server/setup.sh data --check
```

Mặc định, script tải `thichuy/mcot-mvs-weights-full`, `thichuy/mcot-vectors` và `thichuy/fashion-iq-images`. Script đưa các tệp cần dùng về cấu trúc bên dưới và dùng lại dataset nếu đã tìm đủ tệp yêu cầu. Chế độ `--check` kiểm tra sự hiện diện và kích thước khác 0 của checkpoint, gallery và ảnh tham chiếu/đích trong bộ benchmark Qwen. Nếu dữ liệu đã có trên volume theo đúng cấu trúc, có thể chạy thẳng `--check`.

```text
/workspace/mcot-data/
  fashion-iq-images/B005X4PL1G.png
  mcot-mvs-weights-full/{toptee.pt,dress.pt,shirt.pt}
  mcot-mvs-weights-full/ram_plus_swin_large_14m.pth
  mcot-mvs-weights-full/sam2.1_hiera_large.pt
  mcot-vectors/gallery_dress_vectors.pt
```

Ba nguồn này dùng được cho **service Dress**. Chạy `MCOT_CATEGORY=dress bash server/run.sh serve` sau khi nạp khóa của service ở bước 3. Cấu hình service mặc định và benchmark toàn pipeline hiện dùng **Toptee**. Để chuẩn bị gallery Toptee đúng danh mục, chạy `bash server/setup.sh data --toptee`. Lệnh tải thêm `b22dckh099lngminhqu/mcot-vectors-toptee` và đặt `gallery_toptee_vectors.pt` tại `$MCOT_DATA_DIR/mcot-vectors-toptee/`. Có thể dùng `bash server/setup.sh data --check --toptee` để kiểm tra cả gallery này.

### 3. Khởi động service và gọi từ backend

Tạo khóa một lần và lưu ở máy chủ. Chia sẻ riêng giá trị `MCOT_SEARCH_API_KEY` với backend. JWT secret chỉ cần ở phía AI service.

```bash
if [ ! -e "$HOME/.mcot-keys" ]; then
    (umask 077; printf 'export MCOT_SEARCH_API_KEY=%s\nexport MCOT_SEARCH_JWT_SECRET=%s\n' \
        "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > "$HOME/.mcot-keys")
fi
source "$HOME/.mcot-keys"
MCOT_CATEGORY=dress bash server/run.sh serve
```

Sau khi log có `Application startup complete` của FastAPI trên cổng 8000, mở terminal thứ hai trong Pod và thử hai truy vấn Dress. Header `Server-Timing` cho biết thời gian phía AI service theo mili giây.

```bash
source "$HOME/.mcot-keys"
base=http://127.0.0.1:8000
img="${MCOT_DATA_DIR:-/workspace/mcot-data}/fashion-iq-images"
token=$(curl -fsS -X POST "$base/api/token" -H "X-API-KEY: $MCOT_SEARCH_API_KEY" | jq -er .access_token)
curl -fsS -D - "$base/api/list" -H "Authorization: Bearer $token" \
    -F "image=@$img/B005X4PL1G.png" -F 'text=is shiny and silver with shorter sleeves. fit and flare.' -F top_k=5
curl -fsS "$base/api/list/batch" -H "Authorization: Bearer $token" \
    -F "images=@$img/B005X4PL1G.png" -F 'texts=is shiny and silver with shorter sleeves. fit and flare.' \
    -F "images=@$img/B00896JPTE.png" -F 'texts=is longer and less casual and sleeveless. is a sleeveless black dress.' \
    -F batch_size=2 -F top_k=5 | jq
```

Token có hiệu lực một giờ. Gửi tối đa 16 cặp trong một request, trường `images` và `texts` lặp theo cùng thứ tự. `processing_batch_size` trong JSON là kích thước nhóm thực tế sau khi áp dụng giới hạn server. Ví dụ với `MCOT_BATCH_SIZE=2`, một request 6 ảnh và `batch_size=6` được xử lý thành ba nhóm 2. Một Uvicorn worker giữ một bộ trọng số. Dùng Ctrl+C tại terminal chạy service để dừng cả FastAPI và vLLM.

Nếu đã có host `runpod` trong SSH config, chạy `ssh -N -L 8000:127.0.0.1:8000 runpod` từ máy cần gọi API. Giữ phiên SSH mở và gọi `http://127.0.0.1:8000` từ máy đó.

Nếu backend gọi qua HTTP proxy của Pod, thêm **8000** vào danh sách HTTP ports và khởi động bằng `MCOT_CATEGORY=dress MCOT_BIND_HOST=0.0.0.0 bash server/run.sh serve`. Lấy URL HTTPS của cổng 8000 ở tab **Connect**, rồi dùng URL đó cho `/api/token`, `/api/list` và `/api/list/batch`. Cổng 8001 dành cho vLLM trên loopback. Khi mở terminal mới để chạy script, đặt lại ba biến đường dẫn `MCOT_DATA_DIR`, `MCOT_RESULTS_DIR` và `HF_HOME` từ bước 1. [Hướng dẫn mở cổng RunPod](https://docs.runpod.io/pods/configuration/expose-ports)

### 4. Đánh giá Recall trên FashionIQ

Validation sử dụng đặc trưng vùng tính sẵn cho **ảnh tham chiếu**, checkpoint theo danh mục và ảnh gốc. Gallery vector Toptee của dịch vụ online phục vụ một mục đích khác. Chuẩn bị đặc trưng một lần từ gói FashionIQ của tác giả.

```bash
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
.venvs/backend/bin/gdown 19eBDQEFDpzSEALGSnm6lgSY31MJiYsLz -O "$MCOT_DATA_DIR/regions.zip"
.venvs/backend/bin/python server/prepare_regions.py "$MCOT_DATA_DIR/regions.zip" dress shirt toptee
bash server/run.sh validate dress shirt toptee --check-only
bash server/run.sh validate dress shirt toptee --batch-size 16
```

Nếu đã có `$MCOT_DATA_DIR/seg_features_vit-h_patch/<image_id>/seg_feature.pt`, bắt đầu từ `--check-only`. Lần chạy thật chuẩn bị ảnh 256 × 256 còn thiếu và ghi JSON từng danh mục cùng `fashioniq_recall.csv` vào thư mục `validate-*`. Khi so sánh kết quả, đọc cột `gallery` để chọn đúng giao thức `query_gallery` hay `split_gallery`.

### 5. Benchmark pipeline, VRAM và độ trễ

Dừng service trước khi đo. Chuẩn bị gallery Toptee bằng `bash server/setup.sh data --toptee`, rồi chạy `bash server/run.sh bench-pipeline` trên GPU trống. Benchmark nạp Qwen riêng cho phép đo một truy vấn, sau đó lần lượt khởi động toàn pipeline cho batch 1, 2, 4 và 6. Mỗi batch có 2 lượt warm-up và 20 lượt đo. Phép đo Qwen riêng có 5 lượt sau warm-up. Trọng số tải về được dùng lại trên đĩa. Các lượt đo tắt prefix cache và cache tiền xử lý đa phương thức. Thời gian khởi động được ghi riêng.

Kết quả nằm trong `$MCOT_RESULTS_DIR/pipeline-batch-*`, dưới `/workspace/mcot-results` nếu dùng cấu hình ở bước 1. Dùng `table_4_6_qwen_vram.csv`, `table_4_7_stage_timing.csv` và `table_4_8_pipeline_latency.csv` khi `validation_report.json` ghi `status=ok`. CSV từng lượt, telemetry số token, log và mẫu NVML cho phép kiểm tra lượt OOM, timeout hoặc phản hồi chạm giới hạn token. VRAM đỉnh là giá trị cao nhất **quan sát được** khi lấy mẫu. Trong phép đo toàn pipeline, `gpu0_peak_mib` bao gồm cả Qwen, Segment và CIR.

Mặc định launcher đặt ngân sách vLLM khoảng 8 GiB theo tổng VRAM của card, tương ứng khoảng 0,25 trên card 32 GiB hoặc 0,167 trên card 48 GiB. Đây là tham số khởi đầu cho Qwen 3B GPTQ. Bộ nhớ còn lại dành cho backend và phần phát sinh theo batch. Nếu log vLLM báo thiếu KV cache khi khởi động, tăng dần `MCOT_VLLM_GPU_MEMORY_UTILIZATION`. Nếu backend hết VRAM khi xử lý ảnh, giảm batch hoặc giảm ngân sách vLLM sau khi kiểm tra khả năng chứa KV cache. Đo lại với cùng ngân sách trước khi chọn cấu hình triển khai. Ví dụ lệnh chạy sau khi đã kiểm tra trên card thực tế:

```bash
MCOT_VLLM_GPU_MEMORY_UTILIZATION=0.25 bash server/run.sh bench-pipeline
MCOT_VLLM_GPU_MEMORY_UTILIZATION=0.25 MCOT_BATCH_SIZE=4 bash server/run.sh serve
```

### 6. Benchmark Qwen và xuất JSON chấm ngữ nghĩa

```bash
bash server/setup.sh qwen-bench
# Chỉ chạy một cấu hình để thử trước
MCOT_CASES=3b-gptq bash server/run.sh bench-qwen
# Chạy cả 3B và 7B, mỗi loại có FP16, NF4, AWQ, GPTQ
bash server/run.sh bench-qwen
```

Chạy riêng trên GPU trống. Mỗi cấu hình dùng một tiến trình, gồm cả 7B FP16 trên một GPU. Worker thực hiện warm-up rồi đo 9 query dùng chung trong `server/queries.json`, mỗi query 5 lượt. Trong thư mục `qwen-benchmark-*`, `qwen_benchmark_results.json` lưu đầu ra thô, JSON đã phân tích và trạng thái của từng model để chấm ngữ nghĩa. Hai CSV lưu số liệu tổng hợp và từng lượt. Khi đối chiếu số đo RunPod với Kaggle, ghi kèm loại GPU, kích thước batch và cấu hình cache của mỗi lượt chạy.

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

### 1. Download Checkpoints

* **RAM++**: [ram\_plus\_swin\_large\_14m.pth](https://huggingface.co/xinyu1205/recognize-anything-plus-model/blob/main/ram_plus_swin_large_14m.pth)
  → Put it in `./segment/ram_models/` directory

* **SAM2**: [sam2.1\_hiera\_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt)
  → Put it in `./segment/sam2/checkpoints/` directory

### 2. Generate Masks

```bash
cd segment
python get_mask.py
```

### 3. Extract Segmentation Features

```bash
python extract_seg_feature_cirr.py
python extract_seg_feature_fiq.py
```

Or download the pre-extracted segmentation features directly:

* **CIRR**: [Download](https://drive.google.com/file/d/1MV8ITivi-Ik-qehj5Ud3aw11pG-cIp9V/view?usp=drive_link)
* **FashionIQ**: [Download](https://drive.google.com/file/d/19eBDQEFDpzSEALGSnm6lgSY31MJiYsLz/view?usp=drive_link)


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

> 📥 Download FashionIQ images from [Yandex Disk](https://disk.yandex.com/d/Z2E54WCwvrQA3A)
> Then run the [resize\_images.py](https://github.com/XiaoxiaoGuo/fashion-iq/blob/master/start_kit/resize_images.py) script.
> Resized images should be saved to `./data/fiq/fashionIQ_dataset/resized_image/`.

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

> 📥 Follow the [official CIRR repository](https://github.com/Cuberick-Orion/CIRR) to download and unzip the dataset.
> Place the files under `./data/cirr_dataset/`.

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

Download pre-trained checkpoints:

* **CIRR checkpoint**: [Download](https://drive.google.com/file/d/1OJRFIk1TTwd4iRgNNcpBESrNMJuUVo2h/view?usp=drive_link)
* **dress checkpoint**: [Download](https://drive.google.com/file/d/1tNMtH1SABWU7HsREc297STgkj52gtsFL/view?usp=drive_link)
* **shirt checkpoint**: [Download](https://drive.google.com/file/d/1r526gq_lHyDxm1fhrTxDwsFzChDNNTf3/view?usp=drive_link)
* **toptee checkpoint**: [Download](https://1drv.ms/u/c/a76cc9a14c451e3b/EatrK0L9tc9IqboXxSN76DcBwIoXtuDosRsMkn7XRWiFeg?e=t2ZxuS)
  → Place in the `checkpoints/` directory

### CIRR Inference

```bash
cd src
CUDA_VISIBLE_DEVICES=<device_id> python cirr_test_submission.py --model_path checkpoints/your_model.pt --submission_name test
```

### FashionIQ Inference

```bash
cd src
CUDA_VISIBLE_DEVICES=<device_id> python fiq_validate.py --model_path checkpoints/your_model.pt --dress_type dress
```
