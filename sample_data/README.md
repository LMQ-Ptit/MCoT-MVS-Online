# Chạy thử với ba truy vấn Toptee

[Manifest mẫu](fashioniq_toptee_queries.json) chứa ba truy vấn FashionIQ validation. Mỗi truy vấn có mã ảnh tham chiếu, mã ảnh đích và câu chỉnh sửa. Script tải dữ liệu lấy ảnh theo mã từ [FashionIQ Images trên Kaggle](https://www.kaggle.com/datasets/thichuy/fashion-iq-images).

Từ thư mục gốc repo trên RunPod, khi GPU đang trống, có thể chạy ngay với các ảnh đã lưu trong bộ chấm v3. Ảnh tham chiếu ở đây là bản đã chuẩn bị cho Qwen.

```bash
sample_dir=$(mktemp -d)
python3 - "$sample_dir" <<'PY'
import json
from pathlib import Path
from shutil import copyfile
import sys

manifest = json.loads(Path("sample_data/fashioniq_toptee_queries.json").read_text(encoding="utf-8"))
judge_dir = Path("docs/benmark_v3/judge")
judge = json.loads((judge_dir / "input.json").read_text(encoding="utf-8"))["queries"]
images = Path(sys.argv[1]) / "fashion-iq-images"
images.mkdir()
for query in manifest["queries"]:
    assets = judge[query["query_id"]]
    for field, image_key in (("candidate", "reference_image"), ("target", "target_image")):
        copyfile(judge_dir / assets[image_key], images / f"{query[field]}.png")
PY
MCOT_DATA_DIR="$sample_dir" MCOT_QUERY_FILE="$PWD/sample_data/fashioniq_toptee_queries.json" \
  MCOT_CASES=3b-gptq MCOT_QWEN_VRAM_REPEATS=1 \
  bash server/run_qwen_evaluation.sh
```

Lần chạy mẫu có 15 lượt đo định dạng và 3 lượt VRAM. Launcher in đường dẫn kết quả trong `/workspace/mcot-results/` theo mặc định. Có thể dùng ảnh gốc bằng cách chạy `bash server/setup.sh data --images-only` với `MCOT_DATA_DIR` trỏ đến thư mục dữ liệu rồi dùng thư mục đó thay cho `sample_dir`. Để xem số liệu đã đo mà không chạy mô hình, mở [notebook kết quả A40](../notebooks/qwen_a40_results.ipynb).
