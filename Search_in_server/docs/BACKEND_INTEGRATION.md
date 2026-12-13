# Tích hợp backend với AI Search

Backend gọi AI Search qua HTTPS khi service trên RunPod đang chạy. Service hiện dùng Qwen2.5-VL-3B GPTQ Int4 và gallery FashionIQ Toptee.

## Cấu hình trên backend

| Biến môi trường | Giá trị |
| --- | --- |
| `AI_SERVICE_BASE_URL` | `https://stipulate-pesky-denim.ngrok-free.dev` |
| `MCOT_SEARCH_API_KEY` | Khóa do người vận hành AI service cung cấp qua kho bí mật của backend. |

Lưu khóa ở backend và chỉ dùng trong các cuộc gọi server-to-server. JWT secret và ngrok authtoken thuộc cấu hình của AI service. Gửi header `ngrok-skip-browser-warning: true` trong các cuộc gọi qua domain ngrok.

Khi AI service bật, `GET /openapi.json` trên base URL trả schema JSON có các route bên dưới. Có thể xem schema dạng giao diện tại `/docs`. Kiểm tra đầu cuối bằng cách lấy token rồi gửi một ảnh thật. Khi Pod dừng hoặc đội AI đang benchmark, backend có thể mất kết nối tạm thời. Sau khi Pod khởi động và tunnel được bật lại với cùng domain, backend tiếp tục dùng cùng base URL.

## Xác thực

1. Gọi `POST /api/token` với header `X-API-KEY`. Request này không cần body.
2. Đọc `access_token`, `token_type` và `expires_in` từ JSON. Với cấu hình hiện tại, `token_type` là `bearer` và `expires_in` là 3600 giây.
3. Lưu token ngắn hạn ở backend và gửi `Authorization: Bearer <access_token>` cho các API tìm kiếm. Khi API tìm kiếm báo 401 do token hết hạn, lấy token mới và thử lại request một lần.

## Các API tìm kiếm

Cả hai API dùng `multipart/form-data`. Gửi nội dung tệp ảnh ở trường upload. Khi dùng thư viện tạo multipart, để thư viện sinh header `Content-Type` cùng boundary.

| Route | Trường multipart | Phản hồi |
| --- | --- | --- |
| `POST /api/list` | `image` và `text` bắt buộc. `top_k` tùy chọn. | Một đối tượng gồm `query_text` và `results`. |
| `POST /api/list/batch` | Lặp field `images` và `texts` theo đúng thứ tự cặp. `batch_size` và `top_k` tùy chọn. | `batch_size`, `processing_batch_size` và `results` theo thứ tự gửi. Mỗi phần tử trong `results` có cùng cấu trúc với phản hồi tìm kiếm đơn. |

- `top_k` mặc định là 10. Service chặn giá trị trong khoảng từ 1 đến 50 và giới hạn theo số ảnh trong gallery.
- Batch nhận từ 1 đến 16 cặp. `batch_size` trong request là kích thước nhóm xử lý mong muốn. `batch_size` trong phản hồi là tổng số cặp đã nhận. `processing_batch_size` là kích thước nhóm thực tế, mặc định tối đa 2 với cấu hình hiện tại.
- Mỗi kết quả gồm `rank` bắt đầu từ 1, `image_id` trong gallery và `score` tương đồng. Dùng `image_id` để tra ảnh trong hệ thống lưu trữ của backend.
- Header `Server-Timing` cung cấp thời gian xử lý phía AI service theo mili giây.

Ví dụ cấu trúc phản hồi tìm kiếm đơn, với dữ liệu minh họa.

```json
{
  "query_text": "is yellow and has shorter sleeves",
  "results": [
    {"rank": 1, "image_id": "B007TGJOMS", "score": 0.4712}
  ]
}
```

## Kiểm thử qua HTTPS bằng curl

Cần Bash, `curl` và `jq`. Cấp biến `MCOT_SEARCH_API_KEY` từ kho bí mật của backend. Đặt `IMAGE_1` và `IMAGE_2` là đường dẫn đến hai tệp ảnh Toptee trên máy đang gọi.

```bash
set -euo pipefail
: "${MCOT_SEARCH_API_KEY:?Cần cấu hình MCOT_SEARCH_API_KEY}"
: "${IMAGE_1:?Cần đường dẫn đến ảnh Toptee thứ nhất}"
: "${IMAGE_2:?Cần đường dẫn đến ảnh Toptee thứ hai}"
base="${AI_SERVICE_BASE_URL:-https://stipulate-pesky-denim.ngrok-free.dev}"
base="${base%/}"

token=$(
    printf 'X-API-KEY: %s\n' "$MCOT_SEARCH_API_KEY" |
        curl -fsS --max-time 15 "$base/api/token" -X POST -H @- \
            -H 'ngrok-skip-browser-warning: true' |
        jq -er '.access_token'
)

printf 'Authorization: Bearer %s\n' "$token" |
    curl -fsS --max-time 180 "$base/api/list" -H @- \
        -H 'ngrok-skip-browser-warning: true' \
        -F "image=@$IMAGE_1" \
        --form-string 'text=is yellow and has shorter sleeves' \
        -F 'top_k=5' |
    jq .

printf 'Authorization: Bearer %s\n' "$token" |
    curl -fsS --max-time 180 "$base/api/list/batch" -H @- \
        -H 'ngrok-skip-browser-warning: true' \
        -F "images=@$IMAGE_1" \
        --form-string 'texts=is yellow and has shorter sleeves' \
        -F "images=@$IMAGE_2" \
        --form-string 'texts=has longer lace sleeves in white' \
        -F 'batch_size=2' -F 'top_k=5' |
    jq .

unset token
```

## Xử lý lỗi

| Hiện tượng | Xử lý ở backend |
| --- | --- |
| `401` từ `/api/token` | Kiểm tra API key trong cấu hình backend. |
| `401` từ API tìm kiếm | Kiểm tra header Bearer. Nếu token hết hạn, cấp lại token và thử lại một lần. |
| `400` | Kiểm tra tệp ảnh có đọc được. |
| `422` | Kiểm tra tên field, số lượng cặp, thứ tự `images` và `texts` và kiểu dữ liệu của `top_k` và `batch_size`. |
| Lỗi `5xx`, timeout hoặc không kết nối được | Ghi mã trạng thái và thời gian request. Kiểm tra tình trạng AI service và tunnel với người vận hành. |

Khi báo lỗi, gửi route, HTTP status, thời điểm, số ảnh trong request và `Server-Timing` nếu có. Giữ API key, Bearer token và nội dung ảnh ngoài log.
