# Phân tích khám phá dữ liệu (EDA): German Credit

Toàn bộ nằm trong một notebook: [`eda_german_credit.ipynb`](eda_german_credit.ipynb). Notebook xem xét dữ liệu trước khi huấn luyện bất kỳ mô hình nào, và biến những gì tìm được thành khuyến nghị cho pipeline huấn luyện (`ml/`) và API: tên nhóm đã sửa, danh sách feature, cách mã hóa, cách chia dữ liệu và chọn ngưỡng, thiết lập fairness.

| § | Phần |
|---|---|
| 0 | Thiết lập: data contract (nhãn đã sửa, khoảng giá trị, các cột số dạng mã), tham số, hàm phụ trợ, nạp dữ liệu |
| 1 | Bối cảnh dữ liệu và biến mục tiêu (nguồn gốc, lấy mẫu dư, chi phí nghiệp vụ) |
| 2 | Chất lượng dữ liệu, gồm cả bảng mã công khai bị sai (§2.4, Grömping 2019) |
| 3 | Phân phối từng biến |
| 4 | Feature so với mục tiêu: phân phối của khách hàng tốt và xấu, mỗi feature một kiểm định |
| 5 | Sức mạnh feature (IV, AUC, tỷ lệ vỡ nợ theo nhóm) và sự trùng lặp |
| 6 | Chân dung người vỡ nợ (đặc điểm đơn lẻ, cặp đặc điểm, cây độ sâu 3; chỉ dùng tập train) |
| 7 | Thuộc tính nhạy cảm và biến đại diện (proxy) |
| 8 | Độ tin cậy của các con số từ 1.000 dòng |
| 9 | Tổng kết, khuyến nghị, các quyết định còn mở |

**Quan trọng:** nhãn nhóm công bố kèm OpenML `credit-g` sai ở 8 cột. Notebook dịch chúng về đúng nghĩa (§0, §2.4) và khuyến nghị dùng tên đã sửa ở mọi nơi.

Phần giải thích và chữ trên biểu đồ viết bằng tiếng Việt. Tên cột, tên nhóm (giá trị trong data contract, ví dụ `no account`) và tên cột của các bảng trong `eda/outputs/` giữ tiếng Anh để khớp với code.

## Cách chạy

1. `pip install pandas numpy matplotlib scipy scikit-learn ipykernel` (thư viện của EDA không nằm trong `requirements.txt` của API).
2. Mở notebook trong VS Code hoặc Jupyter, chọn môi trường Python đó, rồi **Run All** (khoảng 20 giây).
3. Lần chạy đầu tiên, dữ liệu được tải từ OpenML về `data/raw/german_credit.csv`. `data/` đã được git-ignore: không bao giờ commit dữ liệu.

Hình lưu vào `eda/figures/`, bảng kết quả lưu vào `eda/outputs/`. Cả hai chỉ chứa số tổng hợp (đếm, tỷ lệ, biểu đồ), không bao giờ chứa dòng dữ liệu của từng người vay.
