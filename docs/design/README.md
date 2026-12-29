# Tài liệu yêu cầu, kiến trúc và bộ rule (Phần A, B, Rule-based)

Bản PDF của các tab trên doc chung của nhóm, viết cho bài toán khoản vay P2P (dự đoán vỡ nợ trong 12 tháng, bộ rule RB-2.0). Doc chung là bản để đọc, bình luận và sửa; thư mục này giữ bản chốt cùng với code.

| File | Nội dung |
|---|---|
| [Credit_Risk_MLOps_Phan_A_B_Rule.pdf](Credit_Risk_MLOps_Phan_A_B_Rule.pdf) | Bản gộp tất cả tài liệu dưới đây |
| [01_Phan_A_Dinh_nghia_bai_toan.pdf](01_Phan_A_Dinh_nghia_bai_toan.pdf) | Phần A: bài toán, dữ liệu, use case, yêu cầu chức năng và phi chức năng, chỉ số thành công |
| [02_Phu_luc_A6_Co_so_quyet_dinh.pdf](02_Phu_luc_A6_Co_so_quyet_dinh.pdf) | Phụ lục A.6: quyết định D1–D10 và số liệu làm căn cứ |
| [03_Phan_B_Kien_truc_HLD.pdf](03_Phan_B_Kien_truc_HLD.pdf) | Phần B: thiết kế hệ thống mức cao (HLD), gồm luồng huấn luyện lại tự động |
| [HLD_kien_truc_tong_quan.html](HLD_kien_truc_tong_quan.html) | Sơ đồ kiến trúc, bản tương tác |
| [04_Rule_based_RB-2.0.pdf](04_Rule_based_RB-2.0.pdf) | Bộ rule tín dụng RB-2.0 theo APS 220 và APG 223, khớp với `app/rules/` |
| [05_Danh_gia_bo_rule.pdf](05_Danh_gia_bo_rule.pdf) | Đánh giá RB-2.0 trên holdout và đề xuất RB-2.1 |

## Liên hệ với code trong repo

* **Số liệu model:** lấy từ notebook `eda/Credit_Risk_Assessment.ipynb` (bản nghiên cứu) và `models/investor/manifest.json` (model đang chạy).
* **Bộ rule:** tài liệu RB-2.0 mô tả đúng `app/rules/rule_set.json` và `app/rules/`. Phần đánh giá tính ở `cost_threshold` (0,20), ngưỡng mà API dùng; `eda/investor_results/policy_summary.csv` đang tính ở ngưỡng 0,10 nên số khác.
* **Huấn luyện lại tự động:** mục 3.4 của Phần B mô tả luồng GitHub Actions theo lịch → máy chủ train → so sánh trên cùng holdout → MLflow → pull request.
* **Bản German Credit cũ** (RB-1.1, script `phan_tich/`) đã bỏ khỏi thư mục này; xem lịch sử git nếu cần.
