# Tài liệu yêu cầu, kiến trúc và bộ rule (Phần A, B, Rule-based)

Bản PDF của các tab trên doc chung của nhóm. Doc chung là bản để đọc, bình luận và sửa; thư mục này giữ bản chốt cùng với code.

| File | Nội dung |
|---|---|
| [Credit_Risk_MLOps_Phan_A_B_Rule.pdf](Credit_Risk_MLOps_Phan_A_B_Rule.pdf) | Bản gộp tất cả tài liệu dưới đây |
| [01_Phan_A_Dinh_nghia_bai_toan.pdf](01_Phan_A_Dinh_nghia_bai_toan.pdf) | Phần A: định nghĩa bài toán, use case, yêu cầu chức năng và phi chức năng, chỉ số thành công |
| [02_Phu_luc_A6_Co_so_quyet_dinh.pdf](02_Phu_luc_A6_Co_so_quyet_dinh.pdf) | Phụ lục A.6: quyết định D1–D11 và số liệu làm căn cứ |
| [03_Phan_B_Kien_truc_HLD.pdf](03_Phan_B_Kien_truc_HLD.pdf) | Phần B: thiết kế hệ thống mức cao (HLD), gồm luồng huấn luyện lại tự động |
| [HLD_kien_truc_tong_quan.html](HLD_kien_truc_tong_quan.html) | Sơ đồ kiến trúc, bản tương tác |
| [04_Rule_based_RB-1.0.pdf](04_Rule_based_RB-1.0.pdf) | Bộ rule tín dụng RB-1.0 theo APS 220 và APG 223 |
| [05_Danh_gia_bo_rule.pdf](05_Danh_gia_bo_rule.pdf) | Đánh giá RB-1.0 so với model |
| [phan_tich/](phan_tich/) | Script tạo số liệu cho A.6 và tab đánh giá rule, kèm kết quả JSON |

## Liên hệ với code trong repo

* **Bộ rule:** code đang phục vụ RB-1.1 (`app/rules/`), cài đặt từ RB-1.0 ở đây; số liệu RB-1.1 ở `experiments/rule_based_evaluation.md`.
* **Nhãn dữ liệu:** script trong `phan_tich/` dùng nhãn OpenML gốc, còn code trong `ml/` dùng nhãn đã hiệu chỉnh (Groemping 2019). Vì vậy số trong A.6 và tab đánh giá rule khác số trong `experiments/`; khi trích số cho báo cáo cuối, ưu tiên số chạy bằng code của repo.
* **Huấn luyện lại tự động:** mục 3.4 của Phần B (`03_Phan_B_Kien_truc_HLD.pdf`) mô tả luồng GitHub Actions theo lịch → VPS train → so sánh → MLflow → pull request. Thiết kế dùng Airflow ở `docs/superpowers/specs/2026-12-12-automated-training-pipeline-design.md` là hướng nâng cấp.

## Chạy lại số liệu

Từ thư mục `docs/design/`, với Python có scikit-learn, pandas, numpy:

```bash
python phan_tich/baseline_experiment.py     # khoảng 20 giây, ghi phan_tich/baseline_results.json
python phan_tich/rule_based_experiment.py   # khoảng 5 giây, ghi phan_tich/rule_based_results.json
```
