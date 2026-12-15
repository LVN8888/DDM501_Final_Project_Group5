# Hiệu chỉnh xác suất riêng theo rating cho CatBoost Bondora

## Lý do thử

Chẩn đoán trước cho thấy PD của CatBoost gốc thấp hơn tỷ lệ vỡ nợ quan sát ở G tới 13,79 điểm phần trăm. Lượt này kiểm tra xem một ánh xạ xác suất riêng theo từng rating có khắc phục được phần lệch đó hay không, đồng thời giữ nguyên quy trình đánh giá Credit Risk Assessment của Topic 4.

Tích hợp vào pipeline dự đoán để cùng một đường chạy luôn áp dụng đúng cách hiệu chỉnh đã chọn khi nhận khoản vay mới. Nếu phép hiệu chỉnh chỉ nằm trong mã đánh giá offline, dự đoán vận hành có thể tiếp tục trả PD CatBoost gốc và bỏ qua điều chỉnh theo rating. Pipeline giữ cả PD gốc và PD hiệu chỉnh để có thể kiểm tra chênh lệch.

## Chọn cách hiệu chỉnh

- Tạo dự đoán CatBoost ngoài kỳ fit theo hai fold thời gian đã dùng trước đó. Dự đoán tháng 1–3/2024 dùng để fit ứng viên. Tháng 4–5/2024 dùng riêng để chọn cho từng rating giữa CatBoost gốc, Sigmoid và Isotonic.
- Chọn theo Brier thấp nhất trên validation. Khi hòa, dùng log loss rồi ưu tiên cách đơn giản hơn. Sau khi chọn, fit lại phương pháp đã chọn trên dự đoán ngoài kỳ fit tháng 1–5/2024.
- Không dùng tháng 6/2024 hay tập test để chọn phương pháp. Không chọn lại ngưỡng review trong lượt này.
- Rating A, B, E và F giữ xác suất gốc vì hai cách hiệu chỉnh không tốt hơn trên validation. AA, C, D và G chọn Sigmoid. Isotonic không được chọn cho rating nào.
- Trong dự đoán, áp dụng map Sigmoid đã lưu cho AA, C, D và G. Các nhóm A, B, E, F và rating không có map dùng PD CatBoost gốc. Calibration JSON lưu hệ số, không phụ thuộc pickle của scikit-learn.

| Rating | Số khoản validation | Phương pháp chọn | Brier gốc | Brier chọn |
|---|---:|---|---:|---:|
| AA | 2.580 | Sigmoid | 0,028238 | 0,028219 |
| A | 2.809 | CatBoost gốc | 0,042292 | 0,042292 |
| B | 4.085 | CatBoost gốc | 0,068453 | 0,068453 |
| C | 4.877 | Sigmoid | 0,075077 | 0,074998 |
| D | 2.703 | Sigmoid | 0,105858 | 0,105836 |
| E | 1.208 | CatBoost gốc | 0,100487 | 0,100487 |
| F | 598 | CatBoost gốc | 0,125559 | 0,125559 |
| G | 560 | Sigmoid | 0,187373 | 0,180866 |

## So sánh trên cùng tập test

Cùng 48.874 khoản từ tháng 7 đến tháng 9/2025. Hash test, AP, ROC-AUC và Brier của CatBoost gốc đã được xác minh khớp kết quả trước.

| Chỉ số | CatBoost gốc | Hiệu chỉnh theo rating |
|---|---:|---:|
| Brier ↓ | 0,073227 | **0,072784** |
| Log loss ↓ | 0,269259 | **0,267523** |
| AP ↑ | 0,172506 | **0,184118** |
| ROC-AUC ↑ | 0,680664 | **0,690713** |
| PD trung bình toàn test | 7,98% | 7,82% |

Chênh lệch Brier sau hiệu chỉnh là **−0,000445**, bootstrap ghép cặp 95% từ **−0,000560 đến −0,000340**. Mức cải thiện trung bình nhỏ, nhưng khoảng này không chứa 0 trên tập test đã xem. AP và AUC tăng trong phép so sánh này. Hiệu chỉnh đơn điệu trong từng rating giữ thứ tự điểm bên trong nhóm, còn dịch chuyển giữa các nhóm có thể đổi thứ tự toàn tập.

### Nhóm G

| Chỉ số | CatBoost gốc | Hiệu chỉnh Sigmoid |
|---|---:|---:|
| PD trung bình | 12,41% | **18,44%** |
| Vỡ nợ quan sát | 26,20% | 26,20% |
| PD trừ tỷ lệ quan sát | −13,79 điểm % | **−7,76 điểm %** |
| Brier ↓ | 0,202659 | **0,187561** |
| Log loss ↓ | 0,616602 | **0,563521** |
| AP | 0,383293 | 0,383293 |
| ROC-AUC | 0,656810 | 0,656810 |

Brier của G giảm **0,01510**, bootstrap ghép cặp 95% cho delta từ **−0,01861 đến −0,01175**. PD trung bình tiến gần tỷ lệ quan sát, nhưng vẫn thấp hơn **7,76 điểm phần trăm**. Vì vậy, hiệu chỉnh có cải thiện G trên kỳ test này nhưng chưa xử lý hết độ lệch. AP và AUC trong G giữ nguyên vì Sigmoid bảo toàn thứ tự trong rating.

Ở C, Brier test tăng từ 0,107891 lên 0,108584 dù Sigmoid nhỉnh hơn trên validation. Điều này cho thấy kết quả hiệu chỉnh validation không đảm bảo mọi nhóm đều cải thiện trên kỳ sau. Các nhóm A, B, E và F dùng PD gốc theo quy tắc chọn validation.

![So sánh calibration theo rating và reliability của nhóm G](ratingwise_calibration_comparison.png)

## Phạm vi kết luận

Kết quả trả lời câu hỏi offline về PD12 của các khoản Bondora đã giải ngân. Tập test đã được xem trong những thí nghiệm trước, nên đây không phải xác nhận độc lập cuối cùng. Cũng không chọn ngưỡng review hay đo chi phí 5:1 trong lượt này. Hiệu chỉnh theo rating không chứng minh khác biệt được loại bỏ, không đánh giá các hồ sơ bị từ chối và không thay thế kiểm tra fairness trên các nhóm người vay.

## Tệp kết quả

- [Bảng chọn phương pháp trên validation](validation_method_selection.csv)
- [So sánh chỉ số toàn test](test_overall_comparison.csv)
- [So sánh theo rating](test_by_rating.csv)
- [Reliability bins](test_reliability_bins.csv)
- [Manifest và hash](manifest.json)
- [Bộ hiệu chỉnh đã fit](ratingwise_calibrators.joblib)
- [Calibration map dùng trực tiếp trong pipeline](ratingwise_calibrators.json)
- [Script tái lập](run_ratingwise_calibration.py)
- [Module dự đoán Bondora](../../../../ml/bondora_pipeline.py)
- [Nhật ký thí nghiệm Bondora](../experiment_notes.md)

## Chạy dự đoán

Cài dependencies ML từ `requirements-ml.txt`, sau đó truyền CSV có năm biến đầu vào, model CatBoost gốc và calibration JSON:

```powershell
python -m ml.bondora_pipeline input.csv output.csv `
  --model reports/bondora_personal/catboost_rating_comparison/bondora_catboost_rating.cbm `
  --calibration reports/bondora_personal/catboost_ratingwise_calibration/ratingwise_calibrators.json
```

CSV đầu ra giữ các cột đầu vào và thêm `raw_pd12`, `calibrated_pd12`, `calibration_method`.
