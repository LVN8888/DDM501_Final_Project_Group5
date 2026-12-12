# Tối ưu Random Forest trên German Credit

Cả 9 cấu hình giữ 300 cây, cùng pipeline và split phân tầng 800/200 (seed 42). Dùng 5-fold CV phân tầng, lặp 3 lần trên tập train. Mỗi cấu hình chọn ngưỡng riêng trên xác suất out-of-fold (OOF) để tối thiểu hóa chi phí (5 × FN + 1 × FP) / số hồ sơ.

Trong 8 cấu hình mới, ưu tiên cấu hình đạt tiêu chí fairness trên OOF, sau đó xét chi phí OOF thấp nhất và ROC-AUC OOF cao nhất nếu hòa. Chỉ baseline và ứng viên đã chọn được đo trên tập test, với ngưỡng đã chốt từ OOF.

## Kết quả OOF (tập train)

| Max depth | Min samples leaf | Ngưỡng | ROC-AUC | Recall bad | Chi phí/hồ sơ | Giới tính DPD / EOD | Nhóm tuổi DPD / EOD | Đạt fairness | Ghi chú |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| 6 | 1 | 0.26 | 0.8000 | 84.58% | 0.5363 | 0.0053 / 0.0643 | 0.2278 / 0.2332 | Có | Ứng viên |
| 8 | 1 | 0.21 | 0.7995 | 89.17% | 0.5363 | 0.0571 / 0.1079 | 0.2182 / 0.2480 | Có | Baseline |
| 6 | 5 | 0.21 | 0.7982 | 91.25% | 0.5363 | 0.0313 / 0.0840 | 0.2227 / 0.2445 | Có |  |
| 8 | 5 | 0.20 | 0.7966 | 91.67% | 0.5375 | 0.0452 / 0.1014 | 0.2319 / 0.2641 | Có |  |
| 8 | 3 | 0.22 | 0.7995 | 87.92% | 0.5437 | 0.0419 / 0.1094 | 0.2164 / 0.2345 | Có |  |
| 6 | 3 | 0.18 | 0.8000 | 95.83% | 0.5300 | 0.1074 / 0.1343 | 0.2010 / 0.2536 | Không |  |
| 4 | 5 | 0.22 | 0.7955 | 93.33% | 0.5337 | 0.1013 / 0.1436 | 0.1815 / 0.1974 | Không |  |
| 4 | 3 | 0.21 | 0.7963 | 95.00% | 0.5350 | 0.1102 / 0.1361 | 0.2031 / 0.2500 | Không |  |
| 4 | 1 | 0.21 | 0.7951 | 94.58% | 0.5387 | 0.1102 / 0.1361 | 0.2075 / 0.2541 | Không |  |

DPD là chênh lệch tỷ lệ duyệt. EOD là chênh lệch lớn nhất giữa TPR và FPR. Chỉ so sánh giới tính trên hồ sơ có giới tính xác định.

## Kiểm tra baseline và ứng viên trên tập test

| Cấu hình (depth, leaf) | ROC-AUC | PR-AUC | Recall bad | FN | FP | Chi phí/hồ sơ | Tiêu chí phát hành |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (8, 1) | 0.7965 | 0.6036 | 90.00% | 6 | 81 | 0.5550 | Đạt |
| Ứng viên (6, 1) | 0.7988 | 0.6354 | 83.33% | 10 | 65 | 0.5750 | Đạt |

## Kết luận

Giữ cấu hình hiện tại `max_depth=8, min_samples_leaf=1` nếu ưu tiên chi phí và tỷ lệ phát hiện hồ sơ vỡ nợ. Ứng viên `(6, 1)` có cùng chi phí OOF và ROC-AUC OOF nhỉnh hơn. Trên 200 hồ sơ test, ứng viên giảm 16 hồ sơ tốt bị từ chối nhầm (FP) nhưng bỏ sót thêm 4 hồ sơ vỡ nợ (FN). Với trọng số 5:1, chi phí tăng từ 0.555 lên 0.575 mỗi hồ sơ (+3.6%) và recall lớp `bad` giảm từ 90.00% xuống 83.33%.

Cấu hình `(6, 3)` có chi phí OOF thấp nhất (0.5300), nhưng chênh lệch tỷ lệ duyệt theo giới tính là 0.1074, vượt giới hạn 0.10 của repo. Các kết quả chỉ mô tả tập German Credit và lần chia tập hiện có.

## Tái lập kết quả

Cài `requirements-ml.txt`, rồi chạy lệnh sau từ thư mục gốc repo.

```powershell
python -X utf8 -m experiments.random_forest_tuning
```

- Nguồn dữ liệu là OpenML 31 (German Credit), labels corrected (Groemping 2019).
- Tập test có SHA-256 `9fd53f838c3e286f6087d821f7809a7ecde71218829675fc7faea807beab1679`.
- Thí nghiệm chạy trên Python 3.12.10, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, joblib 1.6.0.
