# XGBoost học với nhãn bị kiểm duyệt (ý tưởng survival analysis)

Pipeline hiện tại chỉ học từ khoản vay đã đủ 12 tháng, vì lúc đó mới biết chắc khoản vay có vỡ nợ hay không. Khoản vay mới hơn bị bỏ qua, dù một phần trong số đó đã vỡ nợ. Thí nghiệm này đưa các khoản vay mới vào tập train để model thấy dữ liệu gần hiện tại hơn và có thêm mẫu lớp vỡ nợ thật, thay vì sinh mẫu giả như SMOTENC.

## Cách làm

Tại ngày train, mỗi khoản vay thuộc một trong ba nhóm:

| Khoản vay | Nhãn | Base margin |
|---|---|---|
| Đã đủ 12 tháng (tối đa 36 tháng) | Nhãn PD12 như pipeline hiện tại | `PRIOR` |
| Chưa đủ 12 tháng, đã vỡ nợ | 1 | `PRIOR + log(F(tuổi))` |
| Chưa đủ 12 tháng, chưa vỡ nợ | 0, nhưng là "chưa biết" chứ không phải "tốt" | `PRIOR + log(F(tuổi))` |

`F(tuổi)` là tỷ lệ các ca vỡ nợ 12 tháng đã lộ ra ở độ tuổi đó, tính từ các khoản vay đã đủ 12 tháng. Ví dụ, nếu ở tuổi 6 tháng mới lộ 40% số ca thì margin giảm đi `log(0.4)`, nên model không coi "chưa vỡ nợ" là "an toàn". Khi chấm điểm, margin là `PRIOR` (12 tháng), nên đầu ra vẫn là PD12. Khoản vay quá mới (`F` dưới 5%) bị loại.

Đây là phân loại với nhãn bị kiểm duyệt, không phải mô hình Cox.

Mỗi tháng được chấm bằng model chỉ train trên thông tin đã biết vào ngày đầu tháng đó. Mọi biến thể dùng cùng tham số XGBoost của `ml/model_build.py`. Trung bình mỗi tháng giai đoạn 07–10/2025, tập train tăng từ khoảng 185,000 lên 295,000 khoản vay, số ca vỡ nợ từ khoảng 19,000 lên 22,800.

## Kết quả

Trung bình theo tháng, AP càng cao càng tốt. "Đối chứng" dùng cùng cách mã hóa và 2 seed như các biến thể, nhưng vẫn chỉ học nhãn đủ 12 tháng. "Giá" là nhóm đặc trưng so lãi suất và số tiền vay với các khoản vay trước đó cùng quốc gia.

### Giai đoạn chọn phương pháp, 02–06/2025

| Cách làm | AP | KTC 95% mức tăng AP | ROC-AUC | Recall ở top 10% | Hồ sơ cần xem để bắt 60% vỡ nợ | Brier | PD trung bình | Số tháng tốt hơn main |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pipeline main | 0.1580 | - | 0.6872 | 23.8% | 35.3% | 0.0676 | 7.9% | - |
| Đối chứng | 0.1616 | +0.002 đến +0.006 | 0.6873 | 23.4% | 35.4% | 0.0676 | 7.7% | 4/5 |
| + giá | 0.1844 | +0.022 đến +0.031 | 0.7089 | 28.2% | 32.6% | 0.0672 | 7.0% | 5/5 |
| + survival | 0.1957 | +0.033 đến +0.043 | 0.7282 | 29.6% | 30.2% | 0.0666 | 5.9% | 5/5 |
| + giá + survival | 0.1959 | +0.033 đến +0.044 | 0.7304 | 28.9% | 29.9% | 0.0667 | 5.6% | 5/5 |

Tỷ lệ vỡ nợ quan sát được: 7.6%.

### Giai đoạn kiểm tra, 07–10/2025

| Cách làm | AP | KTC 95% mức tăng AP | ROC-AUC | Recall ở top 10% | Hồ sơ cần xem để bắt 60% vỡ nợ | Brier | PD trung bình | Số tháng tốt hơn main |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pipeline main | 0.1826 | - | 0.6934 | 26.1% | 35.3% | 0.0730 | 7.6% | - |
| Đối chứng | 0.1865 | +0.003 đến +0.005 | 0.6930 | 26.5% | 35.5% | 0.0729 | 7.5% | 4/4 |
| + giá | 0.1888 | +0.004 đến +0.009 | 0.6962 | 26.9% | 35.3% | 0.0729 | 7.1% | 4/4 |
| + survival | 0.1983 | +0.009 đến +0.022 | 0.7138 | 28.8% | 31.8% | 0.0723 | 7.2% | 4/4 |
| + giá + survival | 0.1984 | +0.010 đến +0.021 | 0.7092 | 28.2% | 32.3% | 0.0722 | 7.1% | 4/4 |

Tỷ lệ vỡ nợ quan sát được: 8.3%.

KTC 95% lấy từ bootstrap 300 lần, so với pipeline main.

## Kết luận

- Nhãn kiểm duyệt là phần tạo ra cải thiện. So với đối chứng, AP tăng từ 0.162 lên 0.196 ở giai đoạn chọn và từ 0.187 lên 0.198 ở giai đoạn kiểm tra.
- Ở giai đoạn kiểm tra, để bắt được 60% số ca vỡ nợ, cần xem lại 31.8% hồ sơ thay vì 35.3%.
- Khi đã có survival, nhóm "giá" gần như không giúp thêm (AP 0.1984 so với 0.1983). Nên dùng bản "+ survival" vì đơn giản hơn.
- Mức tăng không đều theo tháng: lớn nhất ở 08/2025 (AP 0.187 lên 0.214 so với đối chứng), gần như bằng 0 ở 10/2025 (0.199 lên 0.200).
- Mức cải thiện là vừa phải. ROC-AUC khoảng 0.71 cho thấy dữ liệu đầu vào vẫn là giới hạn chính.

## Giới hạn

- **PD thấp hơn thực tế.** Bản "+ survival" có PD trung bình 7.2% so với 8.3% quan sát được ở giai đoạn kiểm tra. Cần hiệu chỉnh xác suất trước khi dùng PD hoặc ngưỡng cố định. Thứ hạng hồ sơ không bị ảnh hưởng.
- **`F(tuổi)` chung cho mọi khoản vay.** Nếu một nhóm khách vỡ nợ sớm hơn nhóm khác, PD của các nhóm đó sẽ lệch.
- **Thời điểm vỡ nợ là ước lượng.** Workbook chỉ có `months_in_default` theo tháng tròn, nên script lấy mốc muộn nhất có thể. Ngày chốt dữ liệu được suy từ khoản vay mới nhất có nhãn.
- **Giai đoạn 07–10/2025 đã được nhóm xem trong các thí nghiệm trước**, nên không phải là đánh giá độc lập hoàn toàn.
- **Không so trực tiếp với số trong notebook.** Notebook train cả những nhãn mà vào ngày chấm điểm thực tế chưa biết, nên số của notebook cao hơn.
- Model chưa được nối vào `ml.run`, API hay model đang chạy.

## Train và lưu model

`experiments/survival_model.py` train bản "+ survival" trên mọi khoản vay tính đến ngày chốt dữ liệu 24/10/2026, rồi lưu vào `reports/survival_model/` (git bỏ qua thư mục này):

- 434,369 khoản vay, 30,293 ca vỡ nợ. Trong đó 124,347 khoản chưa có nhãn 12 tháng, gồm 5,201 ca đã vỡ nợ mà pipeline hiện tại không dùng được.
- `survival_credit_risk.joblib` gồm 2 model XGBoost, bộ hiệu chỉnh PD và các ngưỡng. `report.json` ghi số liệu.
- Hiệu chỉnh và ngưỡng dùng điểm của 9 tháng 02–10/2025, mỗi tháng được chấm bằng model chưa thấy tháng đó.

Để kiểm tra bước hiệu chỉnh và ngưỡng, script chọn chúng trên 02–06/2025 rồi đo trên 07–10/2025 (59,859 khoản vay, 4,971 ca vỡ nợ):

| | PD trung bình (thực tế 8.3%) | Brier |
|---|---:|---:|
| Chưa hiệu chỉnh | 7.2% | 0.0723 |
| Đã hiệu chỉnh | 9.3% | 0.0727 |

| Ngưỡng | Giá trị | Hồ sơ phải xem | Recall | Precision | Chi phí 5 × FN + FP |
|---|---:|---:|---:|---:|---:|
| Duyệt hết | - | 0% | 0% | - | 24,855 |
| Chi phí thấp nhất (`cost_threshold`) | 0.160 | 15.9% | 38.4% | 20.1% | 22,887 |
| Recall 60% (`threshold`) | 0.093 | 37.5% | 65.3% | 14.5% | 27,836 |

Hiệu chỉnh chưa giúp trong lần kiểm tra này: độ lệch PD đổi theo thời gian, nên mức sửa học từ 02–06/2025 quá tay ở 07–10/2025. Ngưỡng chi phí vẫn giảm 7.9% chi phí so với duyệt hết. Bản lưu dùng bộ hiệu chỉnh của cả 9 tháng, và chưa có dữ liệu sau đó để kiểm tra nó.

```powershell
python -X utf8 -m experiments.survival_model
```

```python
import joblib
from experiments.survival_model import predict_pd

bundle = joblib.load("reports/survival_model/survival_credit_risk.joblib")
pd12 = predict_pd(bundle, loans)  # DataFrame có 7 cột đầu vào trong bundle["features"]
can_xem_lai = pd12 >= bundle["cost_threshold"]
```

## Tái lập kết quả

Cài `requirements-ml.txt`, đặt workbook Investor ở đường dẫn mặc định (hoặc truyền `--workbook`), rồi chạy từ thư mục gốc repo:

```powershell
python -X utf8 -m experiments.survival_xgboost
python -m unittest tests.test_survival_experiment
```

Workbook đã dùng có 843,755 dòng, SHA-256 bắt đầu bằng `463277de`.
