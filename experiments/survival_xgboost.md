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

> **"Pipeline main" trong hai bảng dưới là XGBoost không survival**, chạy bằng pipeline của nhóm. Đó không phải model nhóm đang chọn. Model nhóm chọn là Logistic Regression, được so ở phần [Ghép với model của nhóm](#ghép-với-model-của-nhóm).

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

## So với Cox

`experiments/survival_benchmark.py` so với Cox trên cùng các khoản vay chưa đủ 12 tháng. C-index cho biết model có xếp đúng khoản vay vỡ nợ trước hay không. KTC 95% là mức chênh AP so với XGBoost survival, kiểm tra trên 07–10/2025:

| Model | AP | KTC 95% | ROC-AUC | C-index |
|---|---:|---:|---:|---:|
| XGBoost survival | 0.1983 | - | 0.7138 | 0.7070 |
| XGBoost với hàm mất mát Cox | 0.1949 | -0.007 đến +0.000 | 0.7101 | 0.7032 |
| XGBoost với hàm mất mát Cox, đã dò tham số | 0.1988 | -0.006 đến +0.006 | 0.7107 | 0.7039 |
| Cox tuyến tính | 0.1900 | -0.012 đến -0.005 | 0.6874 | 0.6810 |

Cox tuyến tính dùng bản chỉ train trên khoản vay có rating, vì bản này tốt hơn trên 02–06/2025. Khoảng 20% ca vỡ nợ không có ngày, nên Cox được gán ngẫu nhiên một tháng theo phân phối của các ca có ngày.

## Dò tham số XGBoost

Thử ngẫu nhiên 60 cấu hình cùng cấu hình hiện tại, chọn theo AP trung bình trên 02–06/2025. Cấu hình hiện tại đứng hạng 7/61. Cấu hình tốt nhất: 250 cây, độ sâu 2, learning rate 0.1, `min_child_weight` 200, `reg_lambda` 10, `colsample_bytree` 0.4, chỉ train trên khoản vay có rating. KTC 95% là mức chênh AP so với bản hiện tại cùng loại.

| Giai đoạn | Model | AP hiện tại | AP đã dò | KTC 95% | PD trung bình hiện tại / đã dò / thực tế |
|---|---|---:|---:|---:|---:|
| 02–06/2025 (chọn) | XGBoost survival | 0.1957 | 0.1988 | -0.001 đến +0.007 | 5.9% / 4.7% / 7.6% |
| | Ghép với Logistic | 0.2014 | 0.2027 | -0.001 đến +0.004 | 6.8% / 6.0% / 7.6% |
| 07–10/2025 (kiểm tra) | XGBoost survival | 0.1983 | 0.1991 | -0.006 đến +0.006 | 7.2% / 6.6% / 8.3% |
| | Ghép với Logistic | 0.2042 | 0.2039 | -0.005 đến +0.003 | 7.9% / 7.6% / 8.3% |

Giữ tham số cũ: ngay ở giai đoạn chọn, mức tăng đã nằm trong sai số và PD lệch xa thực tế hơn. Giai đoạn kiểm tra cũng không cho thấy cải thiện.

## Ghép với model của nhóm

Logistic được train như pipeline của nhóm: khoản vay từ 10/2023 đã đủ 12 tháng. Bản ghép lấy trung bình hai PD trên thang log-odds, với tỷ lệ 50/50 chọn trên 02–06/2025. KTC 95% là mức chênh AP so với Logistic.

| Giai đoạn | Model | AP | KTC 95% | ROC-AUC | Hồ sơ cần xem để bắt 60% vỡ nợ | PD trung bình / thực tế |
|---|---|---:|---:|---:|---:|---:|
| 02–06/2025 (chọn) | Logistic của nhóm | 0.1937 | - | 0.7135 | 32.2% | 7.9% / 7.6% |
| | XGBoost survival | 0.1957 | -0.003 đến +0.008 | 0.7282 | 30.2% | 5.9% / 7.6% |
| | **Ghép** | **0.2014** | +0.004 đến +0.012 | 0.7282 | 30.1% | 6.8% / 7.6% |
| 07–10/2025 (kiểm tra) | Logistic của nhóm | 0.1987 | - | 0.6942 | 34.5% | 9.0% / 8.3% |
| | XGBoost survival | 0.1983 | -0.006 đến +0.005 | 0.7138 | 31.8% | 7.2% / 8.3% |
| | **Ghép** | **0.2042** | +0.002 đến +0.009 | 0.7094 | 32.4% | 7.9% / 8.3% |

- XGBoost survival một mình **không** hơn Logistic về AP. Hai model sai ở những chỗ khác nhau, nên bản ghép hơn Logistic ở cả hai giai đoạn.
- Bản ghép thua Logistic ở 07/2025 (0.190 so với 0.201) và hơn ở ba tháng còn lại.
- Logistic train thêm cả khoản vay trước 10/2023 đạt AP 0.2056 ở 07–10/2025, cao hơn bản ghép, nhưng chỉ ngang bằng ở 02–06/2025 (0.1936). Không chọn theo con số này vì nó đến từ giai đoạn kiểm tra.

## Contrastive Learning

Mục 8 của `experiments/deep_survival.ipynb` pretrain mạng nơ-ron bằng SCARF (không cần nhãn) rồi mới học survival. Cách pretrain được chọn trên 02–06/2025. Mỗi model chạy 5 seed ở 07–10/2025, KTC 95% so với Deep Survival:

| Model | AP 02–06/2025 | AP 07–10/2025 | KTC 95% | ROC-AUC |
|---|---:|---:|---:|---:|
| Deep Survival | 0.1913 | 0.1927 | - | 0.7048 |
| Contrastive + Deep Survival | 0.1922 | 0.1926 | -0.001 đến +0.001 | 0.7066 |
| XGBoost survival | 0.1957 | 0.1983 | +0.001 đến +0.011 | 0.7138 |

Contrastive không cải thiện AP, và cả hai mạng đều dưới XGBoost survival. Không đưa vào model lưu.

## Train và lưu model

`experiments/survival_model.py` chọn tỷ lệ ghép, train cả hai model trên mọi khoản vay tính đến ngày chốt dữ liệu 24/10/2026, rồi lưu vào `reports/survival_model/` (git bỏ qua thư mục này):

- XGBoost survival học từ 434,369 khoản vay, 30,293 ca vỡ nợ. Trong đó 124,347 khoản chưa có nhãn 12 tháng, gồm 5,201 ca đã vỡ nợ.
- `survival_credit_risk.joblib` gồm hai model, tỷ lệ ghép và các ngưỡng. `report.json` ghi số liệu.

Ngưỡng chọn trên 02–06/2025, đo trên 07–10/2025 (59,859 khoản vay, 4,971 ca vỡ nợ):

| Ngưỡng | Giá trị | Hồ sơ phải xem | Recall | Precision | Chi phí 5 × FN + FP |
|---|---:|---:|---:|---:|---:|
| Duyệt hết | - | 0% | 0% | - | 24,855 |
| Chi phí thấp nhất (`cost_threshold`) | 0.140 | 14.4% | 37.0% | 21.3% | 22,470 |
| Recall 60% (`threshold`) | 0.083 | 38.5% | 65.3% | 14.1% | 28,399 |

Bản lưu chọn lại ngưỡng trên cả 9 tháng, nên `cost_threshold` của nó là 0.16. Bước hiệu chỉnh PD đã bị bỏ: học từ 02–06/2025, nó đẩy PD trung bình ở 07–10/2025 từ 7.9% lên 9.1%, trong khi thực tế là 8.3%.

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

So với Cox và dò tham số XGBoost (cần thêm `statsmodels`, chạy lâu):

```powershell
python -m pip install statsmodels==0.15.0
python -X utf8 -m experiments.survival_benchmark
```

Workbook đã dùng có 843,755 dòng, SHA-256 bắt đầu bằng `463277de`.
