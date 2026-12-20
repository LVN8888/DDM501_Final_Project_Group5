# Flow thí nghiệm: từ dữ liệu đến model ghép

File này tóm tắt các bước đã làm và lý do. Số liệu chi tiết nằm trong [survival_xgboost.md](survival_xgboost.md).

**Bài toán:** dự đoán khoản vay Bondora có vỡ nợ trong 12 tháng đầu không. Dữ liệu công khai của [goandgrow.eu](https://goandgrow.eu/en/public-statistics/) có 843.755 khoản vay. Từ 2024 chỉ khoảng 8% khoản vay vỡ nợ, nên dữ liệu mất cân bằng.

```mermaid
flowchart TD
    A[EDA] --> B[Chọn hướng: survival thay cho sinh mẫu giả]
    B --> C[XGBoost survival]
    C --> D[So với Cox và dò tham số]
    C --> E[Deep Survival và Contrastive Learning]
    C --> F[Ghép với Logistic của nhóm]
    D --> G[Kiểm tra trên 07-10/2025]
    E --> G
    F --> G
    G --> H[Lưu model ghép]
```

## 1. EDA

Notebook: [EDA_Bondora.ipynb](../eda/EDA_Bondora.ipynb)

**Vì sao làm trước:** để biết cột nào được phép dùng và nhãn có đáng tin không. Sai ở đây thì mọi model phía sau đều sai.

- Chỉ 7 cột biết được lúc cho vay. Các cột có sau khi vay (dư nợ, số ngày trễ, trạng thái) bị loại vì làm lộ đáp án.
- Model của nhóm train từ 10/2023, vì trước đó thiếu rating.
- Vỡ nợ lộ ra muộn: sau 6 tháng mới thấy 19% số ca. Khoản vay mới chưa vỡ nợ là "chưa biết", không phải "tốt".

## 2. Chọn hướng: vì sao là survival?

Nhãn "vỡ nợ trong 12 tháng" phải chờ đủ 12 tháng mới có. Cách thường bỏ hết khoản vay của một năm gần nhất. Cũng không thể coi khoản vay 6 tháng chưa vỡ nợ là "tốt", vì lúc đó mới lộ 19% số ca.

Survival vẫn học từ khoản vay mới nhưng điều chỉnh theo tuổi của nó. Nhờ vậy có thêm ca vỡ nợ thật và dữ liệu gần hiện tại hơn.

Vì sao không chọn các hướng khác:

- **SMOTENC** tạo ca vỡ nợ giả bằng cách trộn các ca cũ, nên không thêm thông tin mới. Nhóm đã thử và không cải thiện.
- **One-Class** học khoản vay tốt trông thế nào rồi coi cái lạ là xấu. Ở đây người vỡ nợ không lạ, chỉ rủi ro cao hơn một chút.

## 3. Cách đánh giá

| Cách làm | Vì sao |
|---|---|
| Mỗi tháng được chấm bằng model chỉ biết thông tin có trước tháng đó | Chia ngẫu nhiên để model nhìn thấy tương lai, nên điểm cao giả |
| Chọn trên 02–06/2025, kiểm tra trên 07–10/2025 | Thử nhiều cách thì sẽ có cách thắng nhờ may |
| Thước đo chính là AP trung bình theo tháng, càng cao càng tốt | Chỉ 8% vỡ nợ, nên đoán "không ai vỡ nợ" đã đúng 92%. AP đo việc xếp đúng người rủi ro lên đầu |

## 4. Các thí nghiệm

| Model | AP 02–06/2025 | AP 07–10/2025 | Kết luận |
|---|---:|---:|---|
| XGBoost không survival | 0.1580 | 0.1826 | Mốc so sánh |
| Logistic (model của nhóm) | 0.1937 | 0.1987 | Mốc cần vượt |
| XGBoost survival | 0.1957 | 0.1983 | Hơn XGBoost thường, ngang Logistic |
| Cox tuyến tính | 0.1866 | 0.1900 | Kém hơn XGBoost survival |
| XGBoost Cox, đã dò tham số | 0.1988 | 0.1988 | Ngang XGBoost survival |
| XGBoost survival, đã dò tham số | 0.1988 | 0.1991 | Mức tăng nằm trong sai số, giữ tham số cũ |
| Deep Survival | 0.1913 | 0.1927 | Kém XGBoost survival |
| Contrastive + Deep Survival | 0.1922 | 0.1926 | Không giúp thêm |
| **Ghép Logistic + XGBoost survival** | **0.2014** | **0.2042** | **Được chọn** |

Vì sao làm từng thí nghiệm:

- **Cox** là phương pháp survival kinh điển, nên cần so để biết XGBoost survival có đáng dùng không.
- **Dò tham số** để chắc rằng kết quả không bị giới hạn bởi tham số. Cấu hình tốt nhất chỉ hơn trong mức sai số, nên đổi sang nó là chạy theo may rủi.
- **Deep Survival và Contrastive Learning** để so ML với DL. Cả hai kém XGBoost, có thể vì dữ liệu chỉ có 7 cột dạng bảng. Đây là suy luận, chưa có thí nghiệm chứng minh.
- **Ghép với Logistic** vì hai model sai ở những chỗ khác nhau. Phần 6 giải thích rõ hơn.

## 5. Kết quả

- Bản ghép lấy trung bình hai model theo tỷ lệ 50/50. So với Logistic, AP ở 07–10/2025 tăng +0.002 đến +0.009 (KTC 95%).
- Để bắt 60% số ca vỡ nợ cần xem 32.4% hồ sơ, thay vì 34.5% với Logistic.
- Nếu bỏ sót một ca vỡ nợ tốn gấp 5 lần báo nhầm, chi phí giảm 9.6% so với duyệt hết.

## 6. Đan Mạch: vì sao survival trông chỉ ngang Logistic?

Đan Mạch là nước mới, chỉ chiếm 1.1% khoản vay ở 02–06/2025 và 2.5% ở 07–10/2025, nhưng vỡ nợ rất nhiều. Ở giai đoạn đầu, tập train chưa có ca vỡ nợ nào của nước này.

| PD trung bình ở Đan Mạch | Logistic | XGBoost survival | Thực tế |
|---|---:|---:|---:|
| 02–06/2025 | 23.2% | 7.7% | 38.7% |
| 07–10/2025 | 21.8% | 25.3% | 31.0% |

Logistic đoán gần hơn ở giai đoạn đầu dù cũng chưa thấy nước này, nhiều khả năng vì nó suy ra rủi ro từ lãi suất và rating. Khi có thêm dữ liệu Đan Mạch, XGBoost survival tự sửa được.

Ở các nước còn lại, survival hơn Logistic ở **cả 9 tháng**, AP tăng khoảng 8–9%:

| AP không tính Đan Mạch | Logistic | XGBoost survival | Ghép | KTC 95%, survival so với Logistic |
|---|---:|---:|---:|---:|
| 02–06/2025 | 0.177 | 0.193 | 0.191 | +0.010 đến +0.022 |
| 07–10/2025 | 0.171 | 0.185 | 0.183 | +0.010 đến +0.020 |

- Survival tạo ra phần cải thiện ở các nước đã có dữ liệu. Logistic chủ yếu giúp bản ghép ở nước mới.
- Bản ghép vẫn được chọn vì model phải chấm mọi nước, kể cả nước mới.
- Đây là phân tích **sau khi đã xem kết quả**, nên phải trình bày cùng bảng chung ở phần 4.

## 7. Đã thử thêm để cải thiện

Vẫn chọn theo 02–06/2025. Bản ghép hiện tại đạt 0.2014 và 0.2042.

| Cách | AP 02–06/2025 | AP 07–10/2025 |
|---|---:|---:|
| Bản ghép, nước mới chấm bằng model không dùng cột quốc gia | 0.2019 | 0.2010 |
| Logistic + CatBoost survival | 0.2010 | 0.2092 |
| Bản ghép + lịch sử vay của cùng một người | 0.2009 | 0.2051 |
| XGBoost survival, ưu tiên dữ liệu mới | 0.1959 | 0.1979 |
| Logistic phi tuyến + survival | 0.1912 | 0.2103 |
| Logistic + quốc gia × rating | 0.1748 | 0.1828 |
| Logistic phi tuyến | 0.1746 | 0.1862 |

Không cách nào hơn rõ bản ghép ở giai đoạn chọn. Vài cách cao hơn ở 07–10/2025, nhưng chọn theo cột đó là nhìn trước đáp án. Cách dùng riêng cho nước mới nhích 0.0005 ở giai đoạn chọn rồi giảm ở giai đoạn kiểm tra, nên không dùng.

Các số ở phần 6 và 7 được tính bằng script tạm, chưa có trong repo.

## 8. Giới hạn

- Mức tăng nhỏ. Dữ liệu chỉ có 7 cột đầu vào, không có lịch sử tín dụng.
- Bản ghép thua Logistic ở 07/2025 và hơn ở ba tháng còn lại.
- 07–10/2025 đã được xem nhiều lần, nên không còn là kiểm tra độc lập hoàn toàn.
- Model ghép chưa được nối vào API.
- Model đoán kém ở nước mới mở. Nên chuyển hồ sơ của nước đó sang người duyệt đến khi có đủ dữ liệu.
- Chưa thử Forecasting. Muốn tăng nhiều hơn thì cần thêm dữ liệu, như lịch sử tín dụng, nghề nghiệp và các khoản nợ khác.

## 9. Chạy lại

Đặt workbook vào `data/loan_dataset_investor.xlsx`, rồi chạy từ thư mục gốc repo:

```powershell
python -m pip install -r requirements-ml.txt statsmodels==0.15.0
python -X utf8 -m experiments.survival_xgboost    # XGBoost survival
python -X utf8 -m experiments.survival_benchmark  # Cox và dò tham số, chạy lâu
python -X utf8 -m experiments.survival_model      # ghép với Logistic và lưu model
```

Deep Survival và Contrastive Learning nằm trong [deep_survival.ipynb](deep_survival.ipynb), nên chạy trên Google Colab. Model và bảng kết quả lưu vào `reports/`, thư mục này không lên git.
