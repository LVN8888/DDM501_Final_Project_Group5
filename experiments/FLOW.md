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

> Bản survival của Tuấn, so sau đó ở phần 11, tốt hơn bản ghép này.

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
| Logistic 50% + XGBoost survival 25% + CatBoost survival 25% | 0.2016 | 0.2074 |
| Ba model trên, chia đều | 0.2013 | 0.2075 |
| Logistic + CatBoost survival | 0.2010 | 0.2087 |
| Bản ghép + lịch sử vay của cùng một người | 0.2009 | 0.2051 |
| XGBoost survival, ưu tiên dữ liệu mới | 0.1959 | 0.1979 |
| Logistic phi tuyến + survival | 0.1912 | 0.2103 |
| Logistic + quốc gia × rating | 0.1748 | 0.1828 |
| Logistic phi tuyến | 0.1746 | 0.1862 |

Không cách nào hơn rõ bản ghép ở giai đoạn chọn. Vài cách cao hơn ở 07–10/2025, nhưng chọn theo cột đó là nhìn trước đáp án. Cách dùng riêng cho nước mới nhích 0.0005 ở giai đoạn chọn rồi giảm ở giai đoạn kiểm tra, nên không dùng.

**Ghép ba model:** tỷ lệ 50/25/25 cao nhất trong 16 tỷ lệ ở giai đoạn chọn, nhưng chỉ hơn bản ghép hiện tại 0.0002 (KTC 95%: -0.001 đến +0.001). Ở 07–10/2025 nó hơn 0.003 (+0.001 đến +0.005). Vì chưa hơn rõ ở giai đoạn chọn nên giữ bản ghép hai model. Nếu có đáp án của khoản vay từ 11/2025, nên so lại đúng tỷ lệ 50/25/25 này.

Các số có CatBoost đến từ `survival_catboost.py`. Các số khác ở phần 6 và 7 được tính bằng script tạm, chưa có trong repo.

## 8. Forecasting: dự báo tỷ lệ vỡ nợ tháng tới

**Vì sao thử:** model trả lời "ai rủi ro hơn ai", còn dự báo chuỗi thời gian trả lời "tháng tới bao nhiêu % sẽ vỡ nợ". Bản ghép đoán trung bình 6.8% ở 02–06/2025, trong khi thực tế là 7.6%, nên dự báo có thể kéo xác suất về đúng mức.

**Cách làm:** mỗi tháng chỉ dùng các tháng cho vay đã đủ 12 tháng, nên phải dự báo trước 13 tháng. So ARIMA, san bằng mũ và trung bình trượt, rồi dịch PD của bản ghép theo dự báo. Dịch chung không đổi thứ hạng hồ sơ. Dịch riêng từng nước thì có.

| Cách | AP 02–06 | Sai số PD 02–06 | AP 07–10 | Sai số PD 07–10 |
|---|---:|---:|---:|---:|
| Bản ghép, không chỉnh | 0.2014 | 1.03 | 0.2042 | **0.36** |
| Dự báo chung, ARIMA(0,1,1) | 0.2014 | 0.73 | 0.2042 | 0.95 |
| Dự báo từng nước, trung bình 3 tháng | 0.1985 | 0.82 | 0.2052 | 0.73 |
| *Biết trước tỷ lệ thật, chung* | *0.2014* | *0* | *0.2042* | *0* |
| *Biết trước tỷ lệ thật, từng nước* | *0.2136* | *0* | *0.2168* | *0* |

Sai số PD là chênh lệch trung bình giữa PD trung bình và tỷ lệ vỡ nợ thật mỗi tháng, tính bằng điểm phần trăm. ARIMA(0,1,1) được chọn vì sai số thấp nhất trên 02/2024–06/2025, ngang với cách lấy luôn tháng gần nhất (cùng 2.27).

**Kết luận: không dùng.**

- Dự báo chung giúp ở giai đoạn chọn nhưng làm sai số PD tăng gần gấp ba ở giai đoạn kiểm tra.
- Dự báo phải nhìn trước 13 tháng trong khi khách hàng thay đổi nhanh, nên luôn đi sau thực tế.
- Nếu biết trước tỷ lệ thật của từng nước, AP tăng khoảng 0.012. Đây là giới hạn trên, không đạt được trong thực tế, vì nước cần dự báo nhất (nước mới như Đan Mạch) lại chưa có lịch sử.

## 9. Mốc 12 tháng có đủ không?

**Vì sao thử:** nhiều khoản vay vỡ nợ sau năm đầu. Với khoản vay quý 3/2024, tỷ lệ vỡ nợ là 8.7% trong 12 tháng và khoảng 17% trong 24 tháng. Có thể model nên học thẳng mốc dài hơn.

**Cách làm:** tự tính nhãn 18 và 24 tháng từ `months_in_default`, rồi chấm mọi model trên nhãn dài đó. Mỗi mốc dùng 6 tháng cho vay gần nhất đã đủ tuổi.

| Model | AP mốc 18 tháng (10/2024–03/2025) | AP mốc 24 tháng (04–09/2024) |
|---|---:|---:|
| **Survival học mốc 12 tháng** | **0.2412** | **0.2482** |
| Survival học thẳng mốc dài | 0.2292 | 0.2263 |
| Không survival, học thẳng mốc dài | 0.1781 | 0.2224 |

**Kết luận: giữ mốc 12 tháng.** Model 12 tháng xếp hạng tốt hơn ở cả 12 tháng được chấm, kể cả khi đáp án là vỡ nợ trong 18 hay 24 tháng. Lý do có thể là mốc dài phải học từ khoản vay cũ hơn, khi chưa có rating và khách hàng đã khác.

- Xác suất model đưa ra chỉ đúng cho 12 tháng. Rủi ro cả đời khoản vay cao hơn nhiều.
- Phép thử dùng XGBoost survival, không phải bản ghép, vì Logistic của nhóm chưa có dữ liệu đủ 12 tháng ở phần lớn các tháng này.
- Với các khoản vay được chấm, 0.4–0.9% vỡ nợ sau 12 tháng mà không có ngày. Chúng được tính là không vỡ nợ ở mốc dài. Khi chấm, tính ngược lại cũng không đổi kết luận (script tạm, chưa có trong repo).

## 10. Xếp hạng theo số tiền có thể mất

**Vì sao thử:** AP coi khoản vay 500 € và 5.000 € vỡ nợ là như nhau, còn người cho vay thì mất số tiền rất khác nhau.

**Cách làm:** số tiền mất là phần gốc chưa trả của khoản vay vỡ nợ trong 12 tháng. Giữ nguyên PD của bản ghép, chỉ đổi cách xếp hạng. Cách xếp hạng được chọn trên 02–06/2025 theo số tiền mất bắt được khi xem 30% hồ sơ. Bảng dưới là kết quả ở 07–10/2025, giai đoạn 02–06/2025 cho cùng kết luận.

| Xếp hạng theo | Xem 30% hồ sơ: tiền mất bắt được | Xem 30% hồ sơ: số ca vỡ nợ bắt được | Chặn 30% tiền cho vay: tiền mất tránh được |
|---|---:|---:|---:|
| PD (hiện tại) | 69.0% | **57.5%** | **52.0%** |
| **PD × số tiền** | **85.8%** | 49.0% | 36.6% |
| PD × số tiền × tỷ lệ mất | 85.8% | 49.0% | 36.5% |
| Chỉ số tiền vay | 80.1% | 35.7% | 27.0% |

**Kết luận: dùng mỗi cách cho một việc.**

- **Chọn hồ sơ để người duyệt xem:** dùng PD × số tiền. Cùng số hồ sơ, nó bắt thêm 17 điểm phần trăm tiền mất (KTC 95%: +14 đến +19).
- **Từ chối khoản vay:** giữ PD. PD × số tiền chặn chủ yếu khoản vay lớn. Nếu chặn cùng số tiền cho vay, nó tránh được ít hơn 15 điểm (KTC 95%: -18 đến -12).
- Phần lớn mức tăng đến từ số tiền vay: chỉ xếp theo số tiền đã bắt được 80%. PD thêm khoảng 6 điểm.
- Tỷ lệ mất theo kỳ hạn không giúp thêm, nên bỏ.

**Lưu ý:** tiền mất tính đến ngày chốt dữ liệu, nên có thể giảm nếu khách trả tiếp. Tiền thu từ bán nợ không có trong dữ liệu. Tổng tiền mất dự kiến thấp hơn thực tế (7.5 so với 9.8 triệu € ở 07–10/2025), nên chỉ dùng để xếp hạng, không dùng để trích lập dự phòng.

## 11. So với bản survival của Tuấn

Tuấn làm survival theo cách khác (nhánh `tuanth1/survival-challenger`, commit `f8a85fc`): hồi quy logistic theo từng tháng tuổi của khoản vay, với hai cách kết thúc là vỡ nợ hoặc trả hết nợ sớm.

**Cách so:** mọi model chấm cùng khoản vay và chỉ dùng thông tin biết được lúc chấm. Cột cuối là tập holdout của Tuấn (24/06–23/10/2025), train một lần tính đến 24/06/2025, AP tính trên cả tập. Trên tập này, bản của Tuấn cho đúng 0.2166 như Tuấn công bố.

| Model | AP 02–06/2025 | AP 07–10/2025 | AP holdout của Tuấn |
|---|---:|---:|---:|
| XGBoost survival | 0.1957 | 0.1983 | 0.1876 |
| Bản ghép ở phần 5 | 0.2014 | 0.2042 | 0.1985 |
| Logistic với feature mới của PR #35 | 0.1995 | 0.2096 | 0.2084 |
| Bản ghép, dùng Logistic của PR #35 | 0.2037 | 0.2081 | 0.2034 |
| **Bản của Tuấn** | **0.2094** | **0.2137** | **0.2166** |
| Trung bình XGBoost survival và bản của Tuấn | 0.2087 | 0.2097 | 0.2084 |

**Kết luận: bản của Tuấn tốt hơn bản ghép.** Nó hơn +0.003 đến +0.012 ở 02–06/2025 và +0.006 đến +0.014 ở 07–10/2025 (KTC 95%), thắng 7 trên 9 tháng. Ghép thêm XGBoost survival không giúp.

- **Chủ yếu nhờ Đan Mạch.** Trên holdout, 31% khoản vay Đan Mạch vỡ nợ. Bản của Tuấn đoán 28%, bản ghép đoán 13%. Không tính Đan Mạch, AP là 0.185 và 0.181; bản ghép dùng Logistic của PR #35 đạt 0.187.
- Bản của Tuấn còn tính việc trả nợ sớm và dùng feature mới. Chưa tách riêng đóng góp của từng phần.
- Bản của Tuấn tự điền ngày cho khoảng 10% ca vỡ nợ thiếu ngày. Khi chặn các ca này đến hết 12 tháng, AP là 0.2082, 0.2140 và 0.2163, nên lợi thế không đến từ việc biết trước kết quả.
- Hai cách làm khác nhau cùng cho thấy học từ khoản vay chưa đủ 12 tháng giúp model tốt hơn.

Chưa so chi phí theo ngưỡng duyệt. Các số ở phần này được tính bằng script tạm, chưa có trong repo.

## 12. Giới hạn

- Bản ghép và model đã lưu dùng feature của `main` trước PR #35. Sau khi gộp PR #35 phải train lại, nếu không các cột bị bỏ sẽ được điền bằng 0 và PD sai mà không báo lỗi.
- Mức tăng nhỏ. Dữ liệu chỉ có 7 cột đầu vào, không có lịch sử tín dụng.
- Bản ghép thua Logistic ở 07/2025 và hơn ở ba tháng còn lại.
- 07–10/2025 đã được xem nhiều lần, nên không còn là kiểm tra độc lập hoàn toàn.
- Model ghép có đường dẫn riêng `/survival/predict` trong API. Model chính của nhóm ở `/predict` không đổi. File model chưa được đưa lên server.
- Model đoán kém ở nước mới mở. Nên chuyển hồ sơ của nước đó sang người duyệt đến khi có đủ dữ liệu.
- Muốn tăng nhiều hơn thì cần thêm dữ liệu, như lịch sử tín dụng, nghề nghiệp và các khoản nợ khác.

## 13. Chạy lại

Đặt workbook vào `data/loan_dataset_investor.xlsx`, rồi chạy từ thư mục gốc repo:

```powershell
python -m pip install -r requirements-ml.txt statsmodels==0.15.0
python -X utf8 -m experiments.survival_xgboost    # XGBoost survival
python -X utf8 -m experiments.survival_benchmark  # Cox và dò tham số, chạy lâu
python -X utf8 -m experiments.survival_model      # ghép với Logistic và lưu model
python -X utf8 -m experiments.survival_forecast   # dự báo tỷ lệ vỡ nợ, khoảng 1 phút
python -X utf8 -m experiments.survival_horizon    # so mốc 12, 18 và 24 tháng, khoảng 3 phút
python -X utf8 -m experiments.survival_catboost   # ghép thêm CatBoost survival, khoảng 20 phút
python -X utf8 -m experiments.survival_expected_loss  # xếp hạng theo số tiền có thể mất, khoảng 2 phút
```

Deep Survival và Contrastive Learning nằm trong [deep_survival.ipynb](deep_survival.ipynb), nên chạy trên Google Colab. Model và bảng kết quả lưu vào `reports/`, thư mục này không lên git.
