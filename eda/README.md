# Phân tích khám phá dữ liệu (EDA): khoản vay Bondora

Dữ liệu là file khoản vay công khai của [goandgrow.eu](https://goandgrow.eu/en/public-statistics/) (843.755 khoản vay, 2009 đến 09/2026).

| File | Nội dung |
|---|---|
| [`EDA_Bondora.ipynb`](EDA_Bondora.ipynb) | Tìm hiểu dữ liệu trước khi train (tiếng Việt) |
| [`Credit_Risk_Assessment.ipynb`](Credit_Risk_Assessment.ipynb) | 12 bước làm sạch, train, chọn ngưỡng và đánh giá; code trong `ml/` đi theo notebook này |
| `investor_results/` | Kết quả xuất ra từ `Credit_Risk_Assessment.ipynb` |

`EDA_Bondora.ipynb` gồm 9 mục:

1. Nhãn: mất cân bằng, và khoản vay mới chưa có kết quả
2. Cột nào biết được lúc cho vay (tránh lộ đáp án)
3. Chất lượng dữ liệu
4. Ai hay vỡ nợ: các cột số
5. Quốc gia và rating
6. Dữ liệu thay đổi theo thời gian
7. Vỡ nợ xảy ra lúc nào
8. Các khoản vay không độc lập với nhau (một người vay nhiều lần)
9. Tổng kết: phát hiện, ảnh hưởng đến model, tình trạng

## Cách chạy

1. `pip install -r requirements-dev.txt`
2. Đặt workbook vào `data/loan_dataset_investor.xlsx`. `data/` đã được git-ignore: không commit dữ liệu.
3. Mở notebook và chọn **Run All**, hoặc chạy `make eda`. Mất khoảng 1 phút.

Notebook chỉ hiện số tổng hợp, không in dòng dữ liệu của từng khách. Các nhận xét được viết theo workbook ở trên, nên cần xem lại nếu đổi sang file mới hơn.
