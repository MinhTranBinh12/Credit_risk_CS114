# Credit Risk Prediction - CS114

Đồ án môn CS114 (Máy học): dự đoán rủi ro tín dụng trên bộ dữ liệu [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (`TARGET = 0` rủi ro thấp, `TARGET = 1` rủi ro cao).

## Thành viên và phân công mô hình

- Lê Văn Viễn (24520035): Logistic Regression
- Trần Bình Minh (24521086): Random Forest & Balanced Random Forest
- Bùi Quốc Cường (24520235): LightGBM

## Cấu trúc dự án

- `data/`: chứa các file CSV tải từ Kaggle (không push lên Git).
- `src/config.py`: đường dẫn và các hằng số dùng chung (`RANDOM_STATE=1`, `TEST_SIZE=0.25`).
- `src/data_loader.py`: đọc dữ liệu, tạo đặc trưng, ghép 5 bảng phụ, chọn 122 đặc trưng bằng Ridge và chia tập Train/Test.
- `src/metrics.py`: tính Balanced Accuracy, ROC-AUC, Confusion Matrix, top đặc trưng và lưu kết quả JSON.
- `results/`: lưu file JSON kết quả của các mô hình.
- `LeVanVien_logistic_regression.ipynb`: mô hình Logistic Regression (Lê Văn Viễn).
- `TranBinhMinh_random_forest.ipynb`: mô hình Random Forest & Balanced Random Forest (Trần Bình Minh).
- `BuiQuocCuong_lightgbm.ipynb`: mô hình LightGBM (Bùi Quốc Cường).
- `compare_models.py`: đọc thư mục `results/` và in bảng so sánh các mô hình.

## Cài đặt và chạy

1. Cài các thư viện cần thiết:

```bash
pip install -r requirements.txt
```

2. Tải dữ liệu từ Kaggle Home Credit Default Risk và đặt 6 file CSV vào thư mục `data/`:
   - `application_train.csv`
   - `bureau.csv`
   - `previous_application.csv`
   - `installments_payments.csv`
   - `POS_CASH_balance.csv`
   - `credit_card_balance.csv`

3. Chạy các file `.ipynb` để huấn luyện mô hình và xuất kết quả vào `results/`, sau đó tổng hợp so sánh bằng:

```bash
python compare_models.py
```

## Tóm tắt pipeline dùng chung

Mọi mô hình trong nhóm đều gọi `get_train_test_data()` từ `src/data_loader.py` để đánh giá trên cùng một tập train/test:

- Xử lý ngoại lai `DAYS_EMPLOYED == 365243`, tạo các tỷ lệ tài chính và nhóm đặc trưng `EXT_SOURCE`.
- Ghép đặc trưng tổng hợp từ 5 bảng lịch sử tín dụng phụ.
- Chia Train/Test phân tầng 75/25 (`stratify=y`, `random_state=1`).
- Tính `neighbors_target_mean_500` trên tập Train, điền giá trị thiếu bằng median, chuẩn hóa `StandardScaler` và lọc còn 122 đặc trưng bằng Ridge Regression.
- Đánh giá bằng `evaluate_and_save()` với Balanced Accuracy, ROC-AUC, Recall/Precision/F1 lớp `high_risk` và Confusion Matrix.
