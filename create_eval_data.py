import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Tải toàn bộ dữ liệu đã sinh ra
# Giả sử file này chứa cả cặp positive (label=1) và negative (label=0)
try:
    full_df = pd.read_csv('generated_train_data.csv')
except FileNotFoundError:
    print("File dữ liệu không tồn tại. Vui lòng tạo file trước.")
    # Tạo dữ liệu mẫu
    data = []
    for i in range(100):
        data.append({'query': f'query_{i}', 'passage': f'positive_passage_{i}', 'label': 1})
        data.append({'query': f'query_{i}', 'passage': f'negative_passage_{i}', 'label': 0})
    full_df = pd.DataFrame(data)

print(f"Tổng số mẫu dữ liệu: {len(full_df)}")

# 2. Chia dữ liệu thành 2 phần: train (90%) và eval (10%)
# `test_size=0.1` nghĩa là tập eval chiếm 10%
# `stratify=full_df['label']` là một kỹ thuật CỰC KỲ QUAN TRỌNG.
# Nó đảm bảo tỷ lệ label 1 và 0 trong tập train và eval là như nhau.
# Điều này giúp việc đánh giá trở nên đáng tin cậy hơn.
train_df, eval_df = train_test_split(
    full_df,
    test_size=0.1,
    random_state=42, # Đảm bảo kết quả chia luôn giống nhau mỗi lần chạy
    stratify=full_df['label']
)

print(f"Số mẫu trong tập huấn luyện (train): {len(train_df)}")
print(f"Số mẫu trong tập đánh giá (eval): {len(eval_df)}")

# 3. Lưu ra 2 file riêng biệt
train_df.to_csv('train_set.csv', index=False)
eval_df.to_csv('eval_set.csv', index=False)

print("\nĐã tạo thành công file 'train_set.csv' và 'eval_set.csv'")