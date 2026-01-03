from sklearn.model_selection import train_test_split
import pandas as pd
from sentence_transformers import InputExample

def load_triplet_dataset_from_csv(file_path):
    """
    Đọc file dữ liệu .csv và chuyển thành danh sách các InputExample.
    File CSV cần có 3 cột với header là: 'anchor', 'positive', 'negative'.
    """
    # Đọc file CSV bằng pandas
    df = pd.read_csv(file_path,  on_bad_lines='skip')

    # Kiểm tra xem các cột cần thiết có tồn tại không
    required_columns = ['anchor', 'positive', 'negative']
    if not all(col in df.columns for col in required_columns):
        raise ValueError(f"File CSV phải chứa các cột: {required_columns}")

    examples = []
    # Lặp qua từng dòng của DataFrame
    for index, row in df.iterrows():
        anchor = str(row['anchor'])
        positive = str(row['positive'])
        negative = str(row['negative'])
        examples.append(InputExample(texts=[anchor, positive, negative]))

    return examples
train_examples = load_triplet_dataset_from_csv('data.csv')

# Chia dữ liệu: 90% cho training, 10% cho validation
# random_state đảm bảo kết quả chia luôn giống nhau mỗi lần chạy
training_set, validation_set = train_test_split(train_examples, test_size=0.1, random_state=42)
print(f"Tổng số mẫu: {len(train_examples)}")
print(f"Số mẫu training: {len(training_set)}")
print(f"Số mẫu validation: {len(validation_set)}")

validation_data = []

for valid in validation_set:
    # print(valid.texts)
    validation_data.append(valid.texts)
df = pd.DataFrame(training_set)

df_qa = pd.DataFrame(validation_data)
df.to_csv("train_data.csv", index=False, encoding='utf-8-sig')
# print(validation_set[0].texts)
df_qa.to_csv("validation_data_new.csv", index=False, encoding='utf-8-sig')