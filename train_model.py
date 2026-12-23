import numpy as np
import pandas as pd
import tensorflow as tf
# ===>>> SỬA LỖI: Import các thành phần từ tf_keras, KHÔNG PHẢI tensorflow.keras <<<===
import tf_keras # Gói tương thích Keras 2
from tf_keras.layers import Dense, Dropout, GlobalAveragePooling1D
from tf_keras.optimizers import Adam
# =================================================================================
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from transformers import BertTokenizer, TFBertModel
import os
import warnings

# Tắt các cảnh báo không cần thiết
warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

# --- 1. Cấu hình (Configuration) ---
DATASET_FILE = "dataset.csv"
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 200
MODEL_SAVE_PATH = "bert_xss_model.keras"

# --- 2. Tải và Chuẩn bị Dữ liệu ---
print(f"Đang tải tệp dữ liệu '{DATASET_FILE}'...")
try:
    df = pd.read_csv(DATASET_FILE)
except FileNotFoundError:
    print(f"LỖI: Không tìm thấy tệp '{DATASET_FILE}'.")
    print("Vui lòng chạy tệp 'prepare_dataset.py' trước.")
    exit()

df = df.dropna(subset=['text'])
df['text'] = df['text'].astype(str)
print(f"Tải thành công! Tổng số mẫu: {len(df)}")
print("Phân tích dữ liệu:")
print(df['label'].value_counts())

X_data = df['text'].values
y_data = df['label'].values

# --- 3. Băm (Tokenization) cho BERT ---
print(f"Đang tải Tokenizer cho mô hình '{MODEL_NAME}'...")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

print("Đang băm (tokenize) dữ liệu cho BERT...")
bert_inputs = tokenizer.batch_encode_plus(
    X_data.tolist(),
    add_special_tokens=True,
    max_length=MAX_LEN,
    padding='max_length',
    truncation=True,
    return_attention_mask=True,
    return_tensors='tf'
)

input_ids = bert_inputs['input_ids']
attention_mask = bert_inputs['attention_mask']

print("Đang chuyển đổi Tensors sang NumPy arrays (để tương thích với sklearn)...")
input_ids_np = input_ids.numpy()
attention_mask_np = attention_mask.numpy()

# --- 4. Phân chia dữ liệu (Train/Validation/Test) ---
print("Đang phân chia dữ liệu...")
(train_ids, test_ids, 
 train_mask, test_mask, 
 y_train, y_test) = train_test_split(input_ids_np, attention_mask_np, y_data, 
                                    test_size=0.2, random_state=42, stratify=y_data)
(train_ids, val_ids, 
 train_mask, val_mask, 
 y_train, y_val) = train_test_split(train_ids, train_mask, y_train, 
                                  test_size=0.125, random_state=42, stratify=y_train)

# ===>>> SỬA LỖI DTYPE: Ép kiểu tất cả đầu vào thành int32 <<<===
print("Đang ép kiểu (cast) dữ liệu đầu vào sang int32...")
train_ids = train_ids.astype('int32')
val_ids = val_ids.astype('int32')
test_ids = test_ids.astype('int32')
train_mask = train_mask.astype('int32')
val_mask = val_mask.astype('int32')
test_mask = test_mask.astype('int32')
# ============================================================

print(f"Số mẫu Train: {len(train_ids)}")
print(f"Số mẫu Validation: {len(val_ids)}")
print(f"Số mẫu Test: {len(test_ids)}")

# --- 5. Xử lý Mất Cân Bằng ---
print("Đang tính toán trọng số Class (Class Weights)...")
class_weights = class_weight.compute_class_weight(
    'balanced',
    classes=np.unique(y_train),
    y=y_train
)
model_class_weights = {0: class_weights[0], 1: class_weights[1]}
print(f"Trọng số - Lành tính (0): {model_class_weights[0]:.2f}, XSS (1): {model_class_weights[1]:.2f}")


# --- 6. Xây dựng Mô hình (BERT + MLP) bằng Kỹ thuật Subclassing ---
print(f"Đang xây dựng mô hình '{MODEL_NAME} + MLP' (Sử dụng Subclassing)...")

class BertClassifier(tf_keras.Model):
    def __init__(self, bert_model_name):
        super(BertClassifier, self).__init__()
        
        print("  Đang tải mô hình BERT (small LLM)...")
        self.bert = TFBertModel.from_pretrained(bert_model_name, from_pt=True)
        self.bert.trainable = False
        
        # 2. Các lớp "MLP"
        self.pool = GlobalAveragePooling1D()
        self.dropout1 = Dropout(0.3)
        self.dense1 = Dense(64, activation='relu')
        self.dropout2 = Dropout(0.2)
        self.output_layer = Dense(1, activation='sigmoid')

    def call(self, inputs):
        bert_outputs = self.bert(
            input_ids=inputs['input_ids'], 
            attention_mask=inputs['attention_mask']
        )
        sequence_output = bert_outputs[0]
        pooled_output = self.pool(sequence_output)
        x = self.dropout1(pooled_output)
        x = self.dense1(x)
        x = self.dropout2(x)
        return self.output_layer(x)

# Khởi tạo mô hình
model = BertClassifier(MODEL_NAME)

# Biên dịch mô hình (Compile)
model.compile(optimizer=Adam(learning_rate=1e-4),
              loss='binary_crossentropy',
              metrics=['accuracy', 
                       tf_keras.metrics.Precision(name='precision'),
                       tf_keras.metrics.Recall(name='recall')])

# --- 7. Huấn luyện Mô hình (Fine-Tuning) ---
print("\nBắt đầu huấn luyện (Tinh chỉnh)...")
EPOCHS = 5
BATCH_SIZE = 64 

# Chuẩn bị dữ liệu đầu vào (phải là int32)
X_train = {'input_ids': train_ids, 'attention_mask': train_mask}
X_val = {'input_ids': val_ids, 'attention_mask': val_mask}
X_test = {'input_ids': test_ids, 'attention_mask': test_mask}

# ===>>> SỬA LỖI BUILD: Build mô hình bằng cách gọi nó với dữ liệu thật <<<===
print("Đang build mô hình với dữ liệu mẫu...")
# Lấy một lô (batch) nhỏ (ví dụ 2 mẫu) từ X_train để "mồi"
# Đảm bảo dữ liệu mồi này cũng là int32
sample_batch = {
    'input_ids': X_train['input_ids'][:2], 
    'attention_mask': X_train['attention_mask'][:2]
}
model(sample_batch) # Gọi mô hình 1 lần để "build" nó
model.summary() # Bây giờ model.summary() sẽ hoạt động
# =========================================================================

history = model.fit(X_train, y_train,
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    validation_data=(X_val, y_val),
                    class_weight=model_class_weights
                   )

# --- 8. Đánh giá trên tập Test ---
print("\n--- ĐÁNH GIÁ CUỐI CÙNG TRÊN TẬP TEST (Mô hình BERT + MLP) ---")
results = model.evaluate(X_test, y_test)

print(f"\nLoss: {results[0]:.4f}")
print(f"Accuracy: {results[1]:.4f}")
print(f"**Precision (Độ chính xác): {results[2]:.4f}**")
print(f"**Recall (Độ phủ): {results[3]:.4f}**")

# --- 9. Lưu mô hình ---
model.save(MODEL_SAVE_PATH)
print(f"\nĐã lưu mô hình đã huấn luyện vào tệp '{MODEL_SAVE_PATH}'")
print("LƯU Ý: Tệp 'tokenizer.pickle' cũ không còn dùng được cho mô hình này.")
print("Chúng ta sẽ phải cập nhật 'batch_predict.py' để sử dụng BERT Tokenizer.")