import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras 
from tf_keras.models import load_model
from tf_keras.layers import Dense, Dropout, GlobalAveragePooling1D
from transformers import BertTokenizer, TFBertModel
import os
import warnings

warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

print("--- Batch Predict (Phiên bản BERT + MLP) ---")

# --- 1. Cấu hình (Configuration) ---
MODEL_FILE = "bert_xss_model.keras"      
TOKENIZER_NAME = "bert-base-uncased"   
INPUT_FILE = "input_data.txt"         
OUTPUT_FILE = "prediction_results_BERT.csv" 

MAX_LEN = 200 
PREDICTION_THRESHOLD = 0.4

# --- 2. Tải Mô hình và Tokenizer ---

@tf_keras.utils.register_keras_serializable(package="BertClassifier")
class BertClassifier(tf_keras.Model):
    def __init__(self, bert_model_name, **kwargs):
        super(BertClassifier, self).__init__(**kwargs)
    
        self.bert = TFBertModel.from_pretrained(bert_model_name, from_pt=True) 
        self.bert.trainable = False
        self.pool = GlobalAveragePooling1D()
        self.dropout1 = Dropout(0.3)
        self.dense1 = Dense(64, activation='relu')
        self.dropout2 = Dropout(0.2)
        self.output_layer = Dense(1, activation='sigmoid')

    def call(self, inputs):
   
        input_ids = tf.cast(inputs['input_ids'], tf.int32)
        attention_mask = tf.cast(inputs['attention_mask'], tf.int32)

        bert_outputs = self.bert(
            input_ids=input_ids, # Sử dụng biến đã ép kiểu
            attention_mask=attention_mask # Sử dụng biến đã ép kiểu
        )
        sequence_output = bert_outputs[0]
        pooled_output = self.pool(sequence_output)
        x = self.dropout1(pooled_output)
        x = self.dense1(x)
        x = self.dropout2(x)
        return self.output_layer(x)

print(f"Đang tải mô hình từ '{MODEL_FILE}'...")
try:
    # Tải mô hình bằng cách chỉ định 'custom_objects'
    model = load_model(MODEL_FILE, custom_objects={"BertClassifier": BertClassifier})
    
    print(f"Đang tải BERT tokenizer '{TOKENIZER_NAME}'...")
    tokenizer = BertTokenizer.from_pretrained(TOKENIZER_NAME)
except Exception as e:
    print(f"LỖI khi tải mô hình hoặc tokenizer: {e}")
    exit()
print("Tải mô hình và tokenizer thành công.")


# --- 3. Đọc và Xử lý Tệp Đầu Vào (Input File) ---
print(f"Đang đọc dữ liệu đầu vào từ '{INPUT_FILE}'...")
if not os.path.exists(INPUT_FILE):
    print(f"LỖI: Không tìm thấy tệp '{INPUT_FILE}'.")
    print("Vui lòng tạo tệp này (chứa 11 mẫu 'lừa') và dán dữ liệu vào.")
    exit()

raw_texts = []
try:
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                raw_texts.append(line)
except UnicodeDecodeError:
    raw_texts = []
    with open(INPUT_FILE, 'r', encoding='latin-1') as f:
        for line in f:
            line = line.strip()
            if line:
                raw_texts.append(line)
except Exception as e:
    print(f"LỖI khi đọc tệp đầu vào: {e}")
    exit()

if not raw_texts:
    print("LỖI: Tệp đầu vào bị rỗng.")
    exit()
print(f"Đã đọc {len(raw_texts)} dòng.")

# --- 4. Tiền xử lý (Vectorize) Dữ liệu cho BERT ---
print("Đang tiền xử lý (vectorizing) dữ liệu cho BERT...")
bert_inputs = tokenizer.batch_encode_plus(
    raw_texts,
    add_special_tokens=True,
    max_length=MAX_LEN,
    padding='max_length',
    truncation=True,
    return_attention_mask=True,
    return_tensors='tf'
)

# Chuyển sang int32 (Rất quan trọng)
X_predict = {
    'input_ids': tf.cast(bert_inputs['input_ids'], tf.int32),
    'attention_mask': tf.cast(bert_inputs['attention_mask'], tf.int32)
}

# --- 5. Chạy Dự đoán (Batch Prediction) ---
print("Đang chạy dự đoán AI (Batch Prediction)...")
predictions = model.predict(X_predict, verbose=0)

# --- 6. Xử lý Kết quả và Xuất File ---
print("Đang xử lý kết quả và xuất ra tệp CSV...")
df_results = pd.DataFrame()
df_results['text_payload'] = raw_texts
df_results['prediction_score'] = predictions.flatten()
df_results['predicted_label'] = np.where(
    df_results['prediction_score'] > PREDICTION_THRESHOLD, 'XSS', 'Lành tính'
)
df_results = df_results.sort_values(by='prediction_score', ascending=False)
df_results.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
print(f"Đã lưu kết quả chi tiết thành công vào tệp: '{OUTPUT_FILE}'")

# --- 7. In Tổng kết ---
print("\n" + "="*30)
print("     TỔNG KẾT BÁO CÁO QUÉT (BERT)")
print("="*30)
label_counts = df_results['predicted_label'].value_counts()
total_xss = label_counts.get('XSS', 0)
total_benign = label_counts.get('Lành tính', 0)
total_scanned = len(df_results)

print(f"Tổng số dòng đã quét: {total_scanned}")
print(f"  > Số lượng XSS phát hiện: {total_xss}")
print(f"  > Số lượng Lành tính: {total_benign}")
print("="*30)
