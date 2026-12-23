import time
import sys
import tensorflow as tf
# ===>>> QUAN TRỌNG: Đảm bảo import tf_keras trước <<<===
import tf_keras
from tf_keras.models import load_model
# =======================================================
from transformers import BertTokenizer, TFBertModel
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

# --- CẤU HÌNH ---
MODEL_FILE = "bert_xss_model.keras"
TOKENIZER_NAME = "bert-base-uncased"
INPUT_DATA_FILE = "input_data.txt"
MAX_LEN = 200
THRESHOLD = 0.4

print("\n" + "="*60)
print("🎭 MÀN 1: KIỂM TRA HÀNG LOẠT (BATCH SCAN)")
print("="*60)
print("⚡ Đang khởi động hệ thống và nạp mô hình AI...")

# --- ĐỊNH NGHĨA CLASS (Y HỆT FILE TRAIN_MODEL.PY) ---
@tf_keras.utils.register_keras_serializable(package="BertClassifier")
class BertClassifier(tf_keras.Model):
    def __init__(self, bert_model_name, **kwargs):
        super(BertClassifier, self).__init__(**kwargs)
        self.bert = TFBertModel.from_pretrained(bert_model_name, from_pt=True)
        self.bert.trainable = False
        self.pool = tf_keras.layers.GlobalAveragePooling1D()
        self.dropout1 = tf_keras.layers.Dropout(0.3)
        self.dense1 = tf_keras.layers.Dense(64, activation='relu')
        self.dropout2 = tf_keras.layers.Dropout(0.2)
        self.output_layer = tf_keras.layers.Dense(1, activation='sigmoid')

    def call(self, inputs):
        input_ids = tf.cast(inputs['input_ids'], tf.int32)
        attention_mask = tf.cast(inputs['attention_mask'], tf.int32)
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = bert_outputs[0]
        pooled_output = self.pool(sequence_output)
        x = self.dropout1(pooled_output)
        x = self.dense1(x)
        x = self.dropout2(x)
        return self.output_layer(x)

# --- LOAD MODEL ---
try:
    # Thử load trực tiếp
    model = load_model(MODEL_FILE, custom_objects={"BertClassifier": BertClassifier})
    tokenizer = BertTokenizer.from_pretrained(TOKENIZER_NAME)
    print("✅ Hệ thống đã sẵn sàng!")
except Exception as e:
    print(f"❌ Lỗi nạp mô hình: {e}")
    print("⚠️ Gợi ý: Hãy thử chạy lại 'pip install tf-keras transformers' để đồng bộ phiên bản.")
    sys.exit()

# --- XỬ LÝ DỮ LIỆU ---
try:
    with open(INPUT_DATA_FILE, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    print(f"📂 Đã tìm thấy {len(lines)} mẫu trong '{INPUT_DATA_FILE}'.")
except:
    print(f"⚠️ Không tìm thấy file '{INPUT_DATA_FILE}'. Đang tạo mẫu...")
    lines = ["<script>alert(1)</script>", "Hello world", "<img src=x onerror=alert(1)>", "This is safe"]
    with open(INPUT_DATA_FILE, 'w', encoding='utf-8') as f:
        for l in lines: f.write(l + "\n")

print("🚀 Bắt đầu quét...\n")
time.sleep(1)

print(f"{'PAYLOAD (Cắt ngắn)':<50} | {'ĐIỂM':<8} | {'KẾT QUẢ'}")
print("-" * 80)

# --- DỰ ĐOÁN ---
for line in lines:
    tokens = tokenizer.batch_encode_plus(
        [line], max_length=MAX_LEN, padding='max_length', truncation=True, return_token_type_ids=False, return_tensors='tf'
    )
    inputs = {'input_ids': tokens['input_ids'], 'attention_mask': tokens['attention_mask']}
    score = model.predict(inputs, verbose=0)[0][0]
    
    is_xss = score > THRESHOLD
    label = "🔴 XSS" if is_xss else "🟢 SẠCH"
    color_code = "\033[91m" if is_xss else "\033[92m"
    reset_code = "\033[0m"
    
    display_text = (line[:47] + '...') if len(line) > 47 else line
    print(f"{display_text:<50} | {score:.4f}   | {color_code}{label}{reset_code}")
    time.sleep(0.02)

print("-" * 80)
print("✅ Hoàn thành Màn 1.")