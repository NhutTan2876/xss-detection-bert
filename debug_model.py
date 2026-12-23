import os
import sys

print("--- BẮT ĐẦU CHẨN ĐOÁN ---")

# 1. Kiểm tra file
model_path = "bert_xss_model.keras"
if os.path.exists(model_path):
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"✅ Tìm thấy file model. Kích thước: {size_mb:.2f} MB")
else:
    print("❌ KHÔNG tìm thấy file 'bert_xss_model.keras'. Vui lòng copy file này vào thư mục.")
    sys.exit()

# 2. Kiểm tra thư viện và Load Model
print("⏳ Đang thử load model (vui lòng đợi)...")
try:
    import tensorflow as tf
    import tf_keras
    from tf_keras.models import load_model
    from transformers import TFBertModel
    from tf_keras.layers import Dense, Dropout, GlobalAveragePooling1D

    # Định nghĩa lại class (Bắt buộc)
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
            # Re-implement call logic needed for loading
            input_ids = tf.cast(inputs['input_ids'], tf.int32)
            attention_mask = tf.cast(inputs['attention_mask'], tf.int32)
            bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            return self.output_layer(self.dropout2(self.dense1(self.dropout1(self.pool(bert_outputs[0])))))

    # Thử load
    model = load_model(model_path, custom_objects={"BertClassifier": BertClassifier})
    print("\n✅ CHÚC MỪNG! Model load thành công.")
    print("Hệ thống AI hoạt động bình thường.")

except Exception as e:
    print(f"\n❌ LỖI NGHIÊM TRỌNG KHI LOAD MODEL:\n{e}")
    print("\n--- GỢI Ý SỬA LỖI ---")
    print("1. Nếu lỗi liên quan đến 'transformers'/'torch': Hãy chạy 'pip install transformers torch'")
    print("2. Nếu lỗi 'params': Hãy đảm bảo bạn đã cài đúng phiên bản thư viện bằng lệnh:")
    print("   pip install tensorflow tf-keras transformers torch scikit-learn")