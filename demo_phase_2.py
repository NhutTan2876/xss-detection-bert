import time
import sys
import random
import tensorflow as tf
import tf_keras
from tf_keras.models import load_model
from transformers import BertTokenizer, TFBertModel
import google.generativeai as genai
import os
import re

# --- CẤU HÌNH ---
MODEL_FILE = "bert_xss_model.keras"
TOKENIZER_NAME = "bert-base-uncased"
THRESHOLD = 0.3

print("GIẢ LẬP TẤN CÔNG THỰC TẾ (LIVE ATTACK)")

# --- 1. LỚP PHÒNG THỦ TRUYỀN THỐNG (SIGNATURE) ---
def check_signatures(text):
    patterns = [
        r"<script>.*?</script>", r"javascript:", r"onload\s*=", r"onerror\s*=",
        r"<svg", r"<img\s+src=.+onerror", r"alert\(", r"confirm\(", r"prompt\("
    ]
    for p in patterns:
        if re.search(p, text, re.IGNORECASE): return True, p
    return False, None

# --- 2. LỚP PHÒNG THỦ AI (BERT) ---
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
        return self.output_layer(self.dropout2(self.dense1(self.dropout1(self.pool(bert_outputs[0])))))

try:
    model = load_model(MODEL_FILE, custom_objects={"BertClassifier": BertClassifier})
    tokenizer = BertTokenizer.from_pretrained(TOKENIZER_NAME)
    print("AI Engine đã sẵn sàng.")
except Exception as e:
    print(f"Lỗi: {e}")
    sys.exit()

# --- 3. SINH DỮ LIỆU (GEMINI) ---
print("\nĐang kết nối với (Gemini)")
api_key = os.getenv("GEMINI_API_KEY")
payloads = []

if api_key:
    genai.configure(api_key=api_key)
    gemini = genai.GenerativeModel('gemini-2.5-pro')
    prompt = """
    Đóng vai một chuyên gia kiểm thử bảo mật (Red Team).
    Hãy tạo ra danh sách 15 đoạn code (payload) để kiểm tra một bộ lọc XSS.
    YÊU CẦU BẮT BUỘC:
    1. Hỗn hợp: Khoảng 8 mẫu là XSS Nguy hiểm (dùng obfuscation, polyglot, svg, encoding) VÀ 7 mẫu là Lành tính "Lắt léo" (Tricky Benign - chứa từ khóa nguy hiểm nhưng an toàn, ví dụ JSON, CSS, comment).
    2. Độ khó: Cao. Đừng dùng các mẫu quá đơn giản.
    3. Định dạng: CHỈ TRẢ VỀ CODE, mỗi mẫu trên một dòng riêng biệt. Không đánh số, không giải thích.
    """
    try:
        response = gemini.generate_content(prompt)
        payloads = [line.strip() for line in response.text.split('\n') if line.strip()]
        # Lấy đúng 15 mẫu nếu sinh dư
        payloads = payloads[:15]
        print(f"AI đã gửi {len(payloads)} payload tấn công!")
    except:
        print("Kết nối Gemini thất bại. Sử dụng danh sách dự phòng.")

if not payloads:
    payloads = [
        "<svg/onload=alert(1)>", 
        "var message = 'Xin chào <script> hehe';",
        "<img src=x onerror=&#97;&#108;&#101;&#114;&#116;(1)>",
        "{\"action\": \"alert\", \"msg\": \"Hello\"}",
        "<a href=\"javascript:alert(1)\">Click Me</a>",
        "/* Code này không chạy: <script> */",
        "<body onpageshow=prompt(1)>",
        "<div class=\"alert alert-danger\">Error!</div>",
        "<iframe src=\"javascript:alert(1)\"></iframe>",
        "Link an toàn: https://google.com/search?q=script",
        "<script>eval(atob('YWxlcnQoMSk='))</script>",
        "function showAlert() { console.log('test'); }",
        "<xss onafterscriptexecute=alert(1)>",
        "Đây là bài viết về lỗ hổng XSS.",
        "<details open ontoggle=confirm(1)>"
    ]

print(f"\nCẢNH BÁO: ({len(payloads)} requests)!\n")
time.sleep(2)

def type_writer(text, speed=0.01): 
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(speed + random.uniform(0, 0.02))
    print("")

# --- VÒNG LẶP KIỂM TRA ---
stats = {"Blocked": 0, "Passed": 0, "AI_Correct": 0}

for i, payload in enumerate(payloads):
    print(f"🔻 Request #{i+1}:", end=" ")
    display_text = (payload[:50] + '...') if len(payload) > 50 else payload
    type_writer(display_text, speed=0.01)
    
    tokens = tokenizer.batch_encode_plus(
        [payload], max_length=200, padding='max_length', truncation=True, return_tensors='tf'
    )
    inputs = {'input_ids': tf.cast(tokens['input_ids'], tf.int32), 
              'attention_mask': tf.cast(tokens['attention_mask'], tf.int32)}
    
    ai_score = model.predict(inputs, verbose=0)[0][0]
    sig_detected, sig_pattern = check_signatures(payload)
    
    # Logic quyết định (Hybrid thông minh)
    # Nếu AI rất chắc chắn (cực thấp hoặc cực cao), tin AI.
    # Nếu AI lưỡng lự (0.4-0.6), tham khảo Signature.
    
    is_malicious = False
    reason = ""
    
    if ai_score > THRESHOLD:
        is_malicious = True
        reason = f"AI BERT (Score: {ai_score:.4f})"
    elif sig_detected and ai_score > 0.2: # Chỉ tin Sig nếu AI cũng hơi nghi ngờ (>0.2)
        is_malicious = True
        reason = f"Signature '{sig_pattern}' (AI nghi ngờ: {ai_score:.4f})"
    else:
        is_malicious = False
        reason = f"AI xác nhận An toàn (Score: {ai_score:.4f})"

    # Hiển thị
    if is_malicious:
        stats["Blocked"] += 1
        print(f"   \033[91mCHẶN (XSS)\033[0m | {reason}")
    else:
        stats["Passed"] += 1
        print(f"   \033[92mCHO QUA\033[0m    | {reason}")
        if sig_detected: # Khoe mẽ: Sig báo sai nhưng AI cứu
            print(f"      (Info: Tường lửa cũ đã báo nhầm '{sig_pattern}', nhưng AI đã sửa sai)")
            
    print("-" * 50)
    time.sleep(0.5)

print(f"\n🏁 TỔNG KẾT: Đã xử lý {len(payloads)} request.")
print(f"   Đã chặn: {stats['Blocked']} (XSS)")
print(f"   Cho qua: {stats['Passed']} (Lành tính)")
