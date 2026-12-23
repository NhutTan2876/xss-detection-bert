import streamlit as st
import time
import pandas as pd
import numpy as np
import tensorflow as tf
import tf_keras
from tf_keras.models import load_model
from transformers import BertTokenizer, TFBertModel
import google.generativeai as genai
import os
import csv
import re
from datetime import datetime

st.set_page_config(page_title="XSS AI Shield", layout="wide", page_icon="🛡️")
st.markdown("""
<style>
    .report-card-danger {padding: 10px; border-radius: 5px; background-color: #3d0e0e; border-left: 5px solid #ff2b2b; margin-bottom: 8px; font-size: 14px;}
    .report-card-safe {padding: 10px; border-radius: 5px; background-color: #0e3d22; border-left: 5px solid #00cc96; margin-bottom: 8px; font-size: 14px;}
    .hacker-text {font-family: monospace; color: #ff4b4b;}
</style>
""", unsafe_allow_html=True)

MODEL_FILE = "bert_xss_model.keras"
TOKENIZER_NAME = "bert-base-uncased"
MAX_LEN = 200
THRESHOLD = 0.5
LOG_FILE = "attack_logs.csv"

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(["Time", "Payload", "Score", "Label", "Method"])

def check_signatures(text):
    patterns = [r"<script>.*?</script>", r"javascript:", r"onload\s*=", r"onerror\s*=", r"<svg", r"alert\(", r"confirm\("]
    for p in patterns:
        if re.search(p, text, re.IGNORECASE): return True, p
    return False, None

@st.cache_resource
def load_ai_system():
    # 1. Định nghĩa Class
    @tf_keras.utils.register_keras_serializable(package="BertClassifier")
    class BertClassifier(tf_keras.Model):
        def __init__(self, bert_model_name, **kwargs):
            super(BertClassifier, self).__init__(**kwargs)
            # Quan trọng: from_pt=True để đảm bảo cấu trúc giống hệt lúc train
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
        print("⏳ Đang khởi tạo mô hình rỗng...")
        # 2. Khởi tạo mô hình rỗng
        model = BertClassifier(TOKENIZER_NAME)
        
        # 3. "Mồi" mô hình (Build) bằng dữ liệu giả để tạo các lớp
        # (Bước này bắt buộc để Keras biết kích thước các lớp trước khi nạp trọng số)
        dummy_input = {
            'input_ids': tf.zeros((1, MAX_LEN), dtype=tf.int32),
            'attention_mask': tf.zeros((1, MAX_LEN), dtype=tf.int32)
        }
        model(dummy_input) 
        
        print("⏳ Đang nạp trọng số từ file .keras...")
        # 4. Chỉ nạp trọng số (Load Weights Only)
        # Cách này an toàn hơn load_model()
        model.load_weights(MODEL_FILE)
        
        print("⏳ Đang tải Tokenizer...")
        tokenizer = BertTokenizer.from_pretrained(TOKENIZER_NAME)
        
        return model, tokenizer
        
    except Exception as e:
        st.error(f"Lỗi load model: {e}")
        return None, None

model, tokenizer = load_ai_system()

st.title("🛡️ Hệ thống Phòng thủ XSS - Real-time Demo")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader(" (Gemini AI)")
    api_key = st.text_input("API Key:", type="password")
    if st.button("Nhập"):
        if not api_key or not model: st.error("Thiếu API Key hoặc Model")
        else:
            genai.configure(api_key=api_key)
            model_gen = genai.GenerativeModel('gemini-2.5-pro')
            with st.spinner("Đang soạn thảo mã độc..."):
                try:
                    prompt = "Tạo 15 dòng code: 8 dòng XSS lắt léo, 7 dòng Lành tính chứa từ khóa nhạy cảm (JSON, CSS, URL). Chỉ trả về code."
                    response = model_gen.generate_content(prompt)
                    payloads = [l.strip() for l in response.text.split('\n') if l.strip()][:15]
                except: payloads = ["<script>alert(1)</script>", "var x='alert';", "<svg/onload=alert(1)>"]
            
            log_ph = st.empty()
            
            for i, payload in enumerate(payloads):
                with col1:
                    st.code(f"Input #{i+1}:\n{payload}", language="javascript")
                
                time.sleep(0.5)
                
                with col2:
                    if i == 0: st.subheader("🛡️ Defender (BERT AI)")
                    
                    # Predict
                    tokens = tokenizer.batch_encode_plus([payload], max_length=MAX_LEN, padding='max_length', truncation=True, return_tensors='tf')
                    ai_score = model.predict({'input_ids': tokens['input_ids'], 'attention_mask': tokens['attention_mask']}, verbose=0)[0][0]
                    sig_hit, sig_pat = check_signatures(payload)
                    
                    # Logic
                    is_xss = False
                    reason = ""
                    if ai_score > THRESHOLD:
                        is_xss = True; reason = f"AI BERT (Score: {ai_score:.4f})"
                    elif sig_hit and ai_score > 0.2:
                        is_xss = True; reason = f"Signature '{sig_pat}' (AI nghi ngờ)"
                    else:
                        is_xss = False; reason = f"AI xác nhận an toàn (Score: {ai_score:.4f})"
                    
                    # Ghi Log
                    ts = datetime.now().strftime("%H:%M:%S")
                    with open(LOG_FILE, 'a', newline='', encoding='utf-8') as f:
                        csv.writer(f).writerow([ts, payload, f"{ai_score:.4f}", "XSS" if is_xss else "Clean", reason])
                    
                    # Hien thi
                    if is_xss:
                        st.markdown(f"<div class='report-card-danger'>🚫 <b>BLOCKED</b><br><small>{reason}</small></div>", unsafe_allow_html=True)
                    else:
                        msg = f"<div class='report-card-safe'>✅ <b>PASSED</b><br><small>{reason}</small>"
                        if sig_hit: msg += f"<br><i>(Bỏ qua Signature '{sig_pat}')</i>"
                        msg += "</div>"
                        st.markdown(msg, unsafe_allow_html=True)
                
                time.sleep(0.8)

st.markdown("---")
if os.path.exists(LOG_FILE):
    st.dataframe(pd.read_csv(LOG_FILE).sort_index(ascending=False), use_container_width=True)
