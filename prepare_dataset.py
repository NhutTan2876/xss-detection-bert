import pandas as pd
import numpy as np
import os
import google.generativeai as genai
import time
import warnings

warnings.filterwarnings("ignore")

print("Pipeline Giai đoạn 4: Lọc và Cân bằng Ngữ cảnh Tự động (Final Fix)")

# --- Cấu hình ---
BASELINE_XSS_FILE = "xss.txt"
BASELINE_BENIGN_FILE = "benign.txt"
TRICKY_BENIGN_FILE = "benign_tricky.txt"
FINAL_DATASET_FILE = "dataset.csv"
SYNTHETIC_BENIGN_FILE = "gemini_generated_balanced_benign.txt"
NAIVE_LINK_SAMPLE_SIZE = 2000 
SAMPLES_PER_BATCH = 300 

# --- Hàm Đọc ---
def read_lines_to_df(filename, label):
    data = []
    if not os.path.exists(filename): return pd.DataFrame(columns=['text', 'label'])
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip(): data.append({'text': line.strip(), 'label': label})
    except UnicodeDecodeError:
        with open(filename, 'r', encoding='latin-1') as f:
            for line in f:
                if line.strip(): data.append({'text': line.strip(), 'label': label})
    except Exception: return None
    return pd.DataFrame(data)

# --- Hàm Gọi API (Prompt Đã Cập Nhật) ---
def generate_synthetic_samples(api_model, num_to_generate):
    # ===>>> PROMPT TẬP TRUNG VÀO URL VÀ CODE AN TOÀN <<<===
    prompt = f"""
    Bạn là chuyên gia bảo mật. Hãy tạo {num_to_generate} mẫu code LÀNH TÍNH (benign) nhưng "lắt léo".
    YÊU CẦU:
    1. Các mẫu này PHẢI AN TOÀN, nhưng chứa từ khóa nguy hiểm (alert, script, onerror).
    2. TẬP TRUNG CAO ĐỘ VÀO 2 NGỮ CẢNH SAU:
       A. URL an toàn chứa tham số XSS giả: https://site.com?q=<script>alert(1)</script>
       B. Code an toàn đã mã hóa HTML (trong thẻ <code>): &lt;script&gt;alert(1)&lt;/script&gt;
    3. Ngoài ra thêm: JSON, biến JS, comment.
    4. CHỈ trả về các mẫu code thô, mỗi mẫu 1 dòng.
    """
    try:
        response = api_model.generate_content(prompt)
        return [p.strip() for p in response.text.strip().split('\n') if p.strip() and len(p) > 4]
    except:
        time.sleep(5)
        return None

# --- Pipeline Chính ---
try:
    # 1. Đọc XSS
    df_xss = read_lines_to_df(BASELINE_XSS_FILE, 1)
    target_count = len(df_xss)
    print(f"Mục tiêu XSS: {target_count}")

    # 2. Đọc & Lọc Lành tính
    df_benign = read_lines_to_df(BASELINE_BENIGN_FILE, 0)
    df_tricky = read_lines_to_df(TRICKY_BENIGN_FILE, 0)
    
    naive_links = df_benign[df_benign['text'].str.startswith('http')]
    meaningful = df_benign[~df_benign['text'].str.startswith('http')]
    
    if len(naive_links) > NAIVE_LINK_SAMPLE_SIZE:
        sampled_links = naive_links.sample(n=NAIVE_LINK_SAMPLE_SIZE, random_state=42)
    else: sampled_links = naive_links
    
    current_benign = pd.concat([meaningful, sampled_links, df_tricky], ignore_index=True)
    print(f"Lành tính hiện có: {len(current_benign)}")

    # 3. Cân bằng
    deficit = target_count - len(current_benign)
    all_syn = []
    
    if deficit > 0:
        print(f"Cần tạo thêm: {deficit} mẫu.")
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel('gemini-2.5-pro')
            batches = int(np.ceil(deficit / SAMPLES_PER_BATCH))
            
            for i in range(batches):
                print(f"  Batch {i+1}/{batches}...")
                rem = deficit - len(all_syn)
                gen = None
                retries = 3
                while gen is None and retries > 0:
                    gen = generate_synthetic_samples(model, min(SAMPLES_PER_BATCH, rem))
                    retries -= 1
                if gen: all_syn.extend(gen)
                time.sleep(1)
            
            # Lưu và Gộp
            if all_syn:
                with open(SYNTHETIC_BENIGN_FILE, "w", encoding="utf-8") as f:
                    for p in all_syn: f.write(p + "\n")
                df_syn = pd.DataFrame(all_syn, columns=['text'])
                df_syn['label'] = 0
                current_benign = pd.concat([current_benign, df_syn], ignore_index=True)

    # 4. Xuất
    final = pd.concat([df_xss, current_benign], ignore_index=True)
    final = final.drop_duplicates(subset=['text']).sample(frac=1, random_state=42)
    final.to_csv(FINAL_DATASET_FILE, index=False)
    print(f"Hoàn tất! Tổng mẫu: {len(final)}")
    print(final['label'].value_counts())

except Exception as e: print(f"Lỗi: {e}")
