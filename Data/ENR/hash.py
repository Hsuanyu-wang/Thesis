import hashlib
import hmac
import pandas as pd
import json
import os

class DeIdProcessor:
    def __init__(self, secret_key: str):
        # 密鑰應妥善保管，若密鑰遺失，將無法產出相同的 Hash 值
        self.secret_key = secret_key.encode('utf-8')

    def hash_value(self, text: str) -> str:
        """產出固定長度的去識別化字串 (SHA256)"""
        if not text:
            return ""
        hash_obj = hmac.new(self.secret_key, text.encode('utf-8'), hashlib.sha256)
        return hash_obj.hexdigest()[:16]  # 取前 16 碼以符合常見病歷號長度，可視需求調整

    def process_csv(self, input_path: str, output_path: str):
        df = pd.read_csv(input_path)
        if 'case_number' in df.columns:
            df['case_number'] = df['case_number'].astype(str).apply(self.hash_value)
        if 'name' in df.columns:
            df['name'] = df['name'].astype(str).apply(self.hash_value)
        
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"CSV 處理完成: {output_path}")

    def process_jsonl(self, input_path: str, output_path: str):
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            for line in infile:
                data = json.loads(line)
                if 'case_number' in data:
                    data['case_number'] = self.hash_value(str(data['case_number']))
                if 'name' in data:
                    data['name'] = self.hash_value(str(data['name']))
                outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
        print(f"JSONL 處理完成: {output_path}")

if __name__ == "__main__":
# --- 使用範例 ---
# 1. 定義一個強大的密鑰（實務上建議從環境變數讀取）
SECRET_KEY = "hospital-secure-salt-2026"
processor = DeIdProcessor(SECRET_KEY)

# 2. 執行轉換
# processor.process_csv('/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/ENR/dialysislist_2026-02_2.csv', '/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/ENR/DeID_dialysislist_2026-02_2.csv')
# processor.process_jsonl('/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/ENR/dialysislist_2026-02_2.jsonl', '/home/End_to_End_RAG/Enhanced_Index_GraphRAG/Data/ENR/DeID_dialysislist_2026-02_2.jsonl')