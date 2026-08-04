import hashlib
import hmac
import json
import os

import pandas as pd


class DeIdProcessor:
    def __init__(self, secret_key: str):
        # 密鑰應妥善保管，若密鑰遺失，將無法產出相同的 Hash 值
        self.secret_key = secret_key.encode("utf-8")

    def hash_value(self, text: str) -> str:
        """產出固定長度的去識別化字串 (SHA256)"""
        if not text:
            return ""
        hash_obj = hmac.new(self.secret_key, text.encode("utf-8"), hashlib.sha256)
        return hash_obj.hexdigest()[:16]

    def process_csv(self, input_path: str, output_path: str):
        df = pd.read_csv(input_path)
        if "case_number" in df.columns:
            df["case_number"] = df["case_number"].astype(str).apply(self.hash_value)
        if "name" in df.columns:
            df["name"] = df["name"].astype(str).apply(self.hash_value)

        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"CSV 處理完成: {output_path}")

    def process_jsonl(self, input_path: str, output_path: str):
        with open(input_path, "r", encoding="utf-8") as infile, open(
            output_path, "w", encoding="utf-8"
        ) as outfile:
            for line in infile:
                data = json.loads(line)
                if "case_number" in data:
                    data["case_number"] = self.hash_value(str(data["case_number"]))
                if "name" in data:
                    data["name"] = self.hash_value(str(data["name"]))
                outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
        print(f"JSONL 處理完成: {output_path}")


if __name__ == "__main__":
    SECRET_KEY = os.environ.get("ENR_DEID_SECRET", "hospital-secure-salt-2026")
    processor = DeIdProcessor(SECRET_KEY)
    # 範例（取消註解後執行；路徑相對專案根目錄）：
    # processor.process_csv(
    #     "Data/ENR/dialysislist_2026-02_2.csv",
    #     "Data/ENR/DeID_dialysislist_2026-02_2.csv",
    # )
    # processor.process_jsonl(
    #     "Data/ENR/dialysislist_2026-02_2.jsonl",
    #     "Data/ENR/DeID_dialysislist_2026-02_2.jsonl",
    # )
    print("DeIdProcessor ready. Set ENR_DEID_SECRET and call process_csv / process_jsonl.")
