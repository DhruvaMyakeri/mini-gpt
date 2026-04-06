import os
import random
from tqdm import tqdm
import pandas as pd

def parquet_files_in_dir(directory):
    return [os.path.join(root, f) 
            for root, dirs, files in os.walk(directory) 
            for f in files if f.endswith(".parquet")]

folder_path = "data"
output_file_train = "output_train.txt"
output_file_val = "output_val.txt"
vocab_file = "vocab.txt"

files = parquet_files_in_dir(folder_path)
total_files = len(files)
print(f"Found {total_files} parquet files")

split_index = int(total_files * 0.9)  # 80% for training
files_train = files[:split_index]
files_val = files[split_index:]

print(f"Train files: {len(files_train)}")
print(f"Val files: {len(files_val)}")

# Ensure output files are empty before appending
open(output_file_train, 'w').close()
open(output_file_val, 'w').close()

vocab = set()

print("Processing training files...")
for file_path in tqdm(files_train):
    df = pd.read_parquet(file_path)
    with open(output_file_train, "a", encoding="utf-8") as outfile:
        for text in df["text"]:
            outfile.write(text + "\n")
            vocab.update(set(text))

print("Processing validation files...")
for file_path in tqdm(files_val):
    df = pd.read_parquet(file_path)
    with open(output_file_val, "a", encoding="utf-8") as outfile:
        for text in df["text"]:
            outfile.write(text + "\n")
            vocab.update(set(text))

with open(vocab_file, "w", encoding="utf-8") as vfile:
    for char in sorted(vocab):
        vfile.write(char + "\n")

print(f"Vocab size: {len(vocab)}")
print("Done!")