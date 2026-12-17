# 将本地文档切块并向量化，检索相关片段供模型回答问题。
from pathlib import Path
import os, glob
import sys

import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ---------- 配置 ----------
embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5")
llm = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
CHUNK_SIZE = 300
OVERLAP = 50
TOP_K = 3


# 1.读文件切块
# def load_chunks():
#     chunks = []
#     for path in glob.glob(f"{DOCS_DIR}/*.txt") + glob.glob(f"{DOCS_DIR}/*.md"):
#         text = open(path, encoding="utf-8").read().strip()
#         for i in range(0, len(text), CHUNK_SIZE - OVERLAP):
#             piece = text[i:i + CHUNK_SIZE].strip()
#             if piece:
#                 chunks.append(piece)
#     return chunks

def load_chunks():
    chunks = []
    for path in glob.glob(f"{DOCS_DIR}/*.txt") + glob.glob(f"{DOCS_DIR}/*.md"):
        text = open(path, encoding="utf-8").read().strip()
        for para in text.split("\n\n"):
            para = para.strip()
            if para:
                chunks.append(para)
    return chunks


chunks = load_chunks()
if not chunks:
    sys.exit(f"{DOCS_DIR}: 文件夹里没有 .txt 或 .md 文件，请先放入资料")
# 2.存入向量知识库
vecs = embedder.encode(chunks, normalize_embeddings=True)
print(f"已载入{len(chunks)} 个文本块")


# 3.检索，在向量知识库中找到最合适的
def search(query, k=TOP_K):
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = vecs @ q
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), chunks[i]) for i in top]


# 4.拼提示词+生成

def ask(question):
    hits = search(question)
    print("\n--- 检索到的资料 ---")
    for score, text in hits:
        print(f"[相似度 {score:.3f}] {text[:60].replace(chr(10), ' ')}...")
    context = "\n\n".join(text for _, text in hits)
    prompt = (
        "请只根据下面的资料回答问题。资料里没有答案就回答“资料中没有相关信息”，不要编造。\n\n"
        f"资料：\n{context}\n\n问题：{question}"
    )
    resp = llm.chat.completions.create(model="deepseek-flash",
                                       messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content


#5. 交互
if __name__ == '__main__':
    while True:
        q = input("\n问题（输入q退出）>").strip()
        if q.lower() == "q":
            break
        if q:
            print("\n回答"+ask(q))