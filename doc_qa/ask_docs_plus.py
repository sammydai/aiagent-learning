# 缓存文档向量索引，拆分复合问题并合并检索结果，支持评估检索参数。
from pathlib import Path
import os, glob
import sys
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import re
from langsmith.wrappers import wrap_openai

# ---------- 配置 ----------
embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5")
llm = wrap_openai(OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com"))
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
CHUNK_SIZE = 300
OVERLAP = 50
TOP_K = 3
MIN_SCORE = 0.35
INDEX_PATH = DOCS_DIR.parent / "index.npz"
DEBUG = False
TESTS = [
    # —— 直接问法 ——
    {"q": "关注类贷款的逾期天数范围是多少？", "must": "1到90天"},
    {"q": "不良率怎么计算？", "must": "不良贷款余额除以贷款总余额"},
    {"q": "调用额度中台多久没响应算超时？", "must": "超过10秒"},
    {"q": "催收节奏是怎样的？", "must": "逾期第7天电话催收"},
    {"q": "一线城市每晚住宿标准是多少？", "must": "每晚住宿标准为500元"},
    {"q": "迟到超过几次开始扣款？", "must": "超过3次后每次扣50元"},
    {"q": "对账差异超过多少要书面说明？", "must": "1000元"},
    # —— 换个说法 ——
    {"q": "借款人欠了200天没还，属于哪一类？", "must": "181到360天"},
    {"q": "系统判定和人工认定结果不一致时以哪个为准？", "must": "就低不就高"},
    {"q": "客户额度不够了会怎么样？", "must": "占用会失败"},
    {"q": "客户卷入官司，系统会怎么处理？", "must": "自动触发风险预警"},
    {"q": "发票开成个人名字能报销吗？", "must": "个人抬头的发票不能报销"},
    {"q": "报销晚了还能处理吗？", "must": "30天内必须提交报销"},
    {"q": "在家办公每周能申请几天？", "must": "最多可以申请2天远程办公"},
    {"q": "生病请假三天以上谁来批？", "must": "三天以上需部门负责人审批"},
    {"q": "数据没同步完，报表显示什么？", "must": "沿用前一天的数据"},
    {"q": "损失类贷款核销之后还追不追？", "must": "仍然继续追收"},
    {"q": "借款人有困难，重组后分类能调高吗？", "must": "不能上调分类等级"},
    # —— 文档里没有的（正确结果是检索为空）——
    {"q": "公司食堂几点开门？", "must": None},
    {"q": "产假有多少天？", "must": None},
    {"q": "公司的股票期权怎么发放？", "must": None},
    {"q": "房贷利率是多少？", "must": None},
]


# ================= 函数定义区（只定义，不执行）=================

def run_eval(min_score, k):
    global MIN_SCORE
    MIN_SCORE = min_score
    hit = hit_total = refuse = refuse_total = 0
    fails = []
    for t in TESTS:
        hits = search(t["q"], k)
        top = hits[0][0] if hits else 0
        if t["must"] is None:
            refuse_total += 1
            if not hits:
                refuse += 1
            else:
                fails.append(f"该拒答却命中({top:.3f}): {t['q']}")
        else:
            hit_total += 1
            if any(t["must"] in text for _, text in hits):
                hit += 1
            else:
                fails.append(f"没命中({top:.3f}): {t['q']}")
    print(f"MIN_SCORE={min_score} k={k} | 命中 {hit}/{hit_total} | 正确拒答 {refuse}/{refuse_total}")
    return fails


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


# 2.存入向量知识库（索引缓存）
def index_is_fresh():
    """索引存在，且比 docs 里所有文件都新，才算有效"""
    if not os.path.exists(INDEX_PATH):
        return False
    index_time = os.path.getmtime(INDEX_PATH)
    for path in glob.glob(f"{DOCS_DIR}/*.*"):
        if os.path.getmtime(path) > index_time:
            return False
    return True


# 加载缓存
def get_index():
    """返回 (vectors, chunks)：能加载就加载，否则重建并保存"""
    t0 = time.time()
    if "--rebuild" not in sys.argv and index_is_fresh():
        data = np.load(INDEX_PATH)
        print(f"[索引] 从缓存加载，用时 {time.time() - t0:.2f}s，共 {len(data['chunks'])} 段")
        return data["vectors"], data["chunks"].tolist()
    chunks = load_chunks()
    # 2.存入向量知识库
    vectors = embedder.encode(chunks, normalize_embeddings=True)
    print(f"已载入{len(chunks)} 个文本块")
    np.savez(INDEX_PATH, vectors=vectors, chunks=np.array(chunks))
    print(f"[索引] 重新构建并保存，用时 {time.time() - t0:.2f}s，共 {len(chunks)} 段")
    return vectors, chunks


# 3.检索，在向量知识库中找到最合适的
def search(query, k=TOP_K):
    q = embedder.encode([query], normalize_embeddings=True)[0]
    scores = vectors @ q
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), chunks[i]) for i in top if scores[i] >= MIN_SCORE]

# 3.检索相关，在向量知识库中找到最合适的
def split_question(question):
    prompt = (
        "把下面的问题拆成相互独立的子问题，每行一个。"
        "如果只有一个问题，原样输出。只输出子问题，不要编号和解释。\n\n"
        f"问题：{question}"
    )
    resp = llm.chat.completions.create(model="deepseek-flash", messages=[{"role": "user", "content": prompt}])
    return [l.strip() for l in resp.choices[0].message.content.splitlines() if l.strip()]

# 3.检索相关，在向量知识库中找到最合适的
def search_multi(questions, k=TOP_K):
    seen = {}
    for q in questions:
        for score, text in search(q, k):
            if text not in seen or score > seen[text]:
                seen[text] = score
    return sorted(((s, t) for t, s in seen.items()), reverse=True)

# 4.拼提示词+生成
def ask(question):
    questions = split_question(question)
    hits = search_multi(questions)
    #hits = search(question)
    if not hits:
        return "资料中没有相关信息", []
    if DEBUG:
        print("\n--- 检索到的资料 ---")
        for i, (score, text) in enumerate(hits, 1):
            print(f"[{i}][相似度 {score:.3f}] {text[:60].replace(chr(10), ' ')}...")
    context = "\n\n".join(f"[{i}]{text}" for i, (_, text) in enumerate(hits, 1))
    prompt = (
        "请只根据下面的资料回答问题，不要编造。\n"
        "要求：\n"
        "1. 输出纯文本，不要使用 Markdown 符号（如 ** 或 #）；"
        "有多个子问题时分行回答，格式为“1. 结论[编号]”。\n\n"
        "2. 回答简洁，只回答问题问到的内容，不要罗列资料里没有提到的缺失信息。\n"
        "3. 如果资料里没有答案，只回答“资料中没有相关信息”。\n\n"
        "4. 如果问题包含多个子问题，分别回答每个子问题。\n"
        "5. 如果资料只能支持部分答案，先回答有依据的部分，再说明无法确定的内容。\n"
        "6. 区分资料明确规定的事实与根据资料推断的结论，不要擅自扩大适用范围。\n"
        "7. 只有资料里完全没有相关内容时，才回答“资料中没有相关信息”。\n\n"
        "8. 如果资料给出的是分阶段、分区间的规则，可以据此判断问题所处的阶段，"
        "并说明依据哪一条规则。\n"
        f"资料：\n{context}\n\n问题：{question}"
    )
    resp = llm.chat.completions.create(model="deepseek-flash",
                                       messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content, hits


# 5. 输出回答和引用
def show(answer, hits):
    print("\n回答:\n" + answer)
    # cited = sorted({int(n) for n in re.findall(r"\[\d\]", answer) if 1 <= int(n) <= len(hits)})
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)
                    if 1 <= int(n) <= len(hits)})
    print("\n" + "-" * 40)
    if cited:
        print("引用原文: ")
        for n in cited:
            score, text = hits[n - 1]
            print(f"{n}: (相似度{score:.3f}) {text}")
    else:
        print("(回答没有引用资料）")

# ================= 启动区（真正开始执行）=================

# 启动时加载资料和索引
chunks = load_chunks()
if not chunks:
    sys.exit(f"{DOCS_DIR}: 文件夹里没有 .txt 或 .md 文件，请先放入资料")

vectors, chunks = get_index()

# ================= 评测入口：在所有函数定义之后 =================
if "--eval" in sys.argv:
    for ms in (0.25, 0.35, 0.45):
        for k in (3, 5):
            fails = run_eval(ms, k)
            if ms == 0.35 and k == 3:
                print("\n".join(fails))
    sys.exit(0)

# ================= 交互循环 =================
# 6. 交互
if __name__ == '__main__':
    while True:
        q = input("\n问题（输入q退出）>").strip()
        if q.lower() == "q":
            break
        if q:
            answer, hits = ask(q)
            show(answer, hits)

            # print("\n回答" + ask(q))
