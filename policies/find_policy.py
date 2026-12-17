# 按段落索引公司制度文档，返回带编号和相似度的相关原文片段。

from llama_index.core import Document
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader, Settings)
from llama_index.llms.deepseek import DeepSeek
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain.tools import tool
from pathlib import Path

# 1.初始化模型配置大模型的embedding模型
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
Settings.chunk_size = 512
Settings.chunk_overlap = 20
MIN_SCORE = 0.35
_index = None
DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"

def _get_index():
    """第一次调用时建索引，之后复用。"""
    # 2. 加载文档，切块，向量化，建索引
    global _index
    if _index is None:
        docs = []
        for p in sorted(Path(DOCS_DIR).glob("*")):
            if p.suffix in (".txt", ".md"):
                text = p.read_text(encoding="utf-8")
                docs += [Document(text=para.strip()) for para in text.split("\n\n") if para.strip()]
        _index = VectorStoreIndex.from_documents(docs)
    return _index


@tool
def search_knowledge(question: str) -> str:
    """检索公司制度文档（报销、请假、数据核算等），返回带编号的原文片段。
    回答时必须用 [编号] 标注依据。复合问题请拆成单个问题分别检索。"""
    # 3. 查询
    # print(">>>>>正在搜索知识库信息")
    nodes = _get_index().as_retriever(similarity_top_k=3).retrieve(question)
    hits = [n for n in nodes if n.score is None or n.score >= MIN_SCORE]
    if not hits:
        return "资料中没有相关信息"
    return "\n\n".join(
        f"[{i}](相似度{n.score:.2f}) {n.get_content()}" for i, n in enumerate(hits, 1)
    )



