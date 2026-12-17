# 用 LlamaIndex 检索公司制度文档，再由 DeepSeek 生成答案。

import os
from llama_index.core import Document
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader, Settings)
from llama_index.llms.deepseek import DeepSeek
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain.tools import tool
from pathlib import Path

# 1.初始化模型配置大模型的embedding模型 旧版本
Settings.llm = DeepSeek(model="deepseek-flash", api_key=os.environ["DEEPSEEK_API_KEY"])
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
        docs = SimpleDirectoryReader(str(DOCS_DIR)).load_data()
        _index = VectorStoreIndex.from_documents(docs)
    return _index

@tool
def search_knowledge(question: str) -> str:
    """查询公司制度文档（报销、请假、数据核算等），直接返回基于文档生成的答案。
    回答制度类问题前必须先调用。复合问题请拆成单个问题分别查询。"""   # 改：描述和实际行为一致
    # 3. 查询
    print(">>>>>正在搜索知识库信息")
    query_engine = _get_index().as_query_engine(similarity_top_k=3)   # 改：_index 换成 _get_index()
    response = query_engine.query(question)
    return str(response)
