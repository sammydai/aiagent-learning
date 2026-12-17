# 用制度问题和无关问题检查知识库返回的片段及匹配情况。
from policies.find_policy import search_knowledge

for q in [
    "出差餐费补贴是多少？",
    "住宿标准是多少？",
    "今天天气怎么样？",
    "工作满12年年假几天？",
]:
    print("Q:", q)
    print(search_knowledge.invoke({"question": q}))
    print("-" * 40)