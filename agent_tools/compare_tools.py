# 重复调用模型，统计工具名称、描述和候选工具数量对工具选择的影响。
import os, json
from collections import Counter
from openai import OpenAI

client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
MODEL = "deepseek-flash"
N = 10   # 每组跑 10 次，0/10 对 4/10 比 0/5 对 1/5 更可信


def kb_tool(name, desc):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object",
                       "properties": {"question": {"type": "string"}},
                       "required": ["question"]}}}


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "查询某个城市的天气",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}

PRECISE = "检索公司制度文档（报销、请假、数据核算等），返回带编号的原文片段。回答制度类问题前必须先调用。"
variants = {
    "精确描述": ("search_knowledge", PRECISE),
    "精确+排除说明": ("search_knowledge", PRECISE + "不适用于天气、闲聊等与公司制度无关的问题。"),
    "模糊描述": ("search_knowledge", "查资料"),
    "模糊名字+模糊描述": ("tool1", "查资料"),
}


def run(tools, q):
    """同一个问题调 N 次，统计：没调用几次、调用了哪个工具、传了什么参数"""
    tool_cnt, arg_cnt, no_call = Counter(), Counter(), 0
    for _ in range(N):
        r = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": q}], tools=tools)
        calls = r.choices[0].message.tool_calls
        if not calls:
            no_call += 1
            continue
        c = calls[0].function
        tool_cnt[c.name] += 1
        arg_cnt[json.dumps(json.loads(c.arguments), ensure_ascii=False)] += 1
    return no_call, tool_cnt, arg_cnt


def report(vname, q, res):
    no_call, tool_cnt, arg_cnt = res
    print(f"{vname} | {q}")
    print(f"    不调用: {no_call}/{N} | 工具: {dict(tool_cnt)}")
    print(f"    参数分布: {dict(arg_cnt)}")


print("========== 实验一：只有一个知识库工具 ==========")
for vname, (name, desc) in variants.items():
    for q in ["出差餐费补贴是多少？", "今天天气怎么样？"]:
        report(vname, q, run([kb_tool(name, desc)], q))

print("\n========== 实验二：知识库工具 + get_weather（多工具选择）==========")
for vname, (name, desc) in variants.items():
    for q in ["出差餐费补贴是多少？", "今天上海天气怎么样？"]:
        report(vname, q, run([kb_tool(name, desc), WEATHER], q))