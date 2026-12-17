# 创建可调用天气、算术和公司制度检索工具的 LangChain 智能体。
import os

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage
from policies.find_policy import search_knowledge
import ast
import operator

ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    raise ValueError("不支持的表达式成分")


@tool
def get_weather(city: str) -> str:
    """查询某个城市的天气"""
    return f"{city}今天晴,25度"


@tool
def calculate(expression: str) -> str:
    """计算一个数学表达式，只支持数字和 + - * / 四则运算。表达式格式如 '5 * 7'。"""
    print(">>>>>正在执行计算器")
    try:
        tree = ast.parse(expression.strip(),mode='eval')
        result = _eval_node(tree)
        return f"计算结果：{expression}={result}"
    except ZeroDivisionError:
        return f"计算错误：除数不能为 0（表达式：{expression}）"
    except (SyntaxError,ValueError) as e:
        return f"非法表达式：{expression}({e})"


model = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
    extra_body={"thinking": {"type": "disabled"}},
)

tools = [get_weather, calculate, search_knowledge]
agent = create_agent(model=model, tools=tools,
                     system_prompt="你是具备多种业务能力的综合助手，能够回答天气、基本计算题目，你还有企业的知识库，可以做智能问答")

# result = agent.invoke(
#     {"messages": [{"role": "user", "content": "北京和上海今天天气有什么区别?还有10/0是多少?"}]}
# )

# print(result["messages"][-1].content)

# for m in result["messages"]:
#     print(type(m).__name__, "->", m.content, getattr(m, "tool_calls", ""))

# ================= 交互循环 =================
# 6. 交互
if __name__ == '__main__':
    while True:
        q = input("\n问题（输入q退出）>").strip()
        if q.lower() == "q":
            break
        if q:
            result = agent.invoke(
                {"messages": [{"role": "user", "content": q}]}
            )
            for message in result["messages"]:
                message.pretty_print()
                if isinstance(message, AIMessage):
                    print(message.usage_metadata)



