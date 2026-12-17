# 在限定轮数内循环处理模型的天气查询请求，直到模型给出回答。
import os
from openai import OpenAI
import json

max_round = 5


def get_weather(city: str) -> str:
    print(">>>>正在执行本地查询天气方法")
    return f"{city}今天晴，25度"


tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "根据城市名称查询天气",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称"
                }
            },
            "required": ["city"]
        }
    }
}]

client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

messages = [{
    "role": "system",
    "content": "你是一名天气助手"
}, {
    "role": "user",
    "content": "北京和上海今天天气有什么区别？"
}]

available_tools = {"get_weather": get_weather}

for round_no in range(max_round):
    print(f"\n======第{round_no+1}轮======")
    #step1: 调用llm
    response = client.chat.completions.create(
        messages=messages,
        model="deepseek-flash",
        tools=tools,
        extra_body={
            "thinking": {
                "type": "disabled",
            }
        }
    )
    #step2: 获取 message，并追加到 messages
    message = response.choices[0].message
    messages.append(message)
    tool_calls = message.tool_calls
    #step3: 判断是否存在 tool_calls
    if not tool_calls:
        print("最终回答",message.content)
        break
    #step4: 遍历工具调用
    for call in tool_calls:
        function_name = call.function.name
        arguments = call.function.arguments
        call_id = call.id
        print("方法名称:", function_name)
        print("调用参数:", arguments)
        print("参数类型:", type(arguments))
        print("Call ID:", call_id)
        params = json.loads(arguments)
        function_to_call = available_tools[function_name]
        tool_result = function_to_call(**params)
        print("工具执行结果:", tool_result)
        messages.append({
            "role": "tool",
            "content": tool_result,
            "tool_call_id": call_id
        })

else:
    print("达到最大执行轮数，结束任务")








