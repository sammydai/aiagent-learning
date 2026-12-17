# 演示一次天气工具调用，将查询结果回传给模型生成最终回答。
import os
from openai import OpenAI
import json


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
    "content": "北京今天天气如何"
}]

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

# print(response.model_dump_json(indent=2))


message = response.choices[0].message

tool_calls = message.tool_calls

messages.append(message)

available_tools = {"get_weather": get_weather}

if tool_calls:
    for call in tool_calls:
        function_name = call.function.name
        arguments = call.function.arguments
        call_id = call.id
        print("方法名称:", function_name)
        print("调用参数:", arguments)
        print("参数类型:", type(arguments))
        print("Call ID:", call_id)
        params = json.loads(arguments)
        print("转换后参数", params)
        print("转换后类型", type(params))
        print("城市:", params["city"])
        function_to_call = available_tools[function_name]
        print("实际函数", function_to_call)
        print("函数类型", type(function_to_call))
        tool_result = function_to_call(**params)
        print("工具执行结果:", tool_result)
        messages.append({
            "role": "tool",
            "content": tool_result,
            "tool_call_id": call_id
        })


second_repsonse = client.chat.completions.create(
    messages=messages,
    tools=tools,
    model="deepseek-flash",
    extra_body={"thinking": {"type": "disabled"}}
)

print("模型最后回答")
print(second_repsonse.choices[0].message.content)
