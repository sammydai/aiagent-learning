# 演示如何通过 OpenAI 兼容接口向 DeepSeek 提问并打印回复。
import os
from openai import OpenAI
from langsmith.wrappers import wrap_openai


client = wrap_openai(OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com"))

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {"role": "system", "content": "你是一个乐于助人的助手"},
        {"role": "user", "content": "用一句话解释什么是 API"}
    ]
)

print(response.choices[0].message.content)
