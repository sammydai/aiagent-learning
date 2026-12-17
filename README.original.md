# Python 示例清单

想直接对话，可以运行 [agent_tools/chat_agent.py](agent_tools/chat_agent.py)。想了解助手怎样查制度，可以先运行 [policies/check_search.py](policies/check_search.py)，查看它找到了哪些原文。

## 模型调用

| 文件 | 用途 |
| --- | --- |
| [models/ask_deepseek.py](models/ask_deepseek.py) | 向 DeepSeek 发送脚本里预设的问题，打印一次回复。 |
| [models/run_codex.py](models/run_codex.py) | 从终端读取任务，用本机 codex-deepseek-lab 项目中的 Codex 执行。 |

## 工具调用

| 文件 | 用途 |
| --- | --- |
| [agent_tools/weather_once.py](agent_tools/weather_once.py) | 演示一次天气工具调用。模型选择城市，脚本把天气结果交回模型生成回答。 |
| [agent_tools/weather_loop.py](agent_tools/weather_loop.py) | 演示多轮调用。每轮检查模型是否还需要查天气，直到得到回答或达到轮数上限。 |
| [agent_tools/chat_agent.py](agent_tools/chat_agent.py) | 交互式助手。根据问题选择天气、计算或制度检索工具，输入 q 退出。 |
| [agent_tools/compare_tools.py](agent_tools/compare_tools.py) | 重复向模型提问，统计修改工具名称、描述和工具数量后，模型选择各工具的次数。 |

## 文档问答

| 文件 | 用途 |
| --- | --- |
| [doc_qa/ask_docs.py](doc_qa/ask_docs.py) | 基础版。读取本地文档，找出与问题最相关的段落，再让模型根据这些段落回答。 |
| [doc_qa/ask_docs_plus.py](doc_qa/ask_docs_plus.py) | 进阶版。把复合问题拆开查找，合并结果并显示引用。支持缓存索引和评估检索效果。 |

## 公司制度

| 文件 | 用途 |
| --- | --- |
| [policies/find_policy.py](policies/find_policy.py) | 按段落搜索制度文档，返回带编号和相似度的原文，方便核对依据。 |
| [policies/ask_policy.py](policies/ask_policy.py) | 根据检索到的制度内容，让 DeepSeek 生成完整回答。 |
| [policies/check_search.py](policies/check_search.py) | 用餐补、住宿、天气和年假四个问题检查检索结果，观察无关问题是否也会命中文档。 |

## 调用关系

- `agent_tools/chat_agent.py` 和 `policies/check_search.py` 都从 `policies/find_policy.py` 导入 `search_knowledge`。
- `policies/ask_policy.py` 也提供同名工具，返回模型整理后的答案。两个工具文件均供导入使用。
- `docs/` 存放资料，`index.npz` 是 `doc_qa/ask_docs_plus.py` 保存的索引缓存。

## 运行示例

在 `aiagent-learning` 目录下，使用已配置好依赖的 Python 环境。下面的命令可单独运行。

```bash
# 查看四个示例问题匹配的原文
.venv/bin/python -m policies.check_search

# 启动交互式助手
.venv/bin/python -m agent_tools.chat_agent

# 评估文档检索效果
.venv/bin/python -m doc_qa.ask_docs_plus --eval
```

首次检索可能需要下载向量模型。调用在线模型的脚本需要有效的 API 密钥，可能产生费用，尤其是会重复请求的 `agent_tools/compare_tools.py`。
