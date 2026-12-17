# Python 示例清单

这些小例子分别练习调用模型、使用工具和根据本地文档回答问题。最初的文件清单保存在 [初版 README](README.original.md)。

在终端进入本目录，用项目里的 Python 运行想看的脚本。例如，下面的命令会让 DeepSeek 用一句话解释 API。

```bash
cd /Users/Sammy/GitProject/aiagent-learning
.venv/bin/python -m models.ask_deepseek
```

从本目录用 `.venv/bin/python -m 包名.文件名` 运行，文件名省略 `.py`。例如 `.venv/bin/python -m agent_tools.chat_agent` 启动聊天助手。交互式的文档问答和聊天助手都可以输入 `q` 退出。

## 模型调用（`models/`）

| 文件 | 想练习什么 | 怎么用 |
| --- | --- | --- |
| [models/ask_deepseek.py](models/ask_deepseek.py) | 试一次 DeepSeek 接口。 | 直接运行，看它用一句话解释 API。 |
| [models/run_codex.py](models/run_codex.py) | 用 Python 启动 Codex，把任务交给 DeepSeek。 | 运行后输入“只回复 OK”，看终端里的模型名和回答。 |

## 工具调用（`agent_tools/`）

| 文件 | 想练习什么 | 怎么用 |
| --- | --- | --- |
| [agent_tools/weather_once.py](agent_tools/weather_once.py) | 看模型怎样调用本地函数。 | 直接运行，看北京天气的调用参数和固定示例结果。 |
| [agent_tools/weather_loop.py](agent_tools/weather_loop.py) | 看助手如何连续查两个城市。 | 直接运行，跟着轮次看北京、上海的查询和最终回答。 |
| [agent_tools/chat_agent.py](agent_tools/chat_agent.py) | 让助手自己选天气、计算或制度工具。 | 输入“用计算器算 12 × 5”，看工具调用和答案 60。 |
| [agent_tools/compare_tools.py](agent_tools/compare_tools.py) | 比较改工具名称和说明后，模型会怎么选。 | 直接运行，看各工具被选中的次数。默认会发起 160 次模型请求。 |

## 文档问答（`doc_qa/`）

| 文件 | 想练习什么 | 怎么用 |
| --- | --- | --- |
| [doc_qa/ask_docs.py](doc_qa/ask_docs.py) | 看模型怎样根据本地资料回答问题。 | 问“一线城市每晚住宿标准是多少？”，对照检索段落和答案 500 元。 |
| [doc_qa/ask_docs_plus.py](doc_qa/ask_docs_plus.py) | 让助手拆开复合问题，并给出原文依据。 | 问“住宿标准和餐补各是多少？”，对照回答后的引用。 |

## 公司制度（`policies/`）

| 文件 | 想练习什么 | 怎么用 |
| --- | --- | --- |
| [policies/find_policy.py](policies/find_policy.py) | 找出可供引用的制度原文。 | 运行 `.venv/bin/python -m policies.check_search`，它会调用这个工具。 |
| [policies/ask_policy.py](policies/ask_policy.py) | 让模型读制度原文后直接作答。 | 使用下方的单行命令查餐补。 |
| [policies/check_search.py](policies/check_search.py) | 检查检索能否找到相关条款。 | 直接运行，核对餐补每天 100 元，并观察天气问题是否误匹配。 |

在本目录单独调用 `policies/ask_policy.py` 的工具可以使用下面的命令。

```bash
.venv/bin/python -c 'from policies.ask_policy import search_knowledge; print(search_knowledge.invoke({"question": "出差餐费补贴是多少？"}))'
```

### 确认 Codex 正在调用 DeepSeek

直接在终端运行下面的命令。它使用和 `models/run_codex.py` 相同的本地配置，并显示 Codex CLI 的启动信息。

```bash
cd ~/GitProject/codex-deepseek-lab/workspace &&
  CODEX_HOME="$HOME/GitProject/codex-deepseek-lab/.codex-deepseek" \
  ../node_modules/.bin/codex exec \
  --sandbox read-only --skip-git-repo-check '只回复 OK'
```

查看启动信息中的 `model: deepseek-flash` 和 `provider: deepseek`。收到 `OK` 即完成一次模型调用。当前配置从 `~/GitProject/codex-deepseek-lab/.codex-deepseek/config.toml` 读取密钥，脚本显示的 `API Key 已配置` 则只检查 `DEEPSEEK_API_KEY` 环境变量。
