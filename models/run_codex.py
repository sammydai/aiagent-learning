# 读取终端输入，使用本地 DeepSeek 配置调用 codex exec 执行任务。
import os
import subprocess
from langsmith import trace,Client

# 1. 配置运行环境
home = os.path.expanduser("~")
lab = f"{home}/GitProject/codex-deepseek-lab"

env = os.environ.copy()
env["CODEX_HOME"] = f"{lab}/.codex-deepseek"

# 2 . 获取用户输入
prompt = input("请输入你的问题：")

# 3. 构建命令
command = [
    f"{lab}/node_modules/.bin/codex",
    "exec",
    "--sandbox",
    "read-only",
    "--skip-git-repo-check",
    prompt
]

print("CODEX_HOME:",env["CODEX_HOME"])
print("API Key 已配置:",bool(env.get("DEEPSEEK_API_KEY")))
print("开始执行 Agent...",flush=True)

# 4. 执行 Codex。启动信息、工具调用和最终回答由 CLI 直接输出。
result = subprocess.run(
    args=command,                 # 运行上面构建的 codex exec 命令，问题已作为参数传入。
    env=env,                      # 继承当前环境，并用指定的 CODEX_HOME 加载模型配置。
    cwd=f"{lab}/workspace",       # 将实验项目的 workspace 作为 Codex 的工作目录。
    capture_output=False,         # 标准输出和标准错误直接显示在当前终端。
    timeout=120,                  # 最多等待 120 秒，超时会抛出 TimeoutExpired。
    stdin=subprocess.DEVNULL,     # 关闭交互输入，子进程读取标准输入时会得到 EOF。
)

# 5. CLI 已显示具体错误，退出码可用于判断命令是否成功。
if result.returncode != 0:
    print(f"执行失败，退出码 {result.returncode}")
