# uv 环境与依赖管理

> [← 返回 install_related 目录](../README.md) · 搭配工具：[Conda 环境管理](./conda.md) · [Python 日常速查](../../dev_related/python.md)

- [核心理念](#核心理念)
- [安装](#安装)
- [项目初始化与解释器](#项目初始化与解释器)
- [依赖管理](#依赖管理)
- [运行与激活](#运行与激活)

## 核心理念

uv 的理念是：**所有项目都应该有自己独立、可复现的环境**。

- 以指定的 Python 解释器（如 `/Users/.../python` 或 Conda 环境中的 Python）为基础；
- 在项目目录下创建 `.venv`，所有依赖安装至 `.venv/lib/pythonX.X/site-packages`；
- 自动生成 `uv.lock` 锁定依赖版本，不污染全局或 Conda 环境。

## 安装

```shell
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

## 项目初始化与解释器

从空项目开始：

```shell
# 1. 初始化项目，生成 .python-version、main.py、pyproject.toml、README.md 等文件
uv init

# 2. （可选）查看可用 Python 解释器（包含当前 Conda 环境）
uv python list

# 3. 修改基础解释器（传版本号若本地没有会自动下载；传绝对路径如 Conda 路径则直接使用）
uv python pin ${python_path}

# 4. 查看当前项目实际使用的 Python 版本与路径
uv run python -V
uv run which python
```

## 依赖管理

```shell
# 查看依赖
uv pip list            # 与 pip list 类似，查看当前环境（如 Conda）的依赖
uv tree [--depth=1]    # 查看当前 uv 项目的依赖树

# 添加 / 移除依赖（写入 pyproject.toml 并安装到项目 .venv，不污染 Conda）
uv add fastapi
uv remove fastapi

# 生成锁文件 uv.lock
uv lock

# 根据锁文件同步安装依赖
uv sync
```

## 运行与激活

```shell
# 推荐：直接通过 uv run 运行（直接使用 python main.py 会落到 Conda 环境，用不到 .venv 依赖）
uv run main.py

# 手动激活项目虚拟环境（激活后可直接执行 python main.py）
source ./.venv/bin/activate

# 退出虚拟环境
deactivate
```
