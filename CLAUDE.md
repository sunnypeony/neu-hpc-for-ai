# 项目规则

## 目标
用 CUDA Tile C++ 实现 Qwen3 的批量推理引擎（HPC 课程作业）。
参考实现：HF transformers 的 modeling_qwen3.py。

## 仓库现状（stage-0 调查结论）
- 开发基线分支：`week7_qwen3_4B_cuTile`。其余内容只有 `week_01/`（C + pthread 矩阵乘法作业）和 `.github/workflows/c-cpp.yml`（只构建 week_01，只在 main 上触发）。
- 以下内容**尚不存在**，需在后续阶段创建，不要假设它们已有：
  - SQLite schema / SQLAlchemy 模型
  - Qwen3MLP 的四个模板文件
  - 任何 `.cu` 文件、`docs/cutile/` 文档
- 本作业的代码放在 `week7_qwen3_4B_cuTile/` 下（与 `week_01/` 的按周目录约定一致）。

## 目录约定（week7_qwen3_4B_cuTile/）
```
db.py                       # SQLAlchemy 模型 + SQLite 读写，所有模块共用
generate_<module>_test.py   # 随机权重跑 HF 模块，写入 SQLite
qwen3_<module>.cu           # CUDA Tile C++ 实现，编译为 lib<module>.so
run_<module>.py             # ctypes 加载 .so，读库、运行、比对
modal_<module>.py           # Modal GPU 上编译并运行 run_<module>.py
```

## 工作流（每个模块都按这个流程）
1. generate_<module>_test.py：随机权重跑 HF 模块，按 `db.py` 中的 schema 写入 SQLite
2. qwen3_<module>.cu：CUDA Tile C++ 实现，编译成共享库（`extern "C"` 导出 host 入口）
3. run_<module>.py：调用共享库，和数据库中的期望输出比对
4. modal_<module>.py：在 Modal GPU 上编译并运行测试
第一个模块是 Qwen3MLP，它的四个文件和 `db.py` 是之后所有模块的结构模板，尽量复用代码。

## 硬性要求
- 所有计算在 CUDA Tile kernel 中完成，不得调用 torch/cuBLAS 做模型计算
- attention 必须是单个融合 kernel（flash attention，online softmax）
- 所有模块支持 batch（batch 维度 + padding mask）
- 生成参考数据时 HF 使用 attn_implementation="eager"
- CUDA Tile API 以 docs/cutile/ 和现有 .cu 文件为准，不确定的 API 不要猜
  - 目前 docs/cutile/ 为空：写第一个 kernel 前，先把官方 CUDA Tile C++ 文档/示例放进 docs/cutile/，或向用户索要

## 环境
- 本地（云端容器）无 GPU、无 nvcc：.cu 只能在 Modal 上编译运行
- 本地 Python 3.13；torch / transformers 未预装（可 pip 安装）；sqlalchemy、modal 需 pip 安装
- Modal 需要 `modal token new` 或环境变量 MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
- `gh` CLI 在本环境不可用，GitHub 操作用 GitHub MCP 工具

## 代码风格
- 简短、直白、可读；一行一个赋值；不加多余的防御性检查
- 不加调试、实验追踪等额外基础设施

## Git
- 每个阶段一个新分支，命名 stage-<N>-<name>，从 `week7_qwen3_4B_cuTile` 拉出
- 通过 PR 合入 `week7_qwen3_4B_cuTile`，不得直接推送到默认分支（main）
- 每个阶段结束时更新 PROGRESS.md

## 每个阶段结束时，按以下格式输出交接报告
```
## 交接报告：stage-<N>-<name>
### 完成内容
- ...
### 新增/修改文件
- path：作用
### 测试结果
- 本地：...
- Modal：...（GPU 型号、最大误差、是否通过）
### 已知问题 / 未验证的假设
- ...
### 下一阶段建议
- ...
### 分支与 PR
- 分支：stage-<N>-<name>
- PR：<链接>
```
