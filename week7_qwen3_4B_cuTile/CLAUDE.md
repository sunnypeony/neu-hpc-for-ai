# 项目规则

## 目标
用 CUDA Tile C++ 实现 Qwen3 的批量推理引擎（HPC 课程作业）。
参考实现：HF transformers 的 modeling_qwen3.py。

## 工作流（每个模块都按这个流程）
1. generate_<module>_test.py：随机权重跑 HF 模块，按现有 schema 写入 SQLite
2. qwen3_<module>.cu：CUDA Tile C++ 实现，编译成共享库
3. run_<module>.py：调用共享库，和数据库中的期望输出比对
4. modal_<module>.py：在 Modal GPU 上编译并运行测试
以 Qwen3MLP 的四个文件为结构模板，尽量复用代码。

## 硬性要求
- 所有计算在 CUDA Tile kernel 中完成，不得调用 torch/cuBLAS 做模型计算
- attention 必须是单个融合 kernel（flash attention，online softmax）
- 所有模块支持 batch（batch 维度 + padding mask）
- 生成参考数据时 HF 使用 attn_implementation="eager"
- CUDA Tile API 以 docs/cutile/ 和现有 .cu 文件为准，不确定的 API 不要猜

## 代码风格
- 简短、直白、可读；一行一个赋值；不加多余的防御性检查
- 不加调试、实验追踪等额外基础设施

## Git
- 每个阶段一个新分支，命名 stage-<N>-<name>
- 通过 PR 提交，不得直接推送到默认分支

## 每个阶段结束时，按以下格式输出交接报告
（见下方模板）

```
## 交接报告：<分支名>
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
- 分支：...
- PR：<链接>
```
