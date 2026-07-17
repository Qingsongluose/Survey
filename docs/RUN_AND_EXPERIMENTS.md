# 运行、产物与实验协议

## 1. 零成本离线验证

在 `MESS_paper_aligned_release/MESS` 目录执行：

```powershell
python -m unittest discover -s tests -v
python scripts/experiments/demo_depth_tree.py --output ./new_output/offline_demo
```

第二条命令生成：

- `*_research_tree.json`：机器可读的完整状态；
- `*_research_tree.md`：人工检查父子关系；
- `*_research_tree.mmd`：Mermaid 绘图源。

## 2. 配置和切换 API/模型

直接编辑本地文件：

```text
configs/providers.local.json
```

每个 profile 填写 `api_url`、`api_key` 和 `model`。修改顶层
`active_provider` 可改变默认 profile；也可以在命令中指定：

```powershell
python scripts/experiments/run_tree_retrieval.py --provider ablation_model_1 ...
```

`providers.local.json` 已被 `.gitignore` 排除，运行 manifest 也只记录 profile、URL
和模型名，不记录 key。如果不想把 key 写进 JSON，可以保留 `api_key` 为空，填写
`api_key_env`，再通过同名环境变量提供。

解析优先级为：命令行覆盖值 > profile 中的值 > `api_key_env` > 旧的
`MESS_API_KEY`。可分享的无密钥模板是 `configs/providers.example.json`。

## 3. 只运行真实树检索

本工作区的真实数据库位于 `D:/BJUT/AAAI2027/AutoSurvey/database`。示例：

```powershell
python scripts/experiments/run_tree_retrieval.py `
  --topic "retrieval augmented generation" `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --max_depth 4 `
  --branch_width 2 `
  --node_budget 24 `
  --output ./new_output/real_tree
```

建议先看 JSON 中以下字段再运行全文生成：

- `stats.max_observed_depth`；
- `stats.verified_edge_ratio`；
- 每条 edge 的 `limitation/rationale/relation_score/temporal_status`；
- 每个 node 的 `expansion_status`；
- `expansion_trace` 是否体现 DFS。

使用原 MESS Phase 1/2 检索、仅把 Phase 3 改成树：

```powershell
python scripts/experiments/run_mess_tree_retrieval.py `
  --topic "Vision Transformers for Image Recognition" `
  --provider ablation_model_1 `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --recursive_depth 1 `
  --tree_node_budget 8 `
  --tree_cross_links_per_node 2 `
  --tree_min_cross_link_score 0.75 `
  --output ./new_output/mess_tree
```

此模式重点检查 `from_causal_edge` 和 `causal_edge_support_ratio`；前者为 false
表示该父子关系是 Phase-3 LLM 推断，而不是原 MESS 递归检索直接产生的边。
同时检查 `cross_link_count`、`supporting_node_count` 和
`supplied_causal_relation_coverage`。辅助边不进入深度和 root-to-leaf path。

开启时间分层召回：

```powershell
python scripts/experiments/run_mess_tree_retrieval.py `
  --topic "Vision Transformers for Image Recognition" `
  --provider ablation_model_1 `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --temporal_stratified_retrieval `
  --temporal_candidate_multiplier 20 `
  --temporal_per_stratum 4 `
  --recursive_depth 1 `
  --tree_node_budget 8 `
  --output ./new_output/mess_tree_temporal
```

该运行会额外输出 `*_temporal_retrieval.json`。为了和原始 MESS 做公平对比，
也可以复用原先的 Phase-1 seeds，只在其前面加入时间分层候选：

```powershell
python scripts/experiments/run_mess_tree_retrieval.py `
  --topic "Vision Transformers for Image Recognition" `
  --reuse_phase1_seeds_json ./prior/*_phase1_seeds.json `
  --temporal_stratified_retrieval `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --output ./new_output/mess_tree_temporal_frozen
```

`compare_tree_graph.py` 也接受相同的 temporal 参数，因此 graph/tree 可以共享增强后的
冻结 anchor pool，而不把召回提升错误归因于树结构。

为了在修改解析器后做严格受控重放，可以冻结之前的论文池、causal edges 和 Phase-3
原始响应，不再次调用检索或 LLM：

```powershell
python scripts/experiments/run_mess_tree_retrieval.py `
  --topic "Vision Transformers for Image Recognition" `
  --reuse_pool_json ./prior/*_research_tree.json `
  --reuse_causal_edges_json ./prior/*_mess_causal_edges.json `
  --reuse_phase3_response_json ./prior/*_research_tree.json `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --output ./new_output/reparsed
```

## 4. 生成一篇树模式综述

```powershell
python main.py `
  --topic "retrieval augmented generation" `
  --retrieval_mode tree `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --tree_max_depth 4 `
  --tree_branch_width 2 `
  --tree_node_budget 24 `
  --tree_context_papers 12 `
  --saving_path ./new_output/tree_run
```

默认不允许未验证边。只有为了诊断 API 格式不稳定时才考虑 `--tree_allow_unverified_fallback`，正式实验不建议开启。

## 5. 原 MESS 图基线

```powershell
python main.py `
  --topic "retrieval augmented generation" `
  --retrieval_mode graph `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --saving_path ./new_output/graph_run
```

## 6. 公平的 graph/tree 对照

不要分别独立运行两次 Phase 1，否则 anti-drift LLM 的随机性会导致种子论文不同。使用：

```powershell
python scripts/experiments/compare_tree_graph.py `
  --topic "retrieval augmented generation" `
  --db_path "D:/BJUT/AAAI2027/AutoSurvey/database" `
  --initial_num 30 `
  --context_papers 12 `
  --output ./new_output/comparison
```

该脚本固定：

- 同一 Phase-1 seed pool；
- 同一模型和 API；
- 同一 subsection 长度；
- 同一每小节证据论文上限。

仍需控制：模型版本、temperature、运行日期和至少三个随机重复。当前 outline/writer 中部分 temperature 为 1，因此单次结果不能作为论文结论。

## 7. 推荐的消融顺序

在相同节点预算下依次比较：

1. 原 MESS graph；
2. tree，但关闭路径路由，使用树论文 flat pool；
3. DFS tree + 1 path；
4. DFS tree + 2 paths；
5. depth 2/3/4；
6. width 1/2/3；
7. relation judge on/off；
8. DFS 与 greedy/beam，在同样 LLM 调用预算下比较。

至少报告：

- 检索：有效边比例、时间倒序率、重复论文率、最大深度、平均路径长、每个有效节点的 API 调用数；
- 结构：outline 与路径的一致性、不同小节证据重叠率；
- 生成：citation precision/recall、MESS 的 IV/SC/RG、人工判断的技术深度和错误因果关系数；
- 成本：token、时间、峰值上下文论文数。

关键判据不是“树画得更好看”，而是在相同检索与上下文预算下，树是否提高技术演化解释并降低无关/重复证据。
