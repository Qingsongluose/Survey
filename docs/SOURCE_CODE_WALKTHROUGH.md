# 源码逐文件讲解与调用关系

## 1. 从入口看完整调用链

树模式的主调用顺序：

```text
main.py / MESSEngine.generate_survey
  ├─ EvolutionaryResearcher.phase1_anti_drift_expansion
  ├─ DepthFirstTreeResearcher.build
  │    ├─ ResearchTree.add_root / add_child / validate
  │    ├─ database.get_ids_with_scores_from_queries
  │    └─ APIModel.chat（抽 limitation + 判断 solution）
  ├─ ResearchTree.write_artifacts
  ├─ TreeEvidenceRouter
  ├─ outlineWriter.draft_outline
  │    └─ TreeEvidenceRouter.select（按 section description 选路径）
  ├─ subsectionWriter.write
  │    └─ TreeEvidenceRouter.select（按 subsection description 选路径）
  └─ citation / optional illustration / LaTeX
```

图模式走原始 `EvolutionaryResearcher.retrieve -> EvolutionaryGraphBuilder.build`，随后进入同一个 `outlineWriter` 和 `subsectionWriter`。

`mess_tree` 模式走原始 `EvolutionaryResearcher.retrieve -> EvolutionaryTreeBuilder.build`：
检索池和 causal edges 与 MESS 一致，Phase 3 输出唯一父节点、时间有效的论文树。

## 2. 原 MESS 源码在做什么

### `main.py`

原作用：配置所有 agent，并串联检索、graph builder、outline、writer、illustrator、LaTeX。

本次修改：

- `MESSConfig` 增加树深度、根数、宽度、节点预算、关系阈值、路径数和局部上下文预算；
- `retrieval_mode` 在 `tree` 与 `graph` 间切换；
- 树模式直接使用 `ResearchTree`，不再调用 graph builder；
- 保留 outline 的 `Description:`。原代码在写作前删除这些行，会让小节证据查询退化成很短的标题；
- 输出名显式带 `_tree` 或 `_graph`，防止覆盖；
- 返回产物路径和论文数量，便于脚本记录实验 manifest。

### `src/agents/researcher.py`

原 Phase 1：

1. 对 topic 取初始论文；
2. 把题目交给 LLM critic，补三个缺失方向查询；
3. 合并去重成为 anchor pool。

原 Phase 2：

1. 仅取 `anchor_ids[:5]` 作为当前层；
2. 每篇论文让 LLM 生成两个查询，但不保存具体 limitation；
3. 每层末尾又截成 `next_layer_ids[:5]`；
4. 返回论文集合与轻量 causal edge 列表。

这实质是固定深度的按层扩展，不是可持续维护的树。本次没有改它的基线行为，只增加 `seed_ids` 参数，使 graph/tree 能共享同一 Phase-1 论文池。

可选的时间分层入口是 `phase1_anti_drift_expansion(..., temporal_stratified=True)`，
以及对冻结 seeds 使用的 `augment_anchors_with_temporal_strata`：

1. 先对主题做较大的 FAISS shortlist（默认 `initial_num * 20`）； 
2. 按候选年份分为 foundation、development、recent；
3. 用 `topic_relevance`、后续论文 `future_support` 和分支内多样性选每层配额；
4. 将 foundation → development → recent anchors 放到列表前面；
5. 继续执行原 MESS Phase 2，因此 `anchor_ids[:5]` 会优先扩展早期论文。

选择记录写入 `last_temporal_metadata`，包括 FAISS rank、年份、分层、相关性和后续
支持度，不把“按时间选中”变成不可审计的硬编码规则。

### `src/agents/graph_builder.py`

读取论文题目、日期和 causal edges，让 LLM 重新生成 3–5 个 branch。输出只是 `{branch_name: [title]}`：

- 一篇论文理论上可被 LLM 重复放置；
- 原 limitation、检索分和停止原因没有进入结构；
- 每次重新调用可能改变分组。

它在 `graph` 基线中保持不变，树模式绕过它。

### `src/agents/outline_writer.py`

分四步：粗 outline、合并 outline、为各 section 展开 subsection、最终去重编辑。

原问题是 subsection 阶段重新对全库搜索 50 篇，前面的结构化检索会被稀释。本次增加：

- `candidate_pool`：图模式至少只在检索池中做语义重排；
- `evidence_selector`：树模式直接调用路径路由器；
- section 的 description 作为路径选择 query。

### `src/agents/writer.py`

解析 outline，为每个 subsection 选择论文、并行调用模型写作，最后把题目引用映射成编号。

原 `_select_rag_ids` 做法是“全库搜索后与 pool 求交，不够再按原顺序填满”。当 `rag_num` 大于 pool 时，每个小节最终看到几乎全部论文。本次改为：

- 图模式使用 `database.rank_ids_by_query`，直接在 pool 内排序；
- 树模式调用 `TreeEvidenceRouter.select`，选择完整路径；
- tree context 默认封顶 12 篇。

`refine_subsections` 在原 release 中仍只是 `deepcopy`，没有真正二次 refinement。本轮没有扩展它，因为当前研究变量应集中在检索结构。

### `src/database.py`

原作用：加载 nomic embedding、537,665 篇论文元数据和 title/abstract FAISS 索引，提供题目、摘要、正文和日期读取。

新增接口：

- `get_ids_with_scores_from_query/queries`：不再丢弃 FAISS 原始分；
- `search_index_with_scores`：返回 `(paper_id, score)`；
- `rank_texts_by_query`：对少量路径文本做 cosine 排序；
- `rank_ids_by_query`：缓存树内论文向量，直接在候选 pool 中 cosine 排序。

原 `get_ids_from_query/queries` 的返回格式没有变化，所以旧代码兼容。

### `src/model.py`

封装 OpenAI-compatible chat API、重试和双线程 batch。树研究器沿用它，没有引入新的模型 SDK。

### `src/provider_config.py` 与 `configs/providers.local.json`

统一解析可切换的 API/model profile。主程序、检索脚本和 graph/tree 对照脚本都使用
同一入口。`ProviderSettings.api_key` 不参与公开序列化；实验 manifest 通过
`public_dict()` 只保存 provider 名、URL 和模型名。本地 JSON 被 `.gitignore` 排除。

### `src/prompt.py`

保存 outline 与 subsection 写作模板。本轮树相关 prompt 放在 `tree_researcher.py` 内，因为它们与树状态字段一一对应；原写作 prompt 保持不变。

### `src/agents/illustrator.py` 与 `src/latex_converter.py`

分别负责可选示意图和 Markdown→LaTeX。两者位于检索实验变量之后，本轮未改。

## 3. 新增源码在做什么

### `src/research_tree.py`

核心数据层。

- `PaperNode`：论文节点状态；
- `TreeEdge`：可审计 limitation→solution 关系；
- `ResearchTree.add_root/add_child`：写入时强制唯一父节点；
- `validate`：检查父节点、深度、根和预算不变量；
- `root_to_leaf_paths`：生成完整演化轨迹；
- `stats`：节点、边、深度直方图、平均路径长、验证边比例；
- `to_outline_instruction`：把路径变成 outline 可消费的机制性指令；
- `write_artifacts`：同时写 JSON、Markdown 和 Mermaid。

此文件不依赖 torch、FAISS 或 API，因此可以单独测试和后续做 schema migration。

### `src/agents/tree_researcher.py`

算法层。

- `_extract_limitation`：每个节点抽一个技术 limitation、依据和查询；
- `_retrieve_candidates`：多 query 搜索、去重、过滤已见论文和已知时间倒序；
- `_judge_solutions`：一次 prompt 批量判断候选是否直接解决 limitation；
- `_select_hybrid_roots`：在完整 Phase-1 pool 上结合主题相关性、后续支持、时间余量和 embedding MMR；
- `_expand_depth_first`：递归完成第一个子树后才处理兄弟节点；
- `build`：冻结配置、均分根预算、验证并返回树。

当 relation judge 返回合法空列表时，节点停止。只有显式设置 `--tree_allow_unverified_fallback`，API JSON 格式失败时才会接入未验证边；默认关闭。

### `src/agents/tree_builder.py`

MESS-style Phase-3 树构造器。输入原 MESS 的论文池、日期、摘要片段和 causal edges，
一次 LLM 调用输出技术分支、每篇核心论文的唯一父节点以及单独的 cross-links。解析器
去除重复/虚构 ID，拆除时间倒序边和循环，限制节点预算与深度；JSON 失败时回退到原
causal edges。每条主边和辅助边都标记是否精确复用了原 MESS edge。未被选作主边的
MESS causal edge 会优先转为辅助边；LLM 新推断的辅助边只有超过阈值才保留。辅助关系
另一端未进入主树时，创建 `supporting_node`，不占主树节点预算。

### `src/tree_evidence.py`

生成层与树的适配器。

- 初始化时枚举 root-to-leaf paths，并把节点、边和 rationale 合成路径文档；
- `select(query, num)` 先选择最相关的若干完整路径，再补入有限个直接 cross-link 邻居，
  不沿辅助边递归扩展，最后才用主树论文语义排序补足预算；
- 返回仍是 `List[paper_id]`，所以 outline/writer 不需要理解树内部结构。

### `tests/test_research_tree.py`

不连接网络、不加载真实模型：

- 检查唯一父节点、深度和序列化；
- 验证 `root→A→A2→B→B2` 的 DFS 扩展顺序；
- 验证比父论文更早的候选被过滤；
- 验证小节选择得到完整 root-to-leaf path；
- 验证三种树产物可读。

### `scripts/experiments/demo_depth_tree.py`

五篇 toy 论文的零成本演示。用于检查算法和产物格式，不代表真实质量结果。

### `scripts/experiments/run_tree_retrieval.py`

连接真实数据库和 API，但只执行 Phase 1 + 建树，不生成综述。适合先检查边质量、深度和停止原因。

### `scripts/experiments/compare_tree_graph.py`

先执行一次 Phase 1 并保存 `frozen_phase1_seeds.json`，再让 graph/tree 使用完全相同的种子、模型和每小节上下文论文数完成生成，最后写 comparison manifest。

## 4. 一次树扩展的源码数据流

```text
PaperNode(parent)
  -> limitation JSON
     {limitation, evidence, queries}
  -> FAISS scored candidates
  -> reciprocal-rank merge + temporal filter
  -> relation judge JSON
     {paper_id, score, rationale}
  -> TreeEdge(parent, child, limitation, rationale, scores)
  -> PaperNode(child)
  -> recursive DFS(child)
```

如果某一步失败，节点通过 `expansion_status` 记录停止位置，不会只留下一个无法解释的短树。
