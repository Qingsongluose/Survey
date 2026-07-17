# MESS 深度优先论文树：方法与架构

## 1. 这次重做的边界

本实现以 `MESS_paper_aligned_release/MESS` 为唯一干净基线，不复制此前实验目录中的 Tree-IR、MVSS 混合树或 notebook 实现。

保留 MESS 的部分：

- Phase 1 语义检索与 anti-drift 查询扩展；
- outline 生成、分小节写作、引用处理、插图和 LaTeX 转换；
- 原 `graph` 模式完整保留，作为同一生成链路上的基线。

替换和新增的部分：

- 用持久化的 limitation-to-solution 论文树替代 Phase 2 的按层递归和 Phase 3 的 LLM 二次归并；
- 用深度优先搜索替代“每层截前 5 篇”的宽度扩散；
- 用路径证据路由替代“每个小节都看到整个论文池”。

本轮仍不做通用 DAG、超图、多智能体、EXP4 或 notebook 的全局比较池。`mess_tree`
只增加受限的稀疏辅助关系层：主树仍然唯一父节点，cross-link 不参与深度、子树遍历
和章节归属，每个目标节点默认最多两条。这样保留次级影响，但不把主干重新耦合成图遍历。

另有独立的 `mess_tree` 实验模式：Phase 1/2 完全使用原 MESS 检索，再像
`EvolutionaryGraphBuilder` 一样通过一次 Phase-3 LLM 调用组织论文，但要求每篇
论文最多一个父节点。树边用 `from_causal_edge` 区分原 MESS 检索边和 Phase-3
新推断边，并报告 `causal_edge_support_ratio`，不与在线 DFS 树混为一个方法。未被选作
主父边的高置信关系存入 `CrossLink`；关系另一端未进入主树时，保存为不占树节点预算的
`supporting_nodes`，只在相关小节有剩余上下文预算时使用。

## 2. 原 MESS 与新树的对应关系

```mermaid
flowchart LR
    Q[Topic] --> P1[MESS Phase 1 anti-drift]
    P1 --> S[Frozen anchor pool]

    S --> G2[Original breadth-layer recursion]
    G2 --> GE[Causal edge list]
    GE --> G3[LLM graph regrouping]
    G3 --> O[Shared outline writer]

    S --> R[Select 3 diverse roots]
    R --> DFS[Depth-first limitation retrieval]
    DFS --> T[Persistent ResearchTree]
    T --> TI[Trajectory instruction]
    T --> ER[Path evidence router]
    TI --> O
    ER --> O

    O --> W[Shared subsection writer]
    ER --> W
    W --> V[Survey + citations + optional figures/LaTeX]
```

两种模式共享 Phase 1、outline 和 writer，因此可在同一模型、同一种子论文、同一上下文论文数下比较，差异集中在结构检索与证据组织。

Phase 1 还可以选择性加入一个共享的历史覆盖通道：

```text
Topic FAISS Top-600
  -> foundation / development / recent strata
  -> relevance + future-support + diversity selection
  -> prepend temporal anchors
  -> original MESS Phase 2 and the chosen Phase 3 structure
```

这是 graph/tree 共用的检索消融，不是树专属启发式；默认关闭以保持原始 MESS baseline。

## 3. 树中究竟存什么

概念上的根是 survey topic；实际可引用节点全部是论文。

`PaperNode` 保存：

- 论文 ID、题目、摘要、日期；
- `depth`、唯一 `parent_id`、所属 `root_id`；
- 检索分、关系判断分；
- 从该论文抽出的主要 limitation、文本依据和后续查询；
- 节点为何停止：深度上限、预算上限、无局限、无合格解等。

`TreeEdge` 保存：

- 父论文和子论文；
- 子论文要回应的具体 limitation；
- 用过的查询；
- 子论文如何回应的机制性 rationale；
- 检索分、直接关系分、是否经 LLM 验证、时间关系状态。

严格不变量：

1. 一篇论文最多一个父节点；
2. 子节点深度必须等于父节点深度加一；
3. 已知日期时，子论文必须晚于父论文；日期缺失记录为 `unknown`，而不是伪造年份；
4. 节点数不得超过预算；
5. LLM 明确返回空解时停止扩展，默认不把纯语义相似论文强行接成边。

辅助层不变量：cross-link 至少一端属于主树、不得重复主树边、不得改变任何节点深度，
每个目标的辅助边数量受限。`supporting_nodes` 的 `depth=-1`，没有父节点和章节归属。

因此 JSON 产物是可恢复、可检查、可追加状态的中间表示，不是只供 prompt 使用的一段临时文字。

## 4. 深度优先算法

每个节点只抽取一个最核心、最具体的 limitation。多个候选后续论文可以用不同机制回应同一个 limitation，所以 `branch_width` 控制同一问题下的替代方案；`max_depth` 控制沿问题链继续追问多少步。

伪代码：

```text
anchors = MESS_phase1(topic)
roots = lexical_diverse_top_roots(anchors, root_num)
split node_budget approximately equally across roots

DFS(parent):
    if depth limit or budget limit: stop
    limitation, evidence, queries = LLM_extract_one_limitation(parent)
    candidates = FAISS_search(queries, branch_width * multiplier)
    candidates = remove_seen_and_time_reversed(candidates)
    children = LLM_keep_direct_solutions(candidates, threshold)
    add children and audited edges
    for child in ranked children:
        DFS(child)  # complete this subtree before expanding the sibling
```

候选合并不直接比较 FAISS 原始距离，因为不同索引度量可能是内积或 L2。实现使用 query 内的 reciprocal rank，并对同时被多个 query 命中的论文加小幅覆盖奖励。FAISS 原始分仍保存在候选记录中用于审计。

根节点使用确定性的 `time_constrained_evolutionary_mmr`：完整 Phase-1 anchor
pool 先过滤 survey/review 与时间余量不足的候选，再按 0.45 主题相关性、0.35
后续语义支持和 0.20 时间余量计分，最后加入 embedding 多样性惩罚。每个分项和
完整 `anchor_ids` 都写入树 JSON，便于冻结候选和做根策略消融。

三个默认控制量体现“深度大于宽度”：

- `tree_max_depth=4`；
- `tree_branch_width=2`；
- `tree_node_budget=24`，且三个根近似均分预算。

深度优先是结构假设，不等于自动得到专业综述。是否更专业仍必须用结构指标、引用正确性和 LLM/human judge 做对照实验。

## 5. 为什么还需要路径证据路由

只建树、不改证据输入，效果通常不会改善：如果树里 24 篇论文仍全部输入每一个小节，局部任务会看到大量无关兄弟分支，局限—解决关系也会丢失。

`TreeEvidenceRouter` 的步骤：

1. 把每条根到叶路径编码成“题目 + 摘要 + limitation + response”的路径文档；
2. 用小节 description 与路径文档做 cosine 相似度排序；
3. 默认取最相关的两条完整路径，先保留路径顺序；
4. 尚有上下文预算时，最多补入两篇与已选路径直接相连的 cross-link 证据，不递归扩展；
5. 仍有预算时，再从主树内做论文级语义补充；
6. 树模式默认每小节最多 12 篇，而不是原 MESS 默认的 60 篇。

这样“深度”不只存在于 JSON 中，而是真正进入 outline 细化和 subsection 写作。

## 6. 可维护性设计

- 原 graph 文件不删除；`--retrieval_mode graph` 可随时回退。
- 树算法只依赖 `model.chat` 和数据库的公开检索/元数据接口，可用 fake model/database 做离线测试。
- 树在完整综述生成前就写出 JSON、Markdown、Mermaid；后续写作失败也不会丢失检索结果。
- 每种停止原因写回节点，方便统计是 API 失败、关系不足、时间过滤还是预算不足。
- `schema_version` 为后续迁移预留版本号。
- 主树边与 `cross_links` 分开序列化；移动或删除子树只依据主树边。

## 7. 当前需要实验验证的假设

1. 更长的有效 root-to-leaf path 是否提高 in-depth comparison；
2. 路径路由是否比 flat pool 降低重复引用并提高证据相关性；
3. `depth=4,width=2` 是否优于相同 24 节点预算下的 greedy/beam/breadth；
4. relation judge 阈值 0.45 是否过松；
5. 三个词面多样化根是否足够，还是要换 embedding MMR；
6. 日期缺失时允许边通过，会不会引入时间倒序噪声。

这些问题属于实验结论，当前代码没有把它们写成既定事实。

当前 CV smoke test 中，原始主题查询的 ViT、DeiT、Swin FAISS 排名为
228/174/144，均不在原始 Top-30。开启时间分层后选入了 ViT 和 DeiT，并让它们
进入 Phase 2 前五个 anchor；Swin 仍未选入。因此该通道改善了历史召回，但还不能
替代 landmark/citation-aware 召回。
