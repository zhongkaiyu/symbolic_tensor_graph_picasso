# CSV 文件与计算图生成完全指南

## ? CSV 文件的作用

CSV 文件是 STG 的 **核心配置文件**，它们以**声明式**的方式定义：
1. **计算图的结构**（节点和边）
2. **张量的形状**（符号表达式）
3. **并行策略**（分片标记）
4. **操作类型**（Matmul, Add, Slice等）
5. **梯度关系**（反向传播图）

**类比**：CSV 文件就像建筑图纸，描述了模型的"蓝图"，代码根据这些蓝图自动"建造"出实际的计算图。

---

## ? CSV 文件格式详解

### 标准列定义

```csv
id,require_grads,x1,x2,op_type,op_attr,x1_shape,x1_hidden,x2_shape,x2_hidden,grad_of,extra_attr
```

| 列名 | 类型 | 含义 | 示例 |
|------|------|------|------|
| **id** | string | 张量的唯一标识符 | `q`, `k`, `v`, `attn` |
| **require_grads** | Y/N | 是否是可训练参数 | `Y` (权重), `N` (激活) |
| **x1** | string | 第一个输入张量的ID | `x` (输入) |
| **x2** | string | 第二个输入张量的ID | `wq` (权重) |
| **op_type** | string | 操作类型 | `M` (Matmul), `A` (Add), `SLICE` |
| **op_attr** | string | 操作属性/参数 | `"bsm,mnh->bsnh"` (einsum) |
| **x1_shape** | string | x1 的形状（符号表达式） | `"Batch, Seq, Dmodel"` |
| **x1_hidden** | int | x1 的分片标记 | `1` (标准), `[tp]` (TP分片) |
| **x2_shape** | string | x2 的形状 | `"Dmodel, Dmodel/Head, Head"` |
| **x2_hidden** | int | x2 的分片标记 | `1` |
| **grad_of** | string | 梯度对应的前向张量 | `q` (表示这是 q 的梯度) |
| **extra_attr** | JSON | 额外属性 | `{"data_deps": ["k", "v"]}` |

### 关键概念解析

#### 1. 符号形状 (Symbolic Shape)

```csv
x1_shape: "Batch/dp, (Seq/cp)/tp, Dmodel/1"
```

**含义**:
- `Batch/dp`: Batch 维度被数据并行度 (dp) 切分
- `(Seq/cp)/tp`: Seq 先被 cp 切分，再被 tp 切分
- `Dmodel/1`: Dmodel 完整，不切分

**关键**: 使用 SymPy 符号计算，支持任意数学表达式！

#### 2. 分片标记 (Hidden Dimension)

```csv
x1_hidden: 1        # 标准数据张量
x1_hidden: [tp]     # 在 tp 维度有分片（实际CSV中用 1 表示）
```

**作用**: 标记张量的哪些维度被并行切分，用于自动推断通信操作。

**状态类型**:
- `DUPLICATED` (1): 所有rank都有完整数据
- `PARTITIONED` ([tp]): 数据在 tp 维度被切分
- `PARTIALSUM` ([tp]): 部分和，需要reduce

#### 3. 操作类型 (op_type)

| 代码 | 全名 | 含义 | 示例 |
|------|------|------|------|
| **T** | PlaceHolder | 占位符（输入/权重） | `x`, `wq` |
| **M** | Matmul (Einsum) | 矩阵乘法 | `q = x @ wq` |
| **A** | Add | 逐元素加法 | `res = x + y` |
| **E** | Element | 逐元素操作 | `relu`, `gelu` |
| **I** | Identical | 恒等映射 | 形状变换 |
| **R** | Reshape | 重塑 | `[B,S,H] → [B,S,D]` |
| **SLICE** | Slice | 切片 | `q = qkv[:,:,:,0:8]` |
| **C** | Concat | 拼接 | `cat(q, k, v)` |
| **B** | Broadcast | 广播 | GQA中的KV扩展 |
| **CUSTOM** | Customized | 自定义操作 | Attention核心 |

---

## ? 完整的代码生成流程

### 流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                    1. CSV文件加载                                │
│  TensorGraph.load_tensor_graph("multi_head_attention.csv")      │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│                 2. 解析CSV → 张量节点                            │
│  Tensor.parse_records() → List[Tensor]                          │
│  ├─ 解析符号形状: "Batch, Seq, Dmodel"                          │
│  ├─ 解析分片标记: [tp], [dp]                                    │
│  ├─ 建立依赖关系: x1 → tensor ← x2                              │
│  └─ 标记梯度: grad_of                                            │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│              3. 图变换 - 符号替换                                │
│  ReplicateGraph.apply(graph, "mha.%s")                          │
│  ├─ 为所有张量添加前缀: q → mha.q                               │
│  ├─ 符号替换: Batch → MicroBatch                                │
│  └─ 深拷贝整个图结构                                             │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│              4. 图连接 - 组装模块                                │
│  ConnectGraph.apply([mha, ffn, layernorm], links)               │
│  ├─ links = {"mha.o": "ffn.x", ...}                             │
│  ├─ 合并多个子图                                                 │
│  └─ 建立跨模块的数据流                                           │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│           5. 梯度图生成                                          │
│  GradUpdater.apply(graph)                                        │
│  ├─ 为每个权重创建梯度张量                                       │
│  ├─ 为每个激活创建反向传播节点                                   │
│  └─ 构建完整的前向+反向图                                        │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│         6. 微批次复制                                            │
│  MicroBatchReplicator.apply(graph, symbol_map_value)            │
│  ├─ Batch=32, MicroBatch=8 → 复制4次                            │
│  ├─ 每个微批次独立的前向+反向                                    │
│  └─ 合并所有微批次的梯度                                         │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│      7. 流水线映射 (Pipeline Parallel)                           │
│  _create_pipeline_tensor_map(tensors, pp, num_stacks)           │
│  ├─ transformer.0.* → Stage 0                                   │
│  ├─ transformer.1.* → Stage 1                                   │
│  └─ pipeline_tensor_map = {tensor_id: {pp: stage}}              │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│          8. 图分发 (核心: GraphDistributer)                      │
│  GraphDistributer.apply(graph, symbol_map_value,                │
│                          spatial_dims=[dp,tp,sp],                │
│                          temporal_dims=[pp],                     │
│                          pipeline_tensor_map)                    │
│  ├─ 时间分桶: 按 pp 阶段分组                                     │
│  ├─ 插入Shadow: 跨阶段通信占位符                                 │
│  ├─ 空间复制: 为每个 (dp,tp,sp,pp) rank创建图副本               │
│  └─ 创建通信组: 定义逻辑拓扑                                     │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│       9. 转换Chakra (核心: BundledConvertChakra)                 │
│  BundledConvertChakra.apply(bundled_graph, symbol_map_value)    │
│  ├─ 插入计算节点: COMP_NODE                                      │
│  ├─ 匹配通信: CommunicationMatcher.match_comms()                │
│  ├─ 插入通信节点: ALL_REDUCE, ALL_GATHER, SEND/RECV             │
│  └─ 建立数据依赖: data_deps                                      │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│            10. 输出ET文件                                        │
│  distributed_chakra_graph.readout(filename, Chakra004Backend)   │
│  ├─ 为每个 rank 输出独立的 .et 文件                             │
│  ├─ 输出通信组 JSON 文件                                         │
│  └─ 二进制 Protobuf 格式                                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## ? 具体例子：MHA 的生成过程

### 输入：CSV 文件

**文件**: `sharding_spreadsheets/module/multi_head_attention.csv`

```csv
id,require_grads,x1,x2,op_type,op_attr,x1_shape,x1_hidden,x2_shape,x2_hidden,grad_of
x,N,,,T,,"Batch, Seq, Dmodel",1,,,
wq,Y,,,T,,"Dmodel, Dmodel/Head, Head",1,,,
q,N,x,wq,M,"bsm,mnh->bsnh","Batch, Seq, Dmodel",1,"Dmodel, Dmodel/Head, Head",1,
...
```

### Step 1: 加载CSV

**代码**: `symbolic_tensor_graph/tensor.py:296-338`

```python
@staticmethod
def parse_records(csv_filename):
    df = pd.read_csv(csv_filename, encoding="utf-8")
    tensors = list()
    
    # 逐行解析
    for i in range(df.shape[0]):
        data = np.array(df[i : i + 1]).reshape(-1)
        tensors.append(Tensor._parse_record(data))
    
    # 建立依赖关系
    tensor_id_map_tensor = dict()
    for tensor in tensors:
        tensor_id_map_tensor[tensor.id] = tensor
    
    # 链接 x1, x2 引用
    for tensor in tensors:
        if tensor.x1 is not None:
            tensor.x1 = tensor_id_map_tensor[tensor.x1]  # 字符串 → 对象引用
        if tensor.x2 is not None:
            tensor.x2 = tensor_id_map_tensor[tensor.x2]
    
    return tensors
```

**关键**: 
- 字符串ID (`"x"`) 转换为对象引用 (`tensor.x1 = x_tensor`)
- 建立完整的图结构

### Step 2: 解析单个张量

**代码**: `symbolic_tensor_graph/tensor.py:206-250`

```python
@staticmethod
def _parse_record(terms):
    tensor = Tensor(create_empty=True)
    
    # 1. 解析ID和版本
    tensor.name, tensor.revision = Tensor.parse_id(terms[0])
    # "q@0" → name="q", revision=0
    
    # 2. 是否需要梯度
    tensor.require_grads = terms[1].strip() == "Y"
    
    # 3. 操作类型和属性
    tensor.op_type = terms[4]  # "M" (Matmul)
    tensor.op_attr = terms[5]  # "bsm,mnh->bsnh"
    
    # 4. 解析形状（关键！）
    tensor.x1_shape = Tensor.parse_shape(terms[6])
    # "Batch, Seq, Dmodel" → [Batch, Seq, Dmodel] (SymPy symbols)
    
    tensor.x1_hidden = Tensor.parse_shape(terms[7])
    # "1" → [1]
    # "[tp]" → [tp]  (实际CSV中仍写作1，但在高级模式下可以标记)
    
    # 5. 梯度关系
    if terms[10] is not None:
        tensor.grad_of = Tensor.stringfy_id(...)
    
    return tensor
```

**关键函数: parse_shape**

```python
@staticmethod
def parse_shape(shape):
    if shape is None:
        return None
    shape = str(shape)
    ret = list()
    terms = shape.strip().split(",")
    for term in terms:
        ret.append(Tensor.parse_expr(term))  # "Batch/dp" → SymPy expression
    return ret
```

```python
@staticmethod
def parse_expr(expr):
    expr = str(expr).strip()
    if expr in Tensor._parsed_expr_cache:
        return Tensor._parsed_expr_cache[expr]
    
    # 使用 SymPy 解析符号表达式
    ret = sp.parse_expr(expr)
    Tensor._parsed_expr_cache[expr] = ret
    return ret
```

**示例**:
```python
"Batch/dp" → sp.Symbol('Batch') / sp.Symbol('dp')
"(Seq/cp)/tp" → (sp.Symbol('Seq') / sp.Symbol('cp')) / sp.Symbol('tp')
"Head+2*KVHead" → sp.Symbol('Head') + 2*sp.Symbol('KVHead')
```

### Step 3: 创建TensorGraph

**代码**: `symbolic_tensor_graph/graph/graph.py:94-121`

```python
@classmethod
def load_tensor_graph(cls, csv_filename, json_filename=None):
    # 1. 解析所有张量
    tensors = Tensor.parse_records(csv_filename)
    graph = cls(tensors)
    
    # 2. 加载元数据 (JSON文件)
    if json_filename is None:
        json_filename = csv_filename[:-3] + "json"
    
    f = open(json_filename, "r")
    meta_data = json.load(f)
    # {
    #   "in_tensors": ["x"],
    #   "out_tensors": ["norm"],
    #   "symbols": ["Batch", "Seq", "Dmodel", "Head"]
    # }
    
    # 3. 标记输入输出
    tensor_id_map_tensor = graph.get_tensor_id_map_tensor()
    for tensor_id in meta_data["in_tensors"]:
        graph.in_tensors.append(tensor_id_map_tensor[tensor_id])
    for tensor_id in meta_data["out_tensors"]:
        graph.out_tensors.append(tensor_id_map_tensor[tensor_id])
    
    return graph
```

### Step 4: 图复制和连接

**代码**: `models/stage1/llama_model.py:10-35`

```python
def group_query_attention():
    # 加载两个子图
    GQA_surrounding = TensorGraph.load_tensor_graph(
        "sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv"
    )
    GQA_kernel = TensorGraph.load_tensor_graph(
        "sharding_spreadsheets/module3/tpsp/group_query_attention_kernel_fused.csv"
    )
    
    # 给 kernel 添加前缀
    GQA_kernel = ReplicateGraph.apply(GQA_kernel, "attn_kernel.%s")
    # q → attn_kernel.q
    # k → attn_kernel.k
    
    # 连接两个图
    links = dict()
    links["q"] = "attn_kernel.q"  # surrounding的q输出连到kernel的q输入
    links["k"] = "attn_kernel.k"
    links["v"] = "attn_kernel.v"
    links["attn_kernel.qkv"] = "attn"  # kernel的输出连到surrounding
    
    GQA = ConnectGraph.apply([GQA_surrounding, GQA_kernel], links)
    return GQA
```

**ConnectGraph.apply 实现**:

**代码**: `symbolic_tensor_graph/graph/connect_graph.py`

```python
@classmethod
def apply(cls, graphs, links):
    # 合并所有图的张量
    merged_tensors = list()
    for graph in graphs:
        merged_tensors.extend(graph.tensors)
    
    # 建立ID到张量的映射
    id_map = dict()
    for tensor in merged_tensors:
        id_map[tensor.id] = tensor
    
    # 根据links重新链接
    for from_id, to_id in links.items():
        from_tensor = id_map[from_id]
        to_tensor = id_map[to_id]
        
        # 将 from 的输出连接到 to 的输入
        # 实际实现会找到 to 的占位符输入并替换
        ...
    
    return TensorGraph(merged_tensors)
```

---

## ? 并行策略的实现位置

### 1. TP (Tensor Parallel) 策略

#### CSV 定义

**文件**: `sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv`

```csv
行3: wqkv,Y,,,T,,"Dmodel, Dmodel/Head, (Head+2*KVHead)/tp",1,,,,
     ↑                                       ↑
   权重张量                              TP切分维度

行5: q,N,qkv,,SLICE,"3:Head/tp",...
           ↑         ↑
       SLICE操作    切分尺寸
```

#### 代码实现

**文件**: `symbolic_tensor_graph/ops/slice.py:26-37`

```python
@classmethod
def _eval_impl(cls, tensor):
    terms = tensor.op_attr.split(":")
    axis = int(terms[0])  # 3
    slice_size = sp.parse_expr(terms[1])  # Head/tp = 64/8 = 8
    
    new_shape = copy.deepcopy(tensor.x1_shape)
    new_shape[axis] = slice_size  # 替换第3维为 Head/tp
    
    return new_shape, tensor.x1_hidden, num_ops
```

#### 通信推断

**文件**: `symbolic_tensor_graph/graph/coll_comm_matcher.py:210-322`

```python
@classmethod
def match_comms(cls, from_shape, from_hidden, to_shape, to_hidden, parallel_symbols):
    # 分析输入和输出的并行状态
    from_parallel_dims = cls.get_parallel_dims(from_shape, from_hidden, [dp, tp, sp])
    # {tp: (PARTITIONED, Head/tp), dp: (DUPLICATED, None), sp: (DUPLICATED, None)}
    
    to_parallel_dims = cls.get_parallel_dims(to_shape, to_hidden, [dp, tp, sp])
    # {tp: (DUPLICATED, None), dp: (DUPLICATED, None), sp: (DUPLICATED, None)}
    
    # 决定通信类型
    for parallel_symbol in [dp, tp, sp]:
        from_state = from_parallel_dims[parallel_symbol]
        to_state = to_parallel_dims[parallel_symbol]
        
        if from_state[0] == PARTITIONED and to_state[0] == DUPLICATED:
            # 从分片到完整 → ALL_GATHER
            comms.append((ALL_GATHER, ..., parallel_symbol))
        elif from_state[0] == PARTIALSUM and to_state[0] == DUPLICATED:
            # 从部分和到完整 → ALL_REDUCE
            comms.append((ALL_REDUCE, ..., parallel_symbol))
    
    return comms
```

### 2. DP (Data Parallel) 策略

#### CSV 定义

```csv
x1_shape: "Batch/dp, Seq, Dmodel"
           ↑
       DP切分维度
```

#### 代码实现

**文件**: `symbolic_tensor_graph/graph/graph_distributer.py:126-167`

```python
@classmethod
def _spatial_copy_graphs(cls, buckets, ..., spatial_parallel_dims, symbol_map_value):
    # spatial_parallel_dims = [dp, tp, sp]
    dim = spatial_parallel_dims[0]  # dp
    
    # 递归处理剩余维度
    buckets, ... = cls._spatial_copy_graphs(..., spatial_parallel_dims[1:], ...)
    
    # 为每个 dp rank 创建图副本
    new_buckets = dict()
    for key in buckets.keys():
        for rank in range(symbol_map_value[dim]):  # dp = 4, rank = 0,1,2,3
            new_key = key + ((dim, rank),)
            new_buckets[new_key] = buckets[key]  # 引用复制（优化模式）
    
    return new_buckets
```

**结果**:
```python
# dp=2, tp=2
{
    ((dp,0), (tp,0)): graph_ref,  # 所有rank共享同一个图对象
    ((dp,0), (tp,1)): graph_ref,
    ((dp,1), (tp,0)): graph_ref,
    ((dp,1), (tp,1)): graph_ref,
}
```

### 3. PP (Pipeline Parallel) 策略

#### 代码实现

**文件**: `main.py:71-116`

```python
def _create_pipeline_tensor_map(_tensors, _temporal_parallel_dims, 
                                 _symbol_map_value, num_stacks):
    parallel_dim = _temporal_parallel_dims[0]  # pp
    range_ = _symbol_map_value[parallel_dim]  # pp = 4
    
    # 计算每个阶段包含多少层
    num_stacks_each_stage = [num_stacks // range_] * range_
    # num_stacks=8, range_=4 → [2, 2, 2, 2]
    
    # 累积边界
    for i in range(1, range_):
        num_stacks_each_stage[i] += num_stacks_each_stage[i - 1]
    # [2, 4, 6, 8]
    
    # 为每个张量分配阶段
    for tensor in _tensors:
        if "transformer.0." in tensor.id:
            _tensor_map[tensor.id] = {parallel_dim: 0}  # Stage 0
        elif "transformer.1." in tensor.id:
            _tensor_map[tensor.id] = {parallel_dim: 0}  # Stage 0 (如果2层/阶段)
        elif "transformer.2." in tensor.id:
            _tensor_map[tensor.id] = {parallel_dim: 1}  # Stage 1
        # ...
    
    return _tensor_map
```

**插入Shadow节点**:

**文件**: `symbolic_tensor_graph/graph/graph_distributer.py:54-91`

```python
@classmethod
def _fix_cross_bucket_data_dependancies(cls, buckets, tensor_id_temporal_map):
    for bucket_key in buckets:
        bucket = buckets[bucket_key]
        
        for tensor in bucket:
            # 检查输入是否在当前bucket中
            if tensor.x1 is not None and tensor.x1 not in bucket:
                # x1 在其他阶段！
                remote = tensor.x1
                
                # 创建Shadow占位符
                shadow = cls._create_shadow(remote)
                tensor.x1 = shadow  # 替换为shadow
                bucket.append(shadow)
                
                # 记录远程通信对
                remote_parent_shadow_pairs.append(
                    ((remote_bucket, remote.id), (current_bucket, shadow.id))
                )
    
    return buckets, remote_parent_shadow_pairs
```

---

## ? 追踪特定策略的实现

### 案例：追踪 GQA 中 tp=8, kvhead=4 的实现

#### 步骤 1: 定位 CSV 定义

```bash
cat sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv | grep -A 2 "wqkv"
```

输出:
```csv
wqkv,Y,,,T,,"Dmodel, Dmodel/Head, (Head+2*KVHead)/tp",1,,,,
```

**解读**: `(Head+2*KVHead)/tp = (64+2*4)/8 = 9`

#### 步骤 2: 追踪 SLICE 操作

```bash
grep -A 20 "class Slice" symbolic_tensor_graph/ops/slice.py
```

查看 `_eval_impl` 如何处理 `KVHead/tp = 0.5`。

#### 步骤 3: 追踪通信匹配

```bash
grep -A 50 "def match_comms" symbolic_tensor_graph/graph/coll_comm_matcher.py
```

查看如何从 `PARTITIONED` 推断出 `ALL_GATHER`。

#### 步骤 4: 追踪空间复制

```bash
grep -A 30 "_spatial_copy_graphs" symbolic_tensor_graph/graph/graph_distributer.py
```

查看如何为 8 个 TP ranks 创建图副本。

#### 步骤 5: 运行并查看日志

```bash
python3 main.py --tp 8 --kvhead 4 ... 2>&1 | grep "optimize: spatial copying"
```

输出:
```
optimize: spatial copying ((pp, 0), (ep, 0), (cp, 0)) to ((pp, 0), (ep, 0), (cp, 0), (tp, 0))
optimize: spatial copying ((pp, 0), (ep, 0), (cp, 0)) to ((pp, 0), (ep, 0), (cp, 0), (tp, 1))
...
optimize: spatial copying ((pp, 0), (ep, 0), (cp, 0)) to ((pp, 0), (ep, 0), (cp, 0), (tp, 7))
```

#### 步骤 6: 验证生成的图

```python
python3 << 'EOF'
from symbolic_tensor_graph.graph.graph import TensorGraph
import sympy as sp

# 加载生成的图
graph = TensorGraph.load_tensor_graph("generated_attn_8npu/graph_snapshot.csv")

# 查找特定张量
for tensor in graph.tensors:
    if tensor.name == "k":
        print(f"K tensor shape: {tensor.y_shape}")
        print(f"K tensor hidden: {tensor.y_hidden}")
        
        # 代入具体值
        symbol_map = {sp.Symbol('KVHead'): 4, sp.Symbol('tp'): 8}
        actual_shape = [dim.subs(symbol_map) for dim in tensor.y_shape]
        print(f"Actual shape with tp=8, kvhead=4: {actual_shape}")
EOF
```

---

## ? 关键文件索引

### CSV 文件位置

| 文件 | 功能 | 并行策略 |
|------|------|---------|
| `sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv` | GQA外围 | TP, SP, DP |
| `sharding_spreadsheets/module3/tpsp/group_query_attention_kernel_fused.csv` | GQA核心 | Broadcast |
| `sharding_spreadsheets/module3/tpsp/llama_feed_forward_network.csv` | FFN | TP, SP, DP |
| `sharding_spreadsheets/module3/tpsp/layer_norm.csv` | LayerNorm | DP |
| `sharding_spreadsheets/module3/tpsp/embedding.csv` | Embedding | TP, DP |
| `sharding_spreadsheets/module3/tpsp/residual.csv` | Residual | DP |

### 代码文件位置

| 文件 | 功能 | 关键函数 |
|------|------|---------|
| `symbolic_tensor_graph/tensor.py` | 张量定义和CSV解析 | `parse_records`, `_parse_record` |
| `symbolic_tensor_graph/graph/graph.py` | 图结构和加载 | `load_tensor_graph` |
| `symbolic_tensor_graph/graph/replicate_graph.py` | 图复制 | `apply` |
| `symbolic_tensor_graph/graph/connect_graph.py` | 图连接 | `apply` |
| `symbolic_tensor_graph/graph/grad_updater.py` | 梯度生成 | `apply`, `FSDPWeightGradManager` |
| `symbolic_tensor_graph/graph/graph_distributer.py` | 图分发 (TP/DP/PP) | `apply`, `_spatial_copy_graphs`, `_fix_cross_bucket_data_dependancies` |
| `symbolic_tensor_graph/graph/coll_comm_matcher.py` | 通信匹配 | `match_comms`, `get_parallel_dims` |
| `symbolic_tensor_graph/graph/convert_chakra.py` | 转换Chakra | `apply`, `_insert_comm_x1` |
| `symbolic_tensor_graph/ops/slice.py` | SLICE操作 | `_eval_impl` |
| `symbolic_tensor_graph/ops/einsum.py` | Matmul操作 | `_eval_impl` |
| `models/stage1/llama_model.py` | LLaMA模型组装 | `llama`, `group_query_attention` |
| `models/stage1/moe_model.py` | MoE模型组装 | `feed_forward_network`, `expert_branch` |
| `main.py` | 主入口 | `_create_pipeline_tensor_map` |

---

## ?? 调试和可视化技巧

### 1. 可视化计算图

```python
from symbolic_tensor_graph.graph.graph import TensorGraph

graph = TensorGraph.load_tensor_graph("path/to/file.csv")
graph.visualize("output_graph", format="pdf")
```

生成 PDF 文件，显示所有张量节点和依赖关系。

### 2. 打印张量信息

```python
for tensor in graph.tensors:
    print(f"Name: {tensor.name}")
    print(f"  Op: {tensor.op_type}")
    print(f"  Shape: {tensor.y_shape}")
    print(f"  Hidden: {tensor.y_hidden}")
    print(f"  Requires Grad: {tensor.require_grads}")
    if tensor.x1:
        print(f"  Input 1: {tensor.x1.name}")
    if tensor.x2:
        print(f"  Input 2: {tensor.x2.name}")
    print()
```

### 3. 追踪符号替换

在 `ReplicateGraph.apply` 中添加调试：

```python
print(f"Before: {tensor.name}, shape: {tensor.y_shape}")
# 执行替换
print(f"After: {tensor.name}, shape: {tensor.y_shape}")
```

### 4. 查看通信组

```bash
python3 -m json.tool generated_attn_8npu/attention_tp8.json
```

### 5. 验证符号计算

```python
import sympy as sp

expr = sp.parse_expr("(Head+2*KVHead)/tp")
symbol_map = {sp.Symbol('Head'): 64, sp.Symbol('KVHead'): 4, sp.Symbol('tp'): 8}
result = expr.subs(symbol_map)
print(f"(Head+2*KVHead)/tp with Head=64, KVHead=4, tp=8: {result}")
```

---

## ? 核心设计理念

### 1. 声明式 > 命令式

**CSV 文件声明"是什么"，代码自动推导"怎么做"**

```
不是: for rank in range(8): create_graph_for_rank(rank)
而是: 声明tp=8，代码自动为每个rank生成图
```

### 2. 符号计算 > 具体数值

**使用 SymPy 进行符号推导，支持任意并行配置**

```python
shape = [Batch/dp, Seq/cp, Dmodel]  # 符号形状
# 可以代入任意 dp, cp 值
```

### 3. 拓扑无关 > 拓扑绑定

**只定义逻辑通信组，不涉及物理拓扑**

```python
comm_group = [rank_0, rank_1, rank_2, rank_3]  # 逻辑组
# ASTRA-sim负责映射到物理拓扑
```

### 4. 模块化 > 单体

**每个CSV定义一个小模块，通过ConnectGraph组装**

```python
mha = load("multi_head_attention.csv")
ffn = load("feed_forward_network.csv")
decoder = ConnectGraph.apply([mha, ffn], links)
```

---

## ? 学习路径建议

### 入门 (1-2天)

1. ? 阅读一个简单的CSV文件 (`feed_forward_network.csv`)
2. ? 理解 `id`, `x1`, `x2`, `op_type`, `x1_shape` 的含义
3. ? 运行 `TensorGraph.load_tensor_graph()` 并打印结果
4. ? 可视化生成的图

### 进阶 (3-5天)

1. ? 学习符号计算：SymPy 基础
2. ? 理解分片标记 (`hidden`)
3. ? 追踪 `ReplicateGraph` 和 `ConnectGraph`
4. ? 理解通信匹配机制

### 高级 (1-2周)

1. ? 深入 `GraphDistributer` 的实现
2. ? 理解 Shadow 节点和跨阶段通信
3. ? 学习 Chakra 转换过程
4. ? 自定义新的并行策略

### 专家 (持续)

1. ? 贡献新的模型 CSV
2. ? 优化图生成性能
3. ? 扩展支持新的操作类型
4. ? 与 ASTRA-sim 深度集成

---

## ? 相关文档

- [并行逻辑实现详解.md](./并行逻辑实现详解.md) - 并行策略总览
- [TP在GQA中的权重复制机制.md](./TP在GQA中的权重复制机制.md) - GQA 详解
- [STG与ASTRAsim配合说明.md](./STG与ASTRAsim配合说明.md) - 仿真集成
- [TP_GQA_实现机制总结.md](./TP_GQA_实现机制总结.md) - 快速参考

---

## ? 总结

### CSV 文件 = 模型的"源代码"

```
CSV文件定义:
  ├─ 计算图结构
  ├─ 张量形状（符号）
  ├─ 分片策略（隐式）
  └─ 梯度关系

代码自动推导:
  ├─ 通信操作
  ├─ 图分发
  ├─ Chakra节点
  └─ ET文件
```

### 核心流程: CSV → 图 → 分发 → Chakra → ET

```
CSV文件
  ↓ parse_records
Tensor列表
  ↓ TensorGraph
计算图
  ↓ Replicate + Connect
完整模型
  ↓ GraphDistributer
分布式图 (每个rank一个)
  ↓ BundledConvertChakra
Chakra节点图
  ↓ readout
.et文件 (每个rank一个)
```

### 并行策略通过符号形状实现

```python
# TP: 在head维度切分
shape = [..., Head/tp]

# DP: 在batch维度切分
shape = [Batch/dp, ...]

# PP: 通过pipeline_tensor_map分配
pipeline_tensor_map = {"transformer.0.*": {pp: 0}, ...}
```

这种设计使得 STG 极其灵活和可扩展！

