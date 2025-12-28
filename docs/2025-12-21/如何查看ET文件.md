# 如何查看 .et (Execution Trace) 文件

## .et 文件是什么？

`.et` 文件是 **Chakra Execution Trace** 格式的二进制文件，采用 Protocol Buffers (protobuf) 编码。它包含了一个完整的执行追踪，记录了每个操作节点（计算、通信等）及其依赖关系。

## 文件结构

每个 .et 文件包含一系列的 **Node** 消息，每个 Node 表示一个操作：

```
[ Node 0 ] [ Node 1 ] [ Node 2 ] ... [ Node N ]
    |          |          |              |
  METADATA   COMP      COMM           COMP
```

## 节点类型

从您生成的文件来看，主要包含：

1. **METADATA_NODE** (Type 1) - 元数据节点，记录版本信息
2. **COMP_NODE** (Type 4) - 计算节点，包含：
   - `num_ops`: 计算量（FLOPs）
   - `tensor_size`: 张量大小（bytes）
3. **COMM_COLL_NODE** (Type 7) - 集合通信节点，包含：
   - `comm_type`: 通信类型（ALL_REDUCE, ALL_GATHER等）
   - `comm_size`: 通信数据量（bytes）
   - `comm_group`: 通信组ID

## 方法 1: 使用文本编辑器查看（简要信息）

虽然 .et 是二进制文件，但您可以用 `strings` 命令查看其中的文本信息：

```bash
strings generated_attn_8npu/attention_tp8.0.et | head -50
```

可以看到节点名称，例如：
- `mb0.transformer.0.input_norm.y@0_COMP`
- `mb0.transformer.0.mha.wqkv@0_COMP`
- `mb0.transformer.0.mha.q@0_COMP`

## 方法 2: 使用 Python 手动解析

由于 protobuf 解析可能有版本兼容问题，这里提供一个简单的分析方法：

```bash
# 查看文件大小
ls -lh generated_attn_8npu/*.et

# 查看节点名称（最直接的方法）
strings generated_attn_8npu/attention_tp8.0.et | grep "@0"
```

## 方法 3: 查看生成日志

从您运行 main.py 时的输出可以看到关键信息：

```
Assembling MoE attention-only model
MoE attention-only model: Distributing
MoE attention-only model: Converting Chakra
empty_comp_nodes: 42  -> 11 -> 5
MoE attention-only model: reading out
```

## 实际查看示例

让我们查看您生成的文件中的关键信息：

### 查看所有节点名称

```bash
cd /home/tim/home/symbolic_tensor_graph_picasso
strings generated_attn_8npu/attention_tp8.0.et | grep -E "@[0-9].*COMP|@[0-9].*COMM" | head -20
```

### 查看计算节点（包含 COMP）

```bash
strings generated_attn_8npu/attention_tp8.0.et | grep "COMP" | head -10
```

### 查看通信节点（包含 COMM）

```bash
strings generated_attn_8npu/attention_tp8.0.et | grep "COMM" | head -10
```

## 关键执行流程（根据您的配置）

您的配置（TP=8, moe_attention）会产生如下执行流程：

```
1. METADATA 节点
   - 记录 schema 和版本信息

2. Input Embedding 
   mb0.in_emb.y@0_COMP
   ↓
3. Attention 层（重复 num_stacks 次）
   a) LayerNorm
      mb0.transformer.0.input_norm.y@0_COMP
      ↓
   b) Q/K/V 投影
      mb0.transformer.0.mha.wqkv@0_COMP (合并的权重乘法)
      ↓
      mb0.transformer.0.mha.q@0_COMP (切片得到 Q)
      mb0.transformer.0.mha.k@0_COMP (切片得到 K)  
      mb0.transformer.0.mha.v@0_COMP (切片得到 V)
      ↓
   c) Attention 计算
      mb0.transformer.0.mha.attn_kernel.*
      ↓
   d) 输出投影
      mb0.transformer.0.mha.wo@0_COMP
      ↓
   e) ALL_REDUCE 通信（TP维度同步）
      mb0.transformer.0.mha.*_X1_COMM
      ↓
   f) Residual Add
      mb0.transformer.0.mha_res.y@0_COMP

4. Output Embedding
   mb0.out_emb.y@0_COMP
   ↓
5. Loss 计算
   mb0.loss.*
```

## 每个 GPU 的差异

8 个 GPU（TP=8）的差异主要在于：

### GPU 0-7 的分工

- **Q 投影**：每个 GPU 计算 Head/8 = 64/8 = 8 个头
- **K/V 投影**：每个 GPU 计算 KVHead/8 = 4/8 = 0.5 个头（实际是每2个GPU共享1个KV头）
- **Attention 计算**：各自计算自己的8个Q头
- **通信**：通过 ALL_REDUCE 在 TP 组内同步结果

### 对比不同 GPU 的文件

```bash
# 查看 GPU 0 的节点
strings generated_attn_8npu/attention_tp8.0.et | grep "COMP" | wc -l

# 查看 GPU 7 的节点
strings generated_attn_8npu/attention_tp8.7.et | grep "COMP" | wc -l

# 应该是相同的数量（因为是数据并行）
```

## 方法 4: 使用 ASTRA-sim 查看

ASTRA-sim 可以读取这些文件并模拟执行：

```bash
# 准备配置文件（需要您创建）
# - system.txt: 硬件性能
# - network.json: 网络拓扑
# - memory.json: 内存配置

# 运行模拟
AnalyticalAstra \
    --workload-configuration=generated_attn_8npu/attention_tp8 \
    --system-configuration=configs/system.txt \
    --network-configuration=configs/network.json \
    --remote-memory-configuration=configs/memory.json
```

ASTRA-sim 会输出：
- 每个节点的执行时间
- 通信时间 vs 计算时间
- 网络利用率
- 总周期数

## 统计信息估算

根据您的配置，每个 GPU 的追踪文件应该包含：

```
文件大小: ~13 KB (您的实际文件)

估计节点数量:
- METADATA: 1 个
- Input Embedding: ~5 个节点
- Attention: 
  * LayerNorm: 2-3 个节点
  * QKV 投影: 10-15 个节点
  * Attention 计算: 5-8 个节点
  * 输出投影: 5-8 个节点
  * 通信节点: 5-10 个节点
  * Residual: 2-3 个节点
- Output Embedding: ~5 个节点
- 总计: 约 40-60 个节点

计算量（每个GPU）:
- Q 投影: Batch×Seq×Dmodel×(Dmodel/Head)×(Head/TP)
  = 1×1024×4096×64×8 = 2.15 GFLOP
- Attention: 约 4-6 GFLOP
- 输出投影: 约 2 GFLOP
- 总计: 约 10-15 GFLOP per GPU

通信量（每个GPU）:
- ALL_REDUCE: tensor_size × (通信次数)
- 估计: 几十 MB 到 几百 MB
```

## 方法 5: 快速查看节点列表

运行以下命令获取所有操作的名称：

```bash
cd /home/tim/home/symbolic_tensor_graph_picasso

# 提取所有节点名称
strings generated_attn_8npu/attention_tp8.0.et | \
    grep -E "transformer|emb|loss" | \
    grep -v "MicroBatch" | \
    head -30
```

## 理解输出的 JSON 文件

同时生成的 `attention_tp8.json` 文件定义了通信组：

```bash
cat generated_attn_8npu/attention_tp8.json | python3 -m json.tool
```

输出示例：
```json
{
  "1": [0],
  "2": [1],
  ...
  "9": [0, 1, 2, 3, 4, 5, 6, 7],  // TP 通信组：所有8个GPU
  ...
}
```

通信组 9 对应的是 TP 维度的 ALL_REDUCE，包含所有 8 个 GPU。

## 总结

对于您生成的 `.et` 文件：

1. **快速查看**：使用 `strings` 命令
   ```bash
   strings generated_attn_8npu/attention_tp8.0.et | grep "@0" | less
   ```

2. **统计信息**：查看文件大小和节点数量
   ```bash
   ls -lh generated_attn_8npu/*.et
   ```

3. **详细分析**：使用 ASTRA-sim 进行完整模拟

4. **对比 GPU**：比较不同 GPU 的 trace 文件（应该是相同的，因为是对称的并行）

## 下一步

您现在可以：
1. 将这些 trace 文件用于 ASTRA-sim 模拟
2. 在不同的网络拓扑上测试性能
3. 比较不同并行策略（TP=4 vs TP=8）的效果
4. 分析通信开销和计算时间的比例

