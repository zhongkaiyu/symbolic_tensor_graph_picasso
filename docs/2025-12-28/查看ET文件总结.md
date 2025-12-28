# .et 文件查看总结

## 您生成的文件分析

### 基本信息
- **文件数量**: 8 个（每个 GPU 一个）
- **文件大小**: 约 13 KB 每个
- **配置**: TP=8, moe_attention, 1 层
- **总节点数**: 约 44 个（37 个计算 + 7 个通信）

### 文件列表
```
generated_attn_8npu/
├── attention_tp8.0.et    (GPU 0 的追踪)
├── attention_tp8.1.et    (GPU 1 的追踪)
├── attention_tp8.2.et    (GPU 2 的追踪)
├── attention_tp8.3.et    (GPU 3 的追踪)
├── attention_tp8.4.et    (GPU 4 的追踪)
├── attention_tp8.5.et    (GPU 5 的追踪)
├── attention_tp8.6.et    (GPU 6 的追踪)
├── attention_tp8.7.et    (GPU 7 的追踪)
└── attention_tp8.json    (通信组配置)
```

## 查看方法

### 方法 1: 使用简单脚本（推荐）

```bash
./view_et_simple.sh generated_attn_8npu/attention_tp8.0.et
```

输出：
- 文件大小
- 计算节点列表
- 通信节点列表
- 执行流程

### 方法 2: 使用 strings 命令

```bash
# 查看所有节点名称
strings generated_attn_8npu/attention_tp8.0.et | grep "_COMP$\|_COMM$"

# 只看计算节点
strings generated_attn_8npu/attention_tp8.0.et | grep "_COMP$"

# 只看通信节点
strings generated_attn_8npu/attention_tp8.0.et | grep "COMM$"
```

### 方法 3: 查看通信组

```bash
# 格式化显示
python3 -m json.tool generated_attn_8npu/attention_tp8.json

# 或者直接查看
cat generated_attn_8npu/attention_tp8.json
```

关键通信组：
- **组 9: [0,1,2,3,4,5,6,7]** - TP 维度的 ALL_REDUCE 通信组

## 执行流程解析

根据您的文件内容，执行流程如下：

### 前向传播（Forward Pass）

```
1. Input Embedding
   in_emb.y@0
   ↓
2. LayerNorm (输入归一化)
   transformer.0.input_norm.y@0_COMP
   ↓
3. QKV 投影
   transformer.0.mha.qkv@0_COMP
   ├→ transformer.0.mha.qkv@0_X1COMM  (通信)
   ↓
4. 分离 Q, K, V
   ├→ transformer.0.mha.q@0_COMP
   ├→ transformer.0.mha.k@0_COMP
   └→ transformer.0.mha.v@0_COMP
   ↓
5. Attention 计算
   transformer.0.mha.attn_kernel.qkv@0_COMP
   ↓
6. 输出投影
   transformer.0.mha.o1@0_COMP
   ├→ transformer.0.mha.o@0_X1COMM  (ALL_REDUCE)
   ↓
7. Residual 连接
   transformer.0.mha_res.y@0
   ↓
8. Output Embedding
   out_emb.y@0
```

### 反向传播（Backward Pass）

```
1. Loss 梯度
   loss.dy@0
   ↓
2. Output Embedding 梯度
   out_emb.dy@0
   ├→ out_emb.w@1_X2_COMM  (权重梯度通信)
   ↓
3. Attention 输出梯度
   transformer.0.mha.do1@0_X1COMM
   ↓
4. Attention 反向
   ├→ transformer.0.mha.dattn@0_COMP
   ├→ transformer.0.mha.dwo@0_COMP
   ├→ transformer.0.mha.attn_kernel.dq@0_COMP
   ├→ transformer.0.mha.attn_kernel.dk@0_COMP
   └→ transformer.0.mha.attn_kernel.dv@0_COMP
   ↓
5. QKV 投影梯度
   ├→ transformer.0.mha.dqkv@0_COMP
   ├→ transformer.0.mha.dwqkv@0_COMP
   └→ transformer.0.mha.dwqkv@0_X2_COMM  (权重梯度ALL_REDUCE)
   ↓
6. LayerNorm 梯度
   ├→ transformer.0.input_norm.dy@0_COMP
   └→ transformer.0.input_norm.dx@0_COMP
   ↓
7. Input Embedding 梯度
   in_emb.w@1_X2_COMM
```

## 关键节点解释

### 计算节点（COMP）

| 节点名称 | 功能 | 计算量估算 |
|---------|------|----------|
| `input_norm.y@0_COMP` | LayerNorm | 小 (~1M ops) |
| `mha.qkv@0_COMP` | Q/K/V 投影矩阵乘法 | 大 (~2G ops) |
| `mha.q/k/v@0_COMP` | 张量切片 | 极小 |
| `mha.attn_kernel.qkv@0_COMP` | Attention 计算 (Q·K^T·V) | 中 (~500M ops) |
| `mha.o1@0_COMP` | 输出投影 | 大 (~2G ops) |

### 通信节点（COMM）

| 节点名称 | 通信类型 | 数据量 | 通信组 |
|---------|---------|-------|--------|
| `mha.qkv@0_X1COMM` | ALL_GATHER | ~几MB | 9 (所有8个GPU) |
| `mha.o@0_X1COMM` | ALL_REDUCE | ~几MB | 9 (所有8个GPU) |
| `mha.dwqkv@0_X2_COMM` | ALL_REDUCE | ~几MB | 9 (梯度同步) |
| `in_emb.w@1_X2_COMM` | ALL_REDUCE | ~几MB | 9 |
| `out_emb.w@1_X2_COMM` | ALL_REDUCE | ~几MB | 9 |

## 数据量估算

### 计算（每个 GPU）

```
模型参数:
- Q 投影: Dmodel × (Dmodel/Head) × (Head/TP) 
        = 4096 × 64 × 8 = 2M 参数
- K/V 投影: Dmodel × (Dmodel/Head) × (KVHead/TP)
          = 4096 × 64 × 0.5 = 0.128M 参数
- 输出投影: (Dmodel/Head) × (Head/TP) × Dmodel
          = 64 × 8 × 4096 = 2M 参数

总参数: 约 4-5M 参数 per GPU
总 FLOPs: 约 10-15 GFLOP per GPU
```

### 通信（每个 GPU）

```
激活通信 (前向):
- QKV 输出: Batch × Seq × (Dmodel/Head) × (Head+2*KVHead)/TP
          = 1 × 1024 × 64 × 9 = 589 KB
- Attention 输出: Batch × Seq × Dmodel
                = 1 × 1024 × 4096 = 4 MB

梯度通信 (反向):
- 类似规模，约 5-10 MB per GPU

总通信量: 约 15-25 MB per GPU per iteration
```

## 8 个 GPU 的对比

所有 8 个文件应该是相同的（因为是对称的 TP 配置）：

```bash
# 验证文件相同
md5sum generated_attn_8npu/attention_tp8.*.et

# 应该看到 8 个相同的 MD5 值（如果是完全对称的）
# 或者略有不同（如果有 rank 相关的标记）
```

### 每个 GPU 的分工

| GPU | Q 头 | KV 头 | 工作负载 |
|-----|------|-------|---------|
| 0 | 0-7 | 0 (部分) | 计算 + 通信 |
| 1 | 8-15 | 0 (部分) + 1 (部分) | 计算 + 通信 |
| 2 | 16-23 | 1 (部分) + 2 (部分) | 计算 + 通信 |
| 3 | 24-31 | 2 (部分) + 3 (部分) | 计算 + 通信 |
| 4 | 32-39 | 3 (部分) | 计算 + 通信 |
| 5 | 40-47 | - | 计算 + 通信 |
| 6 | 48-55 | - | 计算 + 通信 |
| 7 | 56-63 | - | 计算 + 通信 |

**注**: 由于 KVHead=4 < TP=8，每个 KV 头被复制到多个 GPU 上。

## 下一步：使用 ASTRA-sim

您现在可以用这些文件进行模拟：

```bash
# 1. 准备配置文件（需要创建）
# - configs/system_a100.txt
# - configs/network_nvlink.json  
# - configs/memory_default.json

# 2. 运行 ASTRA-sim
AnalyticalAstra \
    --workload-configuration=generated_attn_8npu/attention_tp8 \
    --system-configuration=configs/system_a100.txt \
    --network-configuration=configs/network_nvlink.json \
    --remote-memory-configuration=configs/memory_default.json

# 3. 比较不同拓扑
# - NVLink vs 以太网
# - Switch vs Torus
# - 不同的带宽配置
```

## 常用命令备忘

```bash
# 快速查看
./view_et_simple.sh generated_attn_8npu/attention_tp8.0.et

# 查看通信组
cat generated_attn_8npu/attention_tp8.json | python3 -m json.tool

# 比较不同 GPU
diff <(strings generated_attn_8npu/attention_tp8.0.et) \
     <(strings generated_attn_8npu/attention_tp8.7.et)

# 统计信息
echo "Total computation nodes:"
strings generated_attn_8npu/attention_tp8.0.et | grep "_COMP$" | wc -l
echo "Total communication nodes:"
strings generated_attn_8npu/attention_tp8.0.et | grep "COMM$" | wc -l
```

## 总结

? 您已成功生成 8 个 GPU 的 attention 层 trace 文件
? 每个文件包含约 44 个节点（37 COMP + 7 COMM）
? 文件大小约 13 KB，适合模拟使用
? 通信组配置正确（组 9 包含所有 8 个 GPU）
? 可以使用 `strings` 命令查看内容
? 可以使用 `view_et_simple.sh` 脚本快速分析
? 准备好用于 ASTRA-sim 模拟

祝您使用愉快！?

