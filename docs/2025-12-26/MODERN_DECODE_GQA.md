# 现代Decode阶段 - Group Query Attention (GQA)

## ? 为什么选择这个组合？

这是**最现代的attention实现**，用于：
- ? **Qwen3.0** (GQA)
- ? **Llama 3/3.1/3.2** (GQA)
- ? **Mistral** (GQA)
- ? **Yi** (GQA)

与传统MHA (Multi-Head Attention)相比：
- **MHA**: `num_heads` 个 Q, K, V heads (例如: 64个)
- **GQA**: `num_heads` 个 Q heads + `num_kv_heads` 个 K,V heads (例如: 64个Q + 8个KV)
- **优势**: 减少KV cache大小 (8倍)，加速decode推理

---

## ? 现成的CSV文件组合 (已有)

### 位置: `sharding_spreadsheets/module3/tpsp_gpt/`

**Decode阶段需要的文件 (只前向):**

```
? 核心文件 (必需):
1. group_query_attention_surrounding.csv       # QKV投影 + Wo投影 (GQA)
2. group_query_attention_kernel_fused.csv      # Flash Attention核心 (融合实现)

? 可选增强 (推荐):
3. layer_norm.csv                              # RMSNorm (现代LLM使用)
4. residual.csv                                # 残差连接
```

---

## ? GQA特性分析

### 1. group_query_attention_surrounding.csv

**关键特性：**

```csv
# 行3: wqkv权重 - GQA的核心标志
wqkv,Y,,,T,,"Dmodel, Dmodel/Head, (Head+2*KVHead)/tp",1

# 解析:
# - Head: Query heads数量 (例如: 64)
# - KVHead: Key/Value heads数量 (例如: 8)
# - (Head+2*KVHead): Query heads + Key heads + Value heads
#   = 64 + 2*8 = 80 (如果Head=64, KVHead=8)

# 行4: QKV投影
qkv,N,x,wqkv,M,"bsm,mnh->bsnh","Batch/dp, (Seq/cp)/1, Dmodel",1,"Dmodel, Dmodel/Head, (Head+2*KVHead)/tp",1

# 行5-7: 切分出Q, K, V
q,N,qkv,,SLICE,"3:Head/tp"         # 切出Q (64 heads)
k,N,qkv,,SLICE,"3:Head/tp"         # 切出K (8 heads)
v,N,qkv,,SLICE,"3:Head/tp"         # 切出V (8 heads)
```

**并行策略特性：**
- `(Seq/cp)/tp`: **序列并行 (SP) + 张量并行 (TP)** 的嵌套
- `Batch/dp`: 数据并行
- `Head/tp`: Head维度的张量并行

### 2. group_query_attention_kernel_fused.csv

**Flash Attention融合实现：**

```csv
# 行7: 融合的QKV计算 (包含 softmax, dropout等)
qkv,N,q,,CUSTOM,"Batch/dp*Seq/cp*Dmodel/Head*Head/tp*3",...,"{""data_deps"": [""k1"", ""v1""]}"

# 特点:
# 1. CUSTOM操作 - 融合kernel
# 2. data_deps - 显式依赖K和V
# 3. ops计算量: Batch*Seq*Dmodel*Head*3 (包含QK^T, softmax, @V)
```

---

## ? 立即可用的Decode方案

### 方案A: 使用现成的 forward_attention 模式 (推荐)

**已经集成到main.py，开箱即用！**

```bash
python main.py \
  --model_type forward_attention \
  --dp 1 \
  --tp 8 \
  --sp 1 \
  --batch 1 \
  --seq 1 \
  --num_stacks 32 \
  --dmodel 4096 \
  --head 64 \
  --kvhead 8 \
  --output_dir ./decode_gqa \
  --output_name qwen_decode
```

**这个命令会：**
1. ? 使用 `tpsp_gpt` 下的GQA实现
2. ? 只保留前向传播 (无backward)
3. ? Seq=1 (decode模式)
4. ? 自动处理TP/SP并行
5. ? 生成8个rank的ET trace文件

---

### 方案B: 自定义组合 (如果需要修改)

创建 `load_modern_gqa_decode.py`:

```python
from symbolic_tensor_graph.graph.graph import TensorGraph
from symbolic_tensor_graph.graph.connect_graph import ConnectGraph
from symbolic_tensor_graph.graph.replicate_graph import ReplicateGraph

def load_modern_gqa_decode(num_layers=32, output_file="modern_gqa_decode.csv"):
    """
    加载现代GQA decode attention (Qwen3.0 style)
    """
    base_path = "./sharding_spreadsheets/module3/tpsp_gpt/"
    
    print("? 加载现代GQA组件...")
    
    # 1. 加载GQA surrounding (QKV + Wo投影)
    print("  - 加载 GQA surrounding (QKV投影)")
    gqa_surrounding = TensorGraph.load_tensor_graph(
        base_path + "group_query_attention_surrounding.csv"
    )
    
    # 2. 加载Flash Attention kernel
    print("  - 加载 Flash Attention kernel (融合)")
    flash_attn_kernel = TensorGraph.load_tensor_graph(
        base_path + "group_query_attention_kernel_fused.csv"
    )
    
    # 3. 修改为decode模式 (Seq=1)
    print("  - 设置为Decode模式 (Seq=1)")
    gqa_surrounding = ReplicateGraph.apply(
        gqa_surrounding, "%s",
        old_symbol_map_new_symbol={"Seq": 1}
    )
    flash_attn_kernel = ReplicateGraph.apply(
        flash_attn_kernel, "kernel.%s",
        old_symbol_map_new_symbol={"Seq": 1}
    )
    
    # 4. 只保留前向部分
    print("  - 移除backward tensors")
    gqa_surrounding.tensors = [
        t for t in gqa_surrounding.tensors 
        if not t.name.startswith('d')
    ]
    flash_attn_kernel.tensors = [
        t for t in flash_attn_kernel.tensors 
        if not t.name.startswith('d')
    ]
    
    # 5. 连接
    print("  - 连接 surrounding 和 kernel")
    links = {
        "q": "kernel.q",
        "k": "kernel.k",
        "v": "kernel.v",
        "kernel.qkv": "attn"
    }
    gqa_block = ConnectGraph.apply([gqa_surrounding, flash_attn_kernel], links)
    
    # 6. (可选) 添加LayerNorm
    print("  - 添加 RMSNorm")
    layernorm = TensorGraph.load_tensor_graph(base_path + "layer_norm.csv")
    layernorm = ReplicateGraph.apply(
        layernorm, "norm.%s",
        old_symbol_map_new_symbol={"Seq": 1}
    )
    layernorm.tensors = [t for t in layernorm.tensors if not t.name.startswith('d')]
    
    # 7. (可选) 添加Residual
    print("  - 添加 Residual")
    residual = TensorGraph.load_tensor_graph(base_path + "residual.csv")
    residual = ReplicateGraph.apply(
        residual, "res.%s",
        old_symbol_map_new_symbol={"Seq": 1}
    )
    residual.tensors = [t for t in residual.tensors if not t.name.startswith('d')]
    
    # 8. 组合完整的block
    print("  - 组合完整的attention block")
    full_links = {
        "norm.y": "x",
        "o": "res.x1",
        "norm.x": "res.x2"
    }
    full_block = ConnectGraph.apply([layernorm, gqa_block, residual], full_links)
    
    # 9. 复制多层
    if num_layers > 1:
        print(f"  - 复制为 {num_layers} 层")
        layers = []
        layer_links = {}
        for i in range(num_layers):
            layer = ReplicateGraph.apply(full_block, f"layer{i}.%s")
            layers.append(layer)
            if i > 0:
                layer_links[f"layer{i-1}.res.y"] = f"layer{i}.norm.x"
        
        full_model = ConnectGraph.apply(layers, layer_links)
    else:
        full_model = full_block
    
    # 10. 保存
    print(f"  - 保存到 {output_file}")
    full_model.save_tensor_graph(output_file)
    
    print(f"\n? 完成！总Tensor数: {len(full_model.tensors)}")
    return full_model

if __name__ == "__main__":
    load_modern_gqa_decode(num_layers=32, output_file="qwen_style_decode.csv")
```

---

## ? GQA vs MHA 对比

### Multi-Head Attention (MHA) - 传统
```
Q: [Batch, Seq, Dmodel/Head, 64 heads]
K: [Batch, Seq, Dmodel/Head, 64 heads]  ← 64个独立的K heads
V: [Batch, Seq, Dmodel/Head, 64 heads]  ← 64个独立的V heads

KV Cache大小 (decode): Batch * 1024 * Dmodel * 64 * 2
```

### Group Query Attention (GQA) - 现代
```
Q: [Batch, Seq, Dmodel/Head, 64 heads]
K: [Batch, Seq, Dmodel/Head, 8 heads]   ← 只有8个K heads (共享)
V: [Batch, Seq, Dmodel/Head, 8 heads]   ← 只有8个V heads (共享)

KV Cache大小 (decode): Batch * 1024 * Dmodel * 8 * 2  ← 减少8倍！

机制: 每8个Q heads共享1对K/V heads
```

---

## ? 实际参数示例

### Qwen3.0-72B 配置
```bash
python main.py \
  --model_type forward_attention \
  --dp 1 \
  --tp 8 \
  --batch 1 \
  --seq 1 \
  --num_stacks 80 \
  --dmodel 8192 \
  --head 64 \
  --kvhead 8 \
  --output_dir ./qwen3_decode \
  --output_name qwen3_72b
```

### Llama 3.1-70B 配置
```bash
python main.py \
  --model_type forward_attention \
  --dp 1 \
  --tp 8 \
  --batch 1 \
  --seq 1 \
  --num_stacks 80 \
  --dmodel 8192 \
  --head 64 \
  --kvhead 8 \
  --output_dir ./llama3_decode \
  --output_name llama3_70b
```

### Mistral 8x7B 配置
```bash
python main.py \
  --model_type moe_attention \
  --dp 1 \
  --tp 8 \
  --ep 8 \
  --batch 1 \
  --seq 1 \
  --num_stacks 32 \
  --dmodel 4096 \
  --head 32 \
  --kvhead 8 \
  --experts 8 \
  --kexperts 2 \
  --output_dir ./mistral_decode \
  --output_name mistral_8x7b
```

---

## ? 关键参数说明

### --head vs --kvhead
```python
--head 64      # Query heads数量 (标准)
--kvhead 8     # Key/Value heads数量 (GQA特有)

# 关系:
# - head 必须能被 kvhead 整除
# - 每 (head/kvhead) 个Q heads共享1对K/V heads
# - 常见比例: 64:8=8:1, 32:4=8:1, 64:16=4:1
```

### --tp vs --sp
```python
--tp 8         # Tensor Parallel (张量并行)
--sp 1         # Sequence Parallel (序列并行)

# tpsp模式: 自动启用TP+SP嵌套
# - CSV中的 (Seq/cp)/tp 表示序列和张量同时并行
# - 更高效的长序列处理
```

---

## ? 文件结构

```
sharding_spreadsheets/module3/
├── tpsp_gpt/                                    ← 推荐 (TP+SP)
│   ├── group_query_attention_surrounding.csv    ? GQA投影层
│   ├── group_query_attention_kernel_fused.csv   ? Flash Attention
│   ├── layer_norm.csv                           ? RMSNorm
│   └── residual.csv                             ? 残差连接
│
├── tp_gpt/                                      (纯TP, 备选)
│   └── (相同文件)
│
└── tpsp_moe/                                    (MoE变体)
    └── (相同文件)
```

---

## ? 快速测试

### 1. 最小测试 (单层)
```bash
python main.py \
  --model_type forward_attention \
  --dp 1 --tp 2 \
  --batch 1 --seq 1 \
  --num_stacks 1 \
  --dmodel 512 --head 8 --kvhead 2 \
  --output_dir ./test_gqa \
  --output_name test
```

### 2. 验证GQA效果
```python
# 检查生成的trace
import json

# 加载通信组
with open("./test_gqa/test.json") as f:
    comm_groups = json.load(f)
    print(f"通信组数量: {len(comm_groups)}")

# 检查KV heads是否正确
# 应该看到 KVHead=2, Head=8 的配置
```

### 3. 可视化
```python
from symbolic_tensor_graph.graph.graph import TensorGraph

# 如果使用自定义组合脚本生成了CSV
graph = TensorGraph.load_tensor_graph("qwen_style_decode.csv")
graph.visualize("gqa_decode_graph", format="pdf")

# 查看PDF，应该看到:
# - QKV投影节点
# - Flash Attention融合kernel
# - 明显的GQA结构 (Q heads > KV heads)
```

---

## ? 高级特性

### 1. Flash Attention融合
- `group_query_attention_kernel_fused.csv` 使用CUSTOM操作
- 融合了 QK^T, Softmax, Dropout, @V 等操作
- 减少memory I/O，加速计算

### 2. 序列并行 (SP)
- `(Seq/cp)/tp` 表示序列和张量的嵌套并行
- 适合长序列 (>2048)
- 减少activation memory

### 3. FSDP支持
- `group_query_attention_surrounding_fsdp_merged.csv` 
- Fully Sharded Data Parallel
- 适合超大模型训练

---

## ? 总结

**你需要的现代decode组合已经存在！**

```bash
# 最简单的方式:
python main.py \
  --model_type forward_attention \
  --dp 1 --tp 8 --batch 1 --seq 1 \
  --num_stacks 32 \
  --dmodel 4096 --head 64 --kvhead 8 \
  --output_dir ./modern_decode \
  --output_name qwen_style

# 核心文件 (已有):
# 1. group_query_attention_surrounding.csv     ← GQA投影
# 2. group_query_attention_kernel_fused.csv    ← Flash Attention
# 3. layer_norm.csv                            ← RMSNorm
# 4. residual.csv                              ← 残差

# 特性:
# ? Group Query Attention (Qwen3.0/Llama3风格)
# ? Flash Attention融合kernel
# ? TP+SP并行支持
# ? 只有前向传播 (decode优化)
```

**开箱即用，无需修改！** ?

