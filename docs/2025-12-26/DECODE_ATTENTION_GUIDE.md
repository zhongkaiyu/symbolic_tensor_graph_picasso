# Decode阶段Attention-Only计算图指南

## ? 现有CSV文件说明

### ? CSV文件生成方式
**答案：主要是手动编写的**，不是脚本生成。工作流程：
1. 手动编写CSV定义tensor的shape、op_type等
2. Python代码加载和组合多个CSV
3. 可选保存组合后的完整图

---

## ? Decode阶段Attention-Only最小组合

### 方案1: 最小核心（只有Attention计算）

**需要的CSV文件（2个）：**

```
sharding_spreadsheets/module3/tpsp_gpt/  (或 tp_gpt/)
├── group_query_attention_surrounding.csv    # QKV投影 + Wo投影
└── group_query_attention_kernel_fused.csv   # QK^T × V 计算
```

**特点：**
- ? 只有前向传播
- ? Seq=1（decode模式）
- ? 最小依赖
- ? 无LayerNorm
- ? 无Residual

**使用方法：**
```bash
# 生成最小计算图
python create_decode_attention.py --mode minimal --output decode_minimal.csv

# 或者手动组合
python -c "
from symbolic_tensor_graph.graph.graph import TensorGraph
from symbolic_tensor_graph.graph.connect_graph import ConnectGraph
from symbolic_tensor_graph.graph.replicate_graph import ReplicateGraph

# 加载
surrounding = TensorGraph.load_tensor_graph(
    './sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_surrounding.csv'
)
kernel = TensorGraph.load_tensor_graph(
    './sharding_spreadsheets/module3/tpsp_gpt/group_query_attention_kernel_fused.csv'
)

# 改为Seq=1
surrounding = ReplicateGraph.apply(surrounding, '%s', old_symbol_map_new_symbol={'Seq': 1})
kernel = ReplicateGraph.apply(kernel, 'kernel.%s', old_symbol_map_new_symbol={'Seq': 1})

# 连接
links = {'q': 'kernel.q', 'k': 'kernel.k', 'v': 'kernel.v', 'kernel.qkv': 'attn'}
attn = ConnectGraph.apply([surrounding, kernel], links)

# 保存
attn.save_tensor_graph('decode_minimal.csv')
"
```

---

### 方案2: 完整Block（包含LayerNorm和Residual）

**需要的CSV文件（4个）：**

```
sharding_spreadsheets/module3/tpsp_gpt/
├── group_query_attention_surrounding.csv
├── group_query_attention_kernel_fused.csv
├── layer_norm.csv                          # LayerNorm
└── residual.csv                            # 残差连接
```

**使用方法：**
```bash
python create_decode_attention.py --mode full --output decode_full.csv
```

---

### 方案3: 多层Decode（实际应用）

**需要的CSV文件（相同的4个）+ Python组合**

```python
from symbolic_tensor_graph.graph.replicate_graph import ReplicateGraph
from symbolic_tensor_graph.graph.connect_graph import ConnectGraph

# 加载单层
single_layer = TensorGraph.load_tensor_graph("decode_full.csv")

# 复制多层
num_layers = 32
layers = []
links = {}

for i in range(num_layers):
    layer = ReplicateGraph.apply(single_layer, f"layer{i}.%s")
    layers.append(layer)
    
    if i > 0:
        # 连接层间
        links[f"layer{i-1}.res.y"] = f"layer{i}.input_norm.x"

full_model = ConnectGraph.apply(layers, links)
full_model.save_tensor_graph("decode_32layers.csv")
```

---

## ? 快速开始

### 步骤1: 生成Decode Attention计算图

```bash
# 方法A: 使用提供的脚本
python create_decode_attention.py --mode minimal

# 方法B: 使用已有的forward_attention模式
# (在main.py中已经实现)
```

### 步骤2: 运行模拟

```bash
python main.py \
  --model_type forward_attention \
  --dp 1 \
  --tp 8 \
  --pp 1 \
  --batch 1 \
  --seq 1 \
  --num_stacks 32 \
  --dmodel 4096 \
  --head 64 \
  --kvhead 8 \
  --output_dir ./decode_output \
  --output_name decode_trace
```

### 步骤3: 查看生成的文件

```bash
ls decode_output/
# decode_trace.0.et
# decode_trace.1.et
# ...
# decode_trace.7.et  (tp=8, 8个rank)
# decode_trace.json  (通信组配置)
```

---

## ? CSV文件对比

### group_query_attention_surrounding.csv
**作用**: QKV投影和Wo投影

**关键Tensors（前向部分）：**
```csv
x          - 输入 [Batch/dp, Seq/cp, Dmodel]
wqkv       - QKV权重 [Dmodel, Dmodel/Head, (Head+2*KVHead)/tp]
qkv        - QKV投影结果
q, k, v    - 切分出的Q、K、V
attn       - Attention结果（从kernel来）
wo         - Wo权重
o          - 最终输出
```

### group_query_attention_kernel_fused.csv
**作用**: Attention核心计算（QK^T × V）

**关键Tensors（前向部分）：**
```csv
q, k, v    - 输入的Q、K、V
k1, v1     - 转换维度
qkv        - Attention计算结果 (包含softmax等)
```

**计算流程：**
1. Q @ K^T → QK  (matmul)
2. Softmax(QK) → attention weights
3. attention_weights @ V → output

---

## ? 自定义修改

### 修改1: 添加KV Cache支持

在`group_query_attention_surrounding.csv`中添加：

```csv
# 在文件开头添加KV cache输入
k_cache,N,,,T,,"Batch/dp, 1024, Dmodel/Head, KVHead/tp",1,,,,
v_cache,N,,,T,,"Batch/dp, 1024, Dmodel/Head, KVHead/tp",1,,,,

# 在生成k_new和v_new后，添加Concat
k_full,N,k_cache,k_new,C,"1","Batch/dp, 1024, ...",1,"Batch/dp, 1, ...",1,,
v_full,N,v_cache,v_new,C,"1","Batch/dp, 1024, ...",1,"Batch/dp, 1, ...",1,,

# 修改attention计算使用k_full和v_full
```

### 修改2: 修改并行策略

在CSV中修改shape的切分方式：

```csv
# 改变TP切分
原: "Dmodel, Dff/tp"
新: "Dmodel/tp, Dff"  # 改变切分维度

# 添加新的并行维度
原: "Batch/dp, Seq, Dmodel"
新: "Batch/dp, Seq/sp, Dmodel/tp"  # 添加序列并行
```

---

## ? Tensor命名规范

**前向传播：**
- `x, y, z` - 中间激活值
- `w, wq, wk` - 权重
- `q, k, v` - Query、Key、Value
- `qk, qkv` - 中间计算结果
- `o` - 输出

**反向传播（Decode不需要）：**
- `dx, dy, dz` - 激活值的梯度
- `dw, dwq, dwk` - 权重的梯度
- `dq, dk, dv` - QKV的梯度

---

## ?? 调试技巧

### 1. 可视化计算图
```python
from symbolic_tensor_graph.graph.graph import TensorGraph

graph = TensorGraph.load_tensor_graph("decode_minimal.csv")
graph.visualize("decode_graph", format="pdf")
# 生成 decode_graph.pdf
```

### 2. 检查Tensor依赖
```python
graph = TensorGraph.load_tensor_graph("decode_minimal.csv")
parent_to_child = graph.get_tensor_parent_to_child_link()

for tensor_id, children in parent_to_child.items():
    print(f"{tensor_id} -> {children}")
```

### 3. 验证Shape
```python
import sympy as sp

# 定义符号值
symbol_map = {
    sp.symbols("Batch"): 1,
    sp.symbols("Seq"): 1,
    sp.symbols("Dmodel"): 4096,
    sp.symbols("Head"): 64,
    sp.symbols("dp"): 1,
    sp.symbols("tp"): 8
}

# 加载图
graph = TensorGraph.load_tensor_graph("decode_minimal.csv")

# 检查每个tensor的实际shape
for tensor in graph.tensors:
    actual_shape = [Tensor.eval_expr(dim, symbol_map) for dim in tensor.y_shape]
    print(f"{tensor.name}: {actual_shape}")
```

---

## ? 完整示例

### 创建并运行Decode模拟

```bash
#!/bin/bash

# 1. 生成Decode Attention计算图
echo "生成Decode Attention计算图..."
python create_decode_attention.py --mode full --output my_decode_attention.csv

# 2. (可选) 可视化
python -c "
from symbolic_tensor_graph.graph.graph import TensorGraph
g = TensorGraph.load_tensor_graph('my_decode_attention.csv')
g.visualize('my_decode_attention', format='pdf')
"

# 3. 运行模拟
echo "运行Decode模拟..."
python main.py \
  --model_type forward_attention \
  --dp 1 --tp 8 --batch 1 --seq 1 \
  --num_stacks 32 \
  --dmodel 4096 --head 64 --kvhead 8 \
  --output_dir ./decode_test \
  --output_name decode_llama

# 4. 查看结果
echo "生成的文件:"
ls -lh decode_test/

echo "完成！"
```

---

## ? 参考

### 相关文件
- `models/stage1/moe_model.py` - `mode="forward_attention"`的实现
- `main.py` - 行587-665，forward_attention模式
- `sharding_spreadsheets/module3/` - CSV文件库

### CSV文件位置
```
sharding_spreadsheets/module3/
├── tpsp_gpt/          # TP+SP模式（推荐）
│   ├── group_query_attention_surrounding.csv
│   ├── group_query_attention_kernel_fused.csv
│   ├── layer_norm.csv
│   └── residual.csv
├── tp_gpt/            # 纯TP模式
│   └── (相同的文件)
└── tpsp_moe/          # MoE变体
    └── (相同的文件)
```

---

## ? 常见问题

**Q: 为什么需要两个CSV文件（surrounding和kernel）？**
A: 分离设计便于复用和组合：
- surrounding: 处理线性投影（QKV、Wo）
- kernel: 处理attention计算核心

**Q: Seq=1够用吗？**
A: 对于decode是的，因为：
- 新token的seq=1
- 历史tokens在KV cache中（Seq=1024+）

**Q: 如何添加多头支持？**
A: CSV中已经支持，通过Head维度：
```csv
q: "Batch, Seq, Dmodel/Head, Head/tp"
```

**Q: 如何验证生成的计算图正确？**
A: 三种方法：
1. 可视化查看 (`visualize()`)
2. 检查tensor数量和shape
3. 运行小规模测试并对比理论FLOPs

---

## ? 下一步

1. **运行提供的脚本**: `python create_decode_attention.py`
2. **检查生成的CSV**: 打开查看tensor定义
3. **运行模拟**: 使用`main.py`生成ET trace
4. **分析结果**: 用ASTRAsim或其他工具分析trace

祝使用顺利！?

