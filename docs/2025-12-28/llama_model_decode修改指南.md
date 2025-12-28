# llama_model.py Decode-Only 修改指南

## ? 当前问题分析

您观察的很对！`llama_model.py` 包含了**完整的transformer结构**，包括：

1. ? Input Embedding
2. ? 多层 Decoder Blocks (Attention + FFN + 梯度)
3. ? Output Embedding
4. ? Loss计算

这是一个**完整的训练用transformer**，不是decode-only的推理模式。

---

## ? 当前结构 vs Decode-Only 需求对比

### 当前 llama_model.py 结构

```python
# llama() 函数构建的完整结构
in_emb → [decoder_blocks × N] → out_emb → loss
         ↓
      每个decoder_block包含:
         - input_norm
         - mha (attention)
         - mha_res (residual)
         - post_attn_norm
         - ffn (feed forward)
         - ffn_res (residual)
         - 完整的梯度路径 (dx, dy)
```

### Decode-Only 推理需求

```python
# 应该是这样的结构
in_emb → [decoder_blocks × N] → out_emb
         ↓
      每个decoder_block应该包含:
         - input_norm
         - mha (attention) ← 可能需要KV cache
         - mha_res
         - post_attn_norm
         - ? 无FFN (可选)
         - ? 无梯度路径
         - ? 无loss
```

---

## ? 需要修改的地方

### 1. transformer_decoder_block() - 添加mode参数

**当前问题**: 
```python:45:124:models/stage1/llama_model.py
def transformer_decoder_block(ffn_path=None, layernorm_path=None, residual_path=None):
    # 硬编码包含了FFN和所有梯度路径
    ffn = feed_forward_network(ffn_path)  # ← 总是包含FFN
    # ... 100-120行：总是处理梯度
```

**建议修改**: 参考 `moe_model.py` 的实现，添加 `mode` 参数

```python
def transformer_decoder_block(
    ffn_path=None, 
    layernorm_path=None, 
    residual_path=None,
    mode="default"  # 新增参数
):
    """
    mode: 
        "default" - 完整的attention + FFN + 梯度
        "forward_attention" - 仅attention，无FFN，无梯度
        "attention" - 仅attention + 梯度（训练attention）
        "decode_inference" - decode推理模式（可能需要KV cache）
    """
    components = []
    links = dict()
    
    # Attention部分 - 所有模式都包含
    input_layernorm = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(layernorm_path), "input_norm.%s"
    )
    mha = ReplicateGraph.apply(group_query_attention(), "mha.%s")
    mha_res = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(residual_path), "mha_res.%s"
    )
    components.extend([input_layernorm, mha, mha_res])
    
    # 前向连接
    links["input_norm.y"] = "mha.x"
    links["mha.o"] = "mha_res.x1"
    links["input_norm.x"] = "mha_res.x2"
    
    # 根据mode决定是否包含FFN
    if mode in ["default"]:
        post_layernorm = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(layernorm_path), "post_attn_norm.%s"
        )
        ffn = feed_forward_network(ffn_path)
        ffn_res = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(residual_path), "ffn_res.%s"
        )
        components.extend([post_layernorm, ffn, ffn_res])
        
        links["mha_res.y"] = "post_attn_norm.x"
        links["post_attn_norm.y"] = "ffn.x0"
        links["ffn.xdown"] = "ffn_res.x1"
        links["post_attn_norm.x"] = "ffn_res.x2"
        
        # 梯度连接
        links["mha_res.dx1"] = "mha.do"
        links["post_attn_norm.dx"] = "mha_res.dy"
        links["ffn_res.dx1"] = "ffn.dxdown"
        
    elif mode in ["forward_attention", "decode_inference"]:
        # 仅attention，添加post_norm作为输出
        post_layernorm = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(layernorm_path), "post_attn_norm.%s"
        )
        components.append(post_layernorm)
        links["mha_res.y"] = "post_attn_norm.x"
        # 无梯度连接
        
    decoder_block = ConnectGraph.apply(components, links)
    
    # 梯度处理 - 仅在default模式
    if mode == "default":
        tensor_id_map_tensor = decoder_block.get_tensor_id_map_tensor()
        
        input_norm_dy = tensor_id_map_tensor["input_norm.dy@0"]
        input_norm_dy.op_type = Add.type_name
        input_norm_dy.x1 = tensor_id_map_tensor["mha.dx@0"]
        input_norm_dy.x2 = tensor_id_map_tensor["mha_res.dx2@0"]
        input_norm_dy.x2_shape = copy.deepcopy(input_norm_dy.x1_shape)
        input_norm_dy.x2_hidden = copy.deepcopy(input_norm_dy.x1_hidden)
        decoder_block.in_tensors.remove(input_norm_dy)
        decoder_block.out_tensors.remove(input_norm_dy.x1)
        decoder_block.out_tensors.remove(input_norm_dy.x2)
        
        post_attn_norm_dy = tensor_id_map_tensor["post_attn_norm.dy@0"]
        post_attn_norm_dy.op_type = Add.type_name
        post_attn_norm_dy.x1 = tensor_id_map_tensor["ffn.dx0@0"]
        post_attn_norm_dy.x2 = tensor_id_map_tensor["ffn_res.dx2@0"]
        post_attn_norm_dy.x2_shape = copy.deepcopy(post_attn_norm_dy.x1_shape)
        post_attn_norm_dy.x2_hidden = copy.deepcopy(post_attn_norm_dy.x1_hidden)
        decoder_block.in_tensors.remove(post_attn_norm_dy)
        decoder_block.out_tensors.remove(post_attn_norm_dy.x1)
        decoder_block.out_tensors.remove(post_attn_norm_dy.x2)
        
        decoder_block = FSDPWeightGradManager.apply(decoder_block)
    
    return decoder_block
```

---

### 2. transformer_decoders() - 已经支持mode参数！

**好消息**: 这个函数已经有 `mode` 参数支持了！

```python:127:148:models/stage1/llama_model.py
def transformer_decoders(num_layers, decoder_template, mode="default"):
    forward_link_tensor = "ffn_res.y"
    backward_link_tensor = "ffn_res.dy"
    if mode == "forward_attention":
        forward_link_tensor = "post_attn_norm.y"  # ? 已经处理了forward_attention
        backward_link_tensor = None
```

**需要做的**: 确保传入正确的 `mode` 参数

---

### 3. llama() / gpt() 主函数 - 添加mode参数

**当前问题**:
```python:151:193:models/stage1/llama_model.py
def llama(num_layers, embedding_path=None, regenerate=False, tpsp=False):
    # 硬编码包含loss
    loss = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph("./sharding_spreadsheets/module3/tpsp/loss.csv"),
        "loss.%s",
    )
    # 硬编码连接梯度
    links["out_emb.dx"] = f"transformer.{num_layers-1}.ffn_res.dy"
```

**建议修改**:

```python
def llama(
    num_layers, 
    embedding_path=None, 
    regenerate=False, 
    tpsp=False,
    mode="default"  # 新增参数
):
    from . import CACHE_DIR
    import os

    cache_filename = os.path.join(CACHE_DIR, f"llama_{mode}_{num_layers}.csv")
    if os.path.exists(cache_filename) and not regenerate:
        return TensorGraph.load_tensor_graph(cache_filename)

    if embedding_path is None:
        embedding_path = "./sharding_spreadsheets/module3/tpsp/embedding.csv"
    
    in_emb = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(embedding_path),
        "in_emb.%s",
        old_symbol_map_new_symbol={"Din": "Dvocal", "Dout": "Dmodel"},
    )
    out_emb = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(embedding_path),
        "out_emb.%s",
        old_symbol_map_new_symbol={"Din": "Dmodel", "Dout": "Dvocal"},
    )

    # 传递mode参数
    decoder_template = transformer_decoder_block(mode=mode)
    decoders = transformer_decoders(num_layers, decoder_template, mode=mode)

    links = dict()
    
    if mode == "forward_attention":
        # Forward-only: 无梯度连接
        links["in_emb.y"] = "transformer.0.input_norm.x"
        links[f"transformer.{num_layers-1}.post_attn_norm.y"] = "out_emb.x"
        transformer = ConnectGraph.apply([decoders, in_emb, out_emb], links)
        # 不加载loss
        
    elif mode == "default":
        # 完整训练模式
        links["in_emb.y"] = "transformer.0.input_norm.x"
        links["transformer.0.input_norm.dx"] = "in_emb.dy"
        links[f"transformer.{num_layers-1}.ffn_res.y"] = "out_emb.x"
        links["out_emb.dx"] = f"transformer.{num_layers-1}.ffn_res.dy"
        
        transformer = ConnectGraph.apply([decoders, in_emb, out_emb], links)
        
        # 添加loss
        loss = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph("./sharding_spreadsheets/module3/tpsp/loss.csv"),
            "loss.%s",
        )
        loss_links = dict()
        loss_links["out_emb.y"] = "loss.y"
        loss_links["loss.dy"] = "out_emb.dy"
        transformer = ConnectGraph.apply([transformer, loss], loss_links)

    transformer.save_tensor_graph(cache_filename)
    return transformer
```

---

## ? 完整的修改文件

让我为您创建一个修改版的 `llama_model_decode.py`:

### 方案A: 创建新文件 (推荐)

创建 `models/stage1/llama_model_decode.py`，包含decode-only的实现：

```python
"""
Llama Model with Decode-Only Support
支持forward-only的decode推理模式
"""
import copy
from symbolic_tensor_graph.graph.connect_graph import ConnectGraph
from symbolic_tensor_graph.graph.replicate_graph import ReplicateGraph
from symbolic_tensor_graph.graph.grad_updater import FSDPWeightGradManager
from symbolic_tensor_graph.graph.graph import TensorGraph
from symbolic_tensor_graph.ops import Add, PlaceHolder


def group_query_attention(GQA_surrounding_path=None, GQA_kernel_path=None):
    """加载Group Query Attention组件"""
    if GQA_surrounding_path is None:
        GQA_surrounding_path = (
            "./sharding_spreadsheets/module3/tpsp/group_query_attention_surrounding.csv"
        )
    if GQA_kernel_path is None:
        GQA_kernel_path = "./sharding_spreadsheets/module3/tpsp/group_query_attention_kernel_fused.csv"
    
    GQA_surrounding = TensorGraph.load_tensor_graph(GQA_surrounding_path)
    GQA_kernel = TensorGraph.load_tensor_graph(GQA_kernel_path)
    GQA_kernel = ReplicateGraph.apply(GQA_kernel, "attn_kernel.%s")
    
    links = dict()
    links["q"] = "attn_kernel.q"
    links["k"] = "attn_kernel.k"
    links["v"] = "attn_kernel.v"
    links["attn_kernel.qkv"] = "attn"
    
    # 梯度连接（仅在训练模式使用）
    links["attn_kernel.dq"] = "dq"
    links["attn_kernel.dk"] = "dk"
    links["attn_kernel.dv"] = "dv"
    links["dattn"] = "attn_kernel.dqkv"

    GQA = ConnectGraph.apply([GQA_surrounding, GQA_kernel], links)
    return GQA


def feed_forward_network(ffn_path=None):
    """加载Feed Forward Network"""
    if ffn_path is None:
        ffn_path = "./sharding_spreadsheets/module3/tpsp/llama_feed_forward_network.csv"
    ffn = ReplicateGraph.apply(TensorGraph.load_tensor_graph(ffn_path), "ffn.%s")
    return ffn


def transformer_decoder_block(
    ffn_path=None, 
    layernorm_path=None, 
    residual_path=None,
    mode="default"
):
    """
    构建Transformer Decoder Block
    
    Args:
        mode: 
            - "default": 完整的attention + FFN + 梯度（训练模式）
            - "forward_attention": 仅attention前向，无FFN，无梯度（推理模式）
            - "attention": 仅attention + 梯度（训练attention）
    """
    if layernorm_path is None:
        layernorm_path = "./sharding_spreadsheets/module3/tpsp/layer_norm.csv"
    if residual_path is None:
        residual_path = "./sharding_spreadsheets/module3/tpsp/residual.csv"

    components = []
    links = dict()
    
    # === Attention组件 - 所有模式都包含 ===
    input_layernorm = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(layernorm_path), "input_norm.%s"
    )
    mha = ReplicateGraph.apply(group_query_attention(), "mha.%s")
    mha_res = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(residual_path), "mha_res.%s"
    )
    components.extend([input_layernorm, mha, mha_res])
    
    # Attention前向连接
    links["input_norm.y"] = "mha.x"
    links["mha.o"] = "mha_res.x1"
    links["input_norm.x"] = "mha_res.x2"
    
    # === 根据mode选择是否包含FFN ===
    if mode == "default":
        # 完整模式：包含FFN + 所有梯度
        post_layernorm = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(layernorm_path), "post_attn_norm.%s"
        )
        ffn = feed_forward_network(ffn_path)
        ffn_res = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(residual_path), "ffn_res.%s"
        )
        components.extend([post_layernorm, ffn, ffn_res])
        
        # FFN前向连接
        links["mha_res.y"] = "post_attn_norm.x"
        links["post_attn_norm.y"] = "ffn.x0"
        links["ffn.xdown"] = "ffn_res.x1"
        links["post_attn_norm.x"] = "ffn_res.x2"
        
        # 梯度连接
        links["mha_res.dx1"] = "mha.do"
        links["post_attn_norm.dx"] = "mha_res.dy"
        links["ffn_res.dx1"] = "ffn.dxdown"
        
    elif mode in ["forward_attention", "attention"]:
        # Attention-only模式
        post_layernorm = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph(layernorm_path), "post_attn_norm.%s"
        )
        components.append(post_layernorm)
        links["mha_res.y"] = "post_attn_norm.x"
        
        # 仅在训练模式添加梯度
        if mode == "attention":
            links["mha_res.dx1"] = "mha.do"
            links["post_attn_norm.dx"] = "mha_res.dy"

    decoder_block = ConnectGraph.apply(components, links)
    
    # === 梯度处理 - 仅训练模式 ===
    if mode == "default":
        tensor_id_map_tensor = decoder_block.get_tensor_id_map_tensor()
        
        # Input norm梯度合并
        input_norm_dy = tensor_id_map_tensor["input_norm.dy@0"]
        assert input_norm_dy.op_type == PlaceHolder.type_name
        input_norm_dy.op_type = Add.type_name
        input_norm_dy.x1 = tensor_id_map_tensor["mha.dx@0"]
        input_norm_dy.x2 = tensor_id_map_tensor["mha_res.dx2@0"]
        input_norm_dy.x2_shape = copy.deepcopy(input_norm_dy.x1_shape)
        input_norm_dy.x2_hidden = copy.deepcopy(input_norm_dy.x1_hidden)
        decoder_block.in_tensors.remove(input_norm_dy)
        decoder_block.out_tensors.remove(input_norm_dy.x1)
        decoder_block.out_tensors.remove(input_norm_dy.x2)
        
        # Post attention norm梯度合并
        post_attn_norm_dy = tensor_id_map_tensor["post_attn_norm.dy@0"]
        assert post_attn_norm_dy.op_type == PlaceHolder.type_name
        post_attn_norm_dy.op_type = Add.type_name
        post_attn_norm_dy.x1 = tensor_id_map_tensor["ffn.dx0@0"]
        post_attn_norm_dy.x2 = tensor_id_map_tensor["ffn_res.dx2@0"]
        post_attn_norm_dy.x2_shape = copy.deepcopy(post_attn_norm_dy.x1_shape)
        post_attn_norm_dy.x2_hidden = copy.deepcopy(post_attn_norm_dy.x1_hidden)
        decoder_block.in_tensors.remove(post_attn_norm_dy)
        decoder_block.out_tensors.remove(post_attn_norm_dy.x1)
        decoder_block.out_tensors.remove(post_attn_norm_dy.x2)
        
        decoder_block = FSDPWeightGradManager.apply(decoder_block)
    
    elif mode == "attention":
        # Attention训练模式的梯度处理
        tensor_id_map_tensor = decoder_block.get_tensor_id_map_tensor()
        
        input_norm_dy = tensor_id_map_tensor["input_norm.dy@0"]
        assert input_norm_dy.op_type == PlaceHolder.type_name
        input_norm_dy.op_type = Add.type_name
        input_norm_dy.x1 = tensor_id_map_tensor["mha.dx@0"]
        input_norm_dy.x2 = tensor_id_map_tensor["mha_res.dx2@0"]
        input_norm_dy.x2_shape = copy.deepcopy(input_norm_dy.x1_shape)
        input_norm_dy.x2_hidden = copy.deepcopy(input_norm_dy.x1_hidden)
        decoder_block.in_tensors.remove(input_norm_dy)
        decoder_block.out_tensors.remove(input_norm_dy.x1)
        decoder_block.out_tensors.remove(input_norm_dy.x2)
        
        decoder_block = FSDPWeightGradManager.apply(decoder_block)
    
    # forward_attention模式：无梯度处理
    
    return decoder_block


def transformer_decoders(num_layers, decoder_template, mode="default"):
    """
    连接多层decoder blocks
    
    Args:
        mode: 
            - "default": FFN输出连接到下一层
            - "forward_attention": post_attn_norm输出连接到下一层，无梯度
    """
    forward_link_tensor = "ffn_res.y"
    backward_link_tensor = "ffn_res.dy"
    
    if mode == "forward_attention":
        forward_link_tensor = "post_attn_norm.y"
        backward_link_tensor = None
    elif mode == "attention":
        forward_link_tensor = "post_attn_norm.y"
        backward_link_tensor = "post_attn_norm.dy"
    
    links = dict()
    decoders = list()
    
    for i in range(num_layers):
        decoder = ReplicateGraph.apply(decoder_template, f"transformer.{i}.%s")
        decoders.append(decoder)
        
        if i > 0:
            # 前向连接
            links[
                f"transformer.{i-1}.{forward_link_tensor}"
            ] = f"transformer.{i}.input_norm.x"
            
            # 梯度连接（仅训练模式）
            if backward_link_tensor is not None:
                links[
                    f"transformer.{i}.input_norm.dx"
                ] = f"transformer.{i-1}.{backward_link_tensor}"

    decoders = ConnectGraph.apply(decoders, links)
    return decoders


def llama(
    num_layers, 
    embedding_path=None, 
    regenerate=False, 
    tpsp=False,
    mode="default"
):
    """
    构建Llama模型
    
    Args:
        num_layers: transformer层数
        embedding_path: embedding CSV路径
        regenerate: 是否强制重新生成
        tpsp: 是否使用TPSP并行
        mode: 
            - "default": 完整训练模式（attention + FFN + loss + 梯度）
            - "forward_attention": Decode推理模式（仅attention前向，无FFN，无loss）
            - "attention": 仅训练attention（无FFN，有梯度）
    """
    from . import CACHE_DIR
    import os

    cache_filename = os.path.join(CACHE_DIR, f"llama_{mode}_{num_layers}.csv")
    if os.path.exists(cache_filename) and not regenerate:
        return TensorGraph.load_tensor_graph(cache_filename)

    if embedding_path is None:
        embedding_path = "./sharding_spreadsheets/module3/tpsp/embedding.csv"
    
    # 加载embedding
    in_emb = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(embedding_path),
        "in_emb.%s",
        old_symbol_map_new_symbol={"Din": "Dvocal", "Dout": "Dmodel"},
    )
    out_emb = ReplicateGraph.apply(
        TensorGraph.load_tensor_graph(embedding_path),
        "out_emb.%s",
        old_symbol_map_new_symbol={"Din": "Dmodel", "Dout": "Dvocal"},
    )

    # 构建decoder blocks
    decoder_template = transformer_decoder_block(mode=mode)
    decoders = transformer_decoders(num_layers, decoder_template, mode=mode)

    links = dict()
    
    if mode == "forward_attention":
        # === Forward-only推理模式 ===
        # 仅前向连接，无梯度
        links["in_emb.y"] = "transformer.0.input_norm.x"
        links[f"transformer.{num_layers-1}.post_attn_norm.y"] = "out_emb.x"
        
        transformer = ConnectGraph.apply([decoders, in_emb, out_emb], links)
        # 不添加loss
        
    elif mode == "attention":
        # === Attention训练模式 ===
        links["in_emb.y"] = "transformer.0.input_norm.x"
        links["transformer.0.input_norm.dx"] = "in_emb.dy"
        links[f"transformer.{num_layers-1}.post_attn_norm.y"] = "out_emb.x"
        links["out_emb.dx"] = f"transformer.{num_layers-1}.post_attn_norm.dy"
        
        transformer = ConnectGraph.apply([decoders, in_emb, out_emb], links)
        
        # 添加loss
        loss = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph("./sharding_spreadsheets/module3/tpsp/loss.csv"),
            "loss.%s",
        )
        loss_links = dict()
        loss_links["out_emb.y"] = "loss.y"
        loss_links["loss.dy"] = "out_emb.dy"
        transformer = ConnectGraph.apply([transformer, loss], loss_links)
        
    else:  # mode == "default"
        # === 完整训练模式 ===
        links["in_emb.y"] = "transformer.0.input_norm.x"
        links["transformer.0.input_norm.dx"] = "in_emb.dy"
        links[f"transformer.{num_layers-1}.ffn_res.y"] = "out_emb.x"
        links["out_emb.dx"] = f"transformer.{num_layers-1}.ffn_res.dy"
        
        transformer = ConnectGraph.apply([decoders, in_emb, out_emb], links)
        
        # 添加loss
        loss = ReplicateGraph.apply(
            TensorGraph.load_tensor_graph("./sharding_spreadsheets/module3/tpsp/loss.csv"),
            "loss.%s",
        )
        loss_links = dict()
        loss_links["out_emb.y"] = "loss.y"
        loss_links["loss.dy"] = "out_emb.dy"
        transformer = ConnectGraph.apply([transformer, loss], loss_links)

    transformer.save_tensor_graph(cache_filename)
    return transformer


# 为了兼容性，保留gpt作为llama的别名
gpt = llama
```

---

## ? 使用方法

### 1. 在main.py中调用

如果使用新创建的文件:

```python
# main.py 中
elif args.model_type == "forward_attention":
    from models.stage1.llama_model_decode import llama as transformer_decode
    
    transformer = transformer_decode(
        num_stacks, 
        regenerate=True, 
        tpsp=True,
        mode="forward_attention"  # 指定decode模式
    )
```

### 2. 或直接修改现有的gpt_model.py

在 `models/stage1/gpt_model.py` 的 `gpt()` 函数中添加mode参数支持。

---

## ? 三种模式对比

| 特性 | default | attention | forward_attention |
|------|---------|-----------|-------------------|
| **Attention** | ? | ? | ? |
| **FFN** | ? | ? | ? |
| **梯度** | ? | ? | ? |
| **Loss** | ? | ? | ? |
| **用途** | 完整训练 | 只训练attention | Decode推理 |
| **输出节点** | `ffn_res.y` | `post_attn_norm.y` | `post_attn_norm.y` |
| **FSDP** | ? | ? | ? |

---

## ? 关键拼接逻辑差异

### Default模式的连接
```python
in_emb → transformer.0.input_norm → ... → transformer.N.ffn_res → out_emb → loss
   ↓                                                               ↑
   dy ←──────────────────────────────────────────────────────────── dx
```

### Forward_attention模式的连接
```python
in_emb → transformer.0.input_norm → ... → transformer.N.post_attn_norm → out_emb
(无梯度路径！)
```

**关键区别**:
1. 输出连接点不同：`ffn_res.y` vs `post_attn_norm.y`
2. 无反向梯度连接
3. 无loss节点

---

## ? 总结

您的观察完全正确！如果要decode-only:

1. **必须修改** `transformer_decoder_block()` - 添加mode参数，控制是否包含FFN
2. **必须修改** `llama()`/`gpt()` - 添加mode参数，控制是否包含loss和梯度连接
3. **可以复用** `transformer_decoders()` - 已经有mode支持
4. **可以复用** `group_query_attention()` - attention本身不需要改

**推荐方案**: 创建新文件 `llama_model_decode.py`，避免破坏现有代码。

---

**文档日期**: 2025-12-28  
**相关文件**: 
- `models/stage1/llama_model.py` (当前实现)
- `models/stage1/moe_model.py` (参考实现)

