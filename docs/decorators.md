# Nano-vLLM 装饰器速查

Python 装饰器用于包装函数或类：

```python
@decorator
def func():
    pass
```

近似等价于：

```python
func = decorator(func)
```

本项目使用了以下装饰器。

## `@torch.compile`

出现位置：

- `nanovllm/layers/activation.py`
- `nanovllm/layers/layernorm.py`
- `nanovllm/layers/rotary_embedding.py`
- `nanovllm/layers/sampler.py`

它通过 TorchDynamo 捕获 PyTorch 计算图，再由 Inductor 等后端优化和生成 GPU Kernel。主要作用是融合小算子、减少中间 Tensor 和 CUDA Kernel 启动开销。

首次调用通常包含编译开销；输入 shape、dtype、设备或控制流变化可能触发重新编译。项目中的 `enforce_eager=True` 只关闭 CUDA Graph，不会关闭显式的 `@torch.compile`。

## `@triton.jit`

出现位置：`nanovllm/layers/attention.py`

它把 Triton Language 函数即时编译为 GPU Kernel。项目中的 `store_kvcache_kernel` 使用它把新 token 的 K/V 写入 `slot_mapping` 指定的分页 KV Cache 槽位。

Kernel 使用网格语法启动：

```python
store_kvcache_kernel[(N,)](...)
```

其中 `N` 表示启动 N 个 Triton program。`tl.constexpr` 参数是编译期常量，可用于生成特化的 Kernel。

## `@torch.inference_mode()`

出现位置：`nanovllm/engine/model_runner.py`

它关闭自动求导、View Tracking 和 Version Counter 等训练相关机制，减少纯推理场景的显存与运行开销。与 `torch.no_grad()` 相比，它的限制更强，推理优化也更彻底。

## `@dataclass(slots=True)`

出现位置：

- `nanovllm/config.py`
- `nanovllm/sampling_params.py`
- `nanovllm/utils/context.py`

`@dataclass` 自动生成 `__init__`、`__repr__` 等方法。`slots=True` 使用固定属性槽位，减少实例内存，并阻止随意添加未声明的实例属性。

## `@classmethod`

出现位置：`nanovllm/engine/block_manager.py`

类方法的第一个参数是类 `cls`，而不是实例 `self`，可以通过类或实例调用：

```python
BlockManager.compute_hash(token_ids)
```

## `@property`

出现位置：`nanovllm/engine/sequence.py`

它把无参数方法暴露为只读计算属性。例如：

```python
seq.num_blocks
seq.num_completion_tokens
seq.is_finished
```

调用方不需要添加括号，属性值在访问时计算。

## `@lru_cache(1)`

出现位置：`nanovllm/layers/rotary_embedding.py`

它缓存 `get_rope()` 最近一组参数对应的返回值。相同参数再次调用时会复用已有的 RoPE 模块；`1` 表示缓存最多保留一项。

## 三种 GPU 优化方式的区别

| 机制 | 作用层级 | 主要用途 |
|---|---|---|
| `@torch.compile` | PyTorch 算子图 | 自动融合和生成优化 Kernel |
| `@triton.jit` | 自定义 GPU Kernel | 手工控制并行计算与显存访问 |
| CUDA Graph | GPU 操作序列 | 录制并重放固定操作，降低 CPU 启动开销 |

## 相关 Python 内置函数

### `zip()`

用法：

```python
zip(iterable1, iterable2, ...)
```

它把多个可迭代对象中相同位置的元素配对，返回一个惰性迭代器：

```python
names = ["a", "b"]
scores = [90, 80]
list(zip(names, scores))  # [("a", 90), ("b", 80)]
```

项目中使用它同时遍历请求和参数，以及 Sequence 和采样结果：

```python
for prompt, sp in zip(prompts, sampling_params):
    ...

for seq, token_id in zip(seqs, token_ids):
    ...
```

默认情况下，任一输入迭代结束后 `zip()` 就停止，因此长度不同时，多出的元素会被忽略。

### `isinstance()`

用法：

```python
isinstance(object, classinfo)
```

它判断对象是否为指定类型或其子类的实例：

```python
isinstance("hello", str)          # True
isinstance([1, 2], (list, tuple)) # True
```

项目中用它区分字符串 prompt、token ID 列表和不同配置类型：

```python
if isinstance(prompt, str):
    prompt = self.tokenizer.encode(prompt)

if not isinstance(sampling_params, list):
    sampling_params = [sampling_params] * len(prompts)
```

相比 `type(value) is SomeType`，`isinstance()` 还会接受 `SomeType` 的子类实例。

### `getattr()`

用法：

```python
getattr(object, "attribute_name")
getattr(object, "attribute_name", default)
```

它按照字符串名称读取属性。没有提供默认值且属性不存在时，会抛出 `AttributeError`：

```python
getattr(config, "head_dim", default_head_dim)
```

项目中还使用它进行动态方法分发：

```python
method = getattr(self, method_name, None)
return method(*args)
```

这样 `"run"`、`"exit"` 等字符串可以映射到同名实例方法。

### `hasattr()`

用法：

```python
hasattr(object, "attribute_name")
```

它判断对象是否具有指定属性，返回布尔值：

```python
hasattr(module, "k_cache")
```

项目遍历模型子模块时，用它识别拥有 KV Cache 属性的 Attention 模块：

```python
if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
    module.k_cache = ...
    module.v_cache = ...
```

`hasattr()` 内部会尝试获取属性并捕获 `AttributeError`；如果属性是 `property`，检查时可能执行对应的 getter。
