# 基础设施改动说明（小组成员复用前必读）

本创新点「checkpoint 时序集成」需要保留每张图训练过程中的**中间 checkpoint**。
但仓库原版 checkpoint 剪枝逻辑会删除这些中间文件，因此需要做两处**通用基础设施改动**。
改动是向后兼容的（默认行为不变），不会影响已有的 baseline 和其他创新实验。

## 改动 1：`platform/checkpoint_manager/torch_store.py`

给 `CheckpointStore.__init__` 新增一个可选参数 `keep_intermediate_all`（默认 `False`）。

```python
class CheckpointStore:
    def __init__(self, root: Path, keep_last: int = 3, keep_intermediate_all: bool = False):
        ...
        self.keep_intermediate_all = keep_intermediate_all
        ...
```

并在 `_prune` 里，把原来硬编码的「只有当前图保留 keep_last 个、已完成的图只留 1 个」，
改成：当 `keep_intermediate_all=True` 时，**所有图（含已完成的）都保留 keep_last 个**。

原逻辑：
```python
keep = items[: self.keep_last] if img_idx == current_image_index else items[:1]
```

新逻辑：
```python
if self.keep_intermediate_all:
    keep = items[: self.keep_last]          # 所有图都保留 keep_last 个
else:
    keep = items[: self.keep_last] if img_idx == current_image_index else items[:1]
```

## 改动 2：`papers/ZS-HPD/reproduction/engine.py`

`ExperimentRunner.__init__` 里初始化 `CheckpointStore` 时，从配置读取开关并传入：

原代码：
```python
self.store = CheckpointStore(self.ckpt_dir, keep_last=cfg["checkpoint"]["keep_last"])
```

新代码：
```python
self.store = CheckpointStore(
    self.ckpt_dir,
    keep_last=cfg["checkpoint"]["keep_last"],
    keep_intermediate_all=bool(cfg["checkpoint"].get("keep_intermediate_all", False)),
)
```

## 为什么这样做是安全的

1. `keep_intermediate_all` 默认 `False`，不改任何现有实验的剪枝行为。
2. `keep_intermediate_all` 属于 `checkpoint` 段字段，**不在训练指纹（fingerprint）里**，
   因此打开/关闭它不会导致历史断点失效。
3. 只在 `innov_ckpt_ensemble_s25.toml` 这类专门配置里设 `keep_intermediate_all = true`。

## 注意事项

- 保留全部中间 checkpoint 会增加磁盘占用：每张图 15 个 × ~1.5MB ≈ 22.5MB，24 张图约 540MB。
  实验跑完后若不需中间权重，可手动清理。
- 如果你不想改动 `torch_store.py`，也可以用一个更省事但更脏的办法：把 `keep_last` 设得极大
  （如 100000）**并且**临时注释掉 `_prune` 里的 `else items[:1]` 分支。但推荐用上面的开关方式。
