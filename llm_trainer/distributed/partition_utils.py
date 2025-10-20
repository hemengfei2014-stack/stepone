from typing import Optional, Callable
from contextlib import contextmanager
import itertools
from packaging import version
from torch import nn
import torch.distributed as dist

from ..infrastructure.tools import TrainerTools
from .parallel import DsParallel


@contextmanager
def unwrap_model_for_generation(model: nn.Module):
    """
    用途：在生成/推理场景下，为 DeepSpeed ZeRO-3 引擎暂时提供“完整参数视图”，确保上层调用在访问参数时不与 ZeRO 的自动分片逻辑冲突。
    行为：
    - 若当前并行为 DeepSpeed（DsParallel），且模型为 ZeRO-3：
      1) 在 deepspeed.zero.GatheredParameters 上下文中暂时聚合参数。
      2) 临时移除优化器的前/后向钩子（如果存在），避免钩子在“额外访问参数”期间误触发。
      3) 将原始 nn.Module（engine.module）暴露给调用方使用。
      4) 退出上下文后恢复优化器钩子与参数分片。
    - 其他情况：直接返回 unwrap_model(model)。
    参数：
    - model: DeepSpeedEngine 或普通 nn.Module。
    返回：
    - 生成器语义：yield 一个“可直接访问完整参数”的 nn.Module。
    注意：只读访问无需指定 modifier_rank；若要原地修改参数，建议使用 modifier_rank=0 的上下文（参见 zero3_param_scope）。
    """
    if TrainerTools().parallel.__class__.__name__ == 'DsParallel':
        import deepspeed
        assert isinstance(model, deepspeed.DeepSpeedEngine)
        # 使用更准确的ZeRO-3判断方法
        # 在 ZeRO-3 下，参数被分片存放在各个 rank 上； DeepSpeed 会在前向/反向自动收集和再分片。
        # 为了在这些自动流程之外“额外访问”参数（例如手动初始化、导出全量 state_dict 等）
        # 需要用 deepspeed.zero.GatheredParameters 把参数在上下文里暂时聚合成完整视图，退出时再还原为分片
        if hasattr(model, 'zero_optimization_stage') and model.zero_optimization_stage() == 3:
            # 在 ZeRO-3 下，必须在参数聚合上下文中执行，以确保底层模块拥有完整参数
            # 不添加 modifier_rank 的典型场景：只读访问
            # 添加 modifier_rank=0 的典型场景：就地修改参数，需在退出上下文时将 rank0 的改动同步到所有 rank
            with deepspeed.zero.GatheredParameters(model.parameters()):
                # 仅当优化器存在时，才移除/恢复钩子，避免 None 造成的错误
                if hasattr(model, 'optimizer') and model.optimizer is not None:
                    _remove_hooks(model)
                try:
                    yield unwrap_model(model)
                finally:
                    if hasattr(model, 'optimizer') and model.optimizer is not None:
                        _add_hooks(model)
        else:
            yield unwrap_model(model)
    else:
        # 现在只支持 DeepSpeed，这个分支理论上不会执行
        yield model


def sync_model_params(_from: nn.Module, _to: Optional[nn.Module], mixup_alpha: float = 1.0):
    """
    同步模型参数（支持纯覆盖与线性混合），必须在所有 rank 上调用。
    适用场景：
    - 将一个模型的权重广播/拷贝到另一个模型（如 GRPO 将 ref 模型与主模型权重对齐）。
    约束：
    - _to 为 None 时，仅在 rank0 上提取 state_dict 并广播给其他进程（只用于查询，不写入）。
    - 当前函数不适用于 _to 是 ZeRO-3 引擎对象时的就地原地写入（此类写入请使用 _sync_ds_model_params 或 apply_to_params）。
    参数：
    - _from: 源模型（DeepSpeedEngine）。
    - _to: 目标模型（nn.Module 或 DeepSpeedEngine）。
    - mixup_alpha: 1.0 表示纯覆盖；(0,1) 执行线性混合。
    """
    # 只支持DeepSpeed，简化逻辑
    state_dict = _get_ds_model_params(_from, only_rank0=_to is None)

    if not _to or not state_dict:
        return

    unwrap_to_model = unwrap_model(_to)
    if mixup_alpha == 1.0:
        # 直接覆盖
        unwrap_to_model.load_state_dict(state_dict)
    else:
        # 混合参数
        for param_name, target_param in unwrap_to_model.named_parameters():
            if param_name in state_dict:
                from_param_tensor = state_dict[param_name]
                target_param.data.mul_(1.0 - mixup_alpha).add_(
                    from_param_tensor.data.to(target_param.device),
                    alpha=mixup_alpha
                )


def unwrap_model(model) -> nn.Module:
    """
    解包 DeepSpeedEngine，返回其内部的 nn.Module；若非 DeepSpeedEngine，则原样返回。
    """
    try:
        import deepspeed
        if isinstance(model, deepspeed.DeepSpeedEngine):
            return model.module
    except: ...

    return model


def _get_ds_full_state_dict_on_rank0(model: nn.Module) -> Optional[dict]:
    """
    在所有 rank 上调用，仅在主进程（rank0）返回完整 state_dict，其余返回 None。
    - ZeRO-0/1/2：直接在 rank0 上读取 module.state_dict。
    - ZeRO-3：使用 GatheredParameters(modifier_rank=0) 聚合后在 rank0 上读取。
    返回：
    - dict 或 None（仅 rank0 有值）。
    """
    import deepspeed
    assert isinstance(model, deepspeed.DeepSpeedEngine)

    if model.zero_optimization_stage() != 3:
        if TrainerTools().parallel.is_main_process:
            return {k: v.cpu().clone() for k, v in model.module.state_dict().items()}
        return None

    # --- ZeRO-3 ---
    # 只调用一次 GatheredParameters，传入所有参数
    with deepspeed.zero.GatheredParameters(model.parameters(), modifier_rank=0):
        if TrainerTools().parallel.is_main_process:
            # 在这个 'with' 代码块内，rank 0 上的 model.module 拥有完整的参数
            # 所以我们可以像操作普通模型一样直接调用 state_dict()
            full_state_dict = model.module.state_dict()

            # 将其克隆到 CPU 并返回
            return {k: v.cpu().clone() for k, v in full_state_dict.items()}

    # 其他 rank 执行到这里时，上下文结束，直接返回 None
    return None


def _get_ds_model_params(model: nn.Module, only_rank0=False):
    """
    从 DeepSpeedEngine 高效提取完整的 FP32 state_dict，兼容 ZeRO Stages 0/1/2/3。
    在 ZeRO-3 下先在 rank0 聚合与读取，再通过 dist.broadcast_object_list 广播到所有进程。
    参数：
    - only_rank0: True 时仅在 rank0 返回字典，其他 rank 返回 None；False 时所有 rank 获得副本。
    返回：
    - dict 或 None。
    """
    import deepspeed
    assert isinstance(model, deepspeed.DeepSpeedEngine)
    state_dict = _get_ds_full_state_dict_on_rank0(model)

    # 现在，只有 rank 0 上的 state_dict 是一个有效的字典，其他 rank 上是 None。
    # 我们需要将其广播给所有进程。
    if not only_rank0 and TrainerTools().parallel.world_size > 1:
        # 准备一个列表，rank 0 有数据，其他 rank 是占位符
        object_list = [state_dict] if TrainerTools().parallel.is_main_process else [None]
        # 执行广播，这个操作是阻塞的，会同步所有进程
        dist.broadcast_object_list(object_list, src=0)
        # 所有进程从列表中获取广播后的 state_dict 副本
        state_dict = object_list[0]

    return state_dict


def _copy_params(model, target_model, mixup_alpha):
    for target_param, copy_param in zip(target_model.parameters(), model.parameters()):
        target_param.data.mul_(1.0 - mixup_alpha).add_(copy_param.data, alpha=mixup_alpha)


def _sync_ds_model_params(_from: nn.Module, _to: Optional[nn.Module], mixup_alpha: float = 1.0):
    """
    在 DeepSpeed 引擎之间高效进行参数同步/线性混合。
    - ZeRO-3：在 GatheredParameters(modifier_rank=0) 下聚合 _from 与 _to 的参数，仅在 rank0 执行写入，然后退出时同步到所有 rank。
    - 其他阶段：直接就地写入。
    """
    import deepspeed
    assert isinstance(_from, deepspeed.DeepSpeedEngine)

    origin_from = unwrap_model(_from)

    if _from.zero_optimization_stage() == 3:
        with deepspeed.zero.GatheredParameters(list(origin_from.parameters()) + list(_to.parameters()), modifier_rank=0):
            # why only rank 0?
            if TrainerTools().parallel.is_main_process:
                _copy_params(origin_from, _to, mixup_alpha)
    else:
        _copy_params(origin_from, _to, mixup_alpha)


def _add_hooks(model: nn.Module) -> None:
    """Adds the optimizer hooks from a DeepSpeed ZeRO-3 model."""
    import deepspeed
    assert isinstance(model, deepspeed.DeepSpeedEngine)

    if not hasattr(model, "optimizer"):  # before the first training step, the model has no optimizer
        return
    if model.optimizer is not None and hasattr(model.optimizer, "parameter_offload"):
        optimizer_offload = model.optimizer.parameter_offload
    elif model.optimizer is not None:
        optimizer_offload = model.optimizer
    else:
        raise RuntimeError("The model optimizer is None, which is not yet supported.")
    if version.parse(deepspeed.__version__) >= version.parse("0.16.4"):
        # Account for renaming in https://github.com/deepspeedai/DeepSpeed/pull/6847
        optimizer_offload._register_deepspeed_module(optimizer_offload.module)
    else:
        optimizer_offload._register_hooks_recursively(optimizer_offload.module)


def _remove_hooks(model: nn.Module) -> None:
    """Removes the optimizer hooks from a DeepSpeed ZeRO-3 model."""
    import deepspeed
    assert isinstance(model, deepspeed.DeepSpeedEngine)

    if not hasattr(model, "optimizer"):  # before the first training step, the model has no optimizer
        return
    if model.optimizer is not None and hasattr(model.optimizer, "parameter_offload"):
        optimizer_offload = model.optimizer.parameter_offload
    elif model.optimizer is not None:
        optimizer_offload = model.optimizer
    else:
        raise RuntimeError("The model optimizer is None, which is not yet supported.")

    for param in _iter_params(optimizer_offload.module, recurse=True):
        param.ds_active_sub_modules.clear()

    for hook in optimizer_offload.forward_hooks:
        hook.remove()
    for hook in optimizer_offload.backward_hooks:
        hook.remove()

    optimizer_offload.forward_hooks = []
    optimizer_offload.backward_hooks = []


def _iter_params(module, recurse=False):
    return [param for _, param in _get_all_parameters(module, recurse)]


def _get_all_parameters(sub_module, recurse=False):
    return itertools.chain(sub_module.named_parameters(recurse=recurse), sub_module.ds_external_parameters())


# -------------------------
# 常用辅助功能（新增）
# -------------------------

@contextmanager
def zero3_param_scope(
    model: nn.Module,
    params: Optional[list] = None,
    modifier_rank: Optional[int] = None,
    remove_hooks: bool = True,
    readonly: bool = False,
):
    """
    通用的 ZeRO-3 参数聚合上下文管理器。
    用途：在模块外部“读/写”分片参数时，统一管理 GatheredParameters + 钩子移除/恢复。
    参数：
    - model: DeepSpeedEngine。
    - params: 需要聚合的参数列表（默认使用 model.parameters()）。
    - modifier_rank: 若会原地修改参数，建议设置为 0，确保退出上下文时同步一致性；只读访问可不设置。
    - remove_hooks: 进入上下文前是否移除优化器钩子（默认 True）。
    - readonly: 显式标注只读场景（仅用于语义提示，不改变行为）。
    返回：
    - 生成器语义：yield 已解包的 nn.Module（engine.module），在上下文中具有完整参数视图。
    """
    import deepspeed
    assert isinstance(model, deepspeed.DeepSpeedEngine)

    params = params or list(model.parameters())
    ctx = deepspeed.zero.GatheredParameters(params, modifier_rank=modifier_rank) if hasattr(model, 'zero_optimization_stage') and model.zero_optimization_stage() == 3 else contextmanager(lambda: (yield None))()

    # 钩子处理仅在 ZeRO-3 且 remove_hooks=True 时生效
    if hasattr(model, 'zero_optimization_stage') and model.zero_optimization_stage() == 3:
        if remove_hooks and hasattr(model, 'optimizer') and model.optimizer is not None:
            _remove_hooks(model)
    try:
        with ctx:
            yield unwrap_model(model)
    finally:
        if hasattr(model, 'zero_optimization_stage') and model.zero_optimization_stage() == 3:
            if remove_hooks and hasattr(model, 'optimizer') and model.optimizer is not None:
                _add_hooks(model)


def get_full_state_dict(model: nn.Module, broadcast: bool = True) -> Optional[dict]:
    """
    获取完整 state_dict 的便捷函数。
    - ZeRO-3：在内部处理聚合与广播（如需要）。
    - 返回：当 broadcast=True 时，所有 rank 都获得副本；否则仅 rank0 有值。
    """
    sd = _get_ds_full_state_dict_on_rank0(model)
    if broadcast and sd is not None and TrainerTools().parallel.world_size > 1:
        obj_list = [sd] if TrainerTools().parallel.is_main_process else [None]
        dist.broadcast_object_list(obj_list, src=0)
        return obj_list[0]
    return sd


def apply_to_params(model: nn.Module, fn: Callable[[nn.Parameter, str], None], modifier_rank: int = 0) -> None:
    """
    在 ZeRO-3 模型上安全地“原地修改参数”。
    - 在 GatheredParameters(modifier_rank=0) 下遍历并对每个参数执行 fn(param, name)。
    - 退出上下文时由 DeepSpeed 将 rank0 的改动同步到所有 rank。
    仅在需要写入时使用；只读场景请直接用 zero3_param_scope(..., readonly=True)。
    """
    import deepspeed
    assert isinstance(model, deepspeed.DeepSpeedEngine)
    origin = unwrap_model(model)
    if hasattr(model, 'zero_optimization_stage') and model.zero_optimization_stage() == 3:
        with deepspeed.zero.GatheredParameters(origin.parameters(), modifier_rank=modifier_rank):
            for name, p in origin.named_parameters():
                fn(p, name)
    else:
        for name, p in origin.named_parameters():
            fn(p, name)
