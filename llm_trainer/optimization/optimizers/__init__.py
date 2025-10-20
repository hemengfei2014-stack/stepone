"""
优化器模块

包含各种优化器的实现：
- muon: Muon优化器，基于牛顿法的二阶优化器
- sophia: SophiaG优化器，适用于大模型训练
- lion_pytorch: Lion优化器，内存效率高
"""

# 可选导入，避免缺少依赖时报错
try:
    from .muon import Muon, SingleDeviceMuon, MuonWithAuxAdam, SingleDeviceMuonWithAuxAdam
except ImportError:
    Muon = None
    SingleDeviceMuon = None
    MuonWithAuxAdam = None
    SingleDeviceMuonWithAuxAdam = None

try:
    from .sophia import SophiaG
except ImportError:
    SophiaG = None

try:
    from .lion_pytorch import Lion
except ImportError:
    Lion = None

__all__ = [
    'Muon', 'SingleDeviceMuon', 'MuonWithAuxAdam', 'SingleDeviceMuonWithAuxAdam',
    'SophiaG', 'Lion'
]