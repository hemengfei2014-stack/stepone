"""
优化器工厂模块

基于 scripts/test_optimizers/deepspeed_optimizers.py 的测试结果，
提供统一的优化器创建接口，支持 DeepSpeed原生优化器 和 定义pytorch优化器。

支持的优化器：
- sophia: SophiaG优化器，适用于大模型训练
- lion: Lion优化器，内存效率高
- adafactor: Adafactor优化器，适用于Transformer模型
- muon: Muon优化器，基于牛顿法的二阶优化器
- adam/adamw: 标准的Adam和AdamW优化器

根据测试结果，某些优化器在特定DeepSpeed配置下可能不稳定，
工厂会根据配置自动选择最佳的创建方式。
"""

from typing import Optional, Dict, Any, Union
import torch
import torch.nn as nn
from ..infrastructure.log import log

# 可选依赖导入
try:
    from .optimizers.sophia import SophiaG
except ImportError:
    SophiaG = None

try:
    from .optimizers.lion_pytorch import Lion
except ImportError:
    Lion = None

try:
    from transformers.optimization import Adafactor
except ImportError:
    Adafactor = None

try:
    import deepspeed
except ImportError:
    deepspeed = None


class OptimizerFactory:
    """
    优化器工厂类
    
    根据测试结果和最佳实践，为不同场景提供优化器创建服务：
    1. DeepSpeed场景：优先使用DeepSpeed配置创建优化器
    2. 非DeepSpeed场景：直接创建PyTorch优化器实例
    3. 自动处理参数分组（特别是Muon优化器的特殊要求）
    4. 提供兼容性检查和错误处理
    """
    
    # 支持的优化器类型
    SUPPORTED_OPTIMIZERS = {
        'sophia', 'lion', 'adafactor', 'muon', 'adam', 'adamw'
    }
    
    # 根据测试结果，这些优化器在特定DeepSpeed配置不稳定, 技术发展太快，现在的结论很快就会改变
    DEEPSPEED_INCOMPATIBLE = {
        'muon': ['stage3', 'stage3-cpu', 'stage3-cpuopt', 'fp16'],  # Muon与Stage3和FP16不兼容
        'sophia': ['stage1-cpuopt', 'stage2-cpuopt', 'stage3-cpuopt'],  # Sophia与CPU优化器不兼容
        'adafactor': ['stage1-cpuopt', 'stage2-cpuopt', 'stage3-cpuopt'],  # Adafactor与CPU优化器不兼容
    }
    
    @classmethod
    def create_optimizer(
        cls,
        model: nn.Module,
        optimizer_name: str,
        learning_rate: float,
        weight_decay: float = 0.01,
        use_deepspeed: bool = False,
        deepspeed_config: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Optional[torch.optim.Optimizer]:
        """
        创建优化器实例
        
        Args:
            model: 要优化的模型
            optimizer_name: 优化器名称 ('sophia', 'lion', 'adafactor', 'muon', 'adam', 'adamw')
            learning_rate: 学习率
            weight_decay: 权重衰减
            use_deepspeed: 是否使用DeepSpeed
            deepspeed_config: DeepSpeed配置字典
            **kwargs: 其他优化器参数
            
        Returns:
            优化器实例，如果使用DeepSpeed配置创建则返回None
            
        Raises:
            ValueError: 不支持的优化器类型或配置不兼容
            ImportError: 缺少必要的依赖包
        """
        # 入参日志（截断过长的kwargs键）
        try:
            kw_keys = list(kwargs.keys())
            if len(kw_keys) > 8:
                kw_keys = kw_keys[:8] + ["..."]
            log(
                f"[OptimizerFactory] 准备创建优化器: name={optimizer_name}, lr={learning_rate}, wd={weight_decay}, "
                f"use_deepspeed={use_deepspeed}, kwargs_keys={kw_keys}"
            )
        except Exception:
            pass

        optimizer_name = optimizer_name.lower()
        log(f"[OptimizerFactory] 规范化优化器名称: {optimizer_name}")
        
        if optimizer_name not in cls.SUPPORTED_OPTIMIZERS:
            log(
                f"[OptimizerFactory] 不支持的优化器: {optimizer_name}. 支持: {', '.join(cls.SUPPORTED_OPTIMIZERS)}"
            )
            raise ValueError(
                f"不支持的优化器: {optimizer_name}. "
                f"支持的优化器: {', '.join(cls.SUPPORTED_OPTIMIZERS)}"
            )
        
        # DeepSpeed场景：原生支持的优化器通过配置创建（包括 Muon）
        if use_deepspeed and optimizer_name in ['lion', 'adam', 'adamw']:
            log(
                f"[OptimizerFactory] 走DeepSpeed原生优化器路径: {optimizer_name}, lr={learning_rate}, wd={weight_decay}"
            )
            return None  # 由DeepSpeed通过配置创建
        
        # DeepSpeed场景：原生不支持的优化器通过创建pytorch优化器实例
        # 1. 检查DeepSpeed兼容性
        if use_deepspeed and deepspeed_config:
            variant_attributes = cls.get_deepspeed_variant(deepspeed_config)
            log(
                f"[OptimizerFactory] DeepSpeed兼容性检查: opt={optimizer_name}, variant_attrs={variant_attributes}"
            )
            cls._check_deepspeed_compatibility(optimizer_name, variant_attributes)

        # 2. 直接创建的优化器
        opt = cls._create_pytorch_optimizer(
            model, optimizer_name, learning_rate, weight_decay, **kwargs
        )
        log(
            f"[OptimizerFactory] 已创建PyTorch优化器实例: {optimizer_name}, lr={learning_rate}, wd={weight_decay}"
        )
        return opt
    

    @classmethod
    def _parse_variant_string(cls, variant: str) -> list:
        """
        解析变体字符串为属性列表
        
        Args:
            variant: 变体字符串 (如 'stage2-cpu', 'stage3', 'stage2 bf16')
            
        Returns:
            属性列表 (如 ['stage2', 'cpu'], ['stage3'], ['stage2', 'bf16'])
        """
        # 处理连字符分隔的变体
        if '-' in variant:
            tokens = variant.split('-')
            try:
                log(f"[OptimizerFactory] 解析DeepSpeed变体(连字符): '{variant}' -> {tokens}")
            except Exception:
                pass
            return tokens
        # 处理空格分隔的变体
        elif ' ' in variant:
            tokens = variant.split()
            try:
                log(f"[OptimizerFactory] 解析DeepSpeed变体(空格): '{variant}' -> {tokens}")
            except Exception:
                pass
            return tokens
        # 单一变体
        else:
            try:
                log(f"[OptimizerFactory] 解析DeepSpeed变体(单值): '{variant}' -> {[variant]}")
            except Exception:
                pass
            return [variant]

    @classmethod
    def _check_deepspeed_compatibility(
        cls, 
        optimizer_name: str, 
        variant_attributes: list
    ) -> None:
        """检查优化器与DeepSpeed变体属性的兼容性
        规则：如果当前变体属性集包含某个不兼容组合的所有属性，则判定为不兼容。
        例如：['stage1','cpuopt','fp16'] 应匹配到 'stage1-cpuopt' 的不兼容。
        """
        optimizer_name = optimizer_name.lower()
        
        # 检查DEEPSPEED_INCOMPATIBLE字典中定义的不兼容配置
        if optimizer_name in cls.DEEPSPEED_INCOMPATIBLE:
            incompatible_variants = cls.DEEPSPEED_INCOMPATIBLE[optimizer_name]
            current_attrs_lower = {attr.lower() for attr in variant_attributes}
            
            # 检查是否匹配任何不兼容的组合（子集匹配）
            for incompatible_variant in incompatible_variants:
                tokens = cls._parse_variant_string(incompatible_variant)
                tokens_lower = {t.lower() for t in tokens}
                if tokens_lower.issubset(current_attrs_lower):
                    log(
                        f"[OptimizerFactory] 发现不兼容组合: opt={optimizer_name}, variant={incompatible_variant}, "
                        f"当前属性={current_attrs_lower}"
                    )
                    raise ValueError(
                        f"{optimizer_name}优化器与DeepSpeed {incompatible_variant}不兼容"
                    )
        try:
            log(
                f"[OptimizerFactory] DeepSpeed兼容性检查通过: opt={optimizer_name}, attrs={variant_attributes}"
            )
        except Exception:
            pass
    
    @classmethod
    def _create_pytorch_optimizer(
        cls,
        model: nn.Module,
        optimizer_name: str,
        learning_rate: float,
        weight_decay: float,
        **kwargs
    ) -> torch.optim.Optimizer:
        """创建PyTorch优化器实例"""
        log(
            f"[OptimizerFactory] 创建PyTorch优化器: {optimizer_name}, lr={learning_rate}, wd={weight_decay}, kwargs={{{', '.join([k for k in kwargs.keys()])}}}"
        )
        if optimizer_name == 'sophia':
            if SophiaG is None:
                log("[OptimizerFactory] SophiaG未安装，无法创建sophia优化器")
                raise ImportError(
                    "SophiaG未安装。请确保sophia.py文件在llm_trainer目录中"
                )
            log("[OptimizerFactory] 使用SophiaG优化器")
            return SophiaG(
                model.parameters(),
                lr=learning_rate,
                betas=kwargs.get('betas', (0.965, 0.99)),
                rho=kwargs.get('rho', 0.04),
                weight_decay=weight_decay
            )
        
        elif optimizer_name == 'lion':
            if Lion is None:
                log("[OptimizerFactory] Lion未安装，无法创建lion优化器")
                raise ImportError(
                    "Lion未安装。请确保lion_pytorch目录在llm_trainer目录中"
                )
            log("[OptimizerFactory] 使用Lion优化器")
            return Lion(
                model.parameters(),
                lr=learning_rate,
                betas=kwargs.get('betas', (0.9, 0.99)),
                weight_decay=weight_decay
            )
        
        elif optimizer_name == 'adafactor':
            if Adafactor is None:
                log("[OptimizerFactory] Adafactor未安装，请安装transformers库")
                raise ImportError(
                    "Adafactor未安装。请安装transformers库"
                )
            log("[OptimizerFactory] 使用Adafactor优化器")
            return Adafactor(
                model.parameters(),
                lr=learning_rate,
                scale_parameter=kwargs.get('scale_parameter', True),
                relative_step=kwargs.get('relative_step', False),
                warmup_init=kwargs.get('warmup_init', False),
                eps=kwargs.get('eps', (1e-30, 1e-3)),
                clip_threshold=kwargs.get('clip_threshold', 1.0),
                decay_rate=kwargs.get('decay_rate', -0.8),
                beta1=kwargs.get('beta1', None),
                weight_decay=kwargs.get('weight_decay', 0.0)  # Adafactor通常不使用weight_decay
            )
        
        elif optimizer_name == 'muon':
            # Muon需要特殊的参数分组，使用MuonWithAuxAdam
            log("[OptimizerFactory] 使用Muon优化器，准备创建参数分组")
            param_groups = cls._create_muon_param_groups(model, learning_rate)
            try:
                from .optimizers.muon import MuonWithAuxAdam
            except ImportError:
                log("[OptimizerFactory] Muon未安装，无法创建MuonWithAuxAdam")
                raise ImportError(
                    "Muon未安装。请确保muon.py文件在llm_trainer/optimizers目录中"
                )
            log("[OptimizerFactory] 使用MuonWithAuxAdam优化器")
            return MuonWithAuxAdam(param_groups)
        
        elif optimizer_name == 'adam':
            log("[OptimizerFactory] 使用Adam优化器")
            return torch.optim.Adam(
                model.parameters(),
                lr=learning_rate,
                betas=kwargs.get('betas', (0.9, 0.999)),
                eps=kwargs.get('eps', 1e-8),
                weight_decay=weight_decay
            )
        
        elif optimizer_name == 'adamw':
            log("[OptimizerFactory] 使用AdamW优化器")
            return torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                betas=kwargs.get('betas', (0.9, 0.999)),
                eps=kwargs.get('eps', 1e-8),
                weight_decay=weight_decay
            )
        
        else:
            log(f"[OptimizerFactory] 未实现的优化器类型: {optimizer_name}")
            raise ValueError(f"未实现的优化器: {optimizer_name}")

    @classmethod
    def create_optimizer_for_trainer(
        cls,
        model: nn.Module,
        optim_config,
        *,
        freeze_llm_model: bool = False,
        parallel_backend: Optional[object] = None,
        parallel_kwargs: Optional[Dict[str, Any]] = None,
        learning_rate: Optional[float] = None,
    ) -> torch.optim.Optimizer:
        """为 Trainer 封装的优化器创建入口。
        - 吸收 DeepSpeed 判定与占位符优化器回退逻辑；
        - 统一异常处理，确保返回一个可用的 torch.optim.Optimizer。

        Args:
            model: 训练模型
            optim_config: TrainConfig.optim_config 对象
            freeze_llm_model: 是否冻结 LLM 主干（用于获取可训练参数）
            parallel_backend: 并行后端实例（用于判定 DeepSpeed）
            parallel_kwargs: 并行初始化参数（可能包含 DeepSpeed optimizer 配置）
            learning_rate: 覆盖 optim_config.initial_lr 的可选值

        Returns:
            torch.optim.Optimizer: 始终返回一个可用的优化器实例；若由 DeepSpeed 配置创建真实优化器，则返回占位符 AdamW。
        """
        try:
            # 延迟导入，避免循环依赖
            from ..distributed.parallel import DsParallel
            from ..utils.utils import get_trainable_params
        except Exception:
            DsParallel = None
            get_trainable_params = None

        opt_name = str(getattr(optim_config, 'optim_type', 'adam')).lower()
        wd = float(getattr(optim_config, 'weight_decay', 0.0))
        lr = float(learning_rate if learning_rate is not None else getattr(optim_config, 'initial_lr'))

        # 判定是否走 DeepSpeed 路径
        use_ds = bool(DsParallel is not None and parallel_backend and parallel_backend.__class__.__name__ == 'DsParallel' and parallel_kwargs)

        try:
            created = cls.create_optimizer(
                model=model,
                optimizer_name=opt_name,
                learning_rate=lr,
                weight_decay=wd,
                use_deepspeed=use_ds,
                deepspeed_config=parallel_kwargs if use_ds else None,
            )

            # 若返回 None，表示希望由 DeepSpeed 配置创建真实优化器
            if created is None:
                try:
                    log(f"[OptimizerFactory] 由DeepSpeed配置创建优化器: {opt_name} -> 返回占位符 AdamW")
                except Exception:
                    pass
                # 使用占位符 AdamW（Parallel.process 在检测到 ds_config['optimizer'] 时会忽略传入 optimizer）
                params = model.parameters()
                if get_trainable_params is not None:
                    try:
                        params = get_trainable_params(model, freeze_llm_model)
                    except Exception:
                        params = model.parameters()
                return torch.optim.AdamW(params, lr=lr, weight_decay=wd)

            # 正常返回创建的优化器
            return created

        except (ValueError, ImportError) as e:
            # 创建失败时的统一回退
            try:
                log(f"[OptimizerFactory] 创建优化器失败，回退到 AdamW: {e}")
            except Exception:
                pass
            params = model.parameters()
            if get_trainable_params is not None:
                try:
                    params = get_trainable_params(model, freeze_llm_model)
                except Exception:
                    params = model.parameters()
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    
    @classmethod
    def _create_muon_param_groups(cls, model: nn.Module, learning_rate: float):
        """
        为Muon优化器创建参数分组
        
        基于muon_test.py的实现和实际模型结构：
        - 隐藏矩阵参数 (ndim >= 2, 排除embedding和lm_head): 用 Muon
        - 头部参数 (lm_head, embedding): 用 AdamW
        - 标量参数 (ndim < 2): 用 AdamW
        """
        # 分离不同类型的参数
        hidden_matrix_params = []
        head_params = []
        scalar_params = []
        
        sample_hidden_names = []
        sample_head_names = []
        sample_scalar_names = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
                
            # 头部参数（输出层和嵌入层）- 使用AdamW
            if ('lm_head' in name or 'embed_tokens' in name or 
                'head_norm' in name or 'embed' in name):
                head_params.append(param)
                if len(sample_head_names) < 5:
                    sample_head_names.append(name)
            # 标量参数（bias、norm等1维参数）- 使用AdamW
            elif param.ndim < 2:
                scalar_params.append(param)
                if len(sample_scalar_names) < 5:
                    sample_scalar_names.append(name)
            # 隐藏层矩阵参数（注意力、MLP等2维以上参数）- 使用Muon
            elif param.ndim >= 2:
                hidden_matrix_params.append(param)
                if len(sample_hidden_names) < 5:
                    sample_hidden_names.append(name)
            else:
                # 兜底：其他参数使用AdamW
                head_params.append(param)
                if len(sample_head_names) < 5:
                    sample_head_names.append(name)
        
        param_groups = []
        
        # 汇总日志
        try:
            log(
                f"[OptimizerFactory] Muon参数分组统计: hidden={len(hidden_matrix_params)} (示例: {sample_hidden_names}), "
                f"head={len(head_params)} (示例: {sample_head_names}), scalar={len(scalar_params)} (示例: {sample_scalar_names}), lr={learning_rate}"
            )
        except Exception:
            pass

        # AdamW参数组
        if head_params:
            param_groups.append({
                'params': head_params,
                'lr': learning_rate,
                'betas': (0.8, 0.95),
                'eps': 1e-10,
                'use_muon': False
            })
        
        if scalar_params:
            param_groups.append({
                'params': scalar_params,
                'lr': learning_rate,
                'betas': (0.8, 0.95),
                'eps': 1e-10,
                'use_muon': False
            })
        
        # Muon参数组
        if hidden_matrix_params:
            param_groups.append({
                'params': hidden_matrix_params,
                'lr': learning_rate,
                'momentum': 0.95,
                'use_muon': True
            })
        
        return param_groups
    
    @classmethod
    def get_deepspeed_variant(cls, ds_config) -> list:
        """
        根据DeepSpeed配置确定变体属性列表
        
        Args:
            ds_config: DeepSpeed配置对象
            
        Returns:
            DeepSpeed变体属性列表 (如 ['stage0'], ['stage1'], ['stage2', 'cpu'], ['stage3', 'cpuopt'], ['fp16'], ['bf16'])
        """
        attributes = []
        cfg_type = type(ds_config).__name__
        try:
            log(f"[OptimizerFactory] 解析DeepSpeed变体，配置类型={cfg_type}")
        except Exception:
            pass

        # 兼容对象与字典两种配置结构：优先解析 ZeRO 阶段与 CPU offload
        if isinstance(ds_config, dict):
            zero_opt = ds_config.get('zero_optimization') or ds_config.get('zero_config')
            if isinstance(zero_opt, dict):
                stage = zero_opt.get('stage')
                if stage is not None:
                    attributes.append(f"stage{stage}")
                # offload 到 CPU（参数或优化器）
                if 'offload_param' in zero_opt and zero_opt.get('offload_param'):
                    attributes.append('cpu')
                elif 'offload_optimizer' in zero_opt and zero_opt.get('offload_optimizer'):
                    attributes.append('cpuopt')
            else:
                # 无 ZeRO 信息时，默认 stage0
                attributes.append('stage0')

            # 精度配置（与阶段/CPU属性并存）
            bf16_cfg = ds_config.get('bf16_config') or ds_config.get('torch_autocast')
            fp16_cfg = ds_config.get('fp16_config') or ds_config.get('fp16')
            if isinstance(bf16_cfg, dict) and bf16_cfg.get('enabled', False):
                # torch_autocast 需 dtype=bfloat16
                dtype = bf16_cfg.get('dtype')
                if dtype is None or str(dtype).lower() == 'bfloat16':
                    attributes.append('bf16')
            elif isinstance(fp16_cfg, dict) and fp16_cfg.get('enabled', False):
                attributes.append('fp16')

        else:
            # 对象风格（保持原有逻辑）
            if hasattr(ds_config, 'zero_config') and ds_config.zero_config:
                stage = getattr(ds_config.zero_config, 'stage', None)
                if stage is not None:
                    attributes.append(f"stage{stage}")

                if hasattr(ds_config.zero_config, 'offload_param') and getattr(ds_config.zero_config, 'offload_param', None):
                    attributes.append('cpu')
                elif hasattr(ds_config.zero_config, 'offload_optimizer') and getattr(ds_config.zero_config, 'offload_optimizer', None):
                    attributes.append('cpuopt')
            else:
                attributes.append('stage0')

            # 精度配置（与阶段/CPU属性并存）
            if (hasattr(ds_config, 'bf16_config') and ds_config.bf16_config and 
                getattr(ds_config.bf16_config, 'enabled', False)):
                attributes.append('bf16')
            elif (hasattr(ds_config, 'fp16_config') and ds_config.fp16_config and 
                  getattr(ds_config.fp16_config, 'enabled', False)):
                attributes.append('fp16')

        try:
            log(f"[OptimizerFactory] 解析DeepSpeed变体完成: attributes={attributes}")
        except Exception:
            pass
        return attributes
    
    @classmethod
    def create_deepspeed_config(
        cls,
        optimizer_name: str,
        learning_rate: float,
        weight_decay: float = 0.01,
        variant: Union[str, list] = "stage0",
        micro_batch_size: int = 1,
        **kwargs
    ) -> Dict[str, Any]:
        """
        创建DeepSpeed配置字典
        
        Args:
            optimizer_name: 优化器名称
            learning_rate: 学习率
            weight_decay: 权重衰减
            variant: DeepSpeed变体（字符串或属性列表）。字符串示例：'stage2', 'stage3', 'fp16', 'bf16'；
                     属性列表示例：['stage1','cpuopt','fp16']
            micro_batch_size: 微批次大小
            **kwargs: 其他配置参数
            
        Returns:
            DeepSpeed配置字典
        """
        optimizer_name = optimizer_name.lower()
        try:
            log(
                f"[OptimizerFactory] 构建DeepSpeed配置: opt={optimizer_name}, lr={learning_rate}, wd={weight_decay}, "
                f"variant={variant}, micro_bs={micro_batch_size}"
            )
        except Exception:
            pass

        # 兼容字符串或属性列表
        if isinstance(variant, (list, tuple)):
            variant_attributes = [str(a).lower() for a in variant]
        else:
            variant = str(variant).lower()
            variant_attributes = cls._parse_variant_string(variant)

        # 检查兼容性（子集匹配）
        cls._check_deepspeed_compatibility(optimizer_name, variant_attributes)
        try:
            log(
                f"[OptimizerFactory] DeepSpeed兼容性校验通过，属性={variant_attributes}"
            )
        except Exception:
            pass
        
        # 基础配置
        config = {}
        
        # 添加优化器配置
        if optimizer_name == 'muon':
            config["optimizer"] = {
                "type": "Muon",
                "params": {
                    "lr": learning_rate,
                    "momentum": kwargs.get('momentum', 0.95),
                }
            }
            # Muon在FP16模式下需要特殊处理
            if 'fp16' in variant_attributes:
                config["bfloat16_optimizer"] = True
            log("[OptimizerFactory] DeepSpeed配置添加 Muon 优化器参数")
        
        elif optimizer_name in ['adam', 'adamw']:
            config["optimizer"] = {
                "type": "Adam",
                "params": {
                    "lr": learning_rate,
                    "betas": kwargs.get('betas', [0.9, 0.999]),
                    "eps": kwargs.get('eps', 1e-8),
                    "weight_decay": weight_decay if optimizer_name == 'adamw' else 0.0,
                    "adam_w_mode": optimizer_name == 'adamw',
                    "torch_adam": kwargs.get('torch_adam', False)
                }
            }
            log("[OptimizerFactory] DeepSpeed配置添加 Adam/AdamW 优化器参数")
        
        elif optimizer_name == 'lion':
            config["optimizer"] = {
                "type": "lion",
                "params": {
                    "lr": learning_rate,
                    "betas": kwargs.get('betas', [0.9, 0.99]),
                    "weight_decay": weight_decay
                }
            }
            log("[OptimizerFactory] DeepSpeed配置添加 Lion 优化器参数")

        # 添加ZeRO配置（基于主变体键）
        zero_cfg = cls._get_opt_config()
        config.update(zero_cfg)
        try:
            log(f"[OptimizerFactory] DeepSpeed配置完成，zero扩展={zero_cfg}")
        except Exception:
            pass
        
        return config
    
    @classmethod
    def _get_opt_config(cls) -> Dict[str, Any]:
        """获取ZeRO配置"""
        cfg = {"zero_allow_untested_optimizer": True,}
        try:
            log(f"[OptimizerFactory] 返回ZeRO配置: {cfg}")
        except Exception:
            pass
        return cfg
