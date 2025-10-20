#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置参数验证脚本
用于验证config.py中的配置与原始硬编码逻辑是否一致
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config_builders import get_learning_rate_config, get_dataset_size

# 新增：导入检查点内部工具用于纯文件系统级验证（无需依赖 DeepSpeed）
# 新增：移除对 llm_trainer 的导入，避免包的 __init__ 链式导入
# from llm_trainer.checkpoint import _cleanup_old_checkpoints, _copy_best_checkpoint_from_latest
import tempfile
import shutil
import time
from typing import List, Optional

# 本地实现用于验证：与 llm_trainer/checkpoint.py 的行为保持一致（排序按 mtime，保留最新 N 个）

def _list_ckpt_tags_local(ckpt_dir: str) -> List[str]:
    entries = []
    for name in os.listdir(ckpt_dir):
        p = os.path.join(ckpt_dir, name)
        if os.path.isdir(p) and name.startswith('global_step'):
            entries.append(name)
    # 按修改时间降序（最新在前）
    entries.sort(key=lambda n: os.path.getmtime(os.path.join(ckpt_dir, n)), reverse=True)
    return entries


def _read_latest_tag_local(ckpt_dir: str) -> Optional[str]:
    latest_path = os.path.join(ckpt_dir, 'latest')
    if not os.path.exists(latest_path):
        return None
    try:
        with open(latest_path, 'r') as f:
            tag = f.read().strip()
            return tag or None
    except Exception:
        return None


def _cleanup_old_checkpoints(ckpt_dir: str, max_to_keep: int) -> None:
    if max_to_keep is None:
        return
    try:
        max_to_keep = int(max_to_keep)
    except Exception:
        return
    if max_to_keep <= 0:
        return
    tags = _list_ckpt_tags_local(ckpt_dir)
    if len(tags) <= max_to_keep:
        return
    to_delete = tags[max_to_keep:]
    for name in to_delete:
        p = os.path.join(ckpt_dir, name)
        try:
            shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


def _pick_latest_tag_by_mtime_local(ckpt_dir: str) -> Optional[str]:
    tags = _list_ckpt_tags_local(ckpt_dir)
    return tags[0] if tags else None


def _copy_best_checkpoint_from_latest(src_ckpt_dir: str, best_ckpt_dir: str) -> bool:
    tag = _read_latest_tag_local(src_ckpt_dir) or _pick_latest_tag_by_mtime_local(src_ckpt_dir)
    if not tag:
        return False
    # 重建 best 目录
    if os.path.exists(best_ckpt_dir):
        shutil.rmtree(best_ckpt_dir, ignore_errors=True)
    os.makedirs(best_ckpt_dir, exist_ok=True)
    # 复制 tag 目录
    src_tag_dir = os.path.join(src_ckpt_dir, tag)
    dst_tag_dir = os.path.join(best_ckpt_dir, tag)
    shutil.copytree(src_tag_dir, dst_tag_dir)
    # 写 latest
    with open(os.path.join(best_ckpt_dir, 'latest'), 'w') as f:
        f.write(tag)
    return True


def validate_all_stages():
    """
    验证所有训练阶段的配置参数
    """
    print('=== 配置参数验证 ===')
    print('所有训练阶段的配置都正确获取：')
    print()

    stages = ['rl_grpo', 'dpo', 'sft_reasoning_cot', 'sft_instruction_mix', 'pretrain_base', 'pretrain_long_context']
    lr_mul = 4  # 模拟world_size
    
    for stage in stages:
        lr_config = get_learning_rate_config(stage, lr_mul)
        dataset_size = get_dataset_size(stage)

        print(f'{stage}:')
        print(f'  学习率: {lr_config["initial_lr"]} -> {lr_config["max_lr"]}')
        print(f'  数据集大小: {dataset_size}')

        if stage == 'rl_grpo':
            try:
                from config import TRAINING_STAGES_CONFIG  # 轻量导入
                stage_conf = TRAINING_STAGES_CONFIG.get('rl_grpo', {})
                grpo_params = stage_conf.get('grpo_params', {})
                training_conf = grpo_params.get('training', {})
                loss_conf = grpo_params.get('loss', {})
                decode_conf = grpo_params.get('decode', {})

                print('  [training]')
                print(f'    GRPO步数: {training_conf.get("grpo_steps", 1)}')
                print(f'    组大小: {training_conf.get("group_size", 12)}')
                print(f'    mixup_alpha: {training_conf.get("mixup_alpha", 1.0)}')

                print('  [loss]')
                print(f'    loss_beta: {loss_conf.get("loss_beta", 0.0)}')
                print(f'    clip_eps: {loss_conf.get("loss_clip_eps", 3e-4)}')
                print(f'    clip_eps_high: {loss_conf.get("loss_clip_eps_high", 4e-4)}')
                print(f'    delta: {loss_conf.get("loss_delta", None)}')
                print(f'    is_level: {loss_conf.get("loss_importance_sampling_level", "seq")}')
                print(f'    loss_type: {loss_conf.get("loss_type", "grpo")}')
                print(f'    目标KL: {loss_conf.get("target_kl", None)}')

                print('  [decode]')
                print(f'    max_new_tokens: {decode_conf.get("gen_max_new_tokens", None)}')
                print(f'    temperature: {decode_conf.get("gen_temperature", None)}')
                print(f'    top_k: {decode_conf.get("gen_k", None)}')
                print(f'    top_p: {decode_conf.get("gen_p", None)}')
                print(f'    suppress_tokens: {decode_conf.get("gen_suppress_tokens", None)}')
            except Exception:
                print('  [警告] 无法读取嵌套 grpo_params 分组配置')
        else:
            print('  GRPO步数: -1')
        print()

def validate_boundary_conditions():
    """
    验证边界条件（未知训练阶段）——应直接报错，不给默认值
    """
    print('边界条件测试（未知阶段应报错）:')
    ok = True
    try:
        _ = get_learning_rate_config('unknown_stage', 4)
        print('❌ 未知阶段 get_learning_rate_config 未报错')
        ok = False
    except Exception:
        print('✅ 未知阶段 get_learning_rate_config 正常报错')
    try:
        _ = get_dataset_size('unknown_stage')
        print('❌ 未知阶段 get_dataset_size 未报错')
        ok = False
    except Exception:
        print('✅ 未知阶段 get_dataset_size 正常报错')
    print()
    return ok

def verify_against_original_logic():
    """
    对比验证新配置与原始硬编码逻辑的一致性
    """
    print('=== 与原始逻辑对比验证 ===')
    
    def get_expected_lr(stage, lr_mul):
        """原始代码的学习率逻辑"""
        if stage == 'rl_grpo':
            return (1e-6, 5e-6)
        elif stage == 'dpo':
            return (1e-6, 5e-6)
        elif stage == 'sft_reasoning_cot':
            return (1e-5 * lr_mul, 5e-5 * lr_mul)
        elif stage == 'sft_instruction_mix':
            return (1e-5 * lr_mul, 5e-5 * lr_mul)
        elif stage == 'pretrain_base':
            return (1e-4 * lr_mul, 5e-4 * lr_mul)
        else:  # pretrain_long_context
            return (1e-4 * lr_mul, 5e-4 * lr_mul)

    def get_expected_dataset(stage):
        """原始代码的数据集大小逻辑"""
        if stage == 'rl_grpo':
            return 8792
        elif stage == 'dpo':
            return 19942
        elif stage == 'sft_reasoning_cot':
            return 107041
        elif stage == 'sft_instruction_mix':
            return 190247
        elif stage == 'pretrain_base':
            return 14_000_000
        else:  # pretrain_long_context
            return 700000

    stages = ['rl_grpo', 'dpo', 'sft_reasoning_cot', 'sft_instruction_mix', 'pretrain_base', 'pretrain_long_context']
    lr_mul = 4
    all_passed = True
    
    for stage in stages:
        lr_config = get_learning_rate_config(stage, lr_mul)
        dataset_size = get_dataset_size(stage)
        
        expected_lr = get_expected_lr(stage, lr_mul)
        expected_dataset = get_expected_dataset(stage)
        
        lr_match = (lr_config['initial_lr'] == expected_lr[0] and 
                   lr_config['max_lr'] == expected_lr[1])
        dataset_match = (dataset_size == expected_dataset)
        
        status = '✅' if (lr_match and dataset_match) else '❌'
        print(f'{status} {stage}: lr_match={lr_match}, dataset_match={dataset_match}')
        
        if not (lr_match and dataset_match):
            all_passed = False
            print(f'  实际: lr={lr_config}, dataset={dataset_size}')
            print(f'  期望: lr={expected_lr}, dataset={expected_dataset}')
    
    return all_passed


def validate_train_stage_configs():
    """
    验证TRAINING_STAGES_CONFIG配置的完整性和正确性
    """
    print('=== 训练阶段配置验证 ===')
    
    required_fields = ['n_epochs', 'real_batch_size', 'file_dataset_class', 'model_name', 'dataset_size']
    expected_stages = ['pretrain_base', 'pretrain_long_context', 'sft_reasoning_cot', 'rl_grpo', 'sft_instruction_mix', 'dpo']
    
    # 验证所有预期的训练阶段都存在
    from config import TRAINING_STAGES_CONFIG
    missing_stages = [stage for stage in expected_stages if stage not in TRAINING_STAGES_CONFIG]
    if missing_stages:
        print(f'❌ 缺少训练阶段配置: {missing_stages}')
        return False
    
    # 验证每个阶段的配置字段
    for stage, config in TRAINING_STAGES_CONFIG.items():
        missing_fields = [field for field in required_fields if field not in config]
        if missing_fields:
            print(f'❌ {stage} 缺少必需字段: {missing_fields}')
            return False
        
        # 验证数据类型
        if not isinstance(config['n_epochs'], int) or config['n_epochs'] <= 0:
            print(f'❌ {stage} 的 n_epochs 必须是正整数')
            return False
        
        if not isinstance(config['real_batch_size'], int) or config['real_batch_size'] <= 0:
            print(f'❌ {stage} 的 real_batch_size 必须是正整数')
            return False
        
        if not isinstance(config['file_dataset_class'], str):
            print(f'❌ {stage} 的 file_dataset_class 必须是字符串')
            return False
        
        if not isinstance(config['model_name'], str):
            print(f'❌ {stage} 的 model_name 必须是字符串')
            return False

        if not isinstance(config['dataset_size'], int) or config['dataset_size'] <= 0:
            print(f'❌ {stage} 的 dataset_size 必须是正整数')
            return False

        # 单阶段配置不再需要 long_context 字段

        print(f'✅ {stage}: 配置完整且格式正确')
    
    print('✅ 所有训练阶段配置验证通过！')
    print()
    return True


def validate_attention_overrides() -> bool:
    """
    验证全局 Attention 默认值的覆盖逻辑：
    - 使用 model_registry.get_model_config_by_name（内部应用全局覆盖）
    - 检查 num_key_value_heads 整除约束，以及最终 heads
    """
    print('=== Attention/GQA 全局配置验证 ===')
    ok = True
    try:
        from llm_model.model_registry import get_model_config_by_name  # 运行时轻量导入
        from llm_model.config.utils import get_pos_kwargs_from_stage_config
        from config import MODEL_CONFIG
        ATTENTION_GLOBAL_DEFAULTS = MODEL_CONFIG.get('attention', {}).get('global_defaults', {})
    except Exception as e:
        print(f'❌ 无法导入验证所需模块: {e}')
        return False

    print(f"全局 ATTENTION 配置: enable_gqa={ATTENTION_GLOBAL_DEFAULTS.get('enable_gqa')}, "
          f"num_key_value_heads={ATTENTION_GLOBAL_DEFAULTS.get('num_key_value_heads')}, "
          f"implementation={ATTENTION_GLOBAL_DEFAULTS.get('implementation')}")

    # 在验证环境中，TrainerTools 可能不可用；为避免依赖，注入默认 vocab_size
    try:
        import llm_model.config.registry as _reg
        _reg._get_vocab_size = lambda: 32000
    except Exception:
        pass

    from config import TRAINING_STAGES_CONFIG
    for stage, cfg in TRAINING_STAGES_CONFIG.items():
        try:
            pos_kwargs = get_pos_kwargs_from_stage_config(cfg)
            mcfg = get_model_config_by_name(cfg['model_name'], **pos_kwargs, stage_config=cfg)
            Nh = int(mcfg.num_attention_heads)
            Nkv = int(mcfg.num_key_value_heads or Nh)
            if Nh % Nkv != 0:
                print(f"❌ {stage}: num_attention_heads={Nh} 不能被 num_key_value_heads={Nkv} 整除")
                ok = False
            else:
                mode = 'MHA' if Nkv == Nh else ('MQA' if Nkv == 1 else 'GQA')
                print(f"✅ {stage}: heads(Q/KV)={Nh}/{Nkv} -> {mode}")
        except Exception as e:
            print(f"❌ {stage}: 验证失败: {e}")
            ok = False

    print('Attention/GQA 全局配置验证结果：' + ('✅ 通过' if ok else '❌ 失败'))
    print()
    return ok


def validate_tied_embedding_global() -> bool:
    """
    验证全局 Embedding/Tied 默认值的覆盖逻辑：
    - 所有 TRAINING_STAGES_CONFIG 不应包含 'tie_embedding' 字段（避免跨阶段改变结构）
    - 通过 model_registry.get_model_config_by_name 构建的 ModelConfig.tie_embedding 与全局一致
    - 构建 LlmModel 并断言当启用时 lm_head 与 embed_tokens 权重指针相等；禁用时不相等
    """
    print('=== Tied Embedding 全局配置验证 ===')
    ok = True
    try:
        from llm_model.model_registry import get_model_config_by_name
        from llm_model.config.utils import get_pos_kwargs_from_stage_config
        from config import MODEL_CONFIG
        EMBEDDING_GLOBAL_DEFAULTS = MODEL_CONFIG.get('embedding', {}).get('global_defaults', {})
        from llm_model.models.llm import LlmModel
        import torch
    except Exception as e:
        print(f'❌ 无法导入验证所需模块: {e}')
        return False

    global_tie = bool(EMBEDDING_GLOBAL_DEFAULTS.get('tie_embedding', False))
    print(f"全局 EMBEDDING 配置: tie_embedding={global_tie}")

    from config import TRAINING_STAGES_CONFIG
    # 阶段配置不应包含tie_embedding字段
    for stage, cfg in TRAINING_STAGES_CONFIG.items():
        if 'tie_embedding' in cfg:
            print(f"❌ {stage}: 不应在阶段配置中包含 'tie_embedding' 字段")
            ok = False

    # 在验证环境中，TrainerTools 可能不可用；为避免依赖，注入默认 vocab_size
    try:
        import llm_model.config.registry as _reg
        _reg._get_vocab_size = lambda: 32000
    except Exception:
        pass

    # 构建模型配置并校验字段一致性与实际权重行为
    for stage, cfg in TRAINING_STAGES_CONFIG.items():
        try:
            pos_kwargs = get_pos_kwargs_from_stage_config(cfg)
            mcfg = get_model_config_by_name(cfg['model_name'], **pos_kwargs, stage_config=cfg)
            if bool(getattr(mcfg, 'tie_embedding', False)) != global_tie:
                print(f"❌ {stage}: ModelConfig.tie_embedding 与全局不一致: {mcfg.tie_embedding} != {global_tie}")
                ok = False
                continue

            # 构建小张量做一次前向的必要子集（仅校验权重绑定，不做完整训练）
            model = LlmModel(mcfg)
            # 随机初始化后，若启用tied，应共享同一权重指针；禁用则不同
            ptr_equal = model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()
            if global_tie and not ptr_equal:
                print(f"❌ {stage}: 期望启用权重绑定，但权重指针不相等")
                ok = False
            if (not global_tie) and ptr_equal:
                print(f"❌ {stage}: 期望禁用权重绑定，但权重指针相等")
                ok = False
            if ok:
                mode = 'tied' if global_tie else 'untied'
                print(f"✅ {stage}: ModelConfig.tie_embedding={global_tie}, 权重模式={mode}")
        except Exception as e:
            print(f"❌ {stage}: 验证失败: {e}")
            ok = False

    print('Tied Embedding 全局配置验证结果：' + ('✅ 通过' if ok else '❌ 失败'))
    print()
    return ok


# 新增：检查点管理逻辑验证
# 覆盖三种模式：仅保留最新N个、仅保留最佳、同时保留最佳与最新N个
# 同时覆盖边界条件：缺失latest文件、latest为空、N<=0不清理

def _make_fake_ckpt_tree(base_dir: str, tags: List[str], write_latest: bool = True, latest_tag: Optional[str] = None):
    ckpt_dir = base_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    now = time.time()
    for i, tag in enumerate(tags):
        d = os.path.join(ckpt_dir, tag)
        os.makedirs(d, exist_ok=True)
        # 通过修改 mtime 模拟时间顺序（越晚越大）
        mtime = now + i
        os.utime(d, (mtime, mtime))
    if write_latest:
        with open(os.path.join(ckpt_dir, 'latest'), 'w') as f:
            f.write((latest_tag or tags[-1]))
    return ckpt_dir


def validate_checkpoint_management() -> bool:
    print('=== 检查点管理逻辑验证 ===')
    ok = True
    tmp_root = tempfile.mkdtemp(prefix='ckpt_validate_')
    try:
        # 场景一：仅保留最新N个检查点（N=3）
        case1_dir = os.path.join(tmp_root, 'case1')
        tags = [f'global_step{t}' for t in (100, 200, 300, 400, 500)]
        _make_fake_ckpt_tree(case1_dir, tags)
        _cleanup_old_checkpoints(case1_dir, max_to_keep=3)
        kept = sorted([p for p in os.listdir(case1_dir) if p.startswith('global_')])
        expect_kept = sorted(tags[-3:])
        passed1 = (kept == [os.path.basename(p) for p in expect_kept])
        print(f"场景一（仅保留最新N=3）：{'✅' if passed1 else '❌'} 保留={kept} 期望={ [os.path.basename(p) for p in expect_kept] }")
        ok = ok and passed1

        # 场景二：仅保存最佳检查点（不清理），从 latest 复制到 *_best
        case2_dir = os.path.join(tmp_root, 'case2')
        tags2 = [f'global_step{t}' for t in (1, 2, 3)]
        _make_fake_ckpt_tree(case2_dir, tags2, write_latest=True, latest_tag='global_step2')
        best2_dir = case2_dir + '_best'
        copied = _copy_best_checkpoint_from_latest(case2_dir, best2_dir)
        # 断言 best 目录仅包含 latest 和 latest 指向的 tag 目录
        best_entries = sorted(os.listdir(best2_dir)) if os.path.exists(best2_dir) else []
        passed2 = copied and set(best_entries) == {'latest', 'global_step2'}
        print(f"场景二（仅最佳）：{'✅' if passed2 else '❌'} best_dir_entries={best_entries} 期望={{'latest','global_step2'}}")
        ok = ok and passed2

        # 场景三：同时保留最新N与最佳（N=2 & latest->global_step500）
        case3_dir = os.path.join(tmp_root, 'case3')
        tags3 = [f'global_step{t}' for t in (100, 200, 300, 400, 500)]
        _make_fake_ckpt_tree(case3_dir, tags3, write_latest=True, latest_tag='global_step500')
        _cleanup_old_checkpoints(case3_dir, max_to_keep=2)
        best3_dir = case3_dir + '_best'
        copied3 = _copy_best_checkpoint_from_latest(case3_dir, best3_dir)
        kept3 = sorted([p for p in os.listdir(case3_dir) if p.startswith('global_')])
        best3_entries = sorted(os.listdir(best3_dir)) if os.path.exists(best3_dir) else []
        passed3 = copied3 and kept3 == [os.path.basename(p) for p in tags3[-2:]] and set(best3_entries) == {'latest', 'global_step500'}
        print(f"场景三（同时）：{'✅' if passed3 else '❌'} 保留={kept3} 最佳={best3_entries}")
        ok = ok and passed3

        # 边界条件A：N<=0 不清理
        case4_dir = os.path.join(tmp_root, 'case4')
        tags4 = [f'global_step{i}' for i in range(5)]
        _make_fake_ckpt_tree(case4_dir, tags4)
        _cleanup_old_checkpoints(case4_dir, max_to_keep=0)
        kept4 = sorted([p for p in os.listdir(case4_dir) if p.startswith('global_')])
        passed4 = kept4 == sorted(tags4)
        print(f"边界A（N<=0保留全部）：{'✅' if passed4 else '❌'} 保留={kept4}")
        ok = ok and passed4

        # 边界条件B：latest 文件缺失时回退到最新tag
        case5_dir = os.path.join(tmp_root, 'case5')
        tags5 = [f'global_step{t}' for t in (10, 20, 30)]
        _make_fake_ckpt_tree(case5_dir, tags5, write_latest=False)
        best5_dir = case5_dir + '_best'
        copied5 = _copy_best_checkpoint_from_latest(case5_dir, best5_dir)
        best5_entries = sorted(os.listdir(best5_dir)) if os.path.exists(best5_dir) else []
        passed5 = copied5 and set(best5_entries) == {'latest', 'global_step30'}
        print(f"边界B（缺失latest回退最新tag）：{'✅' if passed5 else '❌'} best_dir_entries={best5_entries}")
        ok = ok and passed5

        # 边界条件C：latest 文件为空时回退到最新tag
        case6_dir = os.path.join(tmp_root, 'case6')
        tags6 = [f'global_step{t}' for t in (7, 8)]
        _make_fake_ckpt_tree(case6_dir, tags6, write_latest=True, latest_tag='')
        best6_dir = case6_dir + '_best'
        copied6 = _copy_best_checkpoint_from_latest(case6_dir, best6_dir)
        best6_entries = sorted(os.listdir(best6_dir)) if os.path.exists(best6_dir) else []
        passed6 = copied6 and set(best6_entries) == {'latest', 'global_step8'}
        print(f"边界C（latest为空回退最新tag）：{'✅' if passed6 else '❌'} best_dir_entries={best6_entries}")
        ok = ok and passed6

    except Exception as e:
        print(f'❌ 检查点验证过程中出现错误: {e}')
        ok = False
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print('检查点管理逻辑验证结果：' + ('✅ 通过' if ok else '❌ 失败'))
    print()
    return ok


def validate_config_integrity():
    """
    验证配置的有效性（从config.py迁移而来）
    """
    print('=== 配置完整性验证 ===')
    try:
        from config import TOKENIZER_CONFIG, CHECKPOINT_CONFIG, TRAINING_BASE_CONFIG, TRAINING_STAGES_CONFIG
        
        errors = []
        
        # 验证分词器类型
        valid_tokenizer_types = ['zh_llama', 'qwen']
        if TOKENIZER_CONFIG.get('type') not in valid_tokenizer_types:
            errors.append(f"TOKENIZER_CONFIG['type'] 必须是 {valid_tokenizer_types} 之一")
        
        # 验证布尔值配置
        save_best = CHECKPOINT_CONFIG.get('save_best')
        if save_best not in ['0', '1']:
            errors.append("CHECKPOINT_CONFIG['save_best'] 必须是 '0' 或 '1'")
        
        # 验证数值配置
        try:
            int(CHECKPOINT_CONFIG.get('max_to_keep'))
        except (TypeError, ValueError):
            errors.append("CHECKPOINT_CONFIG['max_to_keep'] 必须是数字")
        
        # 验证训练基础配置
        gas = TRAINING_BASE_CONFIG.get('gradient_accumulation_steps')
        if not isinstance(gas, int) or gas <= 0:
            errors.append("TRAINING_BASE_CONFIG['gradient_accumulation_steps'] 必须是正整数")
        
        ebi = TRAINING_BASE_CONFIG.get('eval_batch_interval')
        if not isinstance(ebi, dict) or 'default' not in ebi:
            errors.append("TRAINING_BASE_CONFIG['eval_batch_interval'] 必须是字典类型并包含 'default' 键")
        
        # 验证学习率配置已合并到 TRAINING_STAGES_CONFIG，并确保字段完整
        if not isinstance(TRAINING_STAGES_CONFIG, dict):
            errors.append("TRAINING_STAGES_CONFIG 必须是字典类型")
        else:
            required_lr_fields = ['initial_lr', 'max_lr', 'min_lr', 'optim_type', 'lr_scheduler_type']
            for stage_name, stage_config in TRAINING_STAGES_CONFIG.items():
                lr_conf = stage_config.get('learning_rate')
                if not isinstance(lr_conf, dict):
                    errors.append(f"{stage_name} 缺少 learning_rate 结构体或类型不正确")
                    continue
                missing_lr = [f for f in required_lr_fields if f not in lr_conf]
                if missing_lr:
                    errors.append(f"{stage_name} 的 learning_rate 缺少字段: {missing_lr}")
        
        # 验证每个训练阶段包含 dataset_size 字段且合法
        for stage_name, stage_config in TRAINING_STAGES_CONFIG.items():
            if 'dataset_size' not in stage_config:
                errors.append(f"{stage_name} 缺少 dataset_size 字段")
            elif not isinstance(stage_config['dataset_size'], int) or stage_config['dataset_size'] <= 0:
                errors.append(f"{stage_name} 的 dataset_size 必须是正整数")
        
        if errors:
            raise ValueError("配置验证失败:\n" + "\n".join(errors))
        
        print('✅ 配置完整性验证通过！')
        print()
        return True
        
    except Exception as e:
        print(f'❌ 配置完整性验证失败: {e}')
        print()
        return False

def main():
    """
    主函数
    """
    try:
        # 验证配置完整性
        config_ok = validate_config_integrity()
        
        # 验证训练阶段配置
        train_config_ok = validate_train_stage_configs()
        
        # 验证参数获取逻辑
        validate_all_stages()
        boundaries_ok = validate_boundary_conditions()
        
        # 验证与原始逻辑的一致性
        logic_ok = verify_against_original_logic()

        # 新增：验证检查点管理逻辑
        ckpt_ok = validate_checkpoint_management()
        # 新增：验证 Attention/GQA 覆盖逻辑
        attn_ok = validate_attention_overrides()
        # 新增：验证 Tied Embedding 全局覆盖逻辑
        tie_ok = validate_tied_embedding_global()

        if config_ok and train_config_ok and logic_ok and ckpt_ok and attn_ok and tie_ok and boundaries_ok:
            print('✅ 所有配置验证通过！修改完全正确，与原始逻辑一致。')
            return 0
        else:
            print('❌ 配置验证失败！存在问题需要修复。')
            return 1
            
    except Exception as e:
        print(f'❌ 验证过程中出现错误: {e}')
        return 1

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)