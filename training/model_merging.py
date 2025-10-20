from __future__ import annotations
import os
import subprocess
import shutil
from typing import Dict, Any, List, Optional


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

# 新增：读取 DeepSpeed 检查点根目录下的 latest 文件
# 若存在，返回其中的 tag（如 'global_step5771'）；否则返回 None
def _read_latest_tag(ckpt_root: str) -> Optional[str]:
    latest_path = os.path.join(ckpt_root, 'latest')
    if not os.path.exists(latest_path):
        return None
    try:
        with open(latest_path, 'r') as f:
            tag = f.read().strip()
            return tag or None
    except Exception:
        return None


def _split_ds_checkpoint_root_and_tag(path: str, tag: Optional[str]) -> (str, Optional[str]):
    """
    支持两种传参形式：
    - path=检查点根目录（包含 latest 和 global_stepXXXX 子目录），tag 可选（不传则读取 latest）
    - path=具体的 global_stepXXXX 子目录，tag 可选（不传则自动使用该子目录名）
    返回 (checkpoint_root_dir, effective_tag)
    """
    norm = os.path.normpath(path)
    base = os.path.basename(norm)
    # 如果传入的是具体的 step 子目录，则回退到父目录，同时推断 tag
    if base.startswith(('global_step', 'checkpoint-')) and os.path.isdir(norm):
        checkpoint_root = os.path.dirname(norm)
        effective_tag = tag or base
        return checkpoint_root, effective_tag
    # 否则视为根目录；若未提供 tag，则尝试读取 latest
    effective_tag = tag or _read_latest_tag(norm)
    return norm, effective_tag


def _resolve_safetensors_path(source: Dict[str, Any]) -> str:
    """
    Resolve a source spec into a local .safetensors file path.

    Supports:
    - type='pytorch': expects a direct path to a .safetensors file
    - type='ds': converts a DeepSpeed ZeRO checkpoint directory to .safetensors using scripts.zero_to_fp32
    """
    src_type = source.get('type', 'pytorch')
    path = source.get('path')
    if not path:
        raise ValueError("merge source missing 'path'")

    if src_type == 'pytorch':
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing source file: {path}")
        if not path.endswith('.safetensors'):
            raise ValueError(f"pytorch source must be a .safetensors file: {path}")
        return os.path.abspath(path)

    if src_type == 'ds':
        # 解析 checkpoint 根目录与有效 tag
        tag = source.get('tag')
        checkpoint_dir, effective_tag = _split_ds_checkpoint_root_and_tag(path, tag)
        # 计算默认转换输出目录：优先使用用户指定；否则使用“对应 step 目录 + '_safetensors'”
        user_out_dir = source.get('convert_output_dir')
        if user_out_dir:
            out_dir = user_out_dir
        else:
            if effective_tag:
                step_dir = os.path.join(checkpoint_dir, effective_tag)
                out_dir = f"{step_dir}_safetensors"
            else:
                # 无法确定具体 step（latest 缺失），回退到项目临时目录
                out_dir = os.path.join('./merge_tmp', source.get('name', 'source'))
        _ensure_dir(out_dir)
        # 可选：分片大小（如 "5GB"）；None 避免 huggingface_hub 依赖
        max_shard_size = source.get('convert_max_shard_size', None)
        # 导入转换工具并执行转换
        from scripts.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict  # type: ignore
        convert_zero_checkpoint_to_fp32_state_dict(
            checkpoint_dir=checkpoint_dir,
            output_dir=out_dir,
            max_shard_size=max_shard_size,
            safe_serialization=True,
            tag=effective_tag,
            exclude_frozen_parameters=False
        )
        # 预期生成的 safetensors 名为 model.safetensors（或查找任意 .safetensors）
        candidate = os.path.join(out_dir, 'model.safetensors')
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
        for fn in os.listdir(out_dir):
            if fn.endswith('.safetensors'):
                return os.path.abspath(os.path.join(out_dir, fn))
        raise FileNotFoundError(f"failed to locate safetensors in {out_dir}")

    raise ValueError(f"unsupported source type: {src_type}")


def _build_yaml_config(conf: Dict[str, Any]) -> str:
    """
    Build a YAML string for mergekit based on merge configuration.

    For driver='pytorch', models must be local .safetensors files.
    """
    import yaml  # local import to avoid global dependency during cold start

    driver = conf.get('driver', 'pytorch')
    dtype = conf.get('dtype', 'float16')
    merge_method = conf.get('merge_method', 'linear')

    yaml_dict: Dict[str, Any] = {
        'merge_method': merge_method,
        'dtype': dtype,
    }

    # Resolve base model if present
    base = conf.get('base')
    if base and base.get('path'):
        base_path = _resolve_safetensors_path(base) if driver == 'pytorch' else base.get('path')
        yaml_dict['base_model'] = base_path

    # Resolve sources
    models_yaml: List[Dict[str, Any]] = []
    for src in conf.get('sources', []):
        if driver == 'pytorch':
            model_path = _resolve_safetensors_path(src)
        else:
            # For HF driver, src['path'] can be repo id
            model_path = src.get('path')
        params: Dict[str, Any] = {}
        # linear/ties weight
        if 'weight' in src:
            params['weight'] = float(src['weight'])
        # ties density
        if 'density' in src:
            params['density'] = float(src['density'])
        entry: Dict[str, Any] = {'model': model_path}
        if params:
            entry['parameters'] = params
        models_yaml.append(entry)

    if not models_yaml:
        raise ValueError('no sources provided for model merge')

    yaml_dict['models'] = models_yaml

    # Optional global parameters section
    if conf.get('parameters'):
        yaml_dict['parameters'] = conf['parameters']

    # Optional tokenizer_source (HF driver)
    if conf.get('tokenizer_source'):
        yaml_dict['tokenizer_source'] = conf['tokenizer_source']

    return yaml.safe_dump(yaml_dict, sort_keys=False)


def run_model_merge(conf: Dict[str, Any]) -> str:
    """
    Run model merge according to configuration.
    Returns the output directory path containing merged weights.
    """
    driver = conf.get('driver', 'pytorch')
    output_dir = conf.get('output_dir')
    if not output_dir:
        raise ValueError("MERGE_CONFIG must set 'output_dir'")
    _ensure_dir(output_dir)

    # Write YAML to a temp file
    _ensure_dir('./merge_tmp')
    yaml_path = os.path.abspath('./merge_tmp/merge_config.yaml')
    yaml_str = _build_yaml_config(conf)
    with open(yaml_path, 'w') as f:
        f.write(yaml_str)

    # Choose the appropriate command (support env override and PATH detection)
    if driver == 'pytorch':
        bin_path = os.environ.get('MERGEKIT_PYTORCH_BIN') or shutil.which('mergekit-pytorch') or 'mergekit-pytorch'
        cmd = [bin_path, yaml_path, output_dir]
    elif driver == 'hf':
        allow_crimes = conf.get('allow_crimes', False)
        bin_path = os.environ.get('MERGEKIT_YAML_BIN') or shutil.which('mergekit-yaml') or 'mergekit-yaml'
        cmd = [bin_path, yaml_path, output_dir]
        if allow_crimes:
            cmd.append('--allow-crimes')
    else:
        raise ValueError(f"unsupported MERGE_CONFIG driver: {driver}")

    print(f"[mergekit] running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"[mergekit] merged model written to: {output_dir}")
    return os.path.abspath(output_dir)


def generate_merge_yaml_and_print(conf: Dict[str, Any]) -> str:
    """Helper for debugging: write YAML and return the path."""
    _ensure_dir('./merge_tmp')
    yaml_path = os.path.abspath('./merge_tmp/merge_config.yaml')
    yaml_str = _build_yaml_config(conf)
    with open(yaml_path, 'w') as f:
        f.write(yaml_str)
    print(f"[mergekit] YAML written to {yaml_path}\n{yaml_str}")
    return yaml_path