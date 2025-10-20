import argparse

from training.config_builders import init_env, _get_stage_config
from training.model_merging import run_model_merge
from llm_trainer import Trainer, SFTTrainer, DPOTrainer, GRPOTrainer
from training.rewards import reward_func
from training.eval_prompts import build_eval_prompts
import config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=str, default='pretrain_base',
                        choices=['pretrain_base', 'pretrain_long_context', 'sft_reasoning_cot', 'rl_grpo', 'sft_instruction_mix', 'dpo', 'merge'],
                        help='训练阶段名称')
    args, unknown = parser.parse_known_args()

    # 初始化环境变量
    init_env()

    stage = args.stage
    eval_prompts = build_eval_prompts(stage)

    # 合并阶段：直接运行模型合并并退出
    if stage == 'merge':
        merge_output = run_model_merge(config.MODEL_MERGE_CONFIG)
        print(f"模型合并完成，输出目录: {merge_output}")
        return

    # 构造 TrainConfig（非合并阶段）
    train_config = _get_stage_config(stage)

    # 根据阶段选择 Trainer
    if stage in ('pretrain_base', 'pretrain_long_context'):
        trainer = Trainer(train_config=train_config, eval_prompts=eval_prompts)
    elif stage in ('sft_reasoning_cot', 'sft_instruction_mix'):
        trainer = SFTTrainer(train_config=train_config, eval_prompts=eval_prompts)
    elif stage == 'rl_grpo':
        trainer = GRPOTrainer(train_config=train_config, reward_func=reward_func, eval_prompts=eval_prompts)
        # origin_compute_group_relative_advantages = trainer._compute_group_relative_advantages
        #
        # def replace(rewards):
        #     advantages = origin_compute_group_relative_advantages(rewards)
        #     print(f'advantages = {advantages}')
        #     return advantages
        #
        # trainer._compute_group_relative_advantages = replace
    elif stage == 'dpo':
        trainer = DPOTrainer(train_config=train_config, eval_prompts=eval_prompts)

    else:
        raise ValueError(f'Unknown stage: {stage}')

    trainer.train()


if __name__ == '__main__':
    main()