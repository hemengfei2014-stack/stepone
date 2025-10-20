from typing import List

from training.config_builders import get_eval_prompt


def build_eval_prompts(stage: str) -> List[str]:
    if stage == 'pretrain_base':
        return [
            '初中阶段是学生身心发育的一个突变期',
            '癜风病人调节心理要偶尔也要屈服',
            '列举出五种古代建筑的设计特点',
            '吕宽，西汉末年平帝时期人'
            ]
    if stage == 'pretrain_long_context':
        return  [
            '初中阶段是学生身心发育的一个突变期',
            '癜风病人调节心理要偶尔也要屈服',
            '列举出五种古代建筑的设计特点',
            '吕宽，西汉末年平帝时期人',
            '母猪的产后护理',
            ]
    if stage == 'sft_reasoning_cot':
        return [
            get_eval_prompt('写一篇介绍太阳系行星的科普文章'),
            get_eval_prompt('请问今天北京天气如何？？'),
            get_eval_prompt('哪吒和孙悟空谁更厉害？'),
            get_eval_prompt('保持健康的三个提示是什么？'),
            get_eval_prompt('你是谁？'),
            get_eval_prompt('你叫什么？')
        ]
    if stage == 'sft_instruction_mix':
        return [
            get_eval_prompt('写一篇介绍太阳系行星的科普文章', add_think_tag=True),
            get_eval_prompt('请问今天北京天气如何？？', add_think_tag=True, no_think=True),
            get_eval_prompt('哪吒和孙悟空谁更厉害？', add_think_tag=True),
            get_eval_prompt('保持健康的三个提示是什么？', add_think_tag=True, no_think=True),
            get_eval_prompt('你是谁？', add_think_tag=True),
            get_eval_prompt('你叫什么？', add_think_tag=True, no_think=True)
        ]
    if stage == 'dpo':
        return [
            get_eval_prompt('告诉我世界上最大的湖是哪个？', add_think_tag=True, no_think=True),
            get_eval_prompt('请问今天北京天气如何？', add_think_tag=True),
            get_eval_prompt('哪吒和孙悟空谁更厉害？', add_think_tag=True, no_think=True),
            get_eval_prompt('保持健康的三个提示是什么？', add_think_tag=True),
            get_eval_prompt('你是谁？', add_think_tag=True, no_think=True)
        ]
    if stage == 'rl_grpo':
        return [
            get_eval_prompt('朱莉正在读一本 120 页的书。昨天，她能读12页，今天，她读的页数是昨天的两倍。如果她明天想读剩下的一半页，她应该读多少页？'),
            get_eval_prompt('詹姆斯从事教学工作 40 年。他的搭档教书的时间比他少了10年。他们的综合经验有多长？'),
            get_eval_prompt('赫克托买了一盒口香糖。他给了托德 4 个，然后他给了艾丽莎的是托德的两倍，然后他给了鲍比 5 个，比他给艾丽莎的四倍还少。如果赫克托还剩下 6 个口香糖，那么赫克托总共购买了多少个口香糖？'),
            get_eval_prompt('如果艾琳每周工作 40 小时，她将赚取 500 美元，并且每加班一小时即可额外获得 20 美元。如果她上周工作了 50 小时，请计算她的总收入。'),
        ]
    return ['你是谁？']