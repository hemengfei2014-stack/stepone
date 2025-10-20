import torch
from torch.utils.data import Dataset
import pickle
import csv
import json

# 延迟导入以避免循环导入
# from llm_trainer.infrastructure import TrainerTools
# from llm_trainer.utils import repeat_image_tok

__all__ = [
    'TextDataset',
    'LineByLineTextDataset',
    'DPODataset',
    'GRPORolloutDataset',
]


def _get_file_type(file_path: str):
    '''
    识别训练数据文件的类型。
    支持：
    - jsonl：每行一个 JSON 对象；不同任务格式见相应 Dataset 类说明
    - pkl：Python pickle 序列化的对象（通常为已编码的 token 列表或结构化样本）
    返回：'jsonl' | 'pkl' | None
    '''
    if file_path.endswith('.jsonl'):
        return 'jsonl'
    elif file_path.endswith('.pkl'):
        return 'pkl'
    return None


class TextDataset(Dataset):
    '''
    适用于 pretrain 阶段，支持 jsonl 与 pkl：
    - jsonl：形如 {'text': '...'} 的逐行文本；在初始化阶段统一编码为 token 序列
      格式示例：
      {'text': 'text1'}
      {'text': 'text2'}
    - pkl：直接为已编码好的 token 列表（如 [0,1,2,...]）

    该数据集会按给定 block_size 与 stride 进行滑窗切分，得到训练样本片段。
    '''
    def __init__(self, file_path: str, block_size: int, stride: int):
        super().__init__()
        self.input_ids: list[list[int]] = []

        file_type = _get_file_type(file_path)
        if file_type == 'jsonl':
            tokens: list[int] = []
            with open(file_path, 'r') as f:
                for line in f:
                    # 延迟导入以避免循环导入
                    from llm_trainer.infrastructure import TrainerTools
                    tokens.extend(TrainerTools().tokenizer.encode(json.loads(line.strip())['text']))
        elif file_type == 'pkl':
            with open(file_path, 'rb') as f:
                tokens = pickle.load(f)
        else:
            raise Exception(f'unsupported file type for {file_path}')

        for i in range(0, len(tokens) - block_size + 1, stride):
            self.input_ids.append(tokens[i:i+block_size])

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, item: int) -> torch.Tensor:
        return torch.tensor(self.input_ids[item]).long()


class LineByLineTextDataset(Dataset):
    '''
    适用于 sft 阶段，支持 jsonl 与 pkl：
    - jsonl：每行一个对话样本（system/user/assistant 等角色），在 getitem 阶段再进行编码，以降低初始化时间
      格式示例：
      [
          {'role': 'system', 'content': 'system_content'},
          {'role': 'user', 'content': 'user_content'},
          {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
      ]
      [
          {'role': 'system', 'content': 'system_content'},
          {'role': 'user', 'content': 'user_content'},
          {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
      ]
    - pkl：直接存储已编码好的 token 序列
      格式示例：
      [
          [0, 1, 2, 3],
          [4, 5, 6, 7]
      ]

    可选：
    - image_tags_file_path：CSV 文件，按行提供 image tag；
    - tokens_per_image：若>0，则按该值复制图像相关 token（用于 VLM 训练）。
    '''
    def __init__(self, file_path: str, max_len: int, image_tags_file_path: str | None = None, tokens_per_image: int = -1):
        super().__init__()
        self.max_len = max_len
        self.tokens_per_image = tokens_per_image
        self.input_ids: list = []
        self.image_tags: list[str] = []
        self.plain_text = False

        file_type = _get_file_type(file_path)
        if file_type == 'jsonl':
            self.plain_text = True
            with open(file_path, 'r') as f:
                for line in f:
                    self.input_ids.append(json.loads(line.strip()))
        elif file_type == 'pkl':
            with open(file_path, 'rb') as f:
                self.input_ids = pickle.load(f)
        else:
            raise Exception(f'unsupported file type for {file_path}')

        if image_tags_file_path:
            with open(image_tags_file_path, 'r') as f:
                csv_reader = csv.reader(f)
                for line in csv_reader:
                    self.image_tags.append(line[0])

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, item: int) -> dict:
        if self.plain_text:
            # 延迟导入以避免循环导入
            from llm_trainer.infrastructure import TrainerTools
            inputs = TrainerTools().tokenizer.apply_chat_template(self.input_ids[item])
        else:
            inputs = self.input_ids[item]

        inputs = torch.tensor(inputs).long()
        image_tag = self.image_tags[item] if self.image_tags else None

        if self.tokens_per_image != -1:
            # 延迟导入以避免循环导入
            from llm_trainer.utils import repeat_image_tok
            inputs = repeat_image_tok(inputs, self.tokens_per_image)
        else:
            image_tag = None

        inputs = inputs[:self.max_len]
        return {'inputs': inputs, 'image_tag': image_tag}


class DPODataset(Dataset):
    '''
    适用于 dpo 阶段，支持 jsonl 与 pkl：
    - jsonl：每行一个包含 chosen/rejected 的样本；若为文本格式，则在 getitem 阶段转换为 token 序列
      格式示例：
      {
          'chosen': [
              {'role': 'system', 'content': 'system_content'},
              {'role': 'user', 'content': 'user_content'},
              {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
          ],
          'rejected': [
              {'role': 'system', 'content': 'system_content'},
              {'role': 'user', 'content': 'user_content'},
              {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
          ]
      }
      {
          'chosen': [
              {'role': 'system', 'content': 'system_content'},
              {'role': 'user', 'content': 'user_content'},
              {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
          ],
          'rejected': [
              {'role': 'system', 'content': 'system_content'},
              {'role': 'user', 'content': 'user_content'},
              {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
          ]
      }
    - pkl：直接存储已编码好的序列或结构化样本
      格式示例：
      [
          {'chosen': xxx, 'rejected': xxx},
          {'chosen': xxx, 'rejected': xxx}
      ]
    '''
    def __init__(self, file_path: str, max_len: int):
        self.max_len = max_len
        self.chosen_ids: list = []
        self.rejected_ids: list = []
        self.plain_text = False

        file_type = _get_file_type(file_path)
        if file_type == 'jsonl':
            self.plain_text = True
            with open(file_path, 'r') as f:
                for line in f:
                    json_ = json.loads(line.strip())
                    self.chosen_ids.append(json_['chosen'])
                    self.rejected_ids.append(json_['rejected'])
        elif file_type == 'pkl':
            with open(file_path, 'rb') as f:
                tokens = pickle.load(f)
            for token in tokens:
                self.chosen_ids.append(token['chosen'])
                self.rejected_ids.append(token['rejected'])
        else:
            raise Exception(f'unsupported file type for {file_path}')

    def __len__(self) -> int:
        return len(self.chosen_ids)

    def __getitem__(self, item: int) -> dict:
        if self.plain_text:
            # 延迟导入以避免循环导入
            from llm_trainer.infrastructure import TrainerTools
            chosen_id = TrainerTools().tokenizer.apply_chat_template(self.chosen_ids[item])
            rejected_id = TrainerTools().tokenizer.apply_chat_template(self.rejected_ids[item])
        else:
            chosen_id = self.chosen_ids[item]
            rejected_id = self.rejected_ids[item]

        return {'chosen': chosen_id[:self.max_len], 'rejected': rejected_id[:self.max_len]}


class GRPORolloutDataset(Dataset):
    '''
    适用于 grpo(gspo) 阶段，支持 jsonl 与 pkl：
    - jsonl：每行一个包含 prompt/answer 的样本；若为文本格式，则在 getitem 阶段转换为 token 序列
      格式示例：
      {
          'prompt': [
              {'role': 'system', 'content': 'system_content'},
              {'role': 'user', 'content': 'user_content'},
              {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
          ],
          'answer': '10'
      }
      {
          'prompt': [
              {'role': 'system', 'content': 'system_content'},
              {'role': 'user', 'content': 'user_content'},
              {'role': 'assistant', 'think': 'think_content', 'content': 'assistant_content'}
          ],
          'answer': '10'
      }
    - pkl：直接存储已编码好的序列或结构化样本
      格式示例：
      [
          {'prompt': xxx, 'answer': xxx},
          {'prompt': xxx, 'answer': xxx}
      ]
    '''
    def __init__(self, file_path: str):
        self.questions: list = []
        self.answers: list = []
        self.plain_text = False

        file_type = _get_file_type(file_path)
        if file_type == 'jsonl':
            self.plain_text = True
            with open(file_path, 'r') as f:
                for line in f:
                    json_ = json.loads(line.strip())
                    self.questions.append(json_['prompt'])
                    self.answers.append(json_['answer'])
        elif file_type == 'pkl':
            with open(file_path, 'rb') as f:
                tokens = pickle.load(f)
            for token in tokens:
                self.questions.append(token['prompt'])
                self.answers.append(token['answer'])
        else:
            raise Exception(f'unsupported file type for {file_path}')

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, item: int) -> dict:
        if self.plain_text:
            # 延迟导入以避免循环导入
            from llm_trainer.infrastructure import TrainerTools
            question = TrainerTools().tokenizer.apply_chat_template(self.questions[item])
            answer = TrainerTools().tokenizer.encode(self.answers[item])
        else:
            question = self.questions[item]
            answer = self.answers[item]

        return {
            'prompt': torch.tensor(question).long(),
            'answer': torch.tensor(answer).long(),
        }
