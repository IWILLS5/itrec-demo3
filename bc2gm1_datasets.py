import json

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from utils import init

class Bc2gm1_Datasets(Dataset):
    def __init__(self, data_path, tokenizer, system_prompt, ignore_index = -100):
        super().__init__()

        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.ignore_index = ignore_index

        self.sentences, self.entities = [], []

        with open(data_path, 'r', encoding='utf-8') as f:
            for s_e in json.load(f):
                self.sentences.append(s_e["sentence"])
                self.entities.append(s_e["entities"])

        
    def __len__(self):
        return len(self.sentences)
    
    def __getitem__(self, index):
        return self.sentences[index], self.entities[index]      

    def collate_fn(self, batch):

        texts = []
        for sentence, entities in batch:
            texts.append([
                {'role' : 'system', 'content' : self.system_prompt},
                {'role' : 'user', 'content' : sentence},
                #apply_chat_template只能使用str，使用 json.dumps()，将实体列表序列化为 JSON 字符串。
                {'role' : 'assistant', 'content' : json.dumps(entities, ensure_ascii=False)},
            ])

        #用来统计不计算loss的内容
        prompt_ids = self.tokenizer.apply_chat_template(
            [text[:-1] for text in texts],
            tokenize = True,
            add_generation_prompt = True,
            padding = False,
            return_dict = False #默认是True（返回不止ids，还有mask），配置False，只返回ids
        )
        #输入
        inputs = self.tokenizer.apply_chat_template(
            texts,
            tokenize = True,
            #不进行生成promot，因为已手动添加
            add_generation_prompt = False,
            padding = True,
            return_dict = True,
            return_tensors = "pt"
        )

        # 构造 labels
        labels = inputs["input_ids"].clone()

        #将prompt的labels设置为-100，不参与loss计算
        for idx, ids in enumerate(prompt_ids):
            labels[idx, : len(ids)] = self.ignore_index
        #将padding填充的labels设置为0
        labels[inputs['attention_mask'] == 0] = self.ignore_index

        #标签对齐，将labels左移一位，并-100补齐
        shift_labels = torch.full_like(labels, self.ignore_index)
        shift_labels[:, :-1] = labels[:, 1:]

        inputs["labels"] = shift_labels
  
        return inputs
    
    def getDataloader(self, batch_size, shuffle, num_workers, pin_memory):
        return DataLoader(
            dataset=self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self.collate_fn,
            pin_memory=pin_memory
        )


if __name__ == '__main__':

    expConfig = init()
    
    model_name = "Qwen/Qwen2.5-7B"
    #加载qwen2.5的tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    #加载数据集识别的实体类型
    labels_path = expConfig.dataConfig.dataset.labels
    with open(labels_path, 'r', encoding="utf-8") as f:
        entity_types = json.load(f)
    #构造system提示词
    system_prompt = (
        f"Extract {', '.join(entity_types)} mentions exactly as written. "
        "Return only a JSON list of objects with name, type, and pos. "
        f"The type must be one of: {', '.join(entity_types)}. "
        "Use zero-based character spans [start, end), with end exclusive. "
        "Return [] if none."
    )

    batch_size = 2
    shuffle = False
    num_workers = 0
    pin_memory = True

    #加载dev数据
    data_path = expConfig.dataConfig.dataset.train
    bc2gm1_dataset = Bc2gm1_Datasets(data_path, tokenizer, system_prompt)

    dataloader = bc2gm1_dataset.getDataloader(batch_size, shuffle, num_workers, pin_memory)
    for data in dataloader:
        print(data)
        break