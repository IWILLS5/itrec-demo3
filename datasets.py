import json

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from utils import init

class Bc2gm1_Datasets(Dataset):
    def __init__(self, data_path):
        super().__init__()
        self.user_contents, self.assistant_contents = [], []

        with open(data_path, 'r', encoding='utf-8') as f:
            for s_e in json.load(f):
                self.user_contents.append(s_e["sentence"])
                self.assistant_contents.append(s_e["entities"])

        
    def __len__(self):
        return len(self.user_contents)
    def __getitem__(self, index):
        return self.user_contents[index], self.assistant_contents[index]      

    def collate_fn(self, batch):
        pass




if __name__ == '__main__':

    expConfig = init()
    
    model_name = "Qwen/Qwen2.5-7B"
    #加载qwen2.5的tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    #加载数据集识别的实体类型
    labels_path = expConfig.dataConfig.dataset.labels
    with open(labels_path, 'r', encoding="utf-8") as f:
        entity_types = json.load(f)

    entity_types = ["GENE"]

    system_prompt = (
        "You are a biomedical named entity recognition assistant. "
        f"Entity types: {', '.join(entity_types)}. "
        "Identify all entity mentions belonging to the specified types in the given text. "
        "Extract entity names exactly as they appear in the original text. "
        "Return the entities as a JSON list of objects. "
        "Each object must contain 'name', 'type', and 'pos'. "
        "The 'pos' field must be a zero-based character span [start, end), "
        "where start is inclusive and end is exclusive. "
        "Return an empty list if no entities are found. "
        "Do not provide any additional explanation."
    )

    #加载dev数据
    data_path = expConfig.dataConfig.dataset.dev
    bc2gm1_dataset = Bc2gm1_Datasets(data_path)
    print(len(bc2gm1_dataset))
    # messages = [
    #     {"role" : "system", "content" : system_prompt},
    #     {"role" : "user", "content": "Who are you?"}
    # ]
    # q_input = tokenizer.apply_chat_template(
    #     messages,
    #     tokenize = False,
    #     add_generation_prompt = True,
    #     return_tensors = 'pt'
    # )
    # print(q_input)