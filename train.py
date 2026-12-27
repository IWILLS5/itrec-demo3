import os
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from peft import TaskType
from transformers import AutoTokenizer
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
import swanlab

from model import Qwen_2_5
from bc2gm1_datasets import Bc2gm1_Datasets
from utils import init, op_parse


class Experiment():
    def __init__(self, config, create_output = True):

        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 

        #模型名称
        self.model_name = self.config.expConfig.model
        #system prompt
        self.system_prompt = self.config.expConfig.system_prompt
        self.ignore_index = self.config.expConfig.ignore_index

        self.config.loraConfig.task_type = TaskType.CAUSAL_LM
        #* 获取模型并增加LoRA适配器
        self.model = Qwen_2_5(self.model_name).return_adapt_lora_model(
            self.config.loraConfig
        )

        #* 获取tokenizer+dataloader
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.datasets_len, self.dataLoaders = self.get_DataLoader(
            self.config.dataConfig, self.tokenizer, self.system_prompt, self.ignore_index
        )
        #* 损失函数
        self.criterion = nn.CrossEntropyLoss(ignore_index = self.ignore_index)
        #* 优化器
        self.optimizer = optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.config.expConfig.lr,
            weight_decay=self.config.expConfig.weight_decay,
            eps=self.config.expConfig.eps
        )
        total_steps = self.config.expConfig.epochs * self.datasets_len['train']
        warmup_steps = max(int(self.config.expConfig.warmup * total_steps), 1)
        decay_steps = max(total_steps - warmup_steps, 1)

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=self.config.expConfig.warmup,
            total_iters= warmup_steps
        )
        decay_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=decay_steps,
            eta_min=0
        )

        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, decay_scheduler],
            milestones=[warmup_steps]
        )
        output_path = self.mk_op_pt(create_output)
        self.best_check_point_path = output_path / "best_model.pt"
        self.history_path = output_path / 'history.json'
        self.result_path = output_path / 'result.json'

    #获取输出路径
    def mk_op_pt(self, create_output = True):
        output_folder = Path(self.config.exexpConfigp.output_folder)
        output_path = op_parse(output_folder, self.config)

        if create_output:
            if os.path.exists(output_path):
                option = input("实验数据文件夹已存在，请确认已经保存，是否继续(y or n):\n")
                if option not in ('y', 'yes'):
                    raise SystemExit("已终止程序运行！！！")
            else:
                os.mkdir(output_path)

        return output_path

    #保存历史数据
    def save_history(self, history, output_path):
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    #保存最优checkpoint
    def _save_best_checkpoint(self, epoch, best_entity_f1):
            
        checkpoint = {
            'model' : self.model_name,
            'epoch' : epoch,
            'model_state_dict' : self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
        }
        torch.save(checkpoint, self.best_check_point_path)


    def get_DataLoader(self, dataConfig, tokenizer, system_prompt):

        datasets_len, datasets = {}, {}
        
        datasets_dit = {
            'train' : dataConfig.dataset.train,
            'dev' : dataConfig.dataset.dev,
            'test' : dataConfig.dataset.test,
        }
        for data_n, data_p in datasets_dit.items():
            datasets[data_n] = Bc2gm1_Datasets(data_p, tokenizer, system_prompt)
            datasets_len[data_n] = len(datasets[data_n])
        
        batch_size = dataConfig.batch_size
        num_workers = dataConfig.num_workers
        pin_memory = self.device.type == 'cuda'
        
        dataLoaders = {}
        
        for name, dataset in datasets.items():
            shuffle = False         
            if name == 'train':
                shuffle = True

            dataLoaders[name] = dataset.getDataloader(
                batch_size = batch_size, shuffle = shuffle, num_workers = num_workers,
                pin_memory = pin_memory
            )
        return datasets_len, dataLoaders

    def train_epoch(self, model):
        model.train()

        
    def evaluate(self):
        pass

    def train(self):
        # 初始化一个新的 swanlab 实验
        swanlab.init(
            # 设置将记录此次实验的项目信息
            project="Qwen2.5-7B_bc2gm",
            workspace="iwills",
            # 跟踪超参数和实验元数据
            config={
                'model' : self.model_name,
                'batch_size' : self.dataConfig.batch_size,
                'num_workers' : self.dataConfig.num_workers,
                'epochs' : self.expConfig.epochs,
                'lr' : self.config.expConfig.lr,
                'r' : self.config.loraConfig.r,
                'lora_alpha' : self.config.loraConfig.lora_alpha,
                'lora_dropout' : self.config.loraConfig.lora_dropout
            }
        )
        history = {
            'train_token_loss' : [],
            'train_token_acc' : [],
            'dev_token_loss' : [],
            'dev_token_acc' : [],
            'train_entity_precision' : [],
            'train_entity_recall' : [],
            'train_entity_f1' : [],
            'dev_entity_precision' : [],
            'dev_entity_recall' : [],
            'dev_entity_f1' : []
        }

    def run(self):
        pass

def main():
    #获取配置
    config = init()
    
    #构造实验类
    exp = Experiment(config)
    exp.run()
if __name__ == "__main__":
    main()