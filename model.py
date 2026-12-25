import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM

class Qwen_2_5(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        #device_map=auto，自动加载可加速设备,不必后续model.to('cuda')
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map = 'auto')
    def forward(self, x):
        return x 



if __name__ == '__main__':
    from transformers import AutoConfig
    from accelerate import init_empty_weights

    model_name = 'Qwen/Qwen2.5-7B'

    config = AutoConfig.from_pretrained(model_name)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    print(model)