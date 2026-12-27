import torch.nn as nn
from transformers import AutoModelForCausalLM
from peft import get_peft_model, LoraConfig

class Qwen_2_5(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        #device_map=auto，自动加载可加速设备,不必后续model.to('cuda')
        self.model = AutoModelForCausalLM.from_pretrained(model_name, device_map = 'auto')

    def return_adapt_lora_model(self, loraConfigs):
        lora_config = LoraConfig(
            task_type = loraConfigs.task_type,
            target_modules= loraConfigs.target_modules,
            inference_mode = loraConfigs.inference_mode,
            r = loraConfigs.r,
            lora_alpha = loraConfigs.lora_alpha,
            lora_dropout = loraConfigs.lora_dropout,
            bias = loraConfigs.bias
        )
        return get_peft_model(model = self.model, peft_config = lora_config)
    
    def forward(self, input_ids, attention_mask):
        return self.model(
            input_ids = input_ids,
            attention_mask = attention_mask
        )

if __name__ == '__main__':
    from transformers import AutoConfig
    from accelerate import init_empty_weights
    from peft import TaskType

    model_name = 'Qwen/Qwen2.5-7B'

    config = AutoConfig.from_pretrained(model_name)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)

    lora_config = LoraConfig(
        task_type = TaskType.CAUSAL_LM,
        target_modules=["q_proj", "v_proj"],
        inference_mode = False,
        r = 8,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none"
    )
    lora_model = get_peft_model(model=model, peft_config = lora_config)
    print(lora_model)