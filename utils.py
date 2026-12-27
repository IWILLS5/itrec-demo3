import os
import json
from pathlib import Path
from types import SimpleNamespace

#配置保存文件
expconfigs_path = "./MyExpConfigs/"


def to_ns(context):
    #如果是dict，创建simplenamespace对象
    if isinstance(context, dict):
        return SimpleNamespace(**{k: to_ns(v)  for k, v in context.items()})
    #遍历list(tuple/set/datetime 不可能从 JSON 里来)，检测内部是否是dict
    if isinstance(context, list):
        return [to_ns(ctx) for ctx in context]
    return context

def init():

    print("可选择的模型参数配置如下：")
    file_len = 0
    #所有配置文件
    config_file_names = os.listdir(expconfigs_path)
    #遍历选择
    for idx, config_file_name in enumerate(config_file_names, start=1):
        print(f"{idx}.{config_file_name}")
        #不适用len函数，赋值到最后一个就好
        file_len = idx
    
    opt_config = input("请选择模型参数:")
    #直到选对
    while not (opt_config.isdigit() and 1 <= int(opt_config) <= file_len):
        opt_config = input("请选择模型参数:")
    
    #1.加载config
    with open(expconfigs_path + config_file_names[int(opt_config) - 1], 'r', encoding='utf-8') as f:
        config = json.load(f)

    #2.加载数据集识别的实体类型
    labels_path = config['dataConfig']['dataset']['labels']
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
    config['expConfig']['system_prompt'] = system_prompt
    #namespace表达
    return to_ns(config)

def fmt(x):
    if isinstance(x, int):
        return str(x)
    s = f"{x:e}"                       # 1e-3 → '1.000000e-03'
    mantissa, exp = s.split('e')
    mantissa = mantissa.rstrip('0.')  # '1.000000' → '1'
    exp = str(int(exp))                # '-03' → '-3'
    return f"{mantissa}e{exp}"

def op_parse(output_folder, config):
    
    parts = [
        str(config.expConfig.epochs), 
        str(config.dataConfig.batch_size),
        str(config.loraConfig.r),
        str(config.loraConfig.lora_alpha),
        str(config.loraConfig.lora_dropout),
        fmt(config.expConfig.lr)
    ]
    return output_folder/ '_'.join(parts)



if __name__ == "__main__":
    from peft import TaskType

    config = init()
    print(f"选择的配置:{config}")
    config.loraConfig.task_type = TaskType.CAUSAL_LM

    print(f"选择的配置:{config}")