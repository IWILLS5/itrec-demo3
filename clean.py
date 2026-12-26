import json

from utils import init

def check(data_paths):

    #获取labels
    with open(data_paths.labels, 'r', encoding='utf-8') as f:
        labels = json.load(f)

    #train数据检查
    print("---------------train---------------")
    trian_len = 0
    train_dirty_data = []
    with open(data_paths.train, 'r', encoding='utf-8') as f:
        for idx, s_e in enumerate(json.load(f), start=1):
            sentience, entities = s_e['sentence'], s_e['entities']
            #如果有实体
            if entities:
                for idx2, entity in enumerate(entities, start=1):
                    #如果实体类型不在labels中，收集脏数据;第三个数据1表示类型错误
                    if entity['type'] not in labels:
                        train_dirty_data.append((idx, idx2, 1))
                    #如果pos的范围对不上，左闭右开[pos1, pos2）；第三个数据2表示类型错误
                    elif sentience[entity['pos'][0] : entity['pos'][1]] != entity['name']:
                        train_dirty_data.append((idx, idx2, 2))
            trian_len = idx
    print(f'{trian_len = }\n{train_dirty_data = }')

    #dev数据检查
    print("---------------dev---------------")
    dev_dirty_data = []
    dev_len = 0
    with open(data_paths.dev, 'r', encoding='utf-8') as f:
        for idx, s_e in enumerate(json.load(f), start=1):
            sentience, entities = s_e['sentence'], s_e['entities']
            #如果有实体
            if entities:
                for idx2, entity in enumerate(entities, start=1):
                    #如果实体类型不在labels中，收集脏数据;第三个数据1表示类型错误
                    if entity['type'] not in labels:
                        dev_dirty_data.append((idx, idx2, 1))
                    #如果pos的范围对不上，左闭右开[pos1, pos2）；第三个数据2表示类型错误
                    elif sentience[entity['pos'][0] : entity['pos'][1]] != entity['name']:
                        dev_dirty_data.append((idx, idx2, 2))
            dev_len = idx
    print(f'{dev_len = }\n{dev_dirty_data = }')

    #test数据检查
    print("---------------test---------------")
    test_dirty_data = []
    test_len = 0
    with open(data_paths.test, 'r', encoding='utf-8') as f:
        for idx, s_e in enumerate(json.load(f), start=1):
            sentience, entities = s_e['sentence'], s_e['entities']
            #如果有实体
            if entities:
                for idx2, entity in enumerate(entities, start=1):
                    #如果实体类型不在labels中，收集脏数据;第三个数据1表示类型错误
                    if entity['type'] not in labels:
                        test_dirty_data.append((idx, idx2, 1))
                    #如果pos的范围对不上，左闭右开[pos1, pos2）；第三个数据2表示类型错误
                    elif sentience[entity['pos'][0] : entity['pos'][1]] != entity['name']:
                        test_dirty_data.append((idx, idx2, 2))
            test_len = idx
    print(f'{test_len = }\n{test_dirty_data = }')

#没有错误数据，暂时不写
def modify():
    pass


if __name__ == "__main__":
    configs = init()
    data_paths = configs.dataConfig.dataset
    check(data_paths)