

import pickle

with open('/work/home/zxb_env01/project/ldcast/cache/sampler_nowcaster_train.pkl', 'rb') as f:
    data = pickle.load(f)

# 查看对象的所有属性
print("对象属性:")
print(vars(data))  # 或者用 data.__dict__

# 或者更详细地遍历属性
for attr, value in vars(data).items():
    print(f"{attr}: {value}")