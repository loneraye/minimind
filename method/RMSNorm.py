import torch



#开方求倒数
t = torch.rsqrt(torch.tensor(4.0))
print(t)

#创建全1张量
t2 = torch.ones(3,4)
print(t2)

#创建全0张量
t3 = torch.zeros(3,4)
print(t3)