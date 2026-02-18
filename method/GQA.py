import torch
import torch.nn as nn


# 随机丢弃同时扩大其他元素 保持整体期望不变
# dropout_layer = nn.Dropout(p=0.5)

# t1 = torch.Tensor([1,2,3])
# t2 = dropout_layer(t1)

# print(t2)




# layer = nn.Linear(in_features=3,out_features=5,bias=True) #默认对最后一维进行计算
# t1 = torch.Tensor([[1,2,3],[4,5,6]])
# #这里的w b是随机的
# output = layer(t1)
# #线性变换 就是对应用的张量乘以一个w矩阵然后+b
# print(output)



# t = torch.Tensor([[1,2,3,4,5,6], [7,8,9,10,11,12]])
# print(t.shape)
# t1 = t.view(3,4)
# print(t1)
# t2 = t.view(4,3)
# print(t2)



# t1 = torch.Tensor([[1,2,3], [4,5,6]])
# t2 = t1.transpose(0,1)
# print(t2)





# #掩码计算
# x = torch.Tensor([[1,2,3], [4,5,6], [7,8,9]])
# print(torch.triu(x))
# # 输出
# # tensor([[1., 2., 3.],
# #         [0., 5., 6.],
# #         [0., 0., 9.]])

# print(torch.triu(x,diagonal=1))
# # tensor([[0., 2., 3.],
# #         [0., 0., 6.],
# #         [0., 0., 0.]])

# print(torch.triu(x,diagonal=-1))
# # tensor([[1., 2., 3.],
# #         [4., 5., 6.],
# #         [0., 8., 9.]])





# x = torch.arange(1,7)
# y = torch.reshape(x,(2,3))
# print(y)
# # tensor([[1, 2, 3],
# #         [4, 5, 6]])

# #使用-1自动推断
# z = torch.reshape(x,(-1,2))
# print(z)
# # tensor([[1, 2],
# #         [3, 4],
# #         [5, 6]])

mask = torch.triu(
    torch.full((5,5), float("-inf")),
    diagonal=0
)

print(mask)