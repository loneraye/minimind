import torch

# x = torch.tensor([1,2,3,4,5])
# y = torch.tensor([10,20,30,40,50])

# condition = x > 3
# #这里的意思是 对于每一位，如果满足condition 则用x填充 否则用y填充
# result = torch.where(condition,x,y)

# print(result)

# t = torch.arange(0,10,2)
# print(t) #tensor([0, 2, 4, 6, 8])

# t2 = torch.arange(5,0,-1)
# print(t2) #tensor([5, 4, 3, 2, 1])

# v1 = torch.tensor([1,2,3])
# v2 = torch.tensor([4,5,6])
# result = torch.outer(v1,v2) #外积 它让第一个向量 v1 的每一个元素，分别去乘第二个向量 v2 的整个向量。然后生成一个新的矩阵
# print(result)
# print(torch.dot(v1,v2)) #正常的点积

# t1 = torch.tensor([[[1, 2, 3], [4, 5, 6]], [[13, 14, 15], [16, 17, 18]]])
# t2 = torch.tensor([[[7, 8, 9], [10, 11, 12]], [[19, 20, 21], [22, 23, 24]]])
# print(t1.shape)
# result = torch.cat((t1,t2),dim=0)
# print(result)
# print(result.shape)

# result2 = torch.cat((t1,t2),dim=1)
# print(result2)
# print(result2.shape)

# result3 = torch.cat((t1,t2),dim=-1)
# print(result3)
# print(result3.shape)

# t1 = torch.tensor([1,2,3])
# t2 = t1.unsqueeze(0)
# print(t2)
# print(t2.shape)