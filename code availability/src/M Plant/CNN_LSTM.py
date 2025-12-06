'''
'''
# 1.导入库 对数据集进行处理
import os

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader, Dataset
import torch
import tqdm
from torchvision import transforms
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'SimHei'#绘图正常显示中文
plt.rcParams['axes.unicode_minus']=False#用来正常显示负号#有中文出现的情况，
# 2.定义获取数据函数，数据预处理。
def getData(root, sequence_length, batch_size,ratio,shuffle,scaler=None):
    stock_data = pd.read_csv(root)
    print(stock_data.info())
    print(stock_data.head())
    stock_data.drop('时间', axis=1, inplace=True)  # 删除
    print("整理后\n", stock_data.head())
    close_max = stock_data["实际功率"].max()  # 的最大值
    close_min = stock_data["实际功率"].min()  # 的最小值
    if scaler==None:
        # 2.1对数据进行标准化min-max
        scaler = MinMaxScaler()
        df = scaler.fit_transform(stock_data)
        print("整理后1\n", df.shape)
    else:
        df = scaler.transform(stock_data)
        print("整理后1\n", df.shape)

    # 2.2构造X,Y
    # 根据前n天的数据，预测未来
    sequence = sequence_length
    x = []
    y = []
    for i in range(df.shape[0] - sequence):
        x.append(df[i:i + sequence, :])
        y.append(df[i + sequence, -1])
    x = np.array(x, dtype=np.float32)
    y = np.array(y, dtype=np.float32).reshape(-1, 1)

    print("x.shape=", x.shape)
    print("y.shape", y.shape)
    # 2.3构造batch,构造训练集train与测试集test
    total_len = len(y)
    print("total_len=", total_len)
    trainx, trainy = x[int(ratio * total_len):, ], y[int(ratio* total_len):, ]
    train_loader = DataLoader(dataset=Mydataset(trainx, trainy), shuffle=shuffle, batch_size=batch_size)
    return [close_max, close_min, train_loader,scaler]


# 3.自己重写数据集继承Dataset
class Mydataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)

    def __getitem__(self, index):
        x1 = self.x[index]
        y1 = self.y[index]
        return x1, y1

    def __len__(self):
        return len(self.x)

root = "./data/train_1.csv"
root2="./data/2月.csv"
root5="./data/5月.csv"
root8="./data/8月.csv"
root11="./data/11月.csv"

close_max, close_min, train_loader,scaler= getData(root, sequence_length=10, batch_size=64,ratio=0,shuffle=True,scaler=None)
_, _, test_loader2,_= getData(root2, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
_, _, test_loader5,_= getData(root5, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
_, _, test_loader8,_= getData(root8, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
_, _,test_loader11,_= getData(root11, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
print("close_max=,close_min=",close_max,close_min)
print("train_loader=",len(train_loader))
print("test_loader2=",len(test_loader2))
print("test_loader5=",len(test_loader5))
print("test_loader8=",len(test_loader8))
print("test_loader11=",len(test_loader11))

# 3.构建cnnLSTM模型
import torch.nn as nn

class convNet(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_size, num_layers, output_size):
        super(convNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.num_directions = 1  # 单向LSTM
        self.relu = nn.ReLU(inplace=True)
        # (batch_size=64, seq_len=3, input_size=3) ---> permute(0, 2, 1)
        # (64, 3, 3)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=self.in_channels, out_channels=self.out_channels, kernel_size=2),
            # shape(7,--)  ->(64,3,2)
            nn.ReLU())
        self.lstm = nn.LSTM(input_size=out_channels, hidden_size=hidden_size, num_layers=num_layers,batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        #x.shape= torch.Size([32, 6, 3])
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        #x.shape= torch.Size([32, 9, 6])
        x = x.permute(0, 2, 1)
        batch_size, seq_len = x.size()[0], x.size()[1]
        h_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size).to(device)
        #h_0= torch.Size([6, 32, 64])
        c_0 = torch.randn(self.num_directions * self.num_layers, x.size(0), self.hidden_size).to(device)
        # h_0=Variable(torch.zeros(self.num_layers,x.size(0),self.output_size))
        # c_0=Variable(torch.zeros(self.num_layers,x.size(0),self.output_size))# 初始化h_0和c_0

        # output(batch_size, seq_len, num_directions * hidden_size)
        output, _ = self.lstm(x, (h_0, c_0))
        pred = self.fc(output[:,-1,:])
        return pred


# 4.开始对模型进行训练
input_size = 8
hidden_size = 64
num_layer = 1
output_size = 1
dropout = 0.5
batch_first = True
epoch = 10
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
totall_loss = []  # 记录损失值
out_channel=9

def train():
    model = convNet(input_size, out_channel, hidden_size, num_layer, output_size)
    model.to(device)
    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for i in range(epoch):
        for idx, data in enumerate(train_loader, 0):
            x, y = data
            x = x.to(device)
            y = y.to(device)

            # y.shape=(64,1)
            pred = model(x)
            # pred.shape=(64,1)
            loss = criterion(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if i % 10 == 0:
            print("epoch=", i, "loss=", loss)
        totall_loss.append(loss.item())
    return model


model = train()

def smape(y_true, y_pred):
    assert len(y_true) == len(y_pred), "输入数组必须具有相同的长度。"
    # 将列表转换为NumPy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    # 计算每个元素的绝对百分比误差
    ape = 2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))
    # 处理零除错误，将NaN替换为0
    ape = np.nan_to_num(ape, nan=0.0)
    # 计算绝对百分比误差的平均值
    smape_value = np.mean(ape) * 100
    return smape_value



# 7.构建测试验证函数

def evaluate(loader, month):
    model.eval()
    preds = []
    reals = []
    with torch.no_grad():
        for idx, data in enumerate(loader):
            x, y = data
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            for i in range(len(pred)):
                preds.append(pred[i][0].item() * (close_max - close_min) + close_min)
                reals.append(y[i][0].item() * (close_max - close_min) + close_min)
    # plt.figure(figsize=(10, 8))
    # plt.plot(preds, label="预测值")
    # plt.plot(reals, label="真实值",marker='*')
    # plt.legend()
    #plt.show()

    #MAPE=mape(reals, preds)  # y_test为实际值，y_pre为预测值

    #print(preds)
    r2 = r2_score(y_true=reals, y_pred=preds)
    #决定系数，反映的是模型的拟合程度，​​R2的范围是0到1。
    # 其值越接近1，表明方程的变量对y的解释能力越强，这个模型对数据拟合的也较好。
    print("============="+str(month)+"月==============")
    print("MAE=", mean_absolute_error(reals, preds))
    print("RMSE=", np.sqrt(mean_squared_error(reals, preds)))
    #print("MAPE=", MAPE)
    print("R2=", r2)
    smape_score = smape(reals, preds)
    print("sMAPE:", smape_score)
    return preds,reals

def save_csv(path,loader,month):
    preds, reals = evaluate(loader=loader,month=month)
    preds = pd.DataFrame(preds)
    reals = pd.DataFrame(reals)
    index_1 = ["reals"]
    index_2 = ["好的preds"]
    preds.columns = index_2
    reals.columns = index_1
    preds.to_csv(os.path.join(path, "cnn-lstm好.csv"), index=False)
    reals.to_csv(os.path.join(path,"真实值.csv"), index=False)
    print("完成了")

path1="./预测结果/cnn-lstm/2月"
path2="./预测结果/cnn-lstm/5月"
path3="./预测结果/cnn-lstm/8月"
path4="./预测结果/cnn-lstm/11月"

save_csv(path1,test_loader2,month=2)
save_csv(path2,test_loader5,month=5)
save_csv(path3,test_loader8,month=8)
save_csv(path4,test_loader11,month=11)




