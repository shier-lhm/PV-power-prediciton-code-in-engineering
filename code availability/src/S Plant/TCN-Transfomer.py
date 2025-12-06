# 1.导入库 对数据集进行处理
import os

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from torch import nn
from torch.nn import init
from torch.nn.utils import weight_norm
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

#构建tcn-transfomer模型
class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        """
        其实这就是一个裁剪的模块，裁剪多出来的padding
        """
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        """
        相当于一个Residual block

        :param n_inputs: int, 输入通道数    5 32 16 4
        :param n_outputs: int, 输出通道数   32 16 4  1
        :param kernel_size: int, 卷积核尺寸 3
        :param stride: int, 步长，一般为1
        :param dilation: int, 膨胀系数
        :param padding: int, 填充系数
        :param dropout: float, dropout比率
        """
        super(TemporalBlock, self).__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        # 经过conv1，输出的size其实是(Batch, input_channel, seq_len + padding)
        self.chomp1 = Chomp1d(padding)  # 裁剪掉多出来的padding部分，维持输出时间步为seq_len
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)  # 裁剪掉多出来的padding部分，维持输出时间步为seq_len
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        """
        参数初始化

        :return:
        """
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """
        :param x: size of (Batch, input_channel, seq_len)
        :return:
        """
        #print("x=",x.shape)
        out = self.net(x)
        #print("out=",out.shape)

        res = x if self.downsample is None else self.downsample(x)
        #print("res=", res.shape)

        return (out + res)

class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):#tcn(num_inputs=5,num_channels=[32,16,4,1],kernel_size=3, dropout=0.3)
        """
        TCN，目前paper给出的TCN结构很好的支持每个时刻为一个数的情况，即sequence结构，
        对于每个时刻为一个向量这种一维结构，勉强可以把向量拆成若干该时刻的输入通道，
        对于每个时刻为一个矩阵或更高维图像的情况，就不太好办。

        :param num_inputs: int， 输入通道数
        :param num_channels: list，每层的hidden_channel数，例如[25,25,25,25]表示有4个隐层，每层hidden_channel数为25
        :param kernel_size: int, 卷积核尺寸
        :param dropout: float, drop_out比率
        """
        super(TemporalConvNet, self).__init__()
        #self.linear = nn.Linear(6, 1)
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i  # 膨胀系数：1，2，4，8……
            in_channels = num_inputs if i == 0 else num_channels[i - 1]  # 确定每一层的输入通道数# 5 32 16 4
            out_channels = num_channels[i]  # 确定每一层的输出通道数                               32 16 4  1
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x=x.permute(0,2,1)
        #print("x=",x.shape)#x= torch.Size([64, 5, 6])
        """
        输入x的结构不同于RNN，一般RNN的size为(Batch, seq_len, channels)或者(seq_len, Batch, channels)，
        这里把seq_len放在channels后面，把所有时间步的数据拼起来，当做Conv1d的输入尺寸，实现卷积跨时间步的操作，
        很巧妙的设计。

        :param x: size of (Batch, input_channel, seq_len)
        :return: size of (Batch, output_channel, seq_len)
        """
        out=self.network(x)
        #print("out=",out.shape)torch.Size([64, 1, 6])
        #out=self.linear(out)
        #print("out=",out.shape)#([64, 1, 16])
        #out=out[:,:,-1]
        #print("out=", out.shape)
        out = out.permute(0, 2, 1)  # (Batch, seq_len, d_model)
        return out

#注意力机制
class ScaledDotProductAttention(nn.Module):
    '''
    Scaled dot-product attention
    '''

    def __init__(self, d_model, d_k, d_v, h,dropout=0.1):
        '''
        :param d_model: Output dimensionality of the model  50
        :param d_k: Dimensionality of queries and keys 50
        :param d_v: Dimensionality of values 50
        :param h: Number of heads 2
        '''
        super(ScaledDotProductAttention, self).__init__()
        #print("d_model=",d_model)
        self.fc_q = nn.Linear(d_model, h * d_k)#50 100
        self.fc_k = nn.Linear(d_model, h * d_k)#50 100
        self.fc_v = nn.Linear(d_model, h * d_v)#50 100
        self.fc_o = nn.Linear(h * d_v, d_model)#100 50
        self.dropout=nn.Dropout(dropout)

        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.h = h

        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, queries, keys, values, attention_mask=None, attention_weights=None):
        '''
        Computes
        :param queries: Queries (b_s, nq, d_model)
        :param keys: Keys (b_s, nk, d_model)
        :param values: Values (b_s, nk, d_model)
        :param attention_mask: Mask over attention values (b_s, h, nq, nk). True indicates masking.
        :param attention_weights: Multiplicative weights for attention values (b_s, h, nq, nk).
        :return:
        '''
        #print("queries=",queries.shape)#queries= torch.Size([32, 4, 50])
        b_s, nq = queries.shape[:2]#32 4
        nk = keys.shape[1]#4

        q = self.fc_q(queries).view(b_s, nq, self.h, self.d_k).permute(0, 2, 1, 3)  # (b_s, h, nq, d_k) 32 4 2 50
        k = self.fc_k(keys).view(b_s, nk, self.h, self.d_k).permute(0, 2, 3, 1)  # (b_s, h, d_k, nk)32 4 2 50
        v = self.fc_v(values).view(b_s, nk, self.h, self.d_v).permute(0, 2, 1, 3)  # (b_s, h, nk, d_v)32 4 2 50
        # print("q=",q.shape)
        # print("k=",k.shape)
        # print("v=",v.shape)

        att = torch.matmul(q, k) / np.sqrt(self.d_k)  # (b_s, h, nq, nk)
        #print("att=", att.shape)att= torch.Size([32, 2, 4, 4])

        if attention_weights is not None:
            att = att * attention_weights
        if attention_mask is not None:
            att = att.masked_fill(attention_mask, -np.inf)
        #print("att=",att.shape)att= torch.Size([32, 2, 4, 4])
        att = torch.softmax(att, -1)
        #print("att1=", att.shape)att1= torch.Size([32, 2, 4, 4])
        att=self.dropout(att)

        out = torch.matmul(att, v).permute(0, 2, 1, 3).contiguous().view(b_s, nq, self.h * self.d_v)  # (b_s, nq, h*d_v)# 4 4  *4 50
        #print("out=",out.shape)#out= torch.Size([32, 4, 100])
        out = self.fc_o(out)  # (b_s, nq, d_model)
        #32 4 50
        return out


class TCN_transfomer(nn.Module):
    def __init__(self, num_inputs=8, num_channels=[64, 64, 32], 
                 kernel_size=3, dropout=0.3):
        super(TCN_transfomer, self).__init__()
        self.tcn = TemporalConvNet(
            num_inputs=num_inputs, 
            num_channels=num_channels, 
            kernel_size=kernel_size, 
            dropout=dropout
        )
        d_model = num_channels[-1]   # 统一 d_model
        self.transfomer = ScaledDotProductAttention(
            d_model=d_model, d_k=d_model, d_v=d_model, h=2
        )
        self.project = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (B, seq_len, input_size)
        x = self.tcn(x)              # (B, seq_len, d_model)
        x = self.transfomer(x, x, x) # (B, seq_len, d_model)
        x = x[:, -1, :]              # 取最后一个时间步 (B, d_model)
        x = self.project(x)          # (B, 1)
        return x



# 4.开始对模型进行训练
input_size = 8
hidden_size = 128
num_layer = 1
output_size = 1
dropout = 0.5
batch_first = True
epoch = 100
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
totall_loss = []  # 记录损失值
sequence_length=10
nb_unites=sequence_length
num_channels=[64,16,4,1]
kernel_size=3

def train():

    model = TCN_transfomer(nb_unites=nb_unites, num_inputs=input_size, num_channels=num_channels,
                                    kernel_size=kernel_size, dropout=dropout)
    model.to(device)
    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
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
        if i % 1 == 0:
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

def evaluate(loader,month):
    model.eval()
    preds = []
    reals = []
    # labels=[]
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
    preds.to_csv(os.path.join(path, "tcn-transfomer好.csv"), index=False)
    reals.to_csv(os.path.join(path,"真实值.csv"), index=False)
    print("完成了")

path1="./预测结果/tcn-transfomer/2月"
path2="./预测结果/tcn-transfomer/5月"
path3="./预测结果/tcn-transfomer/8月"
path4="./预测结果/tcn-transfomer/11月"

save_csv(path1,test_loader2,month=2)
save_csv(path2,test_loader5,month=5)
save_csv(path3,test_loader8,month=8)
save_csv(path4,test_loader11,month=11)









