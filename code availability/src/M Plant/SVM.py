# 1.导入库 对数据集进行处理
import os

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.svm import SVR as svm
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
    if scaler == None:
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
    y = np.array(y, dtype=np.float32).reshape(-1, )

    print("x.shape=", x.shape)
    print("y.shape", y.shape)
    # 2.3构造batch,构造训练集train与测试集test
    total_len = len(y)
    print("total_len=", total_len)
    trainx, trainy = x[int(ratio * total_len):, ], y[int(ratio * total_len):, ]

    return [close_max, close_min, trainx.reshape(-1,sequence_length*8), trainy,scaler]



root = "./data/train_1.csv"
root2="./data/2月.csv"
root5="./data/5月.csv"
root8="./data/8月.csv"
root11="./data/11月.csv"

close_max, close_min, trainx, trainy,scaler= getData(root, sequence_length=10, batch_size=64,ratio=0.9,shuffle=True,scaler=None)
_, _, testx2, testy2,_= getData(root2, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
_, _, testx5, testy5,_= getData(root5, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
_, _, testx8, testy8,_= getData(root8, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
_, _,testx11, testy11,_= getData(root11, sequence_length=10, batch_size=64,ratio=0,shuffle=False,scaler=scaler)
print("close_max=,close_min=",close_max,close_min)
print("trainx.shape=", trainx.shape,"trainy.shape", trainy.shape)
print("testx2.shape=", testx2.shape,"testy2.shape=", testy2.shape)
print("testx5.shape=", testx5.shape,"testy5.shape=", testy5.shape)
print("testx8.shape=", testx8.shape,"testy8.shape=", testy8.shape)
print("testx11.shape=", testx11.shape,"testy11.shape=", testy11.shape)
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



#9.数据无量纲化后再次使用模型训练查看准确率
print("---------9.数据无量纲化后使用模型训练查看准确率-----------")
xtrain,ytrain=trainx,trainy
kernel="linear"#线性，多元线性，
clf = svm(kernel=kernel
          , gamma="auto"
          , degree=1  # 只对多元线性有用
          , cache_size=4000  # 表示分配内存mb
          ).fit(xtrain, ytrain)


def save_csv(path,xtest, ytest,clf,month):
    print("=============" + str(month) + "月==============")
    print("the accuracy under kernel=", kernel, "accuracy=", clf.score(xtest, ytest))
    y_pred = clf.predict(xtest)
    preds = []
    reals = []
    for i in range(len(y_pred)):
        preds.append(y_pred[i] * (close_max - close_min) + close_min)
        reals.append(ytest[i] * (close_max - close_min) + close_min)
    # plt.figure(figsize=(10, 8))
    # plt.plot(preds, label="预测值")
    # plt.plot(reals, label="真实值", marker='*')
    # plt.legend()
    # plt.show()

    r2 = r2_score(y_true=reals, y_pred=preds)
    print("MAE=", mean_absolute_error(reals, preds))
    print("RMSE=", np.sqrt(mean_squared_error(reals, preds)))
    print("R2=", r2)
    smape_score = smape(reals, preds)
    print("sMAPE:", smape_score)

    preds = pd.DataFrame(preds)
    index_2 = ["good_preds"]
    preds.columns = index_2
    preds.to_csv(os.path.join(path, "svm_good.csv"), index=False)
    print("完成了")




path1="./预测结果/svm/2月"
path2="./预测结果/svm/5月"
path3="./预测结果/svm/8月"
path4="./预测结果/svm/11月"

save_csv(path1,testx2, testy2,clf,month=2)
save_csv(path2,testx5, testy5,clf,month=5)
save_csv(path3,testx8, testy8,clf,month=8)
save_csv(path4,testx11, testy11,clf,month=11)
















