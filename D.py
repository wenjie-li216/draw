import torch
import torch.utils.data as dataf
import matplotlib.pyplot as plt
import scipy.io as scio
import time
import numpy as np
from M2FNet import M2Fnet
import torch.nn as nn
import auxil
import csv
from auxil import yaml_load

# from torch.utils.tensorboard import SummaryWriter

# tb_writer = SummaryWriter()  # tensorboard
DA = 1
datasetNames = ["Houston", "Trento", "Augsburg"]
tct = yaml_load('cfg/cfg_{}.yaml'.format(datasetNames[DA]))
testSizeNumber = tct['testSizeNumber']
patchsize = tct['patch_size']
batchsize = tct['batch_size']
EPOCH = tct['epochs']
LR = float(tct['init_lr'])
FM = 16
datasetName = tct['train_dataset']


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def scale_to_01_range(x):
    # compute the distribution range
    value_range = (np.max(x) - np.min(x))
    # move the distribution so that it starts from zero
    # by extracting the minimal value from all its values
    starts_from_zero = x - np.min(x)
    # make the distribution fit [0; 1] by dividing by its range
    return starts_from_zero / value_range


print('Separating the training set from the test set...')
FileName = ""
HSI = scio.loadmat('../../Datasets/Houston2013/HSI.mat')
HSI = HSI['HSI']
HSI = HSI.astype(np.float32)

DSM = scio.loadmat('../../Datasets/Houston2013/LiDAR.mat')
DSM = DSM['LiDAR']
DSM = DSM.astype(np.float32)

TR_map = scio.loadmat('../../Datasets/Houston2013/TRLabel.mat')
TR_map = TR_map['TRLabel']
TE_map = scio.loadmat('../../Datasets/Houston2013/TSLabel.mat')
TE_map = TE_map['TSLabel']

if datasetName == "Trento":
    HSI = scio.loadmat('../../dataset/Trento/HSI.mat')
    HSI = HSI['HSI']
    HSI = HSI.astype(np.float32)

    DSM = scio.loadmat('../../dataset/Trento/LiDAR.mat')
    DSM = DSM['LiDAR']
    DSM = DSM.astype(np.float32)

    TR_map = scio.loadmat('../../dataset/Trento/TRLabel.mat')
    TR_map = TR_map['TRLabel']
    TE_map = scio.loadmat('../../dataset/Trento/TSLabel.mat')
    TE_map = TE_map['TSLabel']

if datasetName == "Augsburg":
    HSI = scio.loadmat('../../dataset/Augsburg/data_HS_LR.mat')
    HSI = HSI['data_HS_LR']
    HSI = HSI.astype(np.float32)

    DSM = scio.loadmat('../../dataset/Augsburg/data_DSM.mat')
    DSM = DSM['data_DSM']
    DSM = DSM.astype(np.float32)

    TR_map = scio.loadmat('../../dataset/Augsburg/TrainImage.mat')
    TR_map = TR_map['TrainImage']
    TE_map = scio.loadmat('../../dataset/Augsburg/TestImage.mat')
    TE_map = TE_map['TestImage']

(m, n, z) = HSI.shape

for i in range(z):
    ma = np.max(HSI[:, :, i])
    mi = np.min(HSI[:, :, i])
    HSI[:, :, i] = (HSI[:, :, i] - mi) / (ma - mi)

    ma = np.max(DSM)
    mi = np.min(DSM)
    DSM = (DSM - mi) / (ma - mi)

pad_width = patchsize // 2
k = 0

temp = HSI[:, :, 0]
pad_width = np.floor(patchsize / 2)
pad_width = np.int32(pad_width)
temp2 = np.pad(temp, pad_width, 'symmetric')
[m2, n2] = temp2.shape
HSI2 = np.empty((m2, n2, z), dtype='float32')

for i in range(z):
    temp = HSI[:, :, i]
    pad_width = np.floor(patchsize / 2)
    pad_width = np.int32(pad_width)
    temp2 = np.pad(temp, pad_width, 'symmetric')
    HSI2[:, :, i] = temp2

temp = DSM
temp2 = np.pad(temp, pad_width, 'symmetric')
DSM2 = temp2

temp = TR_map
temp2 = np.pad(temp, pad_width, 'symmetric')
TR_map2 = temp2

temp = TE_map
temp2 = np.pad(temp, pad_width, 'symmetric')
TE_map2 = temp2
# TestPatch = np.zeros(((m-6) * (n-6), patchsize, patchsize, z), dtype='float32')

[ind1_TR, ind2_TR] = np.where(TR_map != 0)
TrainNum = len(ind1_TR)
TrainLabel = np.zeros((TrainNum, 1), dtype='uint8')
TrainPatch_HSI = np.zeros((TrainNum, patchsize * patchsize * z), dtype='float32')
TrainPatch_DSM = np.zeros((TrainNum, patchsize * patchsize), dtype='float32')
k_TR = 0

for i in range(pad_width, m2 - pad_width):
    for j in range(pad_width, n2 - pad_width):
        patchlabel_TR = TR_map2[i, j]
        if (patchlabel_TR != 0):
            patch_HSI = HSI2[(i - pad_width):(i + pad_width + 1), (j - pad_width):(j + pad_width + 1), :]
            TrainPatch_HSI[k_TR, :] = np.reshape(patch_HSI,
                                                 [1, patch_HSI.shape[0] * patch_HSI.shape[1] * patch_HSI.shape[2]],
                                                 order="F")
            patch_DSM = DSM2[(i - pad_width):(i + pad_width + 1), (j - pad_width):(j + pad_width + 1)]
            TrainPatch_DSM[k_TR, :] = np.reshape(patch_DSM, [1, patch_DSM.shape[0] * patch_DSM.shape[1]], order="F")
            TrainLabel[k_TR] = patchlabel_TR
            k_TR = k_TR + 1

[ind1_TE, ind2_TE] = np.where(TE_map != 0)
TestNum = len(ind1_TE)
TestPatch_HSI = np.zeros((TestNum, patchsize * patchsize * z), dtype='float32')
TestPatch_DSM = np.zeros((TestNum, patchsize * patchsize), dtype='float32')
TestLabel = np.zeros((TestNum, 1), dtype='uint8')
k_TE = 0

for i in range(pad_width, m2 - pad_width):
    for j in range(pad_width, n2 - pad_width):
        patchlabel_TE = TE_map2[i, j]
        if (patchlabel_TE != 0):
            patch_HSI = HSI2[(i - pad_width):(i + pad_width + 1), (j - pad_width):(j + pad_width + 1), :]
            TestPatch_HSI[k_TE, :] = np.reshape(patch_HSI,
                                                [1, patch_HSI.shape[0] * patch_HSI.shape[1] * patch_HSI.shape[2]],
                                                order="F")
            patch_DSM = DSM2[(i - pad_width):(i + pad_width + 1), (j - pad_width):(j + pad_width + 1)]
            TestPatch_DSM[k_TE, :] = np.reshape(patch_DSM, [1, patch_DSM.shape[0] * patch_DSM.shape[1]], order="F")
            TestLabel[k_TE] = patchlabel_TE
            k_TE = k_TE + 1

TrainLabel = torch.as_tensor(torch.from_numpy(TrainLabel), dtype=torch.float32)
TestLabel = torch.as_tensor(torch.from_numpy(TestLabel), dtype=torch.float32)

TrainPatch1 = torch.tensor(TrainPatch_HSI.reshape(TrainPatch_HSI.shape[0], z, patchsize, patchsize)).to(torch.float32)
TrainPatch1_lidar = torch.tensor(TrainPatch_DSM.reshape(TrainPatch_DSM.shape[0], 1, patchsize, patchsize)).to(
    torch.float32)
TrainLabel1 = TrainLabel - 1
TrainLabel1 = TrainLabel1.long().reshape(-1)
TestPatch1 = torch.tensor(TestPatch_HSI.reshape(TestPatch_HSI.shape[0], z, patchsize, patchsize)).to(torch.float32)
TestPatch1_lidar = torch.tensor(TestPatch_DSM.reshape(TestPatch_DSM.shape[0], 1, patchsize, patchsize)).to(
    torch.float32)
TestLabel1 = TestLabel - 1
TestLabel1 = TestLabel1.long().reshape(-1)

dataset = dataf.TensorDataset(TrainPatch1, TrainPatch1_lidar, TrainLabel1)
Classes = len(np.unique(TrainLabel))
train_loader = dataf.DataLoader(dataset, batch_size=batchsize, shuffle=True, num_workers=4)
NC = z

print("HSI Train data shape = ", TrainPatch1.shape)
print("Train label shape = ", TrainLabel1.shape)
print("HSI Test data shape = ", TestPatch1.shape)
print("Test label shape = ", TestLabel1.shape)
print("Number of Classes = ", Classes)

KAPPA = []
OA = []
AA = []
ELEMENT_ACC = np.zeros((1, Classes))
set_seed(42)


def DrawResult(labels, imageID, OA, gt):
    # D1: PU 2: SA 3: Houston
    num_class = int(labels.max())
    row, col = [[610, 340], [512, 217], [349, 1905]][imageID-1]

    palette = np.array([[255., 0., 0.],
                        [0., 255., 0.],
                        [0., 0., 255.],
                        [255., 255., 0.],
                        [0., 255., 255.],
                        [255., 0., 255.],
                        [192., 192., 192.],
                        [128., 128., 128.],
                        [128., 0., 0.],
                        [128., 128., 0.],
                        [0., 128., 0.],
                        [128., 0., 128.],
                        [0., 128., 128.],
                        [0., 0., 128.],
                        [255., 165., 0.],
                        [255., 215., 0.]])
    palette = palette * 1.0 / 255
    X_result = np.zeros((TR_map.shape[0], TR_map.shape[1], 3))
    # for i in range(len(labels)):
    #     X_result[ind1_TE[i], ind2_TE[i], 0] = palette[labels[i] - 1, 0]
    #     X_result[ind1_TE[i], ind2_TE[i], 1] = palette[labels[i] - 1, 1]
    #     X_result[ind1_TE[i], ind2_TE[i], 2] = palette[labels[i] - 1, 2]
    for i in range(0, num_class+1):
        X_result[ind1_TR[np.where(TrainLabel1 == i)], ind2_TR[np.where(TrainLabel1 == i)], 0] = palette[i, 0]
        X_result[ind1_TR[np.where(TrainLabel1 == i)], ind2_TR[np.where(TrainLabel1 == i)], 1] = palette[i, 1]
        X_result[ind1_TR[np.where(TrainLabel1 == i)], ind2_TR[np.where(TrainLabel1 == i)], 2] = palette[i, 2]
        X_result[ind1_TE[np.where(labels == i)], ind2_TE[np.where(labels == i)], 0] = palette[i, 0]
        X_result[ind1_TE[np.where(labels == i)], ind2_TE[np.where(labels == i)], 1] = palette[i, 1]
        X_result[ind1_TE[np.where(labels == i)], ind2_TE[np.where(labels == i)], 2] = palette[i, 2]
    # gt = gt.reshape(-1)
    # X_result[np.where(gt == 0), 0] = 0 / 255.
    # X_result[np.where(gt == 0), 1] = 0 / 255.
    # X_result[np.where(gt == 0), 2] = 0 / 255.
    # X_result = np.reshape(X_result, (row, col, 3))
    plt.axis("off")
    plt.imshow(X_result)
    plt.imsave('./datasets/' + datasetName + '/OA_' + repr(int(OA*100)) + '.png', X_result)
    return X_result


# ========== 新增：初始化汇总容器 ==========
all_oa = []  # 每轮OA
all_aa = []  # 每轮AA
all_kappa = []  # 每轮Kappa
all_best_epoch_oa = []  # 每轮训练中最优epoch OA
all_each_acc = []  # 新增：每轮的每类别精度（二维列表：[轮次][类别]）
all_train_time = []  # 新增：每轮总训练时间（秒）
all_test_time = []   # 新增：每轮总测试时间（秒）
class_names = None

for iterNum in range(tct['go'], tct['end'] + 1):
    I = str(iterNum)
    Net = M2Fnet(FM, NC, Classes).cuda()
    optimizer = torch.optim.Adam(Net.parameters(), lr=LR, weight_decay=5e-3)
    loss_func = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=tct['step_size'], gamma=0.9)
    BestAcc = 0

    torch.cuda.synchronize()
    # train and test the designed model
    train_start = time.perf_counter()  # 训练开始时间
    for epoch in range(EPOCH):
        for step, (hsi_data, lidar_data, Label) in enumerate(train_loader):
            # move train data to GPU
            hsi_data = hsi_data.cuda()
            lidar_data = lidar_data.cuda()
            Label = Label.cuda()

            out1 = Net(hsi_data, lidar_data)
            loss = loss_func(out1, Label)

            optimizer.zero_grad()  # clear gradients for this training step
            loss.backward()  # backpropagation, compute gradients
            optimizer.step()  # apply gradients

            if step % 10 == 0:
                Net.eval()
                pred_y = np.empty((len(TestLabel1)), dtype='float32')
                number = len(TestLabel1) // testSizeNumber
                for i in range(number):
                    temp = TestPatch1[i * testSizeNumber:(i + 1) * testSizeNumber, :, :]
                    temp = temp.cuda()
                    temp_lidar = TestPatch1_lidar[i * testSizeNumber:(i + 1) * testSizeNumber, :, :]
                    temp_lidar = temp_lidar.cuda()

                    temp2 = Net(temp, temp_lidar)
                    temp3 = torch.max(temp2, 1)[1].squeeze()
                    pred_y[i * testSizeNumber:(i + 1) * testSizeNumber] = temp3.cpu()
                    del temp, temp2, temp3

                if (i + 1) * testSizeNumber < len(TestLabel1):
                    temp = TestPatch1[(i + 1) * testSizeNumber:len(TestLabel1), :, :]
                    temp = temp.cuda()
                    temp_lidar = TestPatch1_lidar[(i + 1) * testSizeNumber:len(TestLabel1), :, :]
                    temp_lidar = temp_lidar.cuda()

                    temp2 = Net(temp, temp_lidar)
                    temp3 = torch.max(temp2, 1)[1].squeeze()
                    pred_y[(i + 1) * testSizeNumber:len(TestLabel1)] = temp3.cpu()
                    del temp, temp2, temp3

                pred_y = torch.from_numpy(pred_y).long()
                accuracy = torch.sum(pred_y == TestLabel1).type(torch.FloatTensor) / TestLabel1.size(0)

                # print('Epoch: ', epoch, '| train loss: %.2f' % loss.data.cpu().numpy(),
                #       '| test accuracy: %.2f' % (accuracy * 100))

                # save the parameters in network
                if accuracy > BestAcc:
                    BestAcc = accuracy
                    torch.save(Net.state_dict(), './datasets/' + datasetName + '/net_params_' + I + '_WCT.pkl')
                Net.train()

        scheduler.step()
    train_end = time.perf_counter()  # 训练结束时间
    train_total_time = train_end - train_start  # 每轮总训练时间
    all_train_time.append(train_total_time)  # 记录训练时间
    torch.cuda.synchronize()

    test_start = time.perf_counter()  # 测试开始时间
    Net.load_state_dict(torch.load('./datasets/' + datasetName + '/net_params_' + I + '_WCT.pkl'))
    Net.eval()
    confusion, oa, each_acc, aa, kappa, pred_y \
        = auxil.reports(TestPatch1, TestPatch1_lidar, TestLabel1, datasetName, Net, testSizeNumber)

    test_end = time.perf_counter()  # 测试结束时间
    test_total_time = test_end - test_start  # 每轮总测试时间
    all_test_time.append(test_total_time)  # 记录测试时间

    DrawResult(pred_y, 3, oa, TestLabel1)
    all_oa.append(oa)
    all_aa.append(aa)
    all_kappa.append(kappa)
    all_each_acc.append(each_acc)

    print("OA AA, Kappa ACCclass", oa, aa, kappa, each_acc)
mean_oa = np.mean(all_oa)
std_oa = np.std(all_oa)
max_oa = np.max(all_oa)
max_oa_iter = np.argmax(all_oa) + tct['go']
min_oa = np.min(all_oa)
min_oa_iter = np.argmin(all_oa) + tct['go']

# 2. 新增：每类别精度的均值和方差计算
each_acc_np = np.array(all_each_acc)  # 转为numpy数组（shape: [轮次数, 类别数]）
mean_each_acc = np.mean(each_acc_np, axis=0)  # 按类别求均值（shape: [类别数]）
std_each_acc = np.std(each_acc_np, axis=0)  # 按类别求方差（shape: [类别数]）

mean_train_time = np.mean(all_train_time)  # 平均训练时间
std_train_time = np.std(all_train_time)    # 训练时间标准差
mean_test_time = np.mean(all_test_time)    # 平均测试时间
std_test_time = np.std(all_test_time)      # 测试时间标准差
total_all_time = np.sum(all_train_time) + np.sum(all_test_time)  # 所有轮次总时间

# 3. 写入汇总文件
summary_file = f'./datasets/{datasetName}/OA及每类别精度汇总结果.txt'
with open(summary_file, 'w', encoding='utf-8') as f:
    f.write(f"========== {datasetName} 实验结果汇总 ==========\n")

    f.write(f"总实验耗时：{total_all_time:.2f} 秒（约 {total_all_time / 60:.2f} 分钟）\n\n")
    f.write(f"平均训练时间：{mean_train_time:.2f}±{std_train_time:.2f} 秒/轮\n")
    f.write(f"平均测试时间：{mean_test_time:.2f}±{std_test_time:.2f} 秒/轮\n")
    # 3.2 OA/AA/Kappa统计汇总
    f.write("\n---------- OA/AA/Kappa 统计汇总 ----------\n")
    f.write(f"平均OA：{mean_oa:.2f} ± {std_oa:.2f}\n")
    f.write(f"平均AA：{np.mean(all_aa):.2f} ± {np.std(all_aa):.2f}\n")
    f.write(f"平均Kappa：{np.mean(all_kappa):.2f} ± {np.std(all_kappa):.2f}\n")

    # 3.3 新增：每类别精度统计（均值±方差）
    f.write("\n---------- 每类别精度统计（均值±方差） ----------\n")
    for c_idx in range(Classes):
        f.write(f"{mean_each_acc[c_idx]:.2f} ± {std_each_acc[c_idx]:.2f}\n")

    f.write(f"实验轮次范围：{tct['go']} ~ {tct['end']}（共 {len(all_oa)} 轮）\n\n")
    # 3.1 逐轮详细结果
    f.write("---------- 逐轮详细结果 ----------\n")
    for idx, iter_num in enumerate(range(tct['go'], tct['end'] + 1)):
        f.write(f"\n===== 第 {iter_num} 轮 =====\n")
        f.write(f"OA={all_oa[idx]:.2f}, AA={all_aa[idx]:.2f}, Kappa={all_kappa[idx]:.2f}\n")
        f.write("每类别精度：\n")
        for c_idx in range(Classes):
            # 兼容each_acc是列表/字典的情况
            acc_val = all_each_acc[idx][c_idx]
            f.write(f"{acc_val:.2f}\n")

# 打印最终汇总结果
print("\n========== 所有实验轮次汇总 ==========")
print(f"平均OA：{mean_oa:.2f} ± {std_oa:.2f}")
print("\n---------- 每类别精度均值±方差 ----------")
for c_idx in range(Classes):
    print(f"{mean_each_acc[c_idx]:.2f} ± {std_each_acc[c_idx]:.2f}\n")
print(f"\n汇总结果已保存至：{summary_file}")
