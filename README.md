# 基于文本条件 Flow Matching 的 12 导联心电图生成

以 PTB-XL 诊断文本为条件，用 Flow Matching（FM）训练一维 Diffusion Transformer（DiT1D）生成 12 导联 10 s 心电图。实验在相同网络、条件和训练设置下与 DDPM 基线对比，用 71 类 one-hot 标签做条件对照，并用 SSSD-ECG 官方权重做已发表方法对比。

## 实验

| # | 实验              | 生成方法                  | 条件                        | 结果目录                    |
| - | ----------------- | ------------------------- | --------------------------- | --------------------------- |
| 1 | FM + PubMedBERT   | Flow Matching（Euler）    | 诊断文本（冻结 PubMedBERT） | `results/fm_pubmedbert`   |
| 2 | FM + one-hot      | Flow Matching（Euler）    | 71 类 SCP 标签              | `results/fm_onehot`       |
| 3 | DDPM + PubMedBERT | DDPM（T=1000，DDIM 采样） | 诊断文本                    | `results/ddpm_pubmedbert` |
| 4 | DDPM + one-hot    | DDPM（T=1000，DDIM 采样） | 71 类 SCP 标签              | `results/ddpm_onehot`     |
| 5 | SSSD-ECG          | 官方权重，DDPM T=200      | 71 类 SCP 标签              | `results/sssd_ecg`        |

实验 1–4 共用 DiT1D（12 层，隐藏维 384，6 头，adaLN-Zero，约 33 M 参数），均训练 10 万步，批大小 256，AdamW，学习率 2e-4（前 2000 步线性预热），条件丢弃概率 0.1（用于无分类器引导），EMA 0.9999，随机种子 0。评估用的一维 ResNet 分类器只在真实训练集上训练，预测 5 个诊断超类（NORM、MI、STTC、CD、HYP）。

数据划分沿用 PTB-XL 官方的 `strat_fold`：fold 1–8 训练（17441 条），fold 9 验证，fold 10 测试（2203 条）。

## 完整流程概览

| 步骤             | 脚本               | 输入                       | 输出                                     |
| ---------------- | ------------------ | -------------------------- | ---------------------------------------- |
| 0                | 手动下载           | —                         | `{ROOT}/data/ptb-xl/`、PubMedBERT 权重 |
| 1 数据预处理     | `prep_data.py`   | PTB-XL 原始数据            | `{ROOT}/data/processed/`               |
| 2 文本编码       | `embed_text.py`  | `texts.json`、PubMedBERT | `{ROOT}/emb/pubmedbert.npy`            |
| 3 训练评估分类器 | `classifier.py`  | 预处理数据                 | `{ROOT}/runs/clf_super_real/best.pt`   |
| 4 训练生成模型   | `train_gen.py`   | 预处理数据、文本嵌入       | `{ROOT}/runs/{name}/ema.pt`            |
| 5 生成并评估     | `sample_eval.py` | 生成模型、评估分类器       | `{ROOT}/runs/{name}/eval.json`         |
| 6 SSSD-ECG 对比  | `sssd_eval.py`   | SSSD-ECG 官方权重          | `{ROOT}/runs/sssd_ecg/eval.json`       |
| 7 画图           | `viz_gen.py` 等  | 生成模型、样本             | `{ROOT}/runs/` 下的 png                |

`{ROOT}` 是数据和输出的根目录，默认为仓库根目录，见第 0.1 步。所有脚本都在仓库根目录下运行。

## 环境

- Python 3.9，PyTorch 2.8，CUDA 12.8。实验在单张 NVIDIA A800（80 GB）上完成，所有脚本都需要 GPU。
- 安装依赖：

```bash
pip install -r requirements.txt
```

## 第 0 步：准备数据和路径

### 0.1 设置根目录

`ROOT` 默认是仓库根目录。如果要把数据和输出放到别处，设置环境变量 `ECGFM_ROOT`，例如：

```bash
export ECGFM_ROOT=/data/ecg_fm
```

其余路径都由 `ROOT` 派生：

```
{ROOT}/data/ptb-xl/       PTB-XL 原始数据（手动下载）
{ROOT}/data/processed/    预处理结果（第 1 步生成）
{ROOT}/emb/               文本嵌入（第 2 步生成）
{ROOT}/pretrained/        文本编码器权重（手动下载）
{ROOT}/runs/              模型权重、评估结果和图（第 3–7 步生成）
```

### 0.2 下载 PTB-XL

- 来源：PTB-XL v1.0.1，https://physionet.org/content/ptb-xl/1.0.1/
- 在页面底部下载 ZIP（约 1.7 GB），解压后把文件夹内容放到 `{ROOT}/data/ptb-xl/`。

只用到 100 Hz 的数据，`records500/` 可以删掉。放好后的目录应为：

```
{ROOT}/data/ptb-xl/
├── ptbxl_database.csv
├── scp_statements.csv
└── records100/
    ├── 00000/00001_lr.dat, 00001_lr.hea, ...
    ├── 01000/
    └── ...（共 21837 条记录）
```

### 0.3 下载 PubMedBERT（只有文本条件模型需要）

- 来源：https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
- 下载整个仓库（`config.json`、`pytorch_model.bin`、`vocab.txt`、`tokenizer_config.json`），放到 `{ROOT}/pretrained/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext/`。

```bash
huggingface-cli download microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext \
    --local-dir {ROOT}/pretrained/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
```

`embed_text.py` 只使用 PubMedBERT，路径由 `config.py` 的 `PRETRAINED` 派生，不需要改代码。

## 第 1 步：数据预处理

```bash
python prep_data.py
```

读取 100 Hz 记录，按导联用训练集均值和标准差做标准化，并把每条记录的 SCP 编码按“节律、诊断、形态”的顺序拼成英文诊断文本，例如 `sinus rhythm; inferior myocardial infarction; abnormal QRS.`。

输出到 `{ROOT}/data/processed/`：

| 文件           | 内容                                               |
| -------------- | -------------------------------------------------- |
| `X.npy`      | 标准化后的心电图，形状 (21837, 12, 1000)，约 1 GB  |
| `stats.npz`  | 各导联均值和标准差，用于还原成 mV                  |
| `Y71.npy`    | 71 类 SCP 多标签，one-hot 条件模型和 SSSD-ECG 使用 |
| `Ysuper.npy` | 5 个超类标签，评估分类器使用                       |
| `meta.csv`   | 每条记录的 fold、诊断文本、文本编号、年龄、性别    |
| `texts.json` | 去重后的诊断文本                                   |
| `codes.json` | 71 个 SCP 编码的顺序                               |

## 第 2 步：编码诊断文本

```bash
python embed_text.py --enc pubmedbert
```

用冻结的 PubMedBERT 对去重后的诊断文本取最后一层平均池化，输出 `{ROOT}/emb/pubmedbert.npy`（约 14 MB，每条文本 768 维）。只训练 one-hot 条件模型时可以跳过这一步。

## 第 3 步：训练评估分类器

```bash
python classifier.py --label super --mode real --name clf_super_real
```

在真实训练集上训练一维 ResNet，预测 5 个超类，共 40 个 epoch，按验证集 AUROC 保存最好的权重。单卡约 2 分钟。

输出到 `{ROOT}/runs/clf_super_real/`：

- `best.pt`：分类器权重（约 9 MB），第 5、6 步评估时使用
- `result.json`：测试集结果。本实验得到测试集 AUROC 0.914、F1 0.712，作为生成数据一致性的上限参考

## 第 4 步：训练生成模型

四个模型的训练命令如下，其余超参数都使用 `train_gen.py` 的默认值：

```bash
python train_gen.py --method fm   --cond pubmedbert --name fm_pubmedbert
python train_gen.py --method fm   --cond onehot     --name fm_onehot
python train_gen.py --method ddpm --cond pubmedbert --name ddpm_pubmedbert
python train_gen.py --method ddpm --cond onehot     --name ddpm_onehot
```

| 参数                       | 含义                                                           | 默认值     |
| -------------------------- | -------------------------------------------------------------- | ---------- |
| `--method`               | `fm` 或 `ddpm`                                             | `fm`     |
| `--cond`                 | `onehot`，或 `{ROOT}/emb/` 下的嵌入名（如 `pubmedbert`） | `onehot` |
| `--steps`                | 训练步数                                                       | 100000     |
| `--bs` / `--lr`        | 批大小 / 学习率                                                | 256 / 2e-4 |
| `--p_drop`               | 条件丢弃概率                                                   | 0.1        |
| `--hidden` / `--depth` | 隐藏维 / 层数                                                  | 384 / 12   |
| `--seed`                 | 随机种子                                                       | 0          |

每个模型在单张 A800 上约需 3–5 小时（日志记录为 2.9–5.1 小时，受服务器上其他任务影响）。四个模型互不依赖，可以用 `CUDA_VISIBLE_DEVICES` 分到不同 GPU 上同时训练。

输出到 `{ROOT}/runs/{name}/`：

| 文件          | 内容                                                                                               |
| ------------- | -------------------------------------------------------------------------------------------------- |
| `ema.pt`    | EMA 权重（约 131 MB），生成和评估都用它                                                            |
| `last.pt`   | 含优化器状态的完整检查点（约 525 MB），每 1 万步保存一次。训练中断后重新运行同一条命令会从这里续训 |
| `args.json` | 训练参数和参数量                                                                                   |
| `log.txt`   | 每 500 步的损失                                                                                    |

种子固定为 0，但 GPU 上的 bf16 训练不保证逐位可复现，重新训练得到的指标会和下面的结果接近，不会完全相同。

## 第 5 步：生成测试集心电图并评估

```bash
for r in fm_pubmedbert fm_onehot ddpm_pubmedbert ddpm_onehot; do
    python sample_eval.py --run $r --steps 1 2 4 8 16 50 200 --w 1.0 2.0
done
```

脚本读取 `{ROOT}/runs/{run}/ema.pt`，以测试集 2203 条记录各自的条件（诊断文本嵌入或 71 类标签）生成同样数量的心电图，再用第 3 步的分类器评估。每组 `--steps` 和 `--w` 的组合都单独评估一次。

| 参数          | 含义                                                  | 默认值                            |
| ------------- | ----------------------------------------------------- | --------------------------------- |
| `--run`     | `{ROOT}/runs/` 下的模型名                           | 必填                              |
| `--steps`   | 采样步数，可给多个                                    | 50                                |
| `--w`       | 无分类器引导强度，1.0 表示不加引导，可给多个          | 1.0                               |
| `--sampler` | 采样器。FM 可选 `euler`、`heun`，DDPM 为 `ddim` | FM 用 `euler`，DDPM 用 `ddim` |
| `--clf`     | 评估分类器名                                          | `clf_super_real`                |
| `--save`    | 另存生成样本为 `gen_{key}.npz`                      | 不保存                            |

评估指标：

- **一致性 AUROC / F1**：把生成的心电图输入评估分类器，用生成时的条件对应的真实超类标签计算 5 个超类的平均 AUROC 和 F1（阈值 0.5）。数值越高，说明生成结果越符合条件中的诊断。
- **FID**：在评估分类器 512 维特征上，计算生成集与真实测试集之间的 Fréchet 距离，越低越好。这个 FID 只适合本实验各模型之间比较，不能和图像领域的 FID 数值对比。
- **ms_per_sample**：批量生成时平均每条的耗时（毫秒）。

结果写入 `{ROOT}/runs/{run}/eval.json`，以 `default_s{步数}_w{引导强度}` 为键。已有的键会保留，所以可以分多次追加评估。单条结果的格式如下（`fm_onehot` 50 步、w=2.0）：

```json
"default_s50_w2.0": {
 "steps": 50,
 "w": 2.0,
 "sampler": null,
 "consist_auc": 0.9642,
 "consist_f1": 0.8185,
 "per_class_auc": [0.9822, 0.9721, 0.9621, 0.9566, 0.9481],
 "fid": 152.73,
 "ms_per_sample": 11.51,
 "real_auc": 0.9140
}
```

`per_class_auc` 的顺序为 NORM、MI、STTC、CD、HYP。`real_auc` 是评估分类器在真实测试集上的 AUROC。

## 第 6 步：SSSD-ECG 对比

1. 从原作者仓库 https://github.com/AI4HealthUOL/SSSD-ECG 的 README 中找到 SSSD-ECG 权重的下载链接，下载 `sssd_ecg_100000_model.pkl`（约 229 MB），放到 `{ROOT}/sssd_ckpt/`。
2. 运行：

```bash
python sssd_eval.py
```

权重放在其他位置时用 `--ckpt` 指定路径。

SSSD-ECG 的模型代码已包含在 `sssd/` 目录中，不需要另外安装。它按测试集的 71 类标签生成 8 个独立导联（I、V1–V6、aVF），脚本再由 I 和 aVF 推出 II、III、aVR、aVL，排成与本实验相同的 12 导联顺序，并用第 1 步的统计量标准化，最后用同一个分类器评估。

输出到 `{ROOT}/runs/sssd_ecg/`：`eval.json`（指标）和 `samples.npz`（生成样本，第 7 步画图使用）。未安装 pykeops 时 S4 层使用较慢的实现，生成全部测试集在单张 A800 上约需 2 小时。可以先用 `--n 100` 只生成 100 条检查流程。

## 第 7 步：画图（可选）

```bash
python viz_gen.py --run fm_pubmedbert --ckpt ema --steps 50 --w 2.0   # 4 条测试集样本的真实与生成 12 导联对比
python viz_sssd.py                                                    # SSSD-ECG 的同类对比图，需先完成第 6 步
python report_fig.py                                                  # 真实、FM、DDPM、SSSD-ECG 四列的 II 和 V1 导联对比
```

输出分别为 `{ROOT}/runs/{run}/viz_{ckpt}_s{steps}_w{w}.png`、`{ROOT}/runs/sssd_ecg/viz_s200_w1.0.png` 和 `{ROOT}/runs/report_waveforms.png`。`report_fig.py` 需要 `fm_pubmedbert`、`ddpm_pubmedbert` 和 SSSD-ECG 的样本都已生成。

## 实验结果

以下结果都在测试集 fold 10（2203 条）上得到，可以在 `results/*/eval.json` 和 `results/*/result.json` 中查到原始数值。

### 主要结果：50 步与 200 步采样

| 模型       | 条件       | w   | 步数 | 一致性 AUROC | 一致性 F1 | FID   | 每条耗时（ms） |
| ---------- | ---------- | --- | ---- | ------------ | --------- | ----- | -------------- |
| 真实测试集 | —         | —  | —   | 0.914        | 0.712     | —    | —             |
| SSSD-ECG   | 71 类标签  | 1.0 | 200  | 0.883        | 0.573     | 305.6 | 2985           |
| DDPM       | one-hot    | 1.0 | 50   | 0.831        | 0.567     | 145.6 | 4.5            |
| DDPM       | PubMedBERT | 1.0 | 50   | 0.822        | 0.552     | 206.0 | 6.8            |
| FM         | one-hot    | 1.0 | 50   | 0.884        | 0.627     | 167.3 | 5.9            |
| FM         | PubMedBERT | 1.0 | 50   | 0.887        | 0.636     | 164.8 | 6.9            |
| DDPM       | one-hot    | 2.0 | 50   | 0.930        | 0.728     | 175.6 | 15.0           |
| DDPM       | PubMedBERT | 2.0 | 50   | 0.914        | 0.691     | 225.5 | 12.5           |
| FM         | one-hot    | 2.0 | 50   | 0.964        | 0.819     | 152.7 | 11.5           |
| FM         | PubMedBERT | 2.0 | 50   | 0.959        | 0.807     | 145.6 | 14.8           |
| DDPM       | one-hot    | 1.0 | 200  | 0.840        | 0.595     | 102.1 | 42.8           |
| DDPM       | PubMedBERT | 1.0 | 200  | 0.829        | 0.579     | 126.0 | 37.8           |
| FM         | one-hot    | 1.0 | 200  | 0.893        | 0.669     | 105.0 | 31.9           |
| FM         | PubMedBERT | 1.0 | 200  | 0.892        | 0.659     | 108.6 | 26.7           |
| DDPM       | one-hot    | 2.0 | 200  | 0.936        | 0.766     | 117.5 | 86.6           |
| DDPM       | PubMedBERT | 2.0 | 200  | 0.923        | 0.731     | 138.6 | 76.9           |
| FM         | one-hot    | 2.0 | 200  | 0.967        | 0.840     | 125.8 | 83.2           |
| FM         | PubMedBERT | 2.0 | 200  | 0.961        | 0.815     | 120.2 | 55.1           |

“真实测试集”一行是评估分类器在真实测试数据上的结果。w=2.0 时多数生成模型的一致性高于这一行，原因是引导让生成结果比真实数据更典型、更容易被分类器识别，不代表生成数据比真实数据更好。耗时受服务器负载影响，只作量级参考。

### 不同采样步数（一致性 AUROC / FID）

w=1.0：

| 模型              | 1 步         | 2 步         | 4 步         | 8 步        | 16 步       | 50 步       | 200 步      |
| ----------------- | ------------ | ------------ | ------------ | ----------- | ----------- | ----------- | ----------- |
| FM + PubMedBERT   | 0.563 / 8541 | 0.545 / 7877 | 0.659 / 3081 | 0.771 / 899 | 0.848 / 386 | 0.887 / 165 | 0.892 / 109 |
| FM + one-hot      | 0.545 / 8968 | 0.546 / 7230 | 0.690 / 2667 | 0.778 / 917 | 0.849 / 390 | 0.884 / 167 | 0.893 / 105 |
| DDPM + PubMedBERT | 0.510 / 1790 | 0.503 / 1793 | 0.510 / 901  | 0.724 / 790 | 0.794 / 454 | 0.822 / 206 | 0.829 / 126 |
| DDPM + one-hot    | 0.498 / 1789 | 0.496 / 1778 | 0.528 / 891  | 0.747 / 470 | 0.821 / 246 | 0.831 / 146 | 0.840 / 102 |

w=2.0：

| 模型              | 1 步         | 2 步         | 4 步         | 8 步        | 16 步       | 50 步       | 200 步      |
| ----------------- | ------------ | ------------ | ------------ | ----------- | ----------- | ----------- | ----------- |
| FM + PubMedBERT   | 0.555 / 7427 | 0.574 / 7371 | 0.749 / 2692 | 0.879 / 679 | 0.939 / 277 | 0.959 / 146 | 0.961 / 120 |
| FM + one-hot      | 0.570 / 8241 | 0.571 / 7049 | 0.776 / 2357 | 0.880 / 705 | 0.940 / 309 | 0.964 / 153 | 0.967 / 126 |
| DDPM + PubMedBERT | 0.472 / 2568 | 0.455 / 2576 | 0.501 / 1250 | 0.735 / 809 | 0.858 / 523 | 0.914 / 226 | 0.923 / 139 |
| DDPM + one-hot    | 0.479 / 2486 | 0.479 / 2466 | 0.520 / 1301 | 0.723 / 661 | 0.891 / 285 | 0.930 / 176 | 0.936 / 117 |

### 各超类一致性 AUROC（50 步，w=2.0；SSSD-ECG 为 200 步，w=1.0）

| 模型              | NORM  | MI    | STTC  | CD    | HYP   |
| ----------------- | ----- | ----- | ----- | ----- | ----- |
| 真实测试集        | 0.935 | 0.913 | 0.925 | 0.906 | 0.891 |
| SSSD-ECG          | 0.935 | 0.919 | 0.890 | 0.857 | 0.815 |
| DDPM + PubMedBERT | 0.961 | 0.914 | 0.921 | 0.891 | 0.884 |
| DDPM + one-hot    | 0.977 | 0.935 | 0.936 | 0.915 | 0.889 |
| FM + PubMedBERT   | 0.979 | 0.968 | 0.962 | 0.947 | 0.937 |
| FM + one-hot      | 0.982 | 0.972 | 0.962 | 0.957 | 0.948 |

### 结论

- 网络、条件和训练设置都相同时，FM 在 16 步及以上的各组设置中，一致性 AUROC 都高于 DDPM。FM 用 50 步的一致性（w=2.0 时 0.959–0.964）已高于 DDPM 用 200 步（0.923–0.936）。
- 只用 1–2 步时两种方法都生成不出有效的心电图，一致性 AUROC 只有 0.46–0.57，接近随机水平。
- 步数从 50 增加到 200，一致性 AUROC 只提高 0.002–0.010，FID 在 w=1.0 时降到 102–126。
- 引导强度 w 从 1.0 提高到 2.0，一致性 AUROC 提高约 0.07–0.10，FID 在 200 步时升高约 12–21，即用一部分分布匹配程度换取更强的条件一致性。
- PubMedBERT 文本条件与 71 类 one-hot 条件的结果接近，FM 在 50 步和 200 步时两者的一致性 AUROC 相差不超过 0.006。
- 同为 200 步时，四个模型的 FID 都低于 SSSD-ECG。w=1.0 时 FM 的一致性也高于 SSSD-ECG，DDPM 则低于 SSSD-ECG。

### 生成样本示例

同一诊断条件下真实心电图（黑）与 FM 生成心电图（红）的 12 导联对比（FM + PubMedBERT，50 步，w=2.0）：

![FM 生成样本示例](results/fm_pubmedbert/viz_ema_s50_w2.0.png)

真实、FM（50 步）、DDPM（50 步）与 SSSD-ECG（200 步）在四种诊断条件下的导联 II 和 V1 对比：

![四种方法波形对比](results/report_waveforms.png)

## 目录结构

```
config.py          路径（ROOT，可用环境变量 ECGFM_ROOT 覆盖）与数据划分
prep_data.py       第 1 步：PTB-XL 预处理
embed_text.py      第 2 步：用冻结文本编码器编码诊断文本
classifier.py      第 3 步：评估分类器（一维 ResNet）的定义与训练
models.py          DiT1D 网络
generative.py      FM 与 DDPM/DDIM 的训练损失、采样器和无分类器引导
train_gen.py       第 4 步：训练生成模型
sample_eval.py     第 5 步：生成测试集样本并计算一致性 AUROC/F1、FID、耗时
sssd_eval.py       第 6 步：用 SSSD-ECG 官方权重生成并用同一分类器评估
viz_gen.py         第 7 步：真实与生成心电图对比图
viz_sssd.py        第 7 步：SSSD-ECG 对比图
report_fig.py      第 7 步：四种方法的波形对比图
requirements.txt   依赖
LICENSE            本仓库的开源许可证
sssd/              SSSD-ECG 官方代码（MIT 许可，见 sssd/LICENCE）
logs/              训练与评估的终端日志
results/           各实验的参数（args.json）、训练损失（log.txt）、指标（eval.json）和图，不含权重
```

## 说明

- 模型权重、预处理数据和文本嵌入较大，没有包含在仓库中，需要按上面的步骤重新生成。
- `results/` 是实验服务器上 `{ROOT}/runs/` 的副本，只保留了小文件，可以直接查看本 README 中所有结果的原始数值。
- 只想复现 one-hot 条件的实验时，可以跳过第 0.3 步和第 2 步。

## 许可与致谢

- 本仓库代码以 `LICENSE` 中的许可证开源。
- `sssd/` 目录为 [AI4HealthUOL/SSSD-ECG](https://github.com/AI4HealthUOL/SSSD-ECG) 的官方代码，遵循其 MIT 许可（见 `sssd/LICENCE`），版权归原作者所有。
- 实验使用 PTB-XL 数据集（PhysioNet）和 PubMedBERT（Microsoft），其使用条款见各自发布页面。
