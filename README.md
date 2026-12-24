# 基于文本条件 Flow Matching 的 12 导联心电图生成

以 PTB-XL 诊断文本为条件，用 Flow Matching（FM）训练一维 Diffusion Transformer（DiT1D）生成 12 导联 10 s 心电图。实验在相同网络、条件和训练设置下与 DDPM 基线对比，用 71 维 SCP 多标签向量做条件对照（沿用实验名 one-hot，每条记录可有多项为 1），并用 SSSD-ECG 官方权重做已发表方法对比。

**主要结果**　以诊断文本为条件、引导强度 w = 2.0 时，FM 采样 16 步的 AUROC 为 0.938，高于 DDPM 采样 50 步的 0.915。两者都采样 50 步时，FM 的 FRD 为 2.074，DDPM 为 7.450。每组使用相同的 2,203 条测试条件。

[结果与图表](#实验结果) · [复现步骤](#完整流程概览) · [评估代码](frd.py) · [补充指标](#补充指标)

## 实验

| # | 实验 | 生成方法 | 条件 | 结果目录 |
|---|------|----------|------|----------|
| 1 | FM + PubMedBERT | Flow Matching（Euler） | 诊断文本（冻结 PubMedBERT） | `results/fm_pubmedbert` |
| 2 | FM + one-hot | Flow Matching（Euler） | 71 类 SCP 标签 | `results/fm_onehot` |
| 3 | DDPM + PubMedBERT | DDPM（T=1000，DDIM 采样） | 诊断文本 | `results/ddpm_pubmedbert` |
| 4 | DDPM + one-hot | DDPM（T=1000，DDIM 采样） | 71 类 SCP 标签 | `results/ddpm_onehot` |
| 5 | SSSD-ECG | 官方权重，DDPM T=200 | 71 类 SCP 标签 | `results/sssd_ecg` |

实验 1–4 共用 DiT1D（12 层，隐藏维 384，6 头，adaLN-Zero，文本条件 33.04 M、标签条件 32.77 M 参数），均训练 10 万步，批大小 256，AdamW，学习率 2e-4（前 2000 步线性预热），条件丢弃概率 0.1（用于无分类器引导），EMA 0.9999，随机种子 0。评估用的一维 ResNet 分类器只在真实训练集上训练，预测 5 个诊断超类（NORM、MI、STTC、CD、HYP）。

数据划分沿用 PTB-XL 官方的 `strat_fold`：fold 1–8 训练（17441 条），fold 9 验证，fold 10 测试（2203 条）。

## 实验结果

### 50 步和 200 步的主实验

每种配置下，AUROC、F1 和 FRD 取自同一批生成波形。不同配置都使用 fold 10 的相同测试记录及顺序。w = 1.0 表示无引导，w = 2.0 表示开启无分类器引导。SSSD-ECG 只参与 200 步、无引导的对照。

| 模型 | 条件 | 步数 | w | AUROC ↑ | F1 ↑ | FRD ↓ | ms/条 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 真实测试集 | — | — | — | 0.914 | 0.712 | — | — |
| DDPM | one-hot | 50 | 1.0 | 0.835 | 0.567 | 4.114 | 4.5 |
| DDPM | PubMedBERT | 50 | 1.0 | 0.826 | 0.548 | 6.056 | 6.8 |
| FM | one-hot | 50 | 1.0 | 0.881 | 0.625 | 3.881 | 5.9 |
| FM | PubMedBERT | 50 | 1.0 | 0.883 | 0.636 | 3.866 | 6.9 |
| DDPM | one-hot | 50 | 2.0 | 0.927 | 0.729 | 6.301 | 15.0 |
| DDPM | PubMedBERT | 50 | 2.0 | 0.915 | 0.706 | 7.450 | 12.5 |
| FM | one-hot | 50 | 2.0 | 0.965 | 0.809 | 2.182 | 11.5 |
| FM | PubMedBERT | 50 | 2.0 | 0.959 | 0.802 | 2.074 | 14.8 |
| DDPM | one-hot | 200 | 1.0 | 0.840 | 0.595 | 2.137 | 42.8 |
| DDPM | PubMedBERT | 200 | 1.0 | 0.829 | 0.579 | 3.235 | 37.8 |
| FM | one-hot | 200 | 1.0 | 0.893 | 0.669 | 1.850 | 31.9 |
| FM | PubMedBERT | 200 | 1.0 | 0.892 | 0.659 | 2.018 | 26.7 |
| DDPM | one-hot | 200 | 2.0 | 0.935 | 0.757 | 4.588 | 86.6 |
| DDPM | PubMedBERT | 200 | 2.0 | 0.925 | 0.730 | 4.367 | 76.9 |
| FM | one-hot | 200 | 2.0 | 0.970 | 0.837 | 1.373 | 83.2 |
| FM | PubMedBERT | 200 | 2.0 | 0.964 | 0.829 | 1.274 | 55.1 |
| SSSD-ECG | one-hot | 200 | 1.0 | 0.883 | 0.573 | 6.630 | 2985.1 |

- **引导强度**　在 50 步的文本条件下，w 从 1.0 提高到 2.0，FM 的 AUROC 从 0.883 升到 0.959，FRD 从 3.866 降到 2.074。DDPM 的 AUROC 也提高了，FRD 却从 6.056 升到 7.450。
- **条件形式**　16、50、200 步下，FM 的两种条件对应的 AUROC 相差最多 0.006。文本由同一批 SCP 标签拼接而成，这项对照只检验了标签信息的两种表示方式。
- **外部基线**　标签条件、无引导时，FM 50 步和 SSSD-ECG 200 步的 AUROC 分别为 0.881 和 0.883。两者均用 200 步时，FM 的 AUROC 为 0.893，FRD 为 1.850。网络、采样器和训练设置均有差异。SSSD-ECG 的计时还受到未安装 pykeops 的影响。
- **指标解读**　引导会使样本更容易被分类器识别。超过真实测试集的 AUROC 不能证明波形更真实。真实验证集与测试集之间的 FRD 为 0.465，仅作同一特征空间内的参考。

### 采样步数与诊断一致性 AUROC

| 方法与条件 | w | 1 步 | 2 步 | 4 步 | 8 步 | 16 步 | 50 步 | 200 步 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FM + PubMedBERT | 1.0 | 0.563 | 0.555 | 0.660 | 0.777 | 0.838 | 0.883 | 0.892 |
| FM + one-hot | 1.0 | 0.545 | 0.555 | 0.680 | 0.777 | 0.839 | 0.881 | 0.893 |
| DDPM + one-hot | 1.0 | 0.498 | 0.499 | 0.529 | 0.748 | 0.820 | 0.835 | 0.840 |
| DDPM + PubMedBERT | 1.0 | 0.510 | 0.511 | 0.501 | 0.729 | 0.800 | 0.826 | 0.829 |
| FM + PubMedBERT | 2.0 | 0.565 | 0.580 | 0.741 | 0.874 | 0.938 | 0.959 | 0.964 |
| FM + one-hot | 2.0 | 0.569 | 0.565 | 0.764 | 0.880 | 0.939 | 0.965 | 0.970 |
| DDPM + one-hot | 2.0 | 0.483 | 0.484 | 0.517 | 0.717 | 0.894 | 0.927 | 0.935 |
| DDPM + PubMedBERT | 2.0 | 0.481 | 0.481 | 0.523 | 0.744 | 0.864 | 0.915 | 0.925 |

![采样步数对诊断一致性 AUROC 和 FRD 的影响](results/report_steps.png)

### 五个诊断超类的 AUROC

| 方法 | NORM | MI | STTC | CD | HYP |
| --- | --- | --- | --- | --- | --- |
| SSSD-ECG（200 步） | 0.935 | 0.919 | 0.890 | 0.857 | 0.815 |
| DDPM + one-hot（50 步，w=1.0） | 0.888 | 0.826 | 0.848 | 0.825 | 0.791 |
| FM + one-hot（50 步，w=1.0） | 0.918 | 0.889 | 0.882 | 0.874 | 0.842 |
| FM + one-hot（50 步，w=2.0） | 0.985 | 0.973 | 0.962 | 0.956 | 0.946 |
| DDPM + one-hot（200 步，w = 1.0） | 0.889 | 0.834 | 0.846 | 0.817 | 0.813 |
| FM + one-hot（200 步，w = 1.0） | 0.925 | 0.897 | 0.882 | 0.880 | 0.883 |

### 测试集波形示例

每一行对应同一诊断条件，依次比较真实记录、FM、DDPM 和 SSSD-ECG 的 II、V1 导联。FM 和 DDPM 使用文本条件且 w = 1.0，SSSD-ECG 始终使用 200 步。这四个例子用于展示波形形态，定量分析覆盖完整测试集。

**FM 和 DDPM 采样 50 步**

![50 步波形对照](results/report_waveforms_s50_w1.0.png)

**FM 和 DDPM 采样 200 步**

![200 步波形对照](results/report_waveforms_s200_w1.0.png)

### 结果文件与精度

| 文件 | 内容与来源 |
| --- | --- |
| [FM 文本](results/fm_pubmedbert/eval.json)、[FM 标签](results/fm_onehot/eval.json)、[DDPM 文本](results/ddpm_pubmedbert/eval.json)、[DDPM 标签](results/ddpm_onehot/eval.json) | 每个模型 7 种步数 × 2 种引导强度。56 组 AUROC 和 FRD 保留汇报第 14 页图表工作簿中的精度。 |
| [SSSD-ECG](results/sssd_ecg/eval.json)、[真实分类器](results/clf_super_real/result.json) | 外部基线与真实测试集参照。SSSD-ECG 的 FRD 取自池化对照表。 |
| [波形指标](results/extra_metrics.json)、[mV 指标](results/paper_metrics.json)、[池化对照](results/pooling.csv) | 实验服务器保存的汇总结果，见附录 A1–A5。 |

报告表 2 提供 16 组 F1 和采样耗时，表 4、表 5 提供外部基线及分超类结果。上述字段保留报告展示的精度。1、2、4、8、16 步的汇总只列 AUROC 和 FRD。未列出的字段未在对应表格中报告。计时沿用原始采样实验，受硬件和任务负载影响。

本次整理沿用已完成的实验结果。旧版连续采样的终端日志保留在 `logs/`，旧版的 `results/report_waveforms.png` 为 50 步、w = 2.0 示例。当前结果以本节链接的文件为准。

## 完整流程概览

以下命令在 Linux 的 Bash 中从仓库根目录执行。只查看实验结果时，直接打开 [results](results/) 即可。复现时用新的工作目录保存输出。数据、模型权重和逐条波形文件均由下列流程准备。仅复现标签条件时可省略文本编码器和相应训练命令。

| 步骤 | 脚本 | 输入 | 输出 |
|------|------|------|------|
| 0 | 手动下载 | — | `{ROOT}/data/ptb-xl/`、PubMedBERT 权重 |
| 1 数据预处理 | `prep_data.py` | PTB-XL 原始数据 | `{ROOT}/data/processed/` |
| 2 文本编码 | `embed_text.py` | `texts.json`、PubMedBERT | `{ROOT}/emb/pubmedbert.npy` |
| 3 训练评估分类器 | `classifier.py` | 预处理数据 | `{ROOT}/runs/clf_super_real/best.pt` |
| 4 训练生成模型 | `train_gen.py` | 预处理数据、文本嵌入 | `{ROOT}/runs/{name}/ema.pt` |
| 5 生成并评估 | `sample_eval.py` | 生成模型、评估分类器 | `{ROOT}/runs/{name}/eval.json` |
| 6 SSSD-ECG 对比 | `sssd_eval.py` | SSSD-ECG 官方权重 | `{ROOT}/runs/sssd_ecg/eval.json` |
| 7 画图 | `viz_gen.py` 等 | 生成模型、样本 | `{ROOT}/runs/` 下的 png |

`{ROOT}` 是数据和输出的根目录，默认为仓库根目录，见第 0.1 步。所有脚本都在仓库根目录下运行。

## 环境

- Python 3.9，PyTorch 2.8，CUDA 12.8。实验在单张 NVIDIA A800（80 GB）上完成，训练、采样与模型评估需要支持 bf16 的 CUDA GPU。数据预处理可在 CPU 上执行。
- 安装依赖：

```bash
python -m pip install -r requirements.txt
export USE_TF=0
```

## 第 0 步：准备数据和路径

### 0.1 设置根目录

`ROOT` 默认是仓库根目录。如果要把数据和输出放到别处，设置环境变量 `ECGFM_ROOT`，例如：

```bash
export ECGFM_ROOT="$PWD"   # 如需外部目录，改成该目录的绝对路径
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
    --local-dir "${ECGFM_ROOT:-$PWD}/pretrained/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
```

`embed_text.py` 只使用 PubMedBERT，路径由 `config.py` 的 `PRETRAINED` 派生，不需要改代码。

## 第 1 步：数据预处理

```bash
python prep_data.py
```

读取 100 Hz 记录，按导联用训练集均值和标准差做标准化，并把每条记录的 SCP 编码按“节律、诊断、形态”的顺序拼成英文诊断文本，例如 `sinus rhythm; inferior myocardial infarction; abnormal QRS.`。

输出到 `{ROOT}/data/processed/`：

| 文件 | 内容 |
|------|------|
| `X.npy` | 标准化后的心电图，形状 (21837, 12, 1000)，约 1 GB |
| `stats.npz` | 各导联均值和标准差，用于还原成 mV |
| `Y71.npy` | 71 类 SCP 多标签，one-hot 条件模型和 SSSD-ECG 使用 |
| `Ysuper.npy` | 5 个超类标签，评估分类器使用 |
| `meta.csv` | 每条记录的 fold、诊断文本、文本编号、年龄、性别 |
| `texts.json` | 去重后的诊断文本 |
| `codes.json` | 71 个 SCP 编码的顺序 |

## 第 2 步：编码诊断文本

```bash
python embed_text.py --enc pubmedbert
```

用冻结的 PubMedBERT 对去重后的诊断文本取最后一层平均池化，输出 `{ROOT}/emb/pubmedbert.npy`（约 14 MB，每条文本 768 维）。只训练 one-hot 条件模型时可以跳过这一步。

## 第 3 步：训练评估分类器

```bash
python classifier.py --label super --name clf_super_real
```

在真实训练集上训练一维 ResNet，预测 5 个超类，共 40 个 epoch，按验证集 AUROC 保存最好的权重。单卡约 2 分钟。

输出到 `{ROOT}/runs/clf_super_real/`：

- `best.pt`：分类器权重（约 9 MB），第 5、6 步评估时使用
- `result.json`：测试集结果。本实验得到测试集 AUROC 0.914、F1 0.712，供比较诊断一致性时参考

## 第 4 步：训练生成模型

四个模型的训练命令如下，其余超参数都使用 `train_gen.py` 的默认值：

```bash
python train_gen.py --method fm   --cond pubmedbert --name fm_pubmedbert
python train_gen.py --method fm   --cond onehot     --name fm_onehot
python train_gen.py --method ddpm --cond pubmedbert --name ddpm_pubmedbert
python train_gen.py --method ddpm --cond onehot     --name ddpm_onehot
```

| 参数 | 含义 | 默认值 |
|------|------|------|
| `--method` | `fm` 或 `ddpm` | `fm` |
| `--cond` | `onehot`，或 `{ROOT}/emb/` 下的嵌入名（如 `pubmedbert`） | `onehot` |
| `--steps` | 训练步数 | 100000 |
| `--bs` / `--lr` | 批大小 / 学习率 | 256 / 2e-4 |
| `--p_drop` | 条件丢弃概率 | 0.1 |
| `--hidden` / `--depth` | 隐藏维 / 层数 | 384 / 12 |
| `--seed` | 随机种子 | 0 |

每个模型在单张 A800 上约需 3–5 小时（日志记录为 2.9–5.1 小时，受服务器上其他任务影响）。四个模型互不依赖，可以用 `CUDA_VISIBLE_DEVICES` 分到不同 GPU 上同时训练。

输出到 `{ROOT}/runs/{name}/`：

| 文件 | 内容 |
|------|------|
| `ema.pt` | EMA 权重（约 131 MB），生成和评估都用它 |
| `last.pt` | 含优化器状态的完整检查点（约 525 MB），每 1 万步保存一次。训练中断后重新运行同一条命令会从这里续训 |
| `args.json` | 训练参数和参数量 |
| `log.txt` | 每 500 步的损失 |

训练种子固定为 0。GPU 和数值精度差异可能使重新训练的结果略有不同。

## 第 5 步：同批波形评估

每个模型的每个步数、引导强度组合在采样前单独执行 `torch.manual_seed(0)`。FM 用 Euler 积分，DDPM 用确定性 DDIM。每个配置按测试集顺序、以 1,000 条为一批进行生成。报告的 50 和 200 步评估读取已存档的 float16 波形，加载时转回 float32。其余步数使用相同 EMA 权重和独立种子生成。

```bash
for run in fm_pubmedbert fm_onehot ddpm_pubmedbert ddpm_onehot; do
    python sample_eval.py --run "$run" --steps 1 2 4 8 16 --w 1.0 2.0
    python sample_eval.py --run "$run" --steps 50 200 --w 1.0 2.0 --save --ablation
done
```

`--save` 将样本和测试行索引写入 `runs/<run>/gen/s<steps>_w<w>.npz`。若已有这批文件，用以下命令直接按索引核验并评估，可跳过生成模型训练和文本编码。仍需预处理数据和训练好的评估分类器。

```bash
python sample_eval.py --run fm_pubmedbert --steps 50 200 --w 1.0 2.0 --reuse --ablation
```

评估写入 `runs/<run>/eval.json`。本地运行可得到各组的完整评估字段。只有在实际生成时才能测量采样耗时。

- **AUROC 和 F1** 使用真实心电图训练的 ResNet1D 对每条波形分类，分别计算 5 个超类的指标后取宏平均。F1 的预测阈值为 0.5。分类头仍然使用原来的 512 维输入。
- **FRD** 从同一个 ResNet1D 的末层卷积输出沿时间轴做全局平均池化，得到 256 维特征。对生成集与真实测试集的特征分别估计均值和协方差，计算 Fréchet 距离，越小越好。绝对值依赖特征提取器。
- **池化对照** 加入 `--ablation` 会额外输出最大池化（256 维）和均值、最大值拼接（512 维）的距离。

## 第 6 步：SSSD-ECG 对比

1. 从原作者仓库 https://github.com/AI4HealthUOL/SSSD-ECG 的 README 中找到 SSSD-ECG 权重的下载链接，下载 `sssd_ecg_100000_model.pkl`（约 229 MB），放到 `{ROOT}/sssd_ckpt/`。
2. 运行：

```bash
python sssd_eval.py --ablation
```

权重放在其他位置时用 `--ckpt` 指定路径。

SSSD-ECG 的模型代码已包含在 `sssd/` 目录中，不需要另外安装。它按测试集的 71 类标签生成 8 个独立导联（I、V1–V6、aVF），脚本再由 I 和 aVF 推出 II、III、aVR、aVL，排成与本实验相同的 12 导联顺序，并用第 1 步的统计量标准化，最后用同一个分类器评估。

输出到 `{ROOT}/runs/sssd_ecg/`：`eval.json`（指标）和 `samples.npz`（生成样本，第 7 步画图使用）。未安装 pykeops 时 S4 层使用较慢的实现，生成全部测试集在单张 A800 上约需 2 小时。可以先用 `--n 100` 只生成 100 条检查流程。

已有全测试集的 `runs/sssd_ecg/samples.npz` 时可运行 `python sssd_eval.py --reuse --ablation`。子集和随机权重的测试输出使用独立目录。

## 第 7 步：论文波形图

```bash
python report_fig.py --steps 50 200 --w 1.0
```

脚本从 fold 10 中为每个指定的诊断文本选出第一条匹配记录，用两组文本模型的 EMA 权重分别生成四个示例，并按测试索引提取 SSSD-ECG 波形。输出为 `runs/report_waveforms_s50_w1.0.png` 和 `runs/report_waveforms_s200_w1.0.png`。示例按四条一批生成，与定量评估的分批不同。

## 补充指标

完成第 5 步的 `--save` 和第 6 步的完整采样后可执行下列命令。使用单独的输出目录进行新实验，两个脚本均会跳过已有结果中的同名配置。

```bash
python extra_metrics.py
python paper_metrics.py
```

| 汇报附录 | 计算方式 | 例子 |
| --- | --- | --- |
| A1–A3 | 按导联标准化，DTW 使用 100 点窗口，累积绝对误差除以序列长度后平均 | 文本 FM 在 50 步、w = 1.0 时为 0.328 |
| A4 | 还原到 mV，使用无窗口的累积绝对误差，按记录与导联平均 | 同一配置为 68.51，200 步、w = 2.0 为 72.75 |
| A5 | 同批比较平均池化、最大池化及拼接特征，最后一列保留旧实验的 FID | 文本 FM 在 200 步、w = 2.0 时 FRD 为 1.274 |

两种 DTW 的量纲和归一化方式不同。Wasserstein、MMD、频谱相似度的具体定义见对应 JSON 的 `_config` 和同名脚本。A4 的实现用于比较计算方式，跨论文数值还受数据划分和预处理影响。池化对照 CSV 与正文图表来自不同导出记录，末位精度可能有微小差别，FRD 按报告保留三位小数时一致。

## 许可与致谢

- 本仓库代码以 `LICENSE` 中的许可证开源。
- `sssd/` 目录为 [AI4HealthUOL/SSSD-ECG](https://github.com/AI4HealthUOL/SSSD-ECG) 的官方代码，遵循其 MIT 许可（见 `sssd/LICENCE`），版权归原作者所有。
- 实验使用 PTB-XL 数据集（PhysioNet）和 PubMedBERT（Microsoft），其使用条款见各自发布页面。
