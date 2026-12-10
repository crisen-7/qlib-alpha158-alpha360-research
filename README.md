# Alpha158 与 Alpha360 模型预测因子的单因子检验

在沪深全 A 与历史最小总市值 10% 股票池，对比两套 Qlib 特征和八种机器学习模型的样本外截面预测表现。原报告完成于 2026 年 10 月 29 日。

[阅读原报告 PDF](reports/alpha158-alpha360-factor-research-2026-10-29.pdf) · [查看主比较结果](results/published_summary_2_10d.csv) · [查看四组标签窗口的结果](results/published_metrics_by_window.csv)

## 实验设计

| 项目 | 口径 |
| --- | --- |
| 样本外信号期 | 2021–2026 年，行情快照截至 2026 年 10 月 27 日。四窗口主比较按最长窗口截取共同成熟期。 |
| 股票池 | 沪深 A 股历史合格池，以及信号日按总市值选出的最小 10% 子池。 |
| 特征集 | Alpha158 与 Alpha360 分别训练。时序模型分别读取 20 日 Alpha158 与 60 日 Alpha360。 |
| 模型 | LightGBM、XGBoost、MLP、残差 MLP、GRU、TCN、小型 Transformer、LSTM。 |
| 滚动与集成 | 5 年训练、1 年验证、下一年预测。剔除跨边界标签，按折拟合输入统计量。每个实验取三个随机种子的原始分数均值。 |
| 标签 | 主标签为未来第 2–10 个交易日的日收益算术均值。训练采用池内逐日秩高斯化，检验读取原始未来收益。 |

## 原报告结果

以下为各自股票池在主标签下平均 Rank IC 排名第一的组合。

| 股票池 | 特征与模型 | 平均 Rank IC | 高低十分组标签差 |
| --- | --- | ---: | ---: |
| 沪深全 A | Alpha360 + GRU | 0.0897 | 20.46 bp/日 |
| 历史最小总市值 10% | Alpha158 + Transformer | 0.0660 | 10.29 bp/日 |

高低组差为未来日均收益标签的截面差。Rank IC、分组差和报告中的研究累计曲线用于衡量该历史样本的预测关联。原报告记载了停牌与退市回收覆盖、复权因子快照以及多重比较的限制。

### 八个模型的特征集对照

![两套 Qlib 特征在全 A 和最小市值 10% 池的八模型 Rank IC 对照](figures/model_rank_ic_comparison.png)

每行连接同一模型在 Alpha158 和 Alpha360 下的结果，两个股票池使用相同横轴。若按高低组差排序，全 A 最高为 Alpha158 + LSTM（20.70 bp/日），最小市值 10% 池最高为 Alpha158 + GRU（12.38 bp/日）。 [主比较 CSV](results/published_summary_2_10d.csv)

### 标签期限与十分组

![全 A 的 Alpha360 GRU 和最小市值 10% 池的 Alpha158 Transformer 在四种期限的表现](figures/representative_horizon_metrics.png)

全 A 的 Alpha360 + GRU 在未来 1 日至 2–20 日标签上的 Rank IC 由 0.0691 升至 0.1029，高低组差由 26.45 降至 16.72 bp/日。多日窗口取所含交易日的收益均值。 [四窗口 CSV](results/published_metrics_by_window.csv)

![未来 2 至 10 个交易日日均标签下两个代表组合的 G1 到 G10 原始标签均值](figures/representative_decile_performance.png)

全 A 的 Alpha360 + GRU 从 G1 的 −10.23 bp/日升至 G10 的 +10.22 bp/日。最小市值 10% 池的 Alpha158 + Transformer 从 +5.96 升至 +16.25 bp/日，中间组有局部起伏。图中为原始标签均值，逐组值取自原报告第 21、49 页，四舍五入可使端点差与上表相差 0.01 bp。 [十分组 CSV](results/published_representative_deciles_2_10d.csv)

## 文件与结果来源

| 路径 | 内容 |
| --- | --- |
| [reports/](reports/) | 原始 68 页 PDF，含研究口径、逐因子图表和分组统计。 |
| [results/](results/) | 从 PDF 表格提取的 32 行主比较、128 行分窗口汇总，以及两个代表模型的十分组。每行记录 PDF 页码，`icir_reported` 沿用报告字段，百分比列按表中百分数存储。 |
| [research/](research/) | 行情张量与标签准备、Qlib 特征构建、八模型滚动训练、三种子预测集成、原实验配置、切分审计和合成数据测试。 |
| [tools/extract_report_tables.py](tools/extract_report_tables.py) | 用 Poppler 的 `pdftotext` 重建 CSV，并逐项核对主表与分窗口表一致。 |

这是对原研究的归档。AutoDL 原训练实例的数据已删除，两套特征全实验的逐股预测、历史模型权重与原报告的完整制表脚本尚无本地副本可核对。仓库 CSV 保留原报告精度。训练和预测集成可基于冻结输入重新计算，复现原报告的完整结果还需要原检验流程及匹配的训练环境。

## 本地验证与重跑

原实验分 6 个年度折，完整训练为 576 个模型任务。使用 Anaconda `backtesting` 环境及 Python 3.12。

1. 安装 [requirements.txt](requirements.txt) 里的依赖。正式 GPU 训练需选择与显卡驱动匹配的 PyTorch CUDA 版本。
2. 从仓库根目录运行 `python tools/extract_report_tables.py`，验证并重建两份汇总 CSV。仓库附带已生成的 CSV。
3. 进入 `research/` 后运行 `python test_pipeline.py`，用合成输入检查特征、切分及各模型训练路径。
4. 完整训练前，将 `QLIB_ROLLING_DATA` 指向已有冻结输入目录，其中包含 `manifest.json`、`raw.npy`、股票与交易日索引、两个股票池掩码及标签数组。原快照包含 5,484 个历史证券代码和 3,015 个交易日。冻结输入来自本地授权行情数据，需单独取得。

已有冻结输入时，可在 Windows 下运行以下命令。Linux 下按相同变量名设置环境变量。

```powershell
conda activate backtesting
cd research
$env:QLIB_ROLLING_DATA = 'D:/path/to/frozen-data'
$env:QLIB_ROLLING_CACHE = Join-Path (Get-Location) 'cache'
python preflight.py
python build_features.py
python train.py --features alpha360 --pool all_a --year 2021 --model gru --seed 2026102801
```

`preflight.py` 校验输入哈希、复算标签并检查滚动切分。`run_server.py` 串行执行完整网格并在三种子齐备时保存集成预测，`run_parallel.py` 是使用 NVIDIA GPU 的并行入口。运行前应为 Alpha158 特征和输出预留磁盘空间。

移植仅为共用模块增加了 `QLIB_ROLLING_DATA`，用于从仓库外读取冻结输入。主训练配置保持原字节内容。`prepare_data.py` 保留了历史数据处理实现，依赖原研究统一后复权的日行情及历史证券状态输入。配置中的行情和证券状态路径记录了研究来源。
