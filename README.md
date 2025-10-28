# Milvus ANN Benchmark

这是一个用于评估Milvus向量数据库在不同算法和数据集上进行近似最近邻(ANN)搜索性能的benchmark系统。

## 功能特点

- 支持多种数据集格式的加载和预处理
- 支持配置Milvus的不同索引类型和参数
- 提供recall和查询时间的性能评估
- 生成可视化结果和性能报告

## 安装

```bash
# 克隆仓库
git clone <repository-url>
cd milvus-ann-benchmark

# 安装依赖
pip install -r requirements.txt

# 安装Milvus (可选，如果没有运行Milvus服务)
# 参考: https://milvus.io/docs/install_standalone-docker.md
```

## 使用方法

```bash
# 运行benchmark
python run_benchmark.py --config configs/default.yaml
```

## 配置文件说明

配置文件示例 (`configs/default.yaml`):

```yaml
dataset:
  name: sift-128-euclidean  # 数据集名称
  path: data/sift/  # 数据集路径
  dimension: 128  # 向量维度
  metric_type: L2  # 距离度量类型: L2, IP, COSINE等

milvus:
  host: localhost
  port: 19530
  collection_name: benchmark_collection
  index_types:  # 要测试的索引类型
    - type: IVF_FLAT
      params:
        nlist: [128, 256, 512]
    - type: HNSW
      params:
        M: [8, 16, 32]
        efConstruction: [200, 400]

benchmark:
  search_params:  # 搜索参数
    - index_type: IVF_FLAT
      params:
        nprobe: [8, 16, 32, 64]
    - index_type: HNSW
      params:
        ef: [32, 64, 128, 256]
  topk: [1, 10, 100]  # 要检索的最近邻数量
  ground_truth_file: data/sift/ground_truth.hdf5  # 真实最近邻文件(用于计算recall)
  num_queries: 1000  # 查询向量数量
```

## 结果示例

运行benchmark后，将在`results/`目录下生成性能报告和可视化图表。

## 支持的数据集

- SIFT
- GIST
- GloVe
- 自定义数据集(符合特定格式)

## 支持的索引类型

- FLAT
- IVF_FLAT
- IVF_SQ8
- IVF_PQ
- HNSW
- ANNOY
- 等其他Milvus支持的索引类型