#!/usr/bin/env python3
import os
import argparse
import yaml
import time
from milvus_benchmark.data_loader import DataLoader
from milvus_benchmark.milvus_handler import MilvusHandler
from milvus_benchmark.evaluator import Evaluator
from milvus_benchmark.visualizer import Visualizer

def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def run_benchmark(config_path):
    """运行benchmark"""
    # 加载配置
    print(f"Loading configuration from {config_path}")
    config = load_config(config_path)
    
    # 创建结果目录
    os.makedirs('results', exist_ok=True)
    
    # 加载数据集
    data_loader = DataLoader(config)
    train_data, query_data, ground_truth = data_loader.load_dataset()
    
    # 初始化Milvus处理器
    milvus_handler = MilvusHandler(config)
    
    # 初始化评估器
    evaluator = Evaluator(milvus_handler, config)
    
    # 运行评估
    start_time = time.time()
    results = evaluator.evaluate_all_configs(train_data, query_data, ground_truth)
    end_time = time.time()
    
    print(f"Benchmark completed in {end_time - start_time:.2f} seconds")
    
    # 生成可视化报告
    visualizer = Visualizer(results, config)
    report_dir = visualizer.generate_report()
    
    print(f"Report generated in {report_dir}")
    print(f"Open {os.path.join(report_dir, 'report.html')} to view the results")
    
    # 关闭Milvus连接
    milvus_handler.close()
    
    return report_dir

def main():
    parser = argparse.ArgumentParser(description='Milvus ANN Benchmark')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to configuration file')
    args = parser.parse_args()
    
    run_benchmark(args.config)

if __name__ == '__main__':
    main()