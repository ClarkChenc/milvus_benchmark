import time
import numpy as np
import pandas as pd
from tqdm import tqdm

class Evaluator:
    """查询和性能评估模块"""
    
    def __init__(self, milvus_handler, config):
        """
        初始化评估器
        
        Args:
            milvus_handler: MilvusHandler实例
            config: 配置字典
        """
        self.milvus = milvus_handler
        self.config = config
        self.benchmark_config = config['benchmark']
        self.results = []
    
    def evaluate_all_configs(self, train_data, query_data, ground_truth):
        """
        评估所有配置组合的性能
        
        Args:
            train_data: 训练数据
            query_data: 查询数据
            ground_truth: 真实最近邻结果
            
        Returns:
            results: 包含所有评估结果的DataFrame
        """
        # 插入数据到Milvus
        self.milvus.create_collection()
        self.milvus.insert_data(train_data)
        
        # 获取要测试的索引类型和参数
        index_types = self.config['milvus']['index_types']
        search_params_configs = self.benchmark_config['search_params']
        topk_list = self.benchmark_config['topk']
        
        # 限制查询数量
        num_queries = min(self.benchmark_config['num_queries'], len(query_data))
        query_subset = query_data[:num_queries]
        ground_truth_subset = ground_truth[:num_queries]
        
        # 遍历所有索引类型
        for index_config in index_types:
            index_type = index_config['type']
            index_param_combinations = self._generate_param_combinations(index_config['params'])
            
            # 遍历索引参数组合
            for index_params in index_param_combinations:
                # 创建索引
                index_time = self.milvus.create_index(index_type, index_params)
                
                # 找到对应的搜索参数配置
                search_params_config = next((config for config in search_params_configs 
                                           if config['index_type'] == index_type), None)
                
                if search_params_config is None:
                    print(f"Warning: No search params found for index type {index_type}")
                    continue
                
                # 生成搜索参数组合
                search_param_combinations = self._generate_param_combinations(search_params_config['params'])
                
                # 遍历搜索参数组合
                for search_params in search_param_combinations:
                    # 遍历topk值
                    for topk in topk_list:
                        # 评估性能
                        result = self._evaluate_single_config(
                            query_subset, 
                            ground_truth_subset, 
                            index_type, 
                            index_params, 
                            search_params, 
                            topk,
                            index_time
                        )
                        
                        self.results.append(result)
        
        # 转换结果为DataFrame
        results_df = pd.DataFrame(self.results)
        
        return results_df
    
    def _evaluate_single_config(self, query_data, ground_truth, index_type, index_params, 
                               search_params, topk, index_time):
        """
        评估单个配置的性能
        
        Args:
            query_data: 查询数据
            ground_truth: 真实最近邻结果
            index_type: 索引类型
            index_params: 索引参数
            search_params: 搜索参数
            topk: 返回的最近邻数量
            index_time: 索引创建时间
            
        Returns:
            result: 包含评估结果的字典
        """
        print(f"\nEvaluating: index={index_type}, index_params={index_params}, "
              f"search_params={search_params}, topk={topk}")
        
        # 准备搜索参数
        search_param_dict = {'params': search_params}
        
        # 执行搜索
        results, search_time = self.milvus.search(query_data, search_param_dict, topk)
        
        # 计算每个查询的平均搜索时间
        avg_search_time = search_time / len(query_data)
        
        # 计算QPS (Queries Per Second)
        qps = len(query_data) / search_time if search_time > 0 else 0
        
        # 计算召回率
        recalls = self._calculate_recall(results, ground_truth, topk)
        avg_recall = np.mean(recalls)
        
        # 记录结果
        result = {
            'index_type': index_type,
            'index_params': str(index_params),
            'search_params': str(search_params),
            'topk': topk,
            'index_time': index_time,
            'total_search_time': search_time,
            'avg_search_time': avg_search_time,
            'qps': qps,
            'avg_recall': avg_recall
        }
        
        print(f"Results: avg_recall={avg_recall:.4f}, avg_search_time={avg_search_time*1000:.2f}ms, qps={qps:.2f}")
        
        return result
    
    def _calculate_recall(self, search_results, ground_truth, topk):
        """
        计算召回率
        
        Args:
            search_results: Milvus搜索结果
            ground_truth: 真实最近邻结果
            topk: 返回的最近邻数量
            
        Returns:
            recalls: 每个查询的召回率
        """
        recalls = []
        
        for i, result in enumerate(search_results):
            # 获取Milvus返回的ID
            milvus_ids = set([hit.id for hit in result])
            
            # 获取ground truth ID (取前topk个)
            gt_ids = set(ground_truth[i][:topk])
            
            # 计算召回率
            if len(gt_ids) > 0:
                recall = len(milvus_ids.intersection(gt_ids)) / len(gt_ids)
            else:
                recall = 0
                
            recalls.append(recall)
        
        return recalls
    
    def _generate_param_combinations(self, param_dict):
        """
        生成参数组合
        
        Args:
            param_dict: 参数字典，每个参数对应一个列表
            
        Returns:
            combinations: 参数组合列表
        """
        import itertools
        
        # 获取所有参数名和可能的值
        param_names = list(param_dict.keys())
        param_values = [param_dict[name] for name in param_names]
        
        # 生成所有组合
        combinations = []
        for values in itertools.product(*param_values):
            combination = {name: value for name, value in zip(param_names, values)}
            combinations.append(combination)
        
        return combinations