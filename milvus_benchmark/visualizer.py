import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime

class Visualizer:
    """结果可视化和报告生成模块"""
    
    def __init__(self, results_df, config):
        """
        初始化可视化器
        
        Args:
            results_df: 包含评估结果的DataFrame
            config: 配置字典
        """
        self.results = results_df
        self.config = config
        self.dataset_name = config['dataset']['name']
        
        # 创建结果目录
        self.results_dir = os.path.join('results', self.dataset_name, 
                                       datetime.now().strftime('%Y%m%d_%H%M%S'))
        os.makedirs(self.results_dir, exist_ok=True)
    
    def generate_report(self):
        """生成性能报告和可视化图表"""
        print(f"Generating performance report in {self.results_dir}")
        
        # 保存原始结果
        self.results.to_csv(os.path.join(self.results_dir, 'results.csv'), index=False)
        
        # 生成可视化图表
        self._plot_recall_vs_time()
        self._plot_recall_by_index_type()
        self._plot_qps_by_index_type()
        self._plot_parameter_impact()
        
        # 生成HTML报告
        self._generate_html_report()
        
        print(f"Report generated successfully in {self.results_dir}")
        
        return self.results_dir
    
    def _plot_recall_vs_time(self):
        """绘制召回率与查询时间的关系图"""
        plt.figure(figsize=(10, 6))
        
        # 为每种索引类型使用不同的标记
        markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*']
        index_types = self.results['index_type'].unique()
        
        for i, index_type in enumerate(index_types):
            df_index = self.results[self.results['index_type'] == index_type]
            
            # 使用不同的颜色表示不同的topk
            for topk in df_index['topk'].unique():
                df_topk = df_index[df_index['topk'] == topk]
                plt.scatter(df_topk['avg_search_time'] * 1000, df_topk['avg_recall'], 
                           label=f"{index_type} (top-{topk})",
                           marker=markers[i % len(markers)], s=50, alpha=0.7)
        
        plt.xlabel('Average Search Time (ms)')
        plt.ylabel('Average Recall')
        plt.title(f'Recall vs Search Time - {self.dataset_name}')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'recall_vs_time.png'), dpi=300)
        plt.close()
    
    def _plot_recall_by_index_type(self):
        """绘制不同索引类型的召回率对比图"""
        plt.figure(figsize=(12, 6))
        
        # 按索引类型和topk分组计算平均召回率
        grouped = self.results.groupby(['index_type', 'topk'])['avg_recall'].mean().reset_index()
        
        # 透视表以便于绘图
        pivot_df = grouped.pivot(index='index_type', columns='topk', values='avg_recall')
        
        # 绘制条形图
        ax = pivot_df.plot(kind='bar', figsize=(12, 6), width=0.8)
        
        plt.xlabel('Index Type')
        plt.ylabel('Average Recall')
        plt.title(f'Average Recall by Index Type - {self.dataset_name}')
        plt.grid(True, axis='y', linestyle='--', alpha=0.7)
        plt.legend(title='Top-K')
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'recall_by_index_type.png'), dpi=300)
        plt.close()
    
    def _plot_qps_by_index_type(self):
        """绘制不同索引类型的QPS对比图"""
        plt.figure(figsize=(12, 6))
        
        # 按索引类型和topk分组计算平均QPS
        grouped = self.results.groupby(['index_type', 'topk'])['qps'].mean().reset_index()
        
        # 透视表以便于绘图
        pivot_df = grouped.pivot(index='index_type', columns='topk', values='qps')
        
        # 绘制条形图
        ax = pivot_df.plot(kind='bar', figsize=(12, 6), width=0.8)
        
        plt.xlabel('Index Type')
        plt.ylabel('Queries Per Second (QPS)')
        plt.title(f'QPS by Index Type - {self.dataset_name}')
        plt.grid(True, axis='y', linestyle='--', alpha=0.7)
        plt.legend(title='Top-K')
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'qps_by_index_type.png'), dpi=300)
        plt.close()
    
    def _plot_parameter_impact(self):
        """绘制参数对性能的影响"""
        # 获取所有索引类型
        index_types = self.results['index_type'].unique()
        
        for index_type in index_types:
            df_index = self.results[self.results['index_type'] == index_type]
            
            # 提取参数值
            # 注意：这里假设参数是以字符串形式存储的字典
            # 需要解析字符串来提取实际参数值
            df_index = self._extract_params(df_index, index_type)
            
            # 如果没有参数列，则跳过
            if len(df_index.columns) <= 5:  # 基本列数
                continue
            
            # 对于每个参数，绘制其对召回率和QPS的影响
            param_columns = [col for col in df_index.columns 
                            if col not in ['index_type', 'search_params', 'index_params', 
                                          'topk', 'index_time', 'total_search_time', 
                                          'avg_search_time', 'qps', 'avg_recall']]
            
            for param in param_columns:
                self._plot_param_impact(df_index, param, 'avg_recall', index_type)
                self._plot_param_impact(df_index, param, 'qps', index_type)
    
    def _extract_params(self, df, index_type):
        """
        从参数字符串中提取参数值
        
        Args:
            df: DataFrame
            index_type: 索引类型
            
        Returns:
            df_with_params: 添加了参数列的DataFrame
        """
        import ast
        
        df_copy = df.copy()
        
        # 提取索引参数
        if 'index_params' in df_copy.columns:
            try:
                # 尝试将字符串转换为字典
                params_list = df_copy['index_params'].apply(ast.literal_eval)
                
                # 将每个参数添加为新列
                for i, params in enumerate(params_list):
                    for key, value in params.items():
                        col_name = f"index_{key}"
                        if col_name not in df_copy.columns:
                            df_copy[col_name] = None
                        df_copy.at[i, col_name] = value
            except:
                pass
        
        # 提取搜索参数
        if 'search_params' in df_copy.columns:
            try:
                # 尝试将字符串转换为字典
                params_list = df_copy['search_params'].apply(ast.literal_eval)
                
                # 将每个参数添加为新列
                for i, params in enumerate(params_list):
                    for key, value in params.items():
                        col_name = f"search_{key}"
                        if col_name not in df_copy.columns:
                            df_copy[col_name] = None
                        df_copy.at[i, col_name] = value
            except:
                pass
        
        return df_copy
    
    def _plot_param_impact(self, df, param, metric, index_type):
        """
        绘制参数对性能指标的影响
        
        Args:
            df: DataFrame
            param: 参数名
            metric: 性能指标 ('avg_recall' 或 'qps')
            index_type: 索引类型
        """
        plt.figure(figsize=(10, 6))
        
        # 按topk分组
        for topk in df['topk'].unique():
            df_topk = df[df['topk'] == topk]
            
            # 按参数值分组计算平均指标
            grouped = df_topk.groupby(param)[metric].mean().reset_index()
            
            # 绘制折线图
            plt.plot(grouped[param], grouped[metric], 'o-', 
                    label=f"top-{topk}", linewidth=2, markersize=8)
        
        metric_name = "Average Recall" if metric == "avg_recall" else "QPS"
        plt.xlabel(param.replace('_', ' ').title())
        plt.ylabel(metric_name)
        plt.title(f'Impact of {param} on {metric_name} - {index_type}')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        plt.tight_layout()
        
        # 保存图表
        filename = f'impact_{param}_on_{metric}_{index_type}.png'
        plt.savefig(os.path.join(self.results_dir, filename), dpi=300)
        plt.close()
    
    def _generate_html_report(self):
        """生成HTML报告"""
        # 计算每种索引类型的最佳配置
        best_configs = self._get_best_configs()
        
        # 生成HTML报告
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Milvus ANN Benchmark Report - {self.dataset_name}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1, h2, h3 {{ color: #333; }}
                table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                tr:nth-child(even) {{ background-color: #f9f9f9; }}
                .chart {{ margin: 20px 0; max-width: 100%; }}
                .summary {{ background-color: #f0f7ff; padding: 15px; border-radius: 5px; margin-bottom: 20px; }}
            </style>
        </head>
        <body>
            <h1>Milvus ANN Benchmark Report</h1>
            <div class="summary">
                <h2>Summary</h2>
                <p><strong>Dataset:</strong> {self.dataset_name}</p>
                <p><strong>Vector Dimension:</strong> {self.config['dataset']['dimension']}</p>
                <p><strong>Metric Type:</strong> {self.config['dataset']['metric_type']}</p>
                <p><strong>Total Configurations Tested:</strong> {len(self.results)}</p>
            </div>
            
            <h2>Best Configurations</h2>
            <table>
                <tr>
                    <th>Index Type</th>
                    <th>Top-K</th>
                    <th>Best Config for Recall</th>
                    <th>Recall</th>
                    <th>Search Time (ms)</th>
                    <th>Best Config for QPS</th>
                    <th>QPS</th>
                    <th>Recall</th>
                </tr>
        """
        
        # 添加最佳配置表格行
        for index_type in best_configs:
            for topk in best_configs[index_type]:
                best_recall = best_configs[index_type][topk]['best_recall']
                best_qps = best_configs[index_type][topk]['best_qps']
                
                html_content += f"""
                <tr>
                    <td>{index_type}</td>
                    <td>{topk}</td>
                    <td>{best_recall['config']}</td>
                    <td>{best_recall['recall']:.4f}</td>
                    <td>{best_recall['time']*1000:.2f}</td>
                    <td>{best_qps['config']}</td>
                    <td>{best_qps['qps']:.2f}</td>
                    <td>{best_qps['recall']:.4f}</td>
                </tr>
                """
        
        html_content += """
            </table>
            
            <h2>Performance Charts</h2>
            
            <h3>Recall vs Search Time</h3>
            <img class="chart" src="recall_vs_time.png" alt="Recall vs Search Time">
            
            <h3>Average Recall by Index Type</h3>
            <img class="chart" src="recall_by_index_type.png" alt="Average Recall by Index Type">
            
            <h3>QPS by Index Type</h3>
            <img class="chart" src="qps_by_index_type.png" alt="QPS by Index Type">
            
            <h2>Parameter Impact Analysis</h2>
        """
        
        # 添加参数影响图表
        param_images = [f for f in os.listdir(self.results_dir) if f.startswith('impact_')]
        for image in param_images:
            param = image.split('_')[1]
            metric = image.split('_')[3].split('.')[0]
            index_type = image.split('_')[4].split('.')[0]
            
            metric_name = "Recall" if metric == "avg_recall" else "QPS"
            
            html_content += f"""
            <h3>Impact of {param} on {metric_name} - {index_type}</h3>
            <img class="chart" src="{image}" alt="Impact of {param} on {metric_name}">
            """
        
        html_content += """
        </body>
        </html>
        """
        
        # 保存HTML报告
        with open(os.path.join(self.results_dir, 'report.html'), 'w') as f:
            f.write(html_content)
    
    def _get_best_configs(self):
        """
        获取每种索引类型和topk的最佳配置
        
        Returns:
            best_configs: 包含最佳配置的字典
        """
        best_configs = {}
        
        for index_type in self.results['index_type'].unique():
            best_configs[index_type] = {}
            df_index = self.results[self.results['index_type'] == index_type]
            
            for topk in df_index['topk'].unique():
                df_topk = df_index[df_index['topk'] == topk]
                
                # 找出召回率最高的配置
                best_recall_idx = df_topk['avg_recall'].idxmax()
                best_recall_row = df_topk.loc[best_recall_idx]
                
                # 找出QPS最高的配置
                best_qps_idx = df_topk['qps'].idxmax()
                best_qps_row = df_topk.loc[best_qps_idx]
                
                best_configs[index_type][topk] = {
                    'best_recall': {
                        'config': f"Index: {best_recall_row['index_params']}, Search: {best_recall_row['search_params']}",
                        'recall': best_recall_row['avg_recall'],
                        'time': best_recall_row['avg_search_time'],
                        'qps': best_recall_row['qps']
                    },
                    'best_qps': {
                        'config': f"Index: {best_qps_row['index_params']}, Search: {best_qps_row['search_params']}",
                        'qps': best_qps_row['qps'],
                        'recall': best_qps_row['avg_recall'],
                        'time': best_qps_row['avg_search_time']
                    }
                }
        
        return best_configs