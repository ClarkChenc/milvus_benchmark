import os
import numpy as np
import h5py
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

class DataLoader:
    """数据集加载和预处理模块"""
    
    def __init__(self, config):
        """
        初始化数据加载器
        
        Args:
            config: 配置字典，包含数据集相关参数
        """
        self.config = config
        self.dataset_name = config['dataset']['name']
        self.dataset_path = config['dataset']['path']
        self.dimension = config['dataset']['dimension']
        self.metric_type = config['dataset']['metric_type']
        
    def load_dataset(self):
        """
        加载数据集
        
        Returns:
            train_data: 训练数据，用于构建索引
            query_data: 查询数据，用于评估性能
            ground_truth: 真实最近邻结果，用于计算recall
        """
        print(f"Loading dataset: {self.dataset_name}")
        
        if self.dataset_name.startswith('sift'):
            return self._load_sift_dataset()
        elif self.dataset_name.startswith('glove'):
            return self._load_glove_dataset()
        elif self.dataset_name.startswith('gist'):
            return self._load_gist_dataset()
        elif self.dataset_name.startswith('custom'):
            return self._load_custom_dataset()
        else:
            raise ValueError(f"Unsupported dataset: {self.dataset_name}")
    
    def _load_sift_dataset(self):
        """加载SIFT数据集"""
        # 检查是否有预处理好的HDF5文件
        h5_path = os.path.join(self.dataset_path, 'sift.h5')
        
        if os.path.exists(h5_path):
            print(f"Loading preprocessed dataset from {h5_path}")
            with h5py.File(h5_path, 'r') as f:
                train_data = f['train'][:]
                query_data = f['query'][:]
                ground_truth = f['ground_truth'][:]
        else:
            # 加载原始数据并预处理
            print("Loading and preprocessing raw SIFT dataset")
            base_file = os.path.join(self.dataset_path, 'sift_base.fvecs')
            query_file = os.path.join(self.dataset_path, 'sift_query.fvecs')
            gt_file = os.path.join(self.dataset_path, 'sift_groundtruth.ivecs')
            
            train_data = self._read_fvecs(base_file)
            query_data = self._read_fvecs(query_file)
            ground_truth = self._read_ivecs(gt_file)
            
            # 保存预处理结果
            os.makedirs(os.path.dirname(h5_path), exist_ok=True)
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('train', data=train_data)
                f.create_dataset('query', data=query_data)
                f.create_dataset('ground_truth', data=ground_truth)
        
        print(f"Dataset loaded: {train_data.shape[0]} train vectors, {query_data.shape[0]} query vectors")
        return train_data, query_data, ground_truth
    
    def _load_glove_dataset(self):
        """加载GloVe数据集"""
        # 实现GloVe数据集加载逻辑
        h5_path = os.path.join(self.dataset_path, 'glove.h5')
        
        if os.path.exists(h5_path):
            with h5py.File(h5_path, 'r') as f:
                train_data = f['train'][:]
                query_data = f['query'][:]
                ground_truth = f['ground_truth'][:]
        else:
            # 加载原始数据
            data_file = os.path.join(self.dataset_path, 'glove.txt')
            vectors = []
            
            with open(data_file, 'r') as f:
                for line in tqdm(f, desc="Loading GloVe vectors"):
                    values = line.strip().split(' ')
                    vectors.append(np.array([float(x) for x in values[1:]]))
            
            vectors = np.array(vectors, dtype=np.float32)
            
            # 分割训练集和查询集
            train_data, query_data = train_test_split(vectors, test_size=0.1, random_state=42)
            
            # 为查询集生成ground truth
            ground_truth = self._generate_ground_truth(train_data, query_data)
            
            # 保存预处理结果
            os.makedirs(os.path.dirname(h5_path), exist_ok=True)
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('train', data=train_data)
                f.create_dataset('query', data=query_data)
                f.create_dataset('ground_truth', data=ground_truth)
        
        return train_data, query_data, ground_truth
    
    def _load_gist_dataset(self):
        """加载GIST数据集"""
        # 实现GIST数据集加载逻辑
        h5_path = os.path.join(self.dataset_path, 'gist.h5')
        
        if os.path.exists(h5_path):
            with h5py.File(h5_path, 'r') as f:
                train_data = f['train'][:]
                query_data = f['query'][:]
                ground_truth = f['ground_truth'][:]
        else:
            # 加载原始数据
            base_file = os.path.join(self.dataset_path, 'gist_base.fvecs')
            query_file = os.path.join(self.dataset_path, 'gist_query.fvecs')
            gt_file = os.path.join(self.dataset_path, 'gist_groundtruth.ivecs')
            
            train_data = self._read_fvecs(base_file)
            query_data = self._read_fvecs(query_file)
            ground_truth = self._read_ivecs(gt_file)
            
            # 保存预处理结果
            os.makedirs(os.path.dirname(h5_path), exist_ok=True)
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('train', data=train_data)
                f.create_dataset('query', data=query_data)
                f.create_dataset('ground_truth', data=ground_truth)
        
        return train_data, query_data, ground_truth
    
    def _load_custom_dataset(self):
        """加载自定义数据集"""
        # 实现自定义数据集加载逻辑
        h5_path = os.path.join(self.dataset_path, 'custom.h5')
        
        if os.path.exists(h5_path):
            with h5py.File(h5_path, 'r') as f:
                train_data = f['train'][:]
                query_data = f['query'][:]
                ground_truth = f['ground_truth'][:]
        else:
            # 加载CSV或其他格式的数据
            data_file = os.path.join(self.dataset_path, 'vectors.csv')
            df = pd.read_csv(data_file)
            
            # 假设CSV文件中每行是一个向量
            vectors = df.values.astype(np.float32)
            
            # 分割训练集和查询集
            train_data, query_data = train_test_split(vectors, test_size=0.1, random_state=42)
            
            # 为查询集生成ground truth
            ground_truth = self._generate_ground_truth(train_data, query_data)
            
            # 保存预处理结果
            os.makedirs(os.path.dirname(h5_path), exist_ok=True)
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('train', data=train_data)
                f.create_dataset('query', data=query_data)
                f.create_dataset('ground_truth', data=ground_truth)
        
        return train_data, query_data, ground_truth
    
    def _generate_ground_truth(self, train_data, query_data, k=100):
        """
        生成ground truth用于计算recall
        
        Args:
            train_data: 训练数据
            query_data: 查询数据
            k: 每个查询向量的最近邻数量
            
        Returns:
            ground_truth: 每个查询向量的k个最近邻索引
        """
        print("Generating ground truth...")
        
        # 使用FAISS生成ground truth
        import faiss
        
        if self.metric_type == 'L2':
            index = faiss.IndexFlatL2(self.dimension)
        elif self.metric_type == 'IP':
            index = faiss.IndexFlatIP(self.dimension)
        else:
            # 默认使用L2
            index = faiss.IndexFlatL2(self.dimension)
        
        index.add(train_data)
        _, ground_truth = index.search(query_data, k)
        
        return ground_truth
    
    def _read_fvecs(self, file_path):
        """读取fvecs格式文件"""
        with open(file_path, 'rb') as f:
            d = np.fromfile(f, dtype=np.int32, count=1)[0]
            vecsizeof = np.dtype('float32').itemsize * d
            
            f.seek(0, 2)
            file_size = f.tell()
            nvecs = file_size // (vecsizeof + 4)
            
            f.seek(0, 0)
            
            result = np.zeros((nvecs, d), dtype=np.float32)
            
            for i in range(nvecs):
                d_check = np.fromfile(f, dtype=np.int32, count=1)[0]
                assert d_check == d
                result[i] = np.fromfile(f, dtype=np.float32, count=d)
                
        return result
    
    def _read_ivecs(self, file_path):
        """读取ivecs格式文件"""
        with open(file_path, 'rb') as f:
            d = np.fromfile(f, dtype=np.int32, count=1)[0]
            vecsizeof = np.dtype('int32').itemsize * d
            
            f.seek(0, 2)
            file_size = f.tell()
            nvecs = file_size // (vecsizeof + 4)
            
            f.seek(0, 0)
            
            result = np.zeros((nvecs, d), dtype=np.int32)
            
            for i in range(nvecs):
                d_check = np.fromfile(f, dtype=np.int32, count=1)[0]
                assert d_check == d
                result[i] = np.fromfile(f, dtype=np.int32, count=d)
                
        return result