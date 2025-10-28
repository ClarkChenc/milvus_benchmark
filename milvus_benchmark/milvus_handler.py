import time
import numpy as np
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
)

class MilvusHandler:
    """Milvus索引创建和配置模块"""
    
    def __init__(self, config):
        """
        初始化Milvus处理器
        
        Args:
            config: 配置字典，包含Milvus相关参数
        """
        self.config = config
        self.host = config['milvus']['host']
        self.port = config['milvus']['port']
        self.collection_name = config['milvus']['collection_name']
        self.index_types = config['milvus']['index_types']
        self.dimension = config['dataset']['dimension']
        self.metric_type = config['dataset']['metric_type']
        self.collection = None
        
        # 连接Milvus服务
        self._connect()
    
    def _connect(self):
        """连接到Milvus服务"""
        print(f"Connecting to Milvus server at {self.host}:{self.port}")
        connections.connect("default", host=self.host, port=self.port)
        print("Connected to Milvus server")
    
    def create_collection(self):
        """创建集合"""
        # 检查集合是否已存在，如果存在则删除
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            print(f"Dropped existing collection: {self.collection_name}")
        
        # 定义集合字段
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimension)
        ]
        
        # 创建集合
        schema = CollectionSchema(fields, description=f"Benchmark collection for {self.dimension}d vectors")
        self.collection = Collection(name=self.collection_name, schema=schema)
        print(f"Created collection: {self.collection_name}")
        
        return self.collection
    
    def insert_data(self, data):
        """
        插入数据到集合
        
        Args:
            data: 要插入的向量数据
        """
        if self.collection is None:
            self.create_collection()
        
        # 插入数据
        print(f"Inserting {len(data)} vectors into collection")
        entities = [
            data
        ]
        
        insert_result = self.collection.insert(entities)
        print(f"Inserted {insert_result.insert_count} entities")
        
        # 刷新集合以确保数据可见
        self.collection.flush()
        print(f"Collection has {self.collection.num_entities} entities")
        
        return insert_result
    
    def create_index(self, index_type, index_params):
        """
        创建索引
        
        Args:
            index_type: 索引类型
            index_params: 索引参数
            
        Returns:
            创建索引所需的时间(秒)
        """
        if self.collection is None:
            raise ValueError("Collection not created yet")
        
        # 删除现有索引
        self.collection.drop_index()
        print(f"Creating {index_type} index with params: {index_params}")
        
        # 设置索引参数
        if self.metric_type == 'L2':
            metric_type = 'L2'
        elif self.metric_type == 'IP':
            metric_type = 'IP'
        elif self.metric_type == 'COSINE':
            metric_type = 'COSINE'
        else:
            metric_type = 'L2'  # 默认使用L2
        
        index_params = {
            'index_type': index_type,
            'metric_type': metric_type,
            'params': index_params
        }
        
        # 创建索引并计时
        start_time = time.time()
        self.collection.create_index(field_name="embedding", index_params=index_params)
        end_time = time.time()
        
        index_time = end_time - start_time
        print(f"Index created in {index_time:.2f} seconds")
        
        # 加载集合到内存
        self.collection.load()
        
        return index_time
    
    def search(self, query_vectors, search_params, top_k=10):
        """
        执行向量搜索
        
        Args:
            query_vectors: 查询向量
            search_params: 搜索参数
            top_k: 返回的最近邻数量
            
        Returns:
            results: 搜索结果
            search_time: 搜索时间(秒)
        """
        if self.collection is None:
            raise ValueError("Collection not created yet")
        
        # 确保集合已加载
        if not utility.has_collection(self.collection_name):
            raise ValueError(f"Collection {self.collection_name} does not exist")
        
        print(f"Searching with params: {search_params}, top_k: {top_k}")
        
        # 执行搜索并计时
        start_time = time.time()
        results = self.collection.search(
            data=query_vectors,
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=[]
        )
        end_time = time.time()
        
        search_time = end_time - start_time
        print(f"Search completed in {search_time:.4f} seconds")
        
        return results, search_time
    
    def get_index_info(self):
        """获取索引信息"""
        if self.collection is None:
            raise ValueError("Collection not created yet")
        
        return self.collection.index().params
    
    def close(self):
        """关闭连接"""
        if self.collection is not None:
            self.collection.release()
        connections.disconnect("default")
        print("Disconnected from Milvus server")