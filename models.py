import math
import os
import pickle
from tqdm import tqdm
import random
import numpy as np
from hnswlib import Index
import torch
import torch.nn as nn
from modules import Encoder, LayerNorm
from utils import cosine_similarity
import json
from torch.nn.parameter import Parameter
from torch.nn.functional import softmax


class SASRecModel(nn.Module):
    def __init__(self, args):
        super(SASRecModel, self).__init__()
        


       # self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
       # === 使用多模态预训练嵌入（替代普通embedding） ===
        if hasattr(args, 'multimodal_embedding_path') and os.path.exists(args.multimodal_embedding_path):
          pretrained_emb = np.load(args.multimodal_embedding_path)  # shape: [item_size, hidden_size]
          print(f"[Info] Loaded multimodal embedding from {args.multimodal_embedding_path}, shape: {pretrained_emb.shape}")
          pretrained_emb = torch.tensor(pretrained_emb, dtype=torch.float)
          self.item_embeddings = nn.Embedding.from_pretrained(pretrained_emb, freeze=False, padding_idx=0)
        else:
          print("[Warning] No multimodal embedding found, using random init")
          self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)

        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        self.item_encoder = Encoder(args)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.args = args

        self.criterion = nn.BCELoss(reduction='none')
        self.apply(self.init_weights)

    # Positional Embedding
    def add_position_embedding(self, sequence):
        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence)
        position_embeddings = self.position_embeddings(position_ids)
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)

        return sequence_emb

    # model same as SASRec
    def transformer_encoder(self, input_ids):
        # 【修复】不管进来是几维，只压掉多余的 1 维度
        if input_ids.dim() > 2:
            input_ids = input_ids.squeeze()

        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        max_len = attention_mask.size(-1)
        attn_shape = (1, max_len, max_len)
        subsequent_mask = torch.triu(torch.ones(attn_shape, device=input_ids.device), diagonal=1)
        subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
        subsequent_mask = subsequent_mask.long()

        if self.args.cuda_condition:
            subsequent_mask = subsequent_mask.cuda()

        extended_attention_mask = extended_attention_mask * subsequent_mask
        extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        sequence_emb = self.add_position_embedding(input_ids)
        item_encoded_layers = self.item_encoder(sequence_emb, extended_attention_mask, output_all_encoded_layers=True)
        sequence_output = item_encoded_layers[-1]
        return sequence_output
    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


class OfflineItemSimilarity:
    def __init__(self, args, data_file=None, similarity_path=None, model_name='ItemCF', \
                 dataset_name='ml-1m'):

        self.args = args
        self.dataset_name = dataset_name
        self.similarity_path = similarity_path
        self.train_data_list, self.train_item_list, self.train_data_dict = self._load_train_data(data_file)
        

        """
            train_data_list:
            [[],[],[]],每个[]为不含后3个item的序列

            train_data将每个用户喜欢的物品转化为一个列表
            [('1', '1', 1), ('1', '2', 1), ('1', '3', 1), ('1', '4', 1), ('1', '5', 1)]
            ()中第一个代表userId
            第二个代表itemId
            第三个每个都是1,表示喜欢

            train_data_dict
            数据为{'1': {'1': 1, '2': 1, '3': 1, '4': 1, '5': 1}, 
            '2': {'9': 1, '10': 1, '11': 1}}
            表示用户1对物品1态度为1(喜欢)
            调用方法为train_data[1][1]
         """


        # 选取模型
        self.model_name = model_name
        self.similarity_model = self.load_similarity_model(self.similarity_path)
        self.max_score, self.min_score = self.get_maximum_minimum_sim_scores()
        self.data_path = data_file

    def get_maximum_minimum_sim_scores(self):
        max_score, min_score = -1, 100
        for item in self.similarity_model.keys():
            for neig in self.similarity_model[item]:
                sim_score = self.similarity_model[item][neig]
                max_score = max(max_score, sim_score)
                min_score = min(min_score, sim_score)
        return max_score, min_score

    def _convert_data_to_dict(self, data):
        """
        split the data set
        testdata is a test data set
        traindata is a train set
        """
        train_data_dict = {}
        for user, item, record in data:
            train_data_dict.setdefault(user, {})
            train_data_dict[user][item] = record
        return train_data_dict

    def _save_dict(self, dict_data, save_path='./similarity.pkl'):
        print("saving data to ", save_path)
        with open(save_path, 'wb') as write_file:
            pickle.dump(dict_data, write_file)

    def _load_train_data(self, data_file=None):
        """
        read the data from the data file which is a data set
        """
        train_data = []
        train_data_list = []
        train_data_set_list = []
        for line in open(data_file).readlines():
            userid, items = line.strip().split(' ', 1)
            # only use training data
            items = items.split(' ')[:-3]
            train_data_list.append(items)
            train_data_set_list += items
            for itemid in items:
                train_data.append((userid, itemid, int(1)))
        return train_data_list, set(train_data_set_list), self._convert_data_to_dict(train_data)

    def _generate_item_similarity(self, train=None, save_path='./'):
        """
        calculate co-rated users between items
        """
        print("getting item similarity...")
        train = train or self.train_data_dict

        C = dict()
        N = dict()  # N统计了每个物品出现的次数

        if self.model_name in ['ItemCF', 'ItemCF_IUF']:
            print("Step 1: Compute Statistics")
            data_iter = tqdm(enumerate(train.items()), total=len(train.items()))
            for idx, (u, items) in data_iter:
                """
                    idx为迭代次数从0开始,u为用户,
                    items格式为{'9': 1, '10': 1, '11': 1} '物品9':喜欢
                """

                if self.model_name == 'ItemCF':
                    for i in items.keys():
                        """
                        i为物品编号
                        setdefault(key[, default]),如果没有 key,会加入这个key,值设为0
                        有这个key,直接返回字典中对应的key 的值    
                        """
                        N.setdefault(i, 0)
                        N[i] += 1  # N统计了每个物品出现的次数
                        for j in items.keys():
                            if i == j:
                                continue
                            C.setdefault(i, {})
                            C[i].setdefault(j, 0)
                            C[i][j] += 1
                elif self.model_name == 'ItemCF_IUF':
                    for i in items.keys():
                        N.setdefault(i, 0)
                        N[i] += 1
                        for j in items.keys():
                            if i == j:
                                continue
                            C.setdefault(i, {})
                            C[i].setdefault(j, 0)
                            C[i][j] += 1 / math.log(1 + len(items) * 1.0)
            self.itemSimBest = dict()
            """
                itemSimBest 是一个嵌套字典，其中第一层的键表示当前物品的编号，
                第二层的键表示与当前物品相似的其他物品的编号，
                第二层的值则表示这些相似物品与当前物品之间的相似度分数。
            """
            print("Step 2: Compute co-rate matrix")
            c_iter = tqdm(enumerate(C.items()), total=len(C.items()))
            for idx, (cur_item, related_items) in c_iter:
                self.itemSimBest.setdefault(cur_item, {})
                for related_item, score in related_items.items():
                    self.itemSimBest[cur_item].setdefault(related_item, 0);
                    self.itemSimBest[cur_item][related_item] = score / math.sqrt(N[cur_item] * N[related_item])
            self._save_dict(self.itemSimBest, save_path=save_path)

        elif self.model_name == 'cosine_similarity':
            item_embed = np.load("/home/qingjiao/wmy/SALC//POI_data/philadelphia/fused_embedding_pca128.npy")
            print(f"Embedding shape: {item_embed.shape}")  # 应该是 (num_items, dim)

            self.args.item_size = item_embed.shape[0]
            item_similarity_matrix = cosine_similarity(item_embed)

            self.itemSimBest = {}
            for i in range(item_similarity_matrix.shape[0]):
                self.itemSimBest[i] = {}
                for j in range(item_similarity_matrix.shape[1]):
                    if i == j:
                        continue
                    self.itemSimBest[i][j] = item_similarity_matrix[i, j]

            self._save_dict(self.itemSimBest, save_path=save_path)
        elif self.model_name == 'HNSW':
            # 创建 HNSW 索引
            item_embed = np.load("/home/qingjiao/wmy/SALC//POI_data/philadelphia/fused_embedding_pca128.npy")
            self.args.item_size = item_embed.shape[0]
            hnsw_index = Index(space='cosine', dim=item_embed.shape[1])
            hnsw_index.init_index(max_elements=item_embed.shape[0], ef_construction=2000, M=64)
            hnsw_index.add_items(item_embed)

            # 计算物品之间的相似度
            itemSimBest = {}
            for i in range(item_embed.shape[0]):
                itemSimBest[i] = {}
                neighbors, _ = hnsw_index.knn_query(item_embed[i], k=item_embed.shape[0])
                for j, score in zip(neighbors[0], _[0]):
                    if i == j:
                        continue
                    itemSimBest[i][j] = 1 - score

            self._save_dict(itemSimBest, save_path=save_path)

    def load_similarity_model(self, similarity_model_path):
        if not similarity_model_path:
            raise ValueError('invalid path')
        elif not os.path.exists(similarity_model_path):
            print("the similirity dict not exist, generating...")

            self._generate_item_similarity(save_path=self.similarity_path)
        if self.model_name in ['ItemCF', 'ItemCF_IUF', 'cosine_similarity', 'HNSW']:
            with open(similarity_model_path, 'rb') as read_file:
                similarity_dict = pickle.load(read_file)
            return similarity_dict
        elif self.model_name == 'Random':
            similarity_dict = self.train_item_list
            return similarity_dict

    def most_similar(self, item, top_k=1, with_score=False):
        if self.model_name in ['ItemCF', 'ItemCF_IUF', 'cosine_similarity', 'HNSW']:
            """TODO: handle case that item not in keys"""
            if str(item) in self.similarity_model:
                top_k_items_with_score = sorted(self.similarity_model[str(item)].items(), key=lambda x: x[1], \
                                                reverse=True)[0:top_k]
                if with_score:
                    return list(
                        map(lambda x: (int(x[0]), (float(x[1]) - self.min_score) / (self.max_score - self.min_score)),
                            top_k_items_with_score))
                return list(map(lambda x: int(x[0]), top_k_items_with_score))
            elif int(item) in self.similarity_model:
                top_k_items_with_score = sorted(self.similarity_model[int(item)].items(), key=lambda x: x[1], \
                                                reverse=True)[0:top_k]
                if with_score:
                    return list(
                        map(lambda x: (int(x[0]), (float(x[1]) - self.min_score) / (self.max_score - self.min_score)),
                            top_k_items_with_score))
                return list(map(lambda x: int(x[0]), top_k_items_with_score))
            else:
                item_list = list(self.similarity_model.keys())
                random_items = random.sample(item_list, k=top_k)
                if with_score:
                    return list(map(lambda x: (int(x), 0.0), random_items))
                return list(map(lambda x: int(x), random_items))
        elif self.model_name == 'Random':
            random_items = random.sample(self.similarity_model, k=top_k)
            if with_score:
                return list(map(lambda x: (int(x), 0.0), random_items))
            return list(map(lambda x: int(x), random_items))



class MultiModalSimilarity:
    """专门处理三模态(图像、评论、元数据)相似度融合的类"""
    def __init__(self, 
                 image_sim_path: str, 
                 text_sim_path: str, 
                 meta_sim_path: str,
                 poi2id_path: str,
                 device: str = 'cuda',
                 enabled_modals: list = ['image', 'text', 'meta']  # 新增参数：控制启用的模态
                 ):
        """
        参数说明:
            image_sim_path: 图像模态相似度矩阵路径(.npy)
            text_sim_path: 评论模态相似度矩阵路径(.npy) 
            meta_sim_path: 元数据模态相似度矩阵路径(.npy)
            poi2id_path: POI到ID的映射文件路径(.json)
            device: 计算设备(cpu/cuda)
        """
        self.device = device
        self.enabled_modals = enabled_modals  # 保存启用的模态
        
        # 根据启用的模态数量初始化权重（默认各占1/len(enabled_modals)）
        init_weights = [1.0 / len(enabled_modals) for _ in enabled_modals]
        '''self.alphas = Parameter(torch.tensor(init_weights, 
                              dtype=torch.float32, 
                              device=self.device))'''
        self.alphas = nn.Parameter(
            torch.ones(len(self.enabled_modals), device=device)  # 初始权重为1
        )
        self.alphas.requires_grad = True  # 强制开启梯度（关键！）
        # 打印权重初始化信息
        print(f"模态权重初始化: {dict(zip(self.enabled_modals, self.alphas.detach().cpu().numpy()))}")
        
        # 加载POI映射
        with open(poi2id_path, 'r') as f:
            self.poi2id = json.load(f)
            self.id2poi = {int(v): k for k, v in self.poi2id.items()}
        
        # 加载三种模态的相似度矩阵
        # 只加载启用的模态的相似度矩阵
        self.sim_matrices = {}
        if 'image' in enabled_modals:
            self.sim_matrices['image'] = self._load_sparse_matrix(image_sim_path)
        if 'text' in enabled_modals:
            self.sim_matrices['text'] = self._load_sparse_matrix(text_sim_path)
        if 'meta' in enabled_modals:
            self.sim_matrices['meta'] = self._load_sparse_matrix(meta_sim_path)
        
        # 计算最大最小相似度用于归一化
        self.max_score, self.min_score = self._get_sim_range()

    def precompute_topk(self, topk=20):
        """
        在训练开始前一次性计算所有物品的 Top-K 相似邻居，离线缓存在 CPU 内存中。
        避免在 DataLoader 里面频繁触发 GPU-CPU 同步和 Python 循环。
        """
        # 1. 在 CPU 上计算当前的模态融合权重
        weights = torch.softmax(self.alphas.detach().cpu(), dim=0).numpy()
        
        # 2. 🚀【修复报错的核心点】：兼容获取所有 item_id
        if hasattr(self, 'item2id') and self.item2id:
            all_items = list(self.item2id.values())
        elif hasattr(self, 'poi2id') and self.poi2id:
            all_items = list(self.poi2id.values())
        elif hasattr(self, 'num_items'):
            all_items = list(range(self.num_items))
        else:
            # 💡 兜底方案：如果都没有，直接从已加载的相似度字典的 keys 中收集所有物品 ID
            all_items = set()
            for modal in self.enabled_modals:
                all_items.update(self.sim_matrices.get(modal, {}).keys())
            all_items = list(all_items)
        
        topk_dict = {}
        
        # 3. 预先构建邻居表
        for item_id in all_items:
            item_id = int(item_id)
            scores = {}
            for modal_idx, modal in enumerate(self.enabled_modals):
                w = weights[modal_idx]
                sim_dict = self.sim_matrices.get(modal, {}).get(item_id, {})
                for target_id, sim_val in sim_dict.items():
                    target_id = int(target_id)
                    scores[target_id] = scores.get(target_id, 0.0) + w * sim_val
            
            # 按相似度排序取 Top-K
            sorted_neighbors = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:topk]
            
            # 存为 [(sim_item, sim_score), ...] 格式
            topk_dict[item_id] = [(int(neighbor_id), float(score)) for neighbor_id, score in sorted_neighbors]
            
        self.topk_dict = topk_dict
        print(f"✅ 已完成 {len(topk_dict)} 个物品的多模态 Top-{topk} 相似邻居表预计算！")
        return topk_dict

    def _load_sparse_matrix(self, path: str) -> dict:
        """
        加载numpy数组格式的相似度矩阵，并转换为嵌套字典格式
        {id_a: {id_b: 相似度分数}}
        只保留非零值以节省内存（如果矩阵是稀疏的）
        """
        # 加载二维numpy数组 (shape: [num_items, num_items])
        matrix = np.load(path, allow_pickle=True)
        num_items = matrix.shape[0]
        
        
        # 转换为嵌套字典 {id_a: {id_b: score}}
        sim_dict = {}
        for id_a in range(num_items):
            # 为当前id_a创建子字典
            sim_dict[id_a] = {}
            # 遍历所有可能的id_b
            for id_b in range(num_items):
                score = matrix[id_a][id_b]
                # 只保留非零相似度（如果矩阵是稀疏的，可大幅减少内存占用）
                if score > 0 and not np.isclose(score, 0.0):
                    sim_dict[id_a][id_b] = float(score)
        # 检查加载的矩阵是否有非零值
        non_zero_count = sum(len(v) for v in sim_dict.values())
        print(f"从 {path} 加载的相似度矩阵非零值数量: {non_zero_count}")
        if non_zero_count == 0:
            print(f"警告：{path} 中未找到有效相似度数据")
        
        return sim_dict

    def _get_sim_range(self) -> tuple:
        """计算所有模态的最大最小相似度"""
        max_score, min_score = -1, 2  # 初始化超出合理范围的值
        
        for modal in self.sim_matrices.values():
            for i in modal:
                for j in modal[i]:
                    score = modal[i][j]
                    max_score = max(max_score, score)
                    min_score = min(min_score, score)
        
        # 如果所有相似度相同，避免除以零
        if max_score == min_score:
            max_score += 0.01
        return max_score, min_score

    def normalize_sim(self, score: float) -> float:
        """将相似度归一化到[0,1]区间"""
        return (score - self.min_score) / (self.max_score - self.min_score)

    def get_fused_similarity(self, poi_a: str, poi_b: str) -> float:
        """
        计算两个POI之间的融合相似度
        参数:
            poi_a: POI ID(字符串)
            poi_b: POI ID(字符串)
        返回:
            融合后的相似度(0-1之间)
        """
        # 转换为内部ID
        id_a = self.poi2id.get(poi_a, -1)
        id_b = self.poi2id.get(poi_b, -1)
        if id_a == -1 or id_b == -1:
            return 0.0
        
        # 只获取启用的模态的相似度
        sims = []
        for modal in self.enabled_modals:
            sim = self.sim_matrices[modal].get(id_a, {}).get(id_b, 0)
            sims.append(sim)
    
        # 基于启用的模态权重计算融合相似度
        weights = softmax(self.alphas, dim=0)  # 权重自动适配启用的模态数量
        fused_sim = sum(w * s for w, s in zip(weights, sims))
    
        return self.normalize_sim(fused_sim)
    def most_similar(self, item, top_k=1, with_score=False):
        """
        兼容数据增强逻辑的相似物品查询接口
        参数:
            item: 输入的POI ID（字符串或整数，根据数据格式调整）
            top_k: 返回的相似物品数量
            with_score: 是否返回相似度分数
        返回:
            若with_score=True，返回 [(相似POI ID, 分数), ...]
            否则返回 [相似POI ID, ...]
        """
        try:
        # 处理两种可能的ID格式：原始字符串ID / 数字简化ID
            item_str = str(item)
            internal_id = None
        
            # 情况1：item是原始字符串ID（和poi2id的key一致）
            if item_str in self.poi2id:
                internal_id = self.poi2id[item_str]
            # 情况2：item是数字简化ID（需要反查id2poi，找到原始字符串ID）
            else:
                # 先尝试把item转成整数，再查id2poi（id2poi是{内部整数ID: 原始字符串ID}）
                try:
                    item_int = int(item_str)
                    if item_int in self.id2poi:  # 验证这个内部ID是否存在
                        internal_id = item_int
                except ValueError:
                    pass
        
            if internal_id is None:
                print(f"获取相似物品失败: {item}（原因：ID格式不匹配，未找到对应映射，错误码：1003）")
                return []
        
            # 直接用内部ID获取相似物品（跳过原始ID转换，提高效率）
            candidates = set()
            for modal in self.sim_matrices.values():
                if internal_id in modal:
                    candidates.update(modal[internal_id].keys())
        
            if not candidates:
                print(f"获取相似物品失败: {item}（原因：无相似物品，错误码：1002）")
                return []
        
            # 计算相似度（复用之前的逻辑）
            weights = torch.softmax(self.alphas, dim=0)  # 形状：[3]（带梯度）
            scores = []
            for candidate_id in candidates:
                if candidate_id == internal_id:
                    continue
                modal_sims = []
                for modal in self.enabled_modals:
                    sim = self.sim_matrices[modal].get(internal_id, {}).get(candidate_id, 0.0)
                    modal_sims.append(sim)
                fused_sim = sum(w * s for w, s in zip(weights, modal_sims))
                normalized_sim = self.normalize_sim(fused_sim)
                scores.append((candidate_id, normalized_sim))
        
            # 排序并返回结果（返回原始字符串ID，适配后续逻辑）
            top_items = sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
            if with_score:
                return [(self.id2poi[item_id], score) for item_id, score in top_items]
            return [self.id2poi[item_id] for item_id, _ in top_items]
    
        except Exception as e:
            print(f"获取相似物品失败: {item}（原因：{str(e)}，错误码：1003）")
            return []
            
    def get_similar_items(self, 
                         poi_id: str, 
                         top_k: int = 10, 
                         return_scores: bool = False):
        """
        获取与指定POI最相似的其他POI
        参数:
            poi_id: 查询POI的ID
            top_k: 返回的最相似项目数
            return_scores: 是否返回相似度分数
        返回:
            相似POI列表(带或不带分数)
        """
        internal_id = self.poi2id.get(poi_id, -1)
        
        if internal_id == -1:
            print(f"POI {poi_id} 不在poi2id映射中")
            return [] if not return_scores else []
         # 计算当前模态权重（softmax归一化）
        weights = softmax(self.alphas, dim=0).detach().cpu().numpy()  # 动态权重
        
        
        # 收集所有候选POI(合并三种模态的邻居)
        candidates = set()
        for modal in self.sim_matrices.values():
            if internal_id in modal:
                candidates.update(modal[internal_id].keys())
        
        
        # 计算融合相似度
        scores = []
        for candidate_id in candidates:
            if candidate_id == internal_id:
                continue  # 排除自身
             # 计算各模态相似度
            modal_sims = []
            for idx, modal in enumerate(self.enabled_modals):
                sim = self.sim_matrices[modal].get(internal_id, {}).get(candidate_id, 0.0)
                modal_sims.append(sim)

            # 加权融合（动态权重）
            fused_sim = sum(w * s for w, s in zip(weights, modal_sims))
        
            normalized_sim = self.normalize_sim(fused_sim)  # 归一化到[0,1]
            scores.append((candidate_id, normalized_sim))
        
        # 按相似度排序并取Top-K
        top_items = sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
        
        if return_scores:
            return [(self.id2poi[item_id], score) for item_id, score in top_items]
        return [self.id2poi[item_id] for item_id, _ in top_items]

    def get_alpha_weights(self) -> dict:
        """获取当前各模态的权重(softmax后)"""
        weights = softmax(self.alphas, dim=0).detach().cpu().numpy()
        return {
            'image_weight': float(weights[0]),
            'text_weight': float(weights[1]),
            'meta_weight': float(weights[2])
        }