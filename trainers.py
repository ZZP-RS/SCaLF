# -*- coding: utf-8 -*-

import numpy as np
from tqdm import tqdm


import torch
import torch.nn as nn
from torch.optim import Adam
from modules import NCELoss, NTXent, IntentCLoss
from utils import recall_at_k, ndcg_k, get_metric, nCr, read_user_interactions, check_user_sequence
from utils import recall_at_k, ndcg_k, precision_at_k, mapk, get_metric
from utils import get_cluster_num, IntentClustering  # 新增聚类相关导入

# 新增：计算序列有效长度（排除padding的0值）
# ========== 新增：计算序列有效长度（只加这一个函数） ==========
def get_effective_seq_length(seq_tensor):
    valid_mask = (seq_tensor > 0).long()
    seq_lengths = torch.sum(valid_mask, dim=1)
    return seq_lengths

class Trainer:
    def __init__(self, model, train_dataloader,
                 eval_dataloader,
                 test_dataloader,
                 args):

        self.args = args
        self.cuda_condition = torch.cuda.is_available() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model

        self.total_augmentaion_pairs = nCr(self.args.n_views, 2)  # 值在n_views=2时恒等于1
        # projection head for contrastive learn task
        self.projection = nn.Sequential(nn.Linear(self.args.max_seq_length * self.args.hidden_size, \
                                                  512, bias=False), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                                        nn.Linear(512, self.args.hidden_size, bias=True))
        if self.cuda_condition:
            self.model.cuda()
            self.projection.cuda()
        # Setting the train and test data loader
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader

        # self.data_name = self.args.data_name
        betas = (self.args.adam_beta1, self.args.adam_beta2)
        self.optim = Adam(self.model.parameters(), lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)

        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))

        # 新增：聚类模块初始化
        self.n_clusters = get_cluster_num(train_dataloader.dataset.user_seq, args.tail_ratio)
        self.cluster_module = IntentClustering(self.n_clusters, self.device)
        self.cluster_centers = None
        self.cluster_labels = None

        # 新增：选择对比损失模式（instance/intent/hybrid）
        if self.args.contrast_mode == "hybrid":
            self.cf_criterion = IntentCLoss(self.args.temperature, self.device, mode="hybrid", alpha=self.args.alpha)
        elif self.args.contrast_mode == "intent":
            self.cf_criterion = IntentCLoss(self.args.temperature, self.device, mode="intent")
        else:  # instance
            self.cf_criterion = NCELoss(self.args.temperature, self.device)
        print(f"Contrast Mode: {self.args.contrast_mode}, Loss: {self.cf_criterion.__class__.__name__}")

    def pre_cluster(self):
        """预聚类：在训练前先获取所有训练样本的表征，生成聚类中心"""
        print("===== 开始预聚类 =====")
        self.model.eval()
        all_features = []
        with torch.no_grad():
            for batch in tqdm(self.train_dataloader, desc="Pre-clustering"):
                # 提取batch中的序列特征（适配SASRecModel的输出）
                user_ids, input_ids, target_pos, target_neg, answer = batch[:5]
                if self.cuda_condition:
                    input_ids = input_ids.cuda()
                # 获取序列表征（SASRec的transformer_encoder输出）
                seq_feat = self.model.transformer_encoder(input_ids)  # [batch, max_len, hidden]
                # 池化得到全局表征 [batch, hidden]
                seq_feat = torch.mean(seq_feat, dim=1)
                all_features.append(seq_feat)
        # 合并所有特征并聚类
        all_features = torch.cat(all_features, dim=0)
        self.cluster_labels = self.cluster_module.fit(all_features)
        self.cluster_centers = self.cluster_module.cluster_centers
        print(f"预聚类完成：聚类数={self.n_clusters}, 中心维度={self.cluster_centers.shape}")
        self.model.train()

    def train(self, epoch):
        self.iteration(epoch, self.train_dataloader)

    def valid(self, epoch, full_sort=False):
        return self.iteration(epoch, self.eval_dataloader, full_sort=full_sort, train=False)

    def test(self, epoch, full_sort=False):
        return self.iteration(epoch, self.test_dataloader, full_sort=full_sort, train=False)

    def iteration(self, epoch, dataloader, full_sort=False, train=True):
         # 初始化batch_idx
        batch_idx = 0
        # 原有训练逻辑（保留）
        for batch in tqdm(dataloader, desc=f"Iteration {epoch}"):
            if train:
                self.optim.zero_grad()
            
            if train:
                # train阶段：cur_rec_tensors (user_id, input_ids, target_pos, target_neg, answer) + view1 + view2
                user_ids = batch[0]
                input_ids = batch[1]
                target_pos = batch[2]
                target_neg = batch[3]
                answer = batch[4]
                view1 = batch[5]
                view2 = batch[6]
                print("===== ID检查 =====")
                print("item_embeddings数量:", self.model.item_embeddings.num_embeddings)

                print("input_ids:",
                    input_ids.min().item(),
                    input_ids.max().item())

                print("target_pos:",
                    target_pos.min().item(),
                    target_pos.max().item())

                print("target_neg:",
                    target_neg.min().item(),
                    target_neg.max().item())

                print("view1:",
                    view1.min().item(),
                    view1.max().item())

                print("view2:",
                    view2.min().item(),
                    view2.max().item())
            else:
                # valid/test阶段：仅cur_rec_tensors
                user_ids = batch[0]
                input_ids = batch[1]
                target_pos = batch[2]
                target_neg = batch[3]
                answer = batch[4]
                view1 = input_ids  # dummy view1（和你原始逻辑一致）
                view2 = input_ids  # dummy view2（和你原始逻辑一致）
            if self.cuda_condition:
                input_ids, view1, view2 = input_ids.cuda(), view1.cuda(), view2.cuda()
            # ========== 核心修改：两阶段训练逻辑（仅新增这部分） ==========
            # 阶段1：预训练（epoch < pretrain_epochs）→ 仅用原始序列（input_ids）
            # 阶段2：微调（epoch >= pretrain_epochs）→ 用增强视图（view1/view2）
            if train and epoch < self.args.pretrain_epochs:
                # 预训练阶段：强制使用原始序列，关闭增强
                view1 = input_ids
                view2 = input_ids
            # ========== 核心修改结束 ==========
            # 2. 获取两个增强视图的表征
            feat1 = self.model.transformer_encoder(view1)  # [batch, max_len, hidden]
            feat2 = self.model.transformer_encoder(view2)
            feat1 = torch.mean(feat1, dim=1)  # 池化 [batch, hidden]
            feat2 = torch.mean(feat2, dim=1)
            # 投影头（原有逻辑）
            feat1 = self.projection(feat1.flatten(1))
            feat2 = self.projection(feat2.flatten(1))

            # 3. 计算对比损失
            if self.args.contrast_mode in ["intent", "hybrid"]:
                # 获取当前batch的聚类标签
                start_idx = batch_idx * self.args.batch_size
                end_idx = start_idx + self.args.batch_size
                batch_cluster_labels = self.cluster_labels[start_idx:end_idx]
                batch_cluster_labels = torch.tensor(batch_cluster_labels, device=self.device)
                # 融合聚类的损失
                loss = self.cf_criterion(feat1, feat2, self.cluster_centers, batch_cluster_labels)
            else:
                # 原有实例对比损失
                loss = self.cf_criterion(feat1, feat2)
            
            # 4. 反向传播（原有逻辑）
            if train:
                loss.backward()
                self.optim.step()
            
            batch_idx += 1  # 更新batch索引

        # 原有评估逻辑（保留）
        pred_list = []
        answers = []
        for batch in tqdm(dataloader, desc=f"Evaluation {epoch}"):
            if not train:
                with torch.no_grad():
                    # 原有评估逻辑（略，保留原始代码）
                    pass
        if not train:
            if full_sort:
                return self.get_full_sort_score(epoch, answers, pred_list)
            else:
                return self.get_sample_scores(epoch, pred_list, answers)

    from utils import precision_at_k, mapk

    def get_sample_scores(self, epoch, pred_list, answers=None):
        # 用于Top-1采样评估（每人一个正例）
        pred_list = (-pred_list).argsort().argsort()[:, 0]
        HIT_1, NDCG_1, MRR = get_metric(pred_list, 1)
        HIT_5, NDCG_5, _ = get_metric(pred_list, 5)
        HIT_10, NDCG_10, _ = get_metric(pred_list, 10)

         # 如果有原始答案（多个正例），计算 MAP / Precision
        MAP_10 = 0
        PREC_10 = 0
        if answers is not None:
            MAP_10 = mapk(answers, pred_list.tolist(), 10)
            PREC_10 = precision_at_k(answers, pred_list.tolist(), 10)

        post_fix = {
            "Epoch": epoch,
            "HR@1": '{:.4f}'.format(HIT_1), "NDCG@1": '{:.4f}'.format(NDCG_1),
            "HR@5": '{:.4f}'.format(HIT_5), "NDCG@5": '{:.4f}'.format(NDCG_5),
            "HR@10": '{:.4f}'.format(HIT_10), "NDCG@10": '{:.4f}'.format(NDCG_10),
            "MRR": '{:.4f}'.format(MRR),
            "Precision@10": '{:.4f}'.format(PREC_10),
            "MAP@10": '{:.4f}'.format(MAP_10)
           }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [
            HIT_1, NDCG_1, HIT_5, NDCG_5, HIT_10, NDCG_10, MRR, MAP_10, PREC_10
         ], str(post_fix)

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg, prec, maps = [], [], [], []
        for k in [5, 10, 15, 20,25,30]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
            prec.append(precision_at_k(answers, pred_list, k))
            maps.append(mapk(answers, pred_list, k))

        post_fix = {
            "Epoch": epoch,
            "HR@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "Precision@5": '{:.4f}'.format(prec[0]), "MAP@5": '{:.4f}'.format(maps[0]),
            "HR@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "Precision@10": '{:.4f}'.format(prec[1]), "MAP@10": '{:.4f}'.format(maps[1]),
            "HR@15": '{:.4f}'.format(recall[2]), "NDCG@15": '{:.4f}'.format(ndcg[2]),
            "Precision@15": '{:.4f}'.format(prec[2]), "MAP@15": '{:.4f}'.format(maps[2]),
            "HR@20": '{:.4f}'.format(recall[3]), "NDCG@20": '{:.4f}'.format(ndcg[3]),
            "Precision@20": '{:.4f}'.format(prec[3]), "MAP@20": '{:.4f}'.format(maps[3]),
            "HR@25": '{:.4f}'.format(recall[4]), "NDCG@25": '{:.4f}'.format(ndcg[4]),
            "Precision@25": '{:.4f}'.format(prec[4]), "MAP@25": '{:.4f}'.format(maps[4]),
            "HR@30": '{:.4f}'.format(recall[5]), "NDCG@30": '{:.4f}'.format(ndcg[5]),
            "Precision@30": '{:.4f}'.format(prec[5]), "MAP@30": '{:.4f}'.format(maps[5]),
         }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')

        return [
          recall[1], ndcg[1], prec[1], maps[1]  # 可作为主要参考
         ], str(post_fix)

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        self.model.load_state_dict(torch.load(file_name))

    def cross_entropy(self, seq_out, pos_ids, neg_ids):
        # [batch seq_len hidden_size]
        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)
        # [batch*seq_len hidden_size]
        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))

        seq_emb = seq_out.view(-1, self.args.hidden_size)  # [batch*seq_len hidden_size]
        pos_logits = torch.sum(pos * seq_emb, -1)  # [batch*seq_len]
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0) * self.model.args.max_seq_length).float()  # [batch*seq_len]
        loss = torch.sum(
            - torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget -
            torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)

        return loss

    def predict_sample(self, seq_out, test_neg_sample):
        # [batch 100 hidden_size]
        test_item_emb = self.model.item_embeddings(test_neg_sample)
        # [batch hidden_size]
        test_logits = torch.bmm(test_item_emb, seq_out.unsqueeze(-1)).squeeze(-1)  # [B 100]
        return test_logits

    def predict_full(self, seq_out):
        # [item_num hidden_size]
        test_item_emb = self.model.item_embeddings.weight
        # [batch hidden_size ]
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred


class KECLRecTrainer(Trainer):

    def __init__(self, model,
                 train_dataloader,
                 eval_dataloader,
                 test_dataloader,
                 args,similarity_model=None):
        super(KECLRecTrainer, self).__init__(
            model,
            train_dataloader,
            eval_dataloader,
            test_dataloader,
            args
        )
        # 初始化相似度模型
        self.similarity_model = similarity_model if similarity_model is not None else args.offline_similarity_model

        self.total_augmentaion_pairs = nCr(self.args.n_views, 2)
        # ===================== 自动定义你缺少的 4 个超参数 =====================
        # Beta 分布参数（mixup 用）
        self.args.beta = getattr(self.args, 'beta', 0.5)          # 默认 0.5，最常用
        # 全局混合次数
        self.args.n_whole_level = getattr(self.args, 'n_whole_level', 2)  # 默认混合 2 次
        # aug_mix 损失权重
        self.args.aml_weight = getattr(self.args, 'aml_weight', 0.1)      # 增强混合权重
        # whole_mix 损失权重
        self.args.wml_weight = getattr(self.args, 'wml_weight', 0.1)      # 全局混合权重
        # ====================================================================
        # 2. 保留你原始的投影头
        self.projection = nn.Sequential(
            nn.Linear(self.args.max_seq_length * self.args.hidden_size, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.args.hidden_size, bias=True)
        )
        if self.cuda_condition:
            self.projection.cuda()
        
        # 3. 新增：多模态权重优化器配置（保留你原始逻辑）
        if hasattr(self.similarity_model, 'alphas'):
            print("✅ 使用多模态相似度计算器 (MultiModalSimilarity)")
            self.optim.add_param_group({
                'params': self.similarity_model.alphas,
                'lr': args.lr * 10.0,
                'weight_decay': args.weight_decay
            })
        else:
            print("✅ 使用传统相似度计算器 (OfflineItemSimilarity)")
        
        # 4. 新增：聚类模块初始化（适配长尾场景）
        # --- 核心修改：条件初始化聚类模块 ---
        if self.args.pre_cluster:
            print("🚀 聚类功能已启用")
            self.n_clusters = get_cluster_num(train_dataloader.dataset.user_seq, args.tail_ratio)
            self.cluster_module = IntentClustering(self.n_clusters, self.device)
            # 只有开启聚类才允许使用 intent 或 hybrid 模式
            if self.args.contrast_mode == "hybrid":
                self.cf_criterion = IntentCLoss(self.args.temperature, self.device, mode="hybrid", alpha=self.args.alpha)
            else:
                self.cf_criterion = IntentCLoss(self.args.temperature, self.device, mode="intent")
        else:
            print("🛡️ 聚类功能已禁用，使用基础 NCELoss")
            self.cluster_module = None
            self.cluster_centers = None
            self.cluster_labels = None
            self.cf_criterion = NCELoss(self.args.temperature, self.device)

        # ==================== 新增：Beta 分布（用于 mixup）====================
        self.beta_distribution = torch.distributions.Beta(
            torch.tensor([args.beta]), torch.tensor([args.beta])
        )
        self.n_whole_level = args.n_whole_level  # 混合次数
        # ====================================================================
   
    def pre_cluster(self):
        """新增：预聚类逻辑（训练前生成意图聚类中心）"""
        if not hasattr(self, 'cluster_module') or self.cluster_module is None:
            print("⚠️ 未启用聚类模块，跳过预聚类")
            return
        if not self.args.pre_cluster or self.cluster_module is None:
            print("跳过预聚类：聚类功能未开启。")
            return
        print("===== 开始预聚类 =====")
        self.model.eval()
        all_features = []
        with torch.no_grad():
            # 遍历训练集生成序列特征（适配datasets.py返回的batch结构）
            for batch in tqdm(self.train_dataloader, desc="Pre-clustering"):
                # 解析batch：前5个元素是rec_batch（user_ids, input_ids, target_pos, target_neg, answer），后2个是增强视图
                # 兼容训练集返回的 (*cur_rec_tensors, view1, view2) 结构
                user_ids, input_ids, target_pos, target_neg, answer, view1, view2 = batch
            
                # 设备迁移（保持和训练逻辑一致）
                if self.cuda_condition:
                    input_ids = input_ids.cuda()
            
                # 使用transformer_encoder生成序列特征（和训练时一致）
                seq_feat = self.model.transformer_encoder(input_ids)  # [batch, max_len, hidden]
                seq_feat = torch.mean(seq_feat, dim=1)  # 池化得到全局表征 [batch, hidden]
                all_features.append(seq_feat)
    
        # 合并所有batch的特征并执行聚类
        all_features = torch.cat(all_features, dim=0)
        self.cluster_labels = self.cluster_module.fit(all_features)
        self.cluster_centers = self.cluster_module.cluster_centers
        print(f"✅ 预聚类完成：聚类数={self.n_clusters}, 中心维度={self.cluster_centers.shape}")
        self.model.train()

    # ========================================================================
    # ====================== 【你要的核心功能 1】aug_mix_learning =============
    # ========================================================================
    def aug_mix_learning(self, input_ids, aug_inputs, target_pos, target_neg):
        """原始序列 + 增强序列 混合学习（修复维度异常）"""
        aug_loss = 0.0
        batch_size = input_ids.size(0)
        device = input_ids.device
        max_seq_len = self.args.max_seq_length  # 取配置的固定序列长度（如50）

        # 遍历增强视图
        for aug_seq in aug_inputs:
            aug_seq = aug_seq.to(device)
            print(f"✅ input_ids shape: {input_ids.shape}, aug_seq shape: {aug_seq.shape}")
        
            # 1. 生成权重
            mix_weight = self.beta_distribution.sample((batch_size, 1)).to(device)  # [B,1]
        
            # ===================== 【修复】把 3 维压成 2 维 =====================
            if mix_weight.dim() == 3:
                mix_weight = mix_weight.squeeze(-1)  # 从 [B,1,1] → [B,1]

            # 2. 序列混合：直接乘，不需要 expand！PyTorch 会自动广播
            mixed_seq = mix_weight * input_ids.float() + (1 - mix_weight) * aug_seq.float()
            mixed_seq = mixed_seq.long()  # 序列必须是整数
            print(f"✅ mixed_seq after mix shape: {mixed_seq.shape}")
    
            # 3. 安全压缩
            if mixed_seq.dim() > 2:
                mixed_seq = mixed_seq.squeeze()  # 只压掉多余的1维度
        
            # 确保是 2 维
            if len(mixed_seq.shape) == 1:
                mixed_seq = mixed_seq.unsqueeze(0)
    
            print(f"✅ mixed_seq final shape: {mixed_seq.shape}")
      
            # 5. 调用transformer_encoder
            mixed_out = self.model.transformer_encoder(mixed_seq)

            # 计算损失
            loss = self.cross_entropy(mixed_out, target_pos, target_neg)
            aug_loss += loss

        return aug_loss
    # ========================================================================
    # ====================== 【你要的核心功能 2】whole_mix_learning ============
    # ========================================================================
    def whole_mix_learning(self, seq_out, pos_ids, neg_ids):
        """特征层面 Batch 混合，制造虚拟样本"""
        mix_loss = 0.0
        B, L, D = seq_out.shape

        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)

        for _ in range(self.n_whole_level):
            # 随机打乱样本
            idx_shuffle = torch.randperm(B).to(self.device)

            # 采样混合系数
            alpha = self.beta_distribution.sample((B, 1, 1)).to(self.device)  # [B,1,1]

            # 混合特征
            mixed_seq = alpha * seq_out + (1 - alpha) * seq_out[idx_shuffle]
            mixed_pos = alpha * pos_emb + (1 - alpha) * pos_emb[idx_shuffle]
            mixed_neg = alpha * neg_emb + (1 - alpha) * neg_emb[idx_shuffle]

            # 计算混合损失
            pos_logits = (mixed_seq * mixed_pos).sum(-1)
            neg_logits = (mixed_seq * mixed_neg).sum(-1)

            # ===================== 【修复】维度完全对齐 =====================
            # 保持形状 [B, L]，不乱 view
            istarget = (pos_ids > 0).float()
        
            pos_loss = -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
            neg_loss = -torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget

            # 直接 sum 平均，不需要 view(-1)
            mix_loss += (pos_loss.sum() + neg_loss.sum()) / istarget.sum()

        return mix_loss


    def _one_pair_contrastive_learning(self, inputs,feat_ori,input_ids, batch_idx):
        '''
        contrastive learning given one pair sequences (batch)
        inputs: [batch1_augmented_data, batch2_augmentated_data]
        '''
        

        # --- 第二步：提取两个增强视图的特征 ---
        cl_batch = torch.cat(inputs, dim=0) # 把两个视图拼在一起处理，[2B, L]
        cl_batch = cl_batch.to(self.device)
        cl_sequence_output = self.model.transformer_encoder(cl_batch)
        cl_sequence_pooled = torch.mean(cl_sequence_output, dim=1) # [2B, D]
        
        # 拆回两个视图的特征
        batch_size = cl_batch.shape[0] // 2
        feat_aug1, feat_aug2 = torch.split(cl_sequence_pooled, batch_size) # 分别为 [B, D]

        # --- 第三步：计算融合权重 weight ---
        # 逻辑保持不变：长度越长，原始特征权重越大
       # 2. 计算自适应融合权重[cite: 1]
        # ✅ 修复点：直接使用参数 input_ids，不再引用不存在的 rec_batch
        seq_len = (input_ids > 0).sum(dim=1, keepdim=True).to(self.device)
        max_len = self.args.max_seq_length
        weight = 0.8 * (seq_len / max_len)
        # --- 第四步：双重融合 (核心修改点) ---
        # 视图1 = 原始特征与增强视图1融合
        safe_emb_1 = weight * feat_ori + (1 - weight) * feat_aug1
        # 视图2 = 原始特征与增强视图2融合
        safe_emb_2 = weight * feat_ori + (1 - weight) * feat_aug2
        #safe_emb_1 = 0.5 * feat_ori +0.5 * feat_aug1
        # 视图2 = 原始特征与增强视图2融合
        #safe_emb_2 =0.5 * feat_ori + 0.5 * feat_aug2
        # --- 第五步：返回用于计算 Loss 的元组 ---
        cl_output_slice = (safe_emb_1, safe_emb_2)

    # ===================== 🛠️ 调试打印（只加在这里，不影响任何逻辑）=====================
        if batch_idx % 50 == 0:  # 每50个batch打印一次，避免刷屏
            print(f"\n===== 🔍 BATCH {batch_idx} 权重调试信息 =====")
            print(f"✅ 自适应权重 (前3个): {weight[:3].squeeze().detach().cpu().numpy()}")
            print(f"✅ 单序列增强融合特征 shape: {safe_emb_1.shape}")
    # ====================================================================================
            
            
    # ====================================================================================


         #========== 核心修改：两阶段训练逻辑（仅新增这部分） ==========
        # 预训练阶段（epoch < pretrain_epochs）→ 强制使用原始序列特征
        if hasattr(self.args, 'pretrain_epochs') and batch_idx < self.args.pretrain_epochs:
            cl_output_slice = (cl_output_slice[0], cl_output_slice[0])  # 两个视图都用原始序列
        # ========== 核心修改结束 ==========

         # 2. 计算批次对应的聚类标签
        if self.args.pre_cluster and self.cluster_centers is not None:
            # 聚类逻辑：计算 batch 标签并调用 IntentCLoss
            start_idx = batch_idx * self.args.batch_size
            end_idx = start_idx + feat_ori.shape[0]
            batch_cluster_labels = torch.tensor(self.cluster_labels[start_idx:end_idx], device=self.device)
        
            cl_loss = self.cf_criterion(
                cl_output_slice[0],  # [64, 128]
                cl_output_slice[1],  # [64, 128]
                self.cluster_centers,  # [52, 128]
                batch_cluster_labels   # [64]
            )
        else:
            # 非聚类逻辑：直接计算实例对比损失 (NCELoss)
            cl_loss = self.cf_criterion(cl_output_slice[0], cl_output_slice[1])

        
            

        cl_loss = torch.relu(cl_loss)

        # 处理多模态权重（仅当特征维度匹配时执行）
        if hasattr(self.similarity_model, 'alphas'):
            # 特征维度：128（和预聚类一致）
            total_dim = cl_output_slice[0].shape[1]  # 128
            num_modals = len(self.similarity_model.alphas)
            weights = torch.softmax(self.similarity_model.alphas, dim=0)
        
            # 动态计算模态维度（128维分配给多模态）
            base_dim = total_dim // num_modals
            remainder = total_dim % num_modals
            modal_sizes = [base_dim + 1 if i < remainder else base_dim for i in range(num_modals)]
            assert sum(modal_sizes) == total_dim, f"模态维度总和 {sum(modal_sizes)} 与总维度 {total_dim} 不匹配"

            # 拆分模态特征（基于128维）
            modal_features1, modal_features2 = [], []
            start = 0
            for size in modal_sizes:
                modal_features1.append(cl_output_slice[0][:, start:start+size])
                modal_features2.append(cl_output_slice[1][:, start:start+size])
                start += size

            # 应用模态权重
            weighted_features1 = torch.zeros_like(cl_output_slice[0])
            weighted_features2 = torch.zeros_like(cl_output_slice[1])
            start = 0
            for i in range(num_modals):
                end = start + modal_sizes[i]
                weighted_features1[:, start:end] = weights[i] * modal_features1[i]
                weighted_features2[:, start:end] = weights[i] * modal_features2[i]
                start = end

            # 重新计算带权重的对比损失（维度匹配）
            if self.args.contrast_mode in ["intent", "hybrid"]:
                cl_loss = self.cf_criterion(
                    weighted_features1, 
                    weighted_features2, 
                    self.cluster_centers, 
                    batch_cluster_labels
                )
            else:
                cl_loss = self.cf_criterion(weighted_features1, weighted_features2)

            # 熵正则化
            entropy = -torch.sum(weights * torch.log(weights + 1e-8))
            entropy = torch.clamp(entropy, min=0.0)
            cl_loss += 0.001 * (1 - entropy)

        return cl_loss
    def iteration(self, epoch, dataloader, full_sort=True, train=True):#对比学习部分

        str_code = "train" if train else "test"

        # Setting the tqdm progress bar
        # 🚀【唯一新增改动】：在每一个 Epoch 开始训练之前，自动更新多模态 Top-K 预计算表！
        if train and hasattr(self.similarity_model, 'precompute_topk'):
            # 只有多模态权重 alphas 在训练时，才需要每轮根据最新梯度更新表（耗时仅 0.1s）
            self.similarity_model.precompute_topk(topk=20)
        if train:
            self.model.train()
            rec_avg_loss = 0.0
            cl_individual_avg_losses = [0.0 for i in range(self.total_augmentaion_pairs)]
            cl_sum_avg_loss = 0.0
            cl_avg_loss = 0.0        # 必须先定义！
            aug_avg_loss = 0.0       # 补上
            whole_avg_loss = 0.0     # 补上
            joint_avg_loss = 0.0
            print(f"rec dataset length: {len(dataloader)}")  # batch的数量
            rec_cf_data_iter = tqdm(enumerate(dataloader), total=len(dataloader))
            # 在iteration方法的train分支中，循环前添加：
            print("✅ 调试：dataloader第一个批次结构：")
            first_batch = next(iter(dataloader))
            print(f"批次长度：{len(first_batch)}")
            for idx, elem in enumerate(first_batch):
                print(f"第{idx}个元素 shape: {elem.shape if hasattr(elem, 'shape') else type(elem)}")
            for i, batch in rec_cf_data_iter:
                '''
                rec_batch shape: key_name x batch_size x feature_dim
                cl_batches shape: 
                    list of n_views x batch_size x feature_dim tensors
                    
                '''
                user_ids, input_ids, target_pos, target_neg, answer = batch[:5]  # 推荐任务数据
                view1, view2 = batch[5], batch[6]  # 对比学习的两个增强视图
                # ========== 核心修改：两阶段训练逻辑（仅新增这部分） ==========
                # 预训练阶段（epoch < pretrain_epochs）→ 强制使用原始序列作为增强视图
                if hasattr(self.args, 'pretrain_epochs') and epoch < self.args.pretrain_epochs:
                    view1 = input_ids
                    view2 = input_ids

                print("===== ID检查 =====")
                print("item_embeddings数量:", self.model.item_embeddings.num_embeddings)

                print("input_ids:",
                    input_ids.min().item(),
                    input_ids.max().item())

                print("target_pos:",
                    target_pos.min().item(),
                    target_pos.max().item())

                print("target_neg:",
                    target_neg.min().item(),
                    target_neg.max().item())

                print("view1:",
                    view1.min().item(),
                    view1.max().item())

                print("view2:",
                    view2.min().item(),
                    view2.max().item())
                # ========== 核心修改结束 ==========
                rec_batch = (user_ids, input_ids, target_pos, target_neg, answer)  # 重构rec_batch
                cl_batches = [[view1, view2]]  # 适配原有cl_loss循环逻辑（cl_batches是增强视图对的列表）
                joint_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
                # 0. batch_data will be sent into the device(GPU or CPU)
                rec_batch = tuple(t.to(self.device) for t in rec_batch)
                _, input_ids, target_pos, target_neg, _ = rec_batch
                """
                    example:
                    input_ids: tensor([0, 0, 727, 2722, 1560]), 
                    target_pos: tensor([0, 0, 2722, 1560, 280], device='cuda:0'), 
                    target_neg: tensor([0, 0, 551, 2332, 3287], device='cuda:0')
                """
                # ---------- recommendation task ---------------#
                sequence_output = self.model.transformer_encoder(input_ids)
                rec_loss = self.cross_entropy(sequence_output, target_pos, target_neg)


                # 🔥 新增：获取原始特征作为融合锚点
                # 使用 mean pooling 得到 [batch_size, hidden_units]
                feat_ori = torch.mean(sequence_output, dim=1).detach() 

                # ---------------- 对比学习损失 ----------------
                if self.args.aug_mode == 'full':
                    # ✅ 修改：传入 feat_ori 和 input_ids (用于计算长度权重)
                    cl_loss = self._one_pair_contrastive_learning([view1, view2], feat_ori, input_ids, i)

                elif self.args.aug_mode == 'cl_only':
                    # 消融实验：两个视图都是原始序列，但也进行融合逻辑
                    cl_loss = self._one_pair_contrastive_learning([input_ids, input_ids], feat_ori, input_ids, i)
                print("cl_loss:", cl_loss)
                print("requires_grad:", cl_loss.requires_grad)
                print("view_equal:", torch.equal(view1, view2))

                 # ---------------- 总损失 ----------------
                joint_loss = self.args.rec_weight * rec_loss
                joint_loss += self.args.cf_weight * cl_loss

                

                # 反向传播
                self.optim.zero_grad()
                joint_loss.backward()
                self.optim.step()

                rec_avg_loss += rec_loss.item()
                cl_avg_loss += cl_loss.item()
                joint_avg_loss += joint_loss.item()

                if (i + 1) % 10 == 0 and hasattr(self.similarity_model, 'alphas'):
                    grad = self.similarity_model.alphas.grad
                    if grad is None:
                        print("警告：多模态权重梯度为 None（未参与损失计算）")
                    else:
                        print(f"多模态权重梯度: {grad.detach().cpu().numpy()}")
            if hasattr(self.similarity_model, 'get_alpha_weights'):
                modal_weights = self.similarity_model.get_alpha_weights()
                print(f"\n===== Epoch {epoch+1} 结束 | 模态权重（softmax后）=====")
                print(f"image: {modal_weights['image_weight']:.4f} | text: {modal_weights['text_weight']:.4f} | meta: {modal_weights['meta_weight']:.4f}")

            post_fix = {
                "epoch": epoch,
                "rec_avg_loss": '{:.4f}'.format(rec_avg_loss / len(rec_cf_data_iter)),
                "joint_avg_loss": '{:.4f}'.format(joint_avg_loss / len(rec_cf_data_iter)),
                "cl_avg_loss": '{:.4f}'.format(
                    cl_avg_loss / (len(rec_cf_data_iter) * self.total_augmentaion_pairs)),
            }
            for idx, cl_individual_avg_loss in enumerate(cl_individual_avg_losses):
                post_fix[f'cl_pair_{idx}_loss'] = '{:.4f}'.format(cl_individual_avg_loss / len(rec_cf_data_iter))


            if (epoch + 1) % self.args.log_freq == 0:
                print(str(post_fix))

            with open(self.args.log_file, 'a') as f:
                f.write(str(post_fix) + '\n')

          

        else:
            rec_data_iter = tqdm(enumerate(dataloader),
                                 desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                 total=len(dataloader),
                                 bar_format="{l_bar}{r_bar}")
            self.model.eval()

            pred_list = None

            if full_sort:
                answer_list = None
                for i, batch in rec_data_iter:
                    # 0. batch_data will be sent into the device(GPU or cpu)
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, input_ids, target_pos, target_neg, answers = batch

                    if self.args.tail_test:
                        filtered_user_ids = []
                        filtered_input_ids = []
                        filtered_target_pos = []
                        filtered_target_neg = []
                        filtered_answers = []
                        user_interactions = read_user_interactions(self.args.data_file)
                        for idx, user_id in enumerate(user_ids):
                            flag = check_user_sequence(input_ids[idx], user_interactions, self.args.threshold)
                            if flag:
                                filtered_user_ids.append(user_id)
                                filtered_input_ids.append(input_ids[idx])
                                filtered_answers.append(answers[idx])

                        filtered_user_ids = torch.stack(filtered_user_ids).to('cuda:0')
                        filtered_input_ids = torch.stack(filtered_input_ids).to('cuda:0')
                        filtered_answers = torch.stack(filtered_answers).to('cuda:0')

                        recommend_output = self.model.transformer_encoder(filtered_input_ids)
                        recommend_output = recommend_output[:, -1, :]
                        # recommendation results
                        rating_pred = self.predict_full(recommend_output)

                        rating_pred = rating_pred.cpu().data.numpy().copy()
                        batch_user_index = filtered_user_ids.cpu().numpy()
                        # self.args.train_matrix[batch_user_index].toarray() > 0
                        rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                        # reference: https://stackoverflow.com/a/23734295, https://stackoverflow.com/a/20104162
                        # argpartition T: O(n)  argsort O(nlogn)
                        ind = np.argpartition(rating_pred, -30)[:, -30:]
                        arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                        arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
                        batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]

                        if i == 0:
                            pred_list = batch_pred_list
                            answer_list = filtered_answers.cpu().data.numpy()
                        else:
                            pred_list = np.append(pred_list, batch_pred_list, axis=0)
                            answer_list = np.append(answer_list, filtered_answers.cpu().data.numpy(), axis=0)
                    else:
                        recommend_output = self.model.transformer_encoder(input_ids)

                        recommend_output = recommend_output[:, -1, :]
                        # recommendation results

                        rating_pred = self.predict_full(recommend_output)

                        rating_pred = rating_pred.cpu().data.numpy().copy()
                        batch_user_index = user_ids.cpu().numpy()

                        #rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                        # 在 trainers.py 的 iteration 方法中，rating_pred 赋值后
                        # 在trainers.py的iteration方法中，rating_pred生成后添加
                        
                        # reference: https://stackoverflow.com/a/23734295, https://stackoverflow.com/a/20104162
                        ind = np.argpartition(rating_pred, -50)[:, -50:]
                        arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                        arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
                        batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]
                        if i % 100 == 0:
                            # 取当前 batch 的前 5 个样本打印（避免过长）
                            for sample_idx in range(min(5, len(batch_pred_list))):
                                # 真实目标（answer）
                                true_item = answers[sample_idx].cpu().item() if not self.args.tail_test else filtered_answers[sample_idx].cpu().item()
                                    # 模型推荐的 Top-K 列表（取前 10 个展示）
                                pred_items = batch_pred_list[sample_idx][:10].tolist()
                                 # 检查交集
                                has_intersection = true_item in pred_items
                                    # 打印信息
                                print(f"\n样本 {i*self.args.batch_size + sample_idx} 评估结果：")
                                print(f"真实目标 (answer)：{true_item}")
                                print(f"Top-10 推荐列表：{pred_items}")
                                print(f"是否命中：{has_intersection}")

                        if i == 0:
                            pred_list = batch_pred_list
                            answer_list = answers.cpu().data.numpy()
                        else:
                            pred_list = np.append(pred_list, batch_pred_list, axis=0)
                            answer_list = np.append(answer_list, answers.cpu().data.numpy(), axis=0)
                return self.get_full_sort_score(epoch, answer_list, pred_list)

            else:
                assert "We need full_sort evaluation"
                return 0
