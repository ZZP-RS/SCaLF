# -*- coding: utf-8 -*-
import os
import sys
import numpy as np
import torch
import argparse
from datetime import datetime, timedelta
import logging
import json
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from datasets import RecWithContrastiveLearningDataset
from models import OfflineItemSimilarity, SASRecModel
from trainers import KECLRecTrainer, Trainer
from utils import check_path, set_seed, EarlyStopping, get_threshold_value
from utils import get_user_seqs_rich, generate_soft_mask_matrix_valid, generate_soft_mask_matrix_test
from models import MultiModalSimilarity  # 假设您把新类放在models.py中
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def show_args_info(args):
    print(f"--------------------Configure Info:------------")
    for arg in vars(args):
        value = getattr(args, arg)
        if value is None:
            value = "None"  # 将 None 转为字符串，避免格式化错误
        if isinstance(value, list):
            value_str = str(value)
            print(f"{arg:<30} : {value_str:>35}")
        else:
            print(f"{arg:<30} : {value:>35}")

def identify_long_tail_users_by_user_ratio(user_seq, ratio=0.2):
    user_lengths = [(i, len(seq)) for i, seq in enumerate(user_seq)]
    user_lengths.sort(key=lambda x: x[1])  # 按序列长度升序
    total_interactions = sum([l for _, l in user_lengths])
    cum_sum = 0
    long_tail_user_ids = []
    for uid, length in user_lengths:
        cum_sum += length
        long_tail_user_ids.append(uid)
        if cum_sum >= total_interactions * ratio:
            break
    return set(long_tail_user_ids)

    # 全体训练、长尾测试（长尾用户有 train/valid/test；非长尾用户只有 train）

#全体训练长尾测试
'''
def split_user_sequences(user_seq, long_tail_users):
    train_seq, valid_seq, test_seq = [], [], []
    for uid, seq in enumerate(user_seq):
        if uid in long_tail_users and len(seq) >= 3:
            train_seq.append(seq[:-2])
            valid_seq.append(seq[:-1])
            test_seq.append(seq)
        else:
            train_seq.append(seq)
            valid_seq.append([])  # 非长尾用户无验证
            test_seq.append([])   # 非长尾用户无测试
    return train_seq, valid_seq, test_seq
#全体测试
'''


def split_user_sequences(user_seq, long_tail_users):
    train_seq, valid_seq, test_seq = [], [], []
    for uid, seq in enumerate(user_seq):
        
            train_seq.append(seq[:-2])
            valid_seq.append(seq[:-1])
            test_seq.append(seq)
       
    return train_seq, valid_seq, test_seq


'''# 只保留长尾用户的训练/测试序列,长尾训练长尾测试
def split_user_sequences(user_seq, long_tail_users):
    train_seq, valid_seq, test_seq = [], [], []
    for uid, seq in enumerate(user_seq):
        # 只处理长尾用户，且序列长度至少为3（确保能分割出train/valid/test）
        if uid in long_tail_users and len(seq) >= 3:
            train_seq.append(seq[:-2])  # 训练集：取到倒数第2个元素
            valid_seq.append(seq[:-1])  # 验证集：取到倒数第1个元素
            test_seq.append(seq)        # 测试集：完整序列
        else:
            # 非长尾用户不参与训练和测试，用空序列表示
            train_seq.append([])
            valid_seq.append([])
            test_seq.append([])
    return train_seq, valid_seq, test_seq'''
def main():
    parser = argparse.ArgumentParser()
    # system args
    parser.add_argument('--data_dir', default='/home/qingjiao/wmy/SALC//data/', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--data_name', default='philadelphia', type=str)
    parser.add_argument('--do_eval', action='store_true')
    #0是长长 1是全长 6消融
    parser.add_argument('--model_idx', default=7, type=int, help="model idenfier 10, 20, 30...")
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu_id")
    parser.add_argument('--tail_test', action='store_true')
    parser.add_argument('--random_augment_combination', default='IS', type=str,
                        help='SM SR IR... choose any two operators from them to combine.')
    parser.add_argument('--similarity_model_name', default='cosine_similarity', type=str,
                        help="Method to generate item similarity score. choices: \
                        cosine_similarity, HNSW, Random")
    parser.add_argument('--similarity_model_path', type=str, default=None,
                    help='路径用于保存/加载传统相似度模型（如ItemCF、cosine_similarity）')
    parser.add_argument('--base_augment_type', default='substitute', type=str,
                        help="default data augmentation types. Chosen from: \
                        mask, crop, reorder, substitute, insert, random, \
                        combinatorial_enumerate (for multi-view).")
    parser.add_argument("--tao", type=float, default=0.1, help="crop ratio for crop operator")
    parser.add_argument("--gamma", type=float, default=0.1, help="mask ratio for mask operator")
    parser.add_argument("--beta", type=float, default=0.1, help="reorder ratio for reorder operator")
    parser.add_argument("--substitute_rate", type=float, default=0.1,
                        help="substitute ratio for substitute operator")
    parser.add_argument("--insert_rate", type=float, default=0.1,
                        help="insert ratio for insert operator")
    parser.add_argument("--max_insert_num_per_pos", type=int, default=1,
                        help="maximum insert items per position for insert operator - not studied")
    parser.add_argument('--use_multimodal', action='store_true', help='是否使用多模态相似度')
    parser.add_argument('--image_sim_path', type=str, help='图像相似度矩阵路径')
    parser.add_argument('--text_sim_path', type=str, help='文本相似度矩阵路径')
    parser.add_argument('--meta_sim_path', type=str, help='元数据相似度矩阵路径')
    parser.add_argument('--poi2id_path', type=str, help='POI到ID映射文件路径') 
    parser.add_argument('--enabled_modals', nargs='+', default=[ 'text','meta','image'],
                        help="启用的模态，可选值: image, text, meta")     
              
              

    # contrastive learning task args
    parser.add_argument('--temperature', default=0.5, type=float,
                        help='softmax temperature (default:  1.0) - not studied.')
    parser.add_argument('--n_views', default=2, type=int, metavar='N',
                        help='Number of augmented data for each sequence - not studied.')

    # model args
    parser.add_argument("--model_name", default='KECLSR', type=str)
    parser.add_argument("--hidden_size", type=int, default=128, help="hidden size of transformer model")
    parser.add_argument("--num_hidden_layers", type=int, default=2, help="number of layers")
    parser.add_argument('--num_attention_heads', default=2, type=int)
    parser.add_argument('--hidden_act', default="gelu", type=str)  # gelu relu
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5, help="attention dropout p")
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5, help="hidden dropout p")
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument('--max_seq_length', default=50, type=int)

    # 新增对比损失/聚类参数（保留）
    parser.add_argument('--contrast_mode', default='hybrid', type=str, choices=['instance', 'intent', 'hybrid'])
    parser.add_argument('--alpha', default=0.5, type=float)
    parser.add_argument('--tail_ratio', default=0.2, type=float)
    # main.py 中参数定义处
    parser.add_argument('--pre_cluster', action='store_true', default=True, 
                    help='是否启用预聚类（默认开启）')

    # ========== 仅新增以下参数（不改动任何原有参数） ==========
    # 簇内邻居筛选参数
    parser.add_argument('--top_n_neighbors', type=int, default=20, help='TOP-N相似邻居数量')
    parser.add_argument('--cluster_threshold', type=float, default=0.5, help='簇内相似度阈值')
    # 两阶段训练参数（仅新增，不改动原有epochs）
    parser.add_argument('--pretrain_epochs', type=int, default=20, help='预训练轮数（前N轮仅训练原始序列）')
    
   
    

    # train args
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate of adam")
    parser.add_argument("--batch_size", type=int, default=64, help="number of batch_size")
    parser.add_argument("--epochs", type=int, default=100, help="number of epochs")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--log_freq", type=int, default=1, help="per epoch print res")
    parser.add_argument("--seed", default=2, type=int)
    parser.add_argument("--cf_weight", type=float, default=0.2, \
                        help="weight of contrastive learning task")
    parser.add_argument("--rec_weight", type=float, default=1.0, \
                        help="weight of contrastive learning task")
    parser.add_argument('--aug_mode', type=str, default='full',choices=['none', 'cl_only', 'full'],help='none: 无CL无增强 | cl_only: 只有CL | full: 增强+CL')

    # learning related
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="adam first beta value")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="adam second beta value")
    parser.add_argument('--use_augmentation', default=False, type=bool, 
                    help='是否启用数据增强（预训练阶段关闭，微调阶段开启）')
    args = parser.parse_args()
    args.multimodal_embedding_path = "/home/qingjiao/wmy/SALC//POI_data/philadelphia/fused_embedding_pca128.npy"
    args.image_sim_path = "/home/qingjiao/wmy/SALC//POI_data/philadelphia/similarity_graphs/image_sim.npy"
    args.text_sim_path = "/home/qingjiao/wmy/SALC//POI_data/philadelphia/similarity_graphs/review_sim.npy"
    args.meta_sim_path = "/home/qingjiao/wmy/SALC//POI_data/philadelphia/similarity_graphs/meta_sim.npy"
    args.poi2id_path = "/home/qingjiao/wmy/SALC//POI_data/philadelphia/poi2id.json"
    args.use_multimodal = True  # 设置为True以启用多模态
    set_seed(args.seed)
    check_path(args.output_dir)  # 检查output路径是否存在,不存在则创建
    
    #
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    print("Using Cuda:", torch.cuda.is_available())
    args.data_file = args.data_dir + args.data_name + '.txt'
    args.tail_test = False
    if not args.pre_cluster:
        args.contrast_mode = 'instance'
        print("已禁用聚类，对比模式强制切换为: instance")
    

    


    rich_json_path = "/home/qingjiao/wmy/SALC//POI_data/philadelphia/philadelphia_user_rich_seq.json"
    rich_seqs = get_user_seqs_rich(rich_json_path)
    num_users = len(rich_seqs)

    # 新增：检查缺失的POI ID
    # 1. 提取交互序列中所有POI ID
    user_seq = [[v["item"] for v in user] for user in rich_seqs]  # 已有代码
    all_poi_in_seq = set()
    for seq in user_seq:
        for poi_id in seq:
            all_poi_in_seq.add(str(poi_id))  # 转为字符串，与poi2id的键类型一致

    # 2. 加载poi2id映射
    with open(args.poi2id_path, 'r') as f:
        poi2id = json.load(f)
    id2poi = {int(v): k for k, v in poi2id.items()}  # 内部ID→原始字符串ID

    # 2. 提取交互序列中的数字ID，并转换为“原始字符串ID”（通过id2poi反查）
    all_poi_in_seq = set()
    user_seq = [[v["item"] for v in user] for user in rich_seqs]  # 已有代码
    for seq in user_seq:
        for num_id in seq:
            num_id_int = int(num_id)  # 序列中的ID是数字（如2965）
            # 反查原始字符串ID（如果内部ID存在于id2poi中）
            raw_poi_id = id2poi.get(num_id_int, None)
            if raw_poi_id:
                all_poi_in_seq.add(raw_poi_id)  # 加入原始字符串ID
            else:
                all_poi_in_seq.add(str(num_id_int))  # 找不到则保留数字字符串

    # 3. 对比poi2id的key（原始字符串ID），找出真正缺失的POI
    poi_in_mapping = set(poi2id.keys())
    missing_pois = all_poi_in_seq - poi_in_mapping
    if missing_pois:
        print(f"真正缺失的原始POI ID数量：{len(missing_pois)}")
        print("前10个缺失的原始POI ID：", list(missing_pois)[:10])
    else:
        print("所有POI ID均已匹配，无缺失！")



    multimodal_embed = np.load(args.multimodal_embedding_path)
    args.item_size = multimodal_embed.shape[0]  # 3815，与嵌入维度一致
    max_item_in_embed = args.item_size - 1  # 嵌入的最大物品ID为3814
    args.mask_id = args.item_size  

    valid_rating_matrix = generate_soft_mask_matrix_valid(rich_seqs, num_users, args.item_size,args.data_name)
    test_rating_matrix = generate_soft_mask_matrix_test(rich_seqs, num_users, args.item_size,args.data_name)

    # 抽取纯 POI 序列用于 RecWithContrastiveLearningDataset
    user_seq = [[v["item"] for v in user] for user in rich_seqs]

    # print(user_seq)
    """
    user_seq是交互序列，是一个包含物品ID的整数列表。
        例如，如果用户1的交互序列是 [2, 5, 6]，用户2的交互序列是 [1, 3, 7, 2]，
        那么user_seq就是一个包含这两个列表的列表：[[2, 5, 6], [1, 3, 7, 2]]。
    valid_rating_matrix是不含有最后两个交互物品的01交互矩阵
    test_rating_matrix是不含有最后一个交互物品的01交互矩阵
    """
    '''if args.data_name.lower() in ["new_orleans", "philadelphia"]:
        long_tail_users = identify_long_tail_users_by_user_ratio(user_seq, ratio=0.8)
    else:
        long_tail_users = identify_long_tail_users_by_user_ratio(user_seq, ratio=0.4)
    train_seq, valid_seq, test_seq = split_user_sequences(user_seq, long_tail_users)'''


    long_tail_users = identify_long_tail_users_by_user_ratio(user_seq, ratio=0.2)
    train_seq, valid_seq, test_seq = split_user_sequences(user_seq, long_tail_users)
    print("用户总数:", len(user_seq))
    print("长尾用户数:", len(long_tail_users))

# 检查划分后每个集合中“有效序列”（至少包含两个以上元素）的用户数量
    train_valid = [s for s in train_seq if len(s) >= 1]
    valid_valid = [s for s in valid_seq if len(s) >= 2]
    test_valid  = [s for s in test_seq  if len(s) >= 3]

    print("训练集中有效序列数:", len(train_valid))
    print("验证集中有效序列数:", len(valid_valid))
    print("测试集中有效序列数:", len(test_valid))

    # ??
    #args.item_size = max_item + 1
    # max_item为3706
    #print(f'max_item = {max_item}')  # 3707
    # sys.exit(0)
    
    max_item_in_seq = max([max(seq) for seq in user_seq if len(seq) > 0])
    print("user_seq 中最大 POI id:", max_item_in_seq)

    #args.mask_id = max_item + 1

    args.threshold = get_threshold_value(args.data_file)
    print(f'threshold = {args.threshold}')

    # save model args
    args_str = f'{args.model_name}-{args.data_name}-{args.model_idx}'
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')

    show_args_info(args)

    with open(args.log_file, 'a',encoding='utf-8') as f:
        f.write(str(args) + '\n')
    print(f"识别出的长尾用户数量：{len(long_tail_users)} / {len(user_seq)}")
    with open(args.log_file, 'a',encoding='utf-8') as f:
        f.write(f"识别出的长尾用户数量：{len(long_tail_users)} / {len(user_seq)}\n")
    # set item score in train set to `0` in validation
    args.train_matrix = valid_rating_matrix

    # save model
    checkpoint = args_str + '.pt'
    args.checkpoint_path = os.path.join(args.output_dir, checkpoint)

    # -----------   pre-computation for item similarity   ------------ #
    args.similarity_model_path = os.path.join(args.data_dir, \
                                              args.data_name + '_' + args.similarity_model_name + '_similarity.pkl')
    # ../data/ml-1m_ItemCF_similarity.pkl

    # model_name需要传递对应的相似度查询信息
    '''offline_similarity_model = OfflineItemSimilarity(args, data_file=args.data_file,
                                                     similarity_path=args.similarity_model_path,
                                                     model_name=args.similarity_model_name,
                                                     dataset_name=args.data_name)
    args.offline_similarity_model = offline_similarity_model'''

    if args.use_multimodal:
        similarity_model = MultiModalSimilarity(
            image_sim_path=args.image_sim_path,
            text_sim_path=args.text_sim_path,
            meta_sim_path=args.meta_sim_path,
            poi2id_path=args.poi2id_path,
            device="cuda" if args.cuda_condition else "cpu",
            enabled_modals=args.enabled_modals
        )
        print(f"使用多模态相似度计算器，启用模态: {args.enabled_modals}")
        
        # 🚀【修改点 1】：在此处显式调用预计算，将相似度结果一次性注入内存字典
        print("正在预计算多模态 Top-K 相似邻居表以加速数据增强...")
        similarity_model.precompute_topk(topk=20)
        
    else:
        print("使用传统相似度计算器")
        similarity_model = OfflineItemSimilarity(
            args, 
            data_file=args.data_file,
            similarity_path=args.similarity_model_path,
            model_name=args.similarity_model_name,
            dataset_name=args.data_name
        )
        # 💡【可选补充】：如果传统相似度模型内部也有 precompute_topk 方法，也可在此调用
        if hasattr(similarity_model, 'precompute_topk'):
            similarity_model.precompute_topk(topk=20)

    args.similarity_model = similarity_model
    args.offline_similarity_model = similarity_model
    
    # training data for node classification
    train_dataset = RecWithContrastiveLearningDataset(args, train_seq, data_type='train')
    eval_dataset = RecWithContrastiveLearningDataset(args, valid_seq, data_type='valid',long_tail_user_set=long_tail_users)
    test_dataset = RecWithContrastiveLearningDataset(args, test_seq, data_type='test',long_tail_user_set=long_tail_users)
    print(f"Train Dataset size: {len(train_dataset)}")
    print(f"Valid Dataset size: {len(eval_dataset)}")
    print(f"Test Dataset  size: {len(test_dataset)}")

    # 🚀【修改点 2】：优化 DataLoader 配置，开启多进程数据加载与内存锁页
    # 注意：使用 RandomSampler 时，不能同时传 shuffle=True，保持原来的 sampler 即可
    num_workers = getattr(args, 'num_workers', 4) # 如果 args 没配置，默认开 4 个进程
    
    train_dataloader = DataLoader(
        train_dataset, 
        sampler=RandomSampler(train_dataset), 
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=True
    )
    eval_dataloader = DataLoader(
        eval_dataset, 
        sampler=SequentialSampler(eval_dataset), 
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=True
    )
    test_dataloader  = DataLoader(
        test_dataset, 
        sampler=SequentialSampler(test_dataset),  
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=True
    )


    model = SASRecModel(args=args)

    trainer = KECLRecTrainer(model, train_dataloader, eval_dataloader,
                             test_dataloader, args,similarity_model=similarity_model)
    if args.pre_cluster:
        trainer.pre_cluster()
    if args.do_eval:
        trainer.args.train_matrix = test_rating_matrix
        trainer.load(args.checkpoint_path)
        print(f'Load model from {args.checkpoint_path} for test!')
        scores, result_info = trainer.test(0, full_sort=True)

    else:
        print(f'Train KECLSR')
        early_stopping = EarlyStopping(args.checkpoint_path, patience=50, verbose=True)
        for epoch in range(args.epochs):
            # 阶段1：预训练（仅原始序列，关闭增强）
            if epoch < args.pretrain_epochs:
                trainer.args.use_augmentation = False
                print(f"\n===== 预训练阶段 | Epoch {epoch}/{args.pretrain_epochs-1} =====")
            # 阶段2：微调（融合增强序列，开启增强）
            else:
                trainer.args.use_augmentation = False
                finetune_epoch = epoch - args.pretrain_epochs
                print(f"\n===== 微调阶段 | Epoch {finetune_epoch}/{args.epochs-args.pretrain_epochs-1} =====")
            
            # 原有训练逻辑（仅新增use_augmentation开关，不改动训练核心）
            trainer.train(epoch)
            
            # evaluate on NDCG@20
            scores, _ = trainer.valid(epoch, full_sort=True)
            early_stopping(np.array(scores[-1:]), trainer.model)
            if early_stopping.early_stop:
                print("Early stopping")
                break
        
        trainer.args.train_matrix = test_rating_matrix
        print('---------------Change to test_rating_matrix!-------------------')
        # load the best model
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        scores, result_info = trainer.test(0, full_sort=True)

    print(args_str)
    print(result_info)
    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')


if __name__ == '__main__':
    main()
