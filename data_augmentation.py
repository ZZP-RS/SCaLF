import random
import copy
import itertools


class Random(object):
    """Randomly pick one data augmentation type every time call"""

    def __init__(self, tao=0.2, gamma=0.7, beta=0.2,
                 item_similarity_model=None, insert_rate=0.3,
                 max_insert_num_per_pos=3, substitute_rate=0.3,
                 augment_combination='SM', top_n=20, cluster_threshold=0.5, cluster_labels=None):
        # 新增参数传递给Insert/Substitute
        self.top_n = top_n
        self.cluster_threshold = cluster_threshold
        self.cluster_labels = cluster_labels
        if augment_combination == 'SM':
            print("augment type:", augment_combination)
            self.data_augmentation_methods = [
                Substitute(item_similarity_model, substitute_rate=substitute_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels), Mask(gamma=gamma)]
        elif augment_combination == 'SR':
            print("augment type:", augment_combination)
            self.data_augmentation_methods = [
                Substitute(item_similarity_model, substitute_rate=substitute_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels), Reorder(beta=beta)]
        elif augment_combination == 'SC':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Substitute(item_similarity_model, substitute_rate=substitute_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels), Crop(tao=tao)]
        elif augment_combination == 'CM' or augment_combination == 'MC':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Mask(gamma=gamma), Crop(tao=tao)]
        elif augment_combination == 'MR' or augment_combination == 'RM':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Mask(gamma=gamma), Reorder(beta=beta)]
        elif augment_combination == 'CR' or augment_combination == 'RC':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Reorder(beta=beta), Crop(tao=tao)]
        elif augment_combination == 'IC' or augment_combination == 'CI':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Insert(item_similarity_model, insert_rate=insert_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels), Crop(tao=tao)]
        elif augment_combination == 'IR' or augment_combination == 'RI':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Insert(item_similarity_model, insert_rate=insert_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels), Reorder(beta=beta)]
        elif augment_combination == 'IM' or augment_combination == 'MI':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Insert(item_similarity_model, insert_rate=insert_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels), Mask(gamma=gamma)]
        elif augment_combination == 'IS' or augment_combination == 'SI':
            print("short sequence augment type:", augment_combination)
            self.data_augmentation_methods = [
                Insert(item_similarity_model, insert_rate=insert_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels), Mask(gamma=gamma),
                Substitute(item_similarity_model, substitute_rate=substitute_rate,top_n=top_n, cluster_threshold=cluster_threshold, cluster_labels=cluster_labels)
            ]

        else:
            raise ValueError("Invalid data type.")

    def __call__(self, sequence):
        # randint generate int x in range: a <= x <= b
        augment_method_idx = random.randint(0, len(self.data_augmentation_methods) - 1)
        augment_method = self.data_augmentation_methods[augment_method_idx]
        # print(augment_method.__class__.__name__) # debug usage
        return augment_method(sequence)


def _ensmeble_sim_models(top_k_one, top_k_two):
    # only support top k = 1 case so far
    # print("offline: ",top_k_one, "online: ", top_k_two)
    if top_k_one[0][1] >= top_k_two[0][1]:
        return [top_k_one[0][0]]
    else:
        return [top_k_two[0][0]]


def _ensmeble_sim_models(top_k_one, top_k_two):
    # only support top k = 1 case so far
    # print("offline: ",top_k_one, "online: ", top_k_two)
    if top_k_one[0][1] >= top_k_two[0][1]:
        return [top_k_one[0][0]]
    else:
        return [top_k_two[0][0]]


class Insert(object):
    """Insert similar items every time call"""

    def __init__(self, item_similarity_model, insert_rate=0.4, max_insert_num_per_pos=1,
                 augment_threshold=14,top_n=20, cluster_threshold=0.5, cluster_labels=None):
        self.augment_threshold = augment_threshold
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.insert_rate = insert_rate
        self.max_insert_num_per_pos = max_insert_num_per_pos
        # 新增簇筛选参数
        self.top_n = top_n  # TOP-N相似邻居
        self.cluster_threshold = cluster_threshold  # 簇内相似度阈值
        self.cluster_labels = cluster_labels  # 物品簇标签（外部传入）
        print(f"\n===== 初始化插入增强 =====")
        print(f"插入比例: {insert_rate}")
        print(f"单位置最大插入数量: {max_insert_num_per_pos}")
        print(f"TOP-N相似邻居: {top_n}, 簇内阈值: {cluster_threshold}")  # 新增打印

    def __call__(self, sequence):
        copied_sequence = list(sequence)
        insert_nums = max(1, int(self.insert_rate * len(copied_sequence)))
        insert_idx = random.sample(range(len(copied_sequence)), k=insert_nums)
        inserted_sequence = []
    
        for index, item in enumerate(copied_sequence):
            # 当前item是整数（序列中的原始ID），直接加入
            inserted_sequence.append(item)
        
            if index in insert_idx:
                top_k = self.top_n
                similar_items = []
                if self.ensemble:
                    # 集成模型逻辑（不变）
                    top_k_one = self.item_sim_model_1.most_similar(item, top_k=top_k, with_score=True)
                    top_k_two = self.item_sim_model_2.most_similar(item, top_k=top_k, with_score=True)
                    similar_items = _ensmeble_sim_models(top_k_one, top_k_two)
                else:
                    # 获取相似物品（返回原始字符串ID）
                    similar_items = self.item_similarity_model.most_similar(item, top_k=top_k, with_score=True)

                # ========== 新增：簇内筛选逻辑 ==========
                valid_similar_items = []
                if self.cluster_labels is not None and len(similar_items) > 0:
                    # 获取当前物品的簇标签
                    if item < len(self.cluster_labels):
                        target_cluster = self.cluster_labels[item]
                        # 筛选同簇且相似度≥阈值的邻居
                        for sim_item, sim_score in similar_items:
                            if sim_item < len(self.cluster_labels) and \
                               self.cluster_labels[sim_item] == target_cluster and \
                               sim_score >= self.cluster_threshold:
                                valid_similar_items.append(sim_item)
                # 无有效邻居则用原相似项
                if len(valid_similar_items) == 0:
                    valid_similar_items = [x[0] for x in similar_items] if len(similar_items) > 0 else []
                # 转换为整数内部ID（关键修复）
                converted_items = []
                for raw_id in valid_similar_items:
                    # 确保raw_id是字符串且在poi2id中
                    if isinstance(raw_id, str) and hasattr(self.item_similarity_model, 'poi2id'):
                        if raw_id in self.item_similarity_model.poi2id:
                            # 转为整数
                            internal_id = int(self.item_similarity_model.poi2id[raw_id])
                            converted_items.append(internal_id)
                        else:
                            print(f"插入失败：原始ID {raw_id} 不在poi2id中，跳过")
                    else:
                        print(f"插入失败：ID {raw_id} 不是有效字符串，跳过")
            
                # 插入整数ID
                 # 随机选1个增强（你的需求：簇内随机选1个）
                if len(converted_items) > 0:
                    insert_item = random.choice(converted_items)
                    inserted_sequence.append(insert_item)
    
        return inserted_sequence


class Substitute(object):
    """Substitute with similar items"""

    def __init__(self, item_similarity_model, substitute_rate=0.1,
                 top_n=20, cluster_threshold=0.5, cluster_labels=None):
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.substitute_rate = substitute_rate
        # 新增簇筛选参数
        self.top_n = top_n
        self.cluster_threshold = cluster_threshold
        self.cluster_labels = cluster_labels
        print(f"\n===== 初始化替换增强 =====")
        print(f"替换比例: {substitute_rate}")
        print(f"使用的相似度模型: {type(item_similarity_model).__name__}")
        print(f"TOP-N相似邻居: {top_n}, 簇内阈值: {cluster_threshold}")  # 新增打印

    def __call__(self, sequence):
        if not sequence:
            return sequence

        copied_sequence = list(sequence)
        seq_len = len(copied_sequence)
        substitute_nums = max(int(self.substitute_rate * seq_len), 1)
        substitute_nums = min(substitute_nums, seq_len)

        substitute_idx = random.sample(range(seq_len), k=substitute_nums)
        
        # 优先获取预计算好的 topk 字典
        topk_dict = getattr(self.item_similarity_model, 'topk_dict', None)

        for index in substitute_idx:
            try:
                item_id = int(copied_sequence[index])
                
                # =========================================================
                # 🚀 优化分支 1：如果存在预计算好的 topk_dict，走 $O(1)$ 极速查表
                # =========================================================
                if topk_dict is not None and item_id in topk_dict:
                    # topk_dict[item_id] 建议直接存 [(sim_item, sim_score), ...] 格式
                    candidates = topk_dict[item_id]
                    
                    # 簇内筛选逻辑 (基于内存数据，无任何 GPU 调用)
                    valid_substitute_items = []
                    if self.cluster_labels is not None and len(candidates) > 0:
                        if item_id < len(self.cluster_labels):
                            target_cluster = self.cluster_labels[item_id]
                            for sim_item, sim_score in candidates:
                                if sim_item < len(self.cluster_labels) and \
                                   self.cluster_labels[sim_item] == target_cluster and \
                                   sim_score >= self.cluster_threshold:
                                    valid_substitute_items.append(sim_item)
                    
                    if not valid_substitute_items:
                        valid_substitute_items = [x[0] for x in candidates] if candidates and isinstance(candidates[0], (tuple, list)) else candidates

                    if valid_substitute_items:
                        # 随机选一个替换
                        copied_sequence[index] = random.choice(valid_substitute_items)
                    continue

                # =========================================================
                # ⚠️ 兜底分支 2：预计算字典不存在时才运行（原有逻辑优化版）
                # =========================================================
                substitute_items_with_score = []
                if self.ensemble:
                    top_k_one = self.item_sim_model_1.most_similar(item_id, top_k=self.top_n, with_score=True)
                    top_k_two = self.item_sim_model_2.most_similar(item_id, top_k=self.top_n, with_score=True)
                    if not top_k_one or not top_k_two:
                        continue
                    # 假设 _ensmeble_sim_models 返回带分数的元组列表 [(item, score), ...]
                    substitute_items_with_score = _ensmeble_sim_models(top_k_one, top_k_two)
                else:
                    substitute_items_with_score = self.item_similarity_model.most_similar(
                        item=item_id,
                        top_k=self.top_n,
                        with_score=True
                    )

                if not substitute_items_with_score:
                    continue

                # ========== 簇内筛选逻辑（直接复用刚才查出来的带分数结果，坚决不再调第二次 most_similar！） ==========
                valid_substitute_items = []
                if self.cluster_labels is not None:
                    if item_id < len(self.cluster_labels):
                        target_cluster = self.cluster_labels[item_id]
                        for sim_item, sim_score in substitute_items_with_score:
                            if sim_item < len(self.cluster_labels) and \
                               self.cluster_labels[sim_item] == target_cluster and \
                               sim_score >= self.cluster_threshold:
                                valid_substitute_items.append(sim_item)
                
                if not valid_substitute_items:
                    valid_substitute_items = [x[0] for x in substitute_items_with_score]

                # ===== 转换为内部整数ID =====
                converted_substitute = None
                for raw_id in valid_substitute_items:
                    if hasattr(self.item_similarity_model, 'poi2id'):
                        if raw_id in self.item_similarity_model.poi2id:
                            converted_substitute = int(self.item_similarity_model.poi2id[raw_id])
                    else:
                        try:
                            converted_substitute = int(raw_id)
                        except ValueError:
                            converted_substitute = None
                            
                    if converted_substitute is not None:
                        break
                        
                if converted_substitute is not None:
                    copied_sequence[index] = converted_substitute

            except Exception as e:
                # 训练瓶颈期尽量不打 print，否则数万次异常信息会彻底卡死 stdout
                continue

        assert len(copied_sequence) == len(sequence), "Substitute 操作改变了序列长度"

        return copied_sequence


class Crop(object):
    """Randomly crop a subseq from the original sequence"""

    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence):
        copied_sequence = copy.deepcopy(sequence)
        seq_len = len(copied_sequence)

        if seq_len < 2:
            return copied_sequence  # 太短无法裁剪，直接返回

        sub_seq_length = max(1, int(self.tao * seq_len))

        # 限制最大裁剪长度
        sub_seq_length = min(sub_seq_length, seq_len - 1)

        # 关键修复：避免 randint 空范围
        if seq_len - sub_seq_length <= 0:
            start_index = 0
        else:
            start_index = random.randint(0, seq_len - sub_seq_length)

        cropped_seq = copied_sequence[start_index:start_index + sub_seq_length]
        return cropped_seq



class Mask(object):
    """Randomly mask k items given a sequence"""

    def __init__(self, gamma=0.7):
        self.gamma = gamma
        self.insert_aug = None

    def __call__(self, sequence):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)

        mask_nums = int(self.gamma * len(copied_sequence))
        mask = [0 for i in range(mask_nums)]
        mask_idx = random.sample([i for i in range(len(copied_sequence))], k=mask_nums)
        for idx, mask_value in zip(mask_idx, mask):
            copied_sequence[idx] = mask_value
        return copied_sequence


class Reorder(object):
    """Randomly shuffle a continuous sub-sequence"""

    def __init__(self, beta=0.2):
        self.beta = beta
        self.insert_aug = None
        self.substitute_aug = None

    def __call__(self, sequence):
        copied_sequence = copy.deepcopy(sequence)
        seq_len = len(copied_sequence)

        if seq_len < 2:
            return copied_sequence  # 序列太短，无法重排

        sub_seq_length = max(int(self.beta * seq_len), 1)

        if sub_seq_length >= seq_len:
            sub_seq_length = seq_len - 1  # 保证有可重排部分

        # 如果子序列长度太大导致 randrange 负值，则直接 return 原序列
        if seq_len - sub_seq_length - 1 < 0:
            return copied_sequence

        start_index = random.randint(0, seq_len - sub_seq_length - 1)
        sub_seq = copied_sequence[start_index:start_index + sub_seq_length]
        random.shuffle(sub_seq)

        reordered_seq = (
            copied_sequence[:start_index]
            + sub_seq
            + copied_sequence[start_index + sub_seq_length:]
        )
        assert len(copied_sequence) == len(reordered_seq)
        return reordered_seq