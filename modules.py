# -*- coding:utf-8 -*-

import numpy as np

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class NCELoss(nn.Module):
    """
    Eq. (12): L_{NCE}
    """

    def __init__(self, temperature, device):
        super(NCELoss, self).__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = temperature
        self.cossim = nn.CosineSimilarity(dim=-1).to(self.device)

    # #modified based on impl: https://github.com/ae-foster/pytorch-simclr/blob/dc9ac57a35aec5c7d7d5fe6dc070a975f493c1a5/critic.py#L5
    def forward(self, batch_sample_one, batch_sample_two):
        # 1. 对输入特征做L2归一化，避免相似度数值过大
        batch_sample_one = F.normalize(batch_sample_one, p=2, dim=1)
        batch_sample_two = F.normalize(batch_sample_two, p=2, dim=1)
    
        # 2. 计算相似度矩阵，添加数值截断（防止极端值）
        sim11 = torch.matmul(batch_sample_one, batch_sample_one.T)
        sim22 = torch.matmul(batch_sample_two, batch_sample_two.T)
        sim12 = torch.matmul(batch_sample_one, batch_sample_two.T)
    
        # 截断相似度至[-1, 1]（余弦相似度理论范围）
        sim11 = torch.clamp(sim11, min=-1.0, max=1.0)
        sim22 = torch.clamp(sim22, min=-1.0, max=1.0)
        sim12 = torch.clamp(sim12, min=-1.0, max=1.0)
    
        # 3. 调整温度参数（若原温度过小，建议调大至0.5~1.0）
        temperature = max(self.temperature, 0.5)  # 避免温度过小导致logits爆炸
        sim11 = sim11 / temperature
        sim22 = sim22 / temperature
        sim12 = sim12 / temperature
    
        # 4. 掩码对角线（自身相似度）
        d = sim12.shape[-1]
        mask = torch.eye(d, device=sim11.device, dtype=torch.bool)
        sim11.masked_fill_(mask, float('-inf'))
        sim22.masked_fill_(mask, float('-inf'))
    
        # 5. 拼接logits并计算损失
        raw_scores1 = torch.cat([sim12, sim11], dim=-1)
        raw_scores2 = torch.cat([sim22, sim12.transpose(-1, -2)], dim=-1)
        logits = torch.cat([raw_scores1, raw_scores2], dim=-2)
    
        # 添加epsilon避免softmax数值不稳定
        logits = logits + 1e-10
        # 在NCELoss和NTXent的logits计算后添加
        logits = torch.clamp(logits, min=-1e4, max=1e4)  # 限制范围，避免溢出
         # 打印logits的极值和labels是否合理
        
        labels = torch.arange(2 * d, dtype=torch.long, device=logits.device)
        if torch.rand(1) < 0.01:  # 随机抽样1%的batch打印，避免刷屏
            print(f"NCELoss logits max: {logits.max().item()}, min: {logits.min().item()}")
            print(f"NCELoss labels: {labels[:5]} (前5个)")
    
        nce_loss = self.criterion(logits, labels)
        if nce_loss.item() < 0:
            print(f"异常NCELoss: {nce_loss.item()}")
        
    
        # 确保损失非负（极端情况保护）
        return torch.clamp(nce_loss, min=0.0)


class NTXent(nn.Module):
    """
    Contrastive loss with distributed data parallel support
    code: https://github.com/AndrewAtanov/simclr-pytorch/blob/master/models/losses.py
    """
    LARGE_NUMBER = 1e9

    def __init__(self, tau=1., gpu=None, multiplier=2, distributed=False):
        super().__init__()
        self.tau = tau
        self.multiplier = multiplier
        self.distributed = distributed
        self.norm = 1.

    def forward(self, batch_sample_one, batch_sample_two):
        z = torch.cat([batch_sample_one, batch_sample_two], dim=0)
        n = z.shape[0]
        assert n % self.multiplier == 0

        z = F.normalize(z, p=2, dim=1) / np.sqrt(self.tau)
        logits = z @ z.t()
        logits[np.arange(n), np.arange(n)] = -self.LARGE_NUMBER
        # 在NCELoss和NTXent的logits计算后添加
        logits = torch.clamp(logits, min=-1e4, max=1e4)  # 限制范围，避免溢出

        logprob = F.log_softmax(logits, dim=1)
        # 检查logprob是否有正值（异常）
        if (logprob > 0).any():
            print(f"NTXent logprob存在正值！最大值: {logprob.max().item()}")

        # choose all positive objects for an example, for i it would be (i + k * n/m), where k=0...(m-1)
        m = self.multiplier
        labels = (np.repeat(np.arange(n), m) + np.tile(np.arange(m) * n // m, n)) % n
        # remove labels pointet to itself, i.e. (i, i)
        labels = labels.reshape(n, m)[:, 1:].reshape(-1)
        if (labels >= n).any() or (labels < 0).any():
            print(f"NTXent labels索引异常: {labels[:5]} (前5个)")

        # TODO: maybe different terms for each process should only be computed here...
        loss = -logprob[np.repeat(np.arange(n), m - 1), labels].sum() / n / (m - 1) / self.norm
        if loss.item() < 0:
            print(f"异常NTXent loss: {loss.item()}")
        return loss

class IntentCLoss(nn.Module):
    """
    融合实例对比 + 聚类中心对比的损失
    mode: 
      - instance: 仅实例对比（原有逻辑）
      - intent: 仅聚类中心对比
      - hybrid: 两者加权融合
    """
    def __init__(self, temperature, device, mode="hybrid", alpha=0.5):
        super().__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(device)
        self.temperature = temperature
        self.cossim = nn.CosineSimilarity(dim=-1).to(device)
        self.mode = mode  # instance/intent/hybrid
        self.alpha = alpha  # hybrid模式下实例损失的权重

    def forward(self, feat1, feat2, cluster_centers=None, cluster_labels=None):
        """
        feat1/feat2: [batch, hidden] (hidden=128)
        cluster_centers: [n_clusters, hidden] (52, 128)
        cluster_labels: [batch] (64)
        """
        # 标准化特征（避免维度缩放问题）
        feat1 = F.normalize(feat1, p=2, dim=-1)
        feat2 = F.normalize(feat2, p=2, dim=-1)

        if self.mode == "instance":
            # 实例级对比损失
            sim = self.cossim(feat1, feat2) / self.temperature
            loss = -torch.log(torch.sigmoid(sim) + 1e-8).mean()

        elif self.mode == "intent":
            # 意图级对比损失（基于聚类中心）
            if cluster_centers is None or cluster_labels is None:
                raise ValueError("Intent mode requires cluster_centers and cluster_labels")
            # 获取当前批次的聚类中心 [batch, hidden]
            batch_centers = cluster_centers[cluster_labels]
            # 计算视图与聚类中心的相似度
            sim1 = self.cossim(feat1, batch_centers) / self.temperature
            sim2 = self.cossim(feat2, batch_centers) / self.temperature
            loss = - (torch.log(torch.sigmoid(sim1)) + torch.log(torch.sigmoid(sim2))).mean() / 2

        elif self.mode == "hybrid":
            # 混合损失
            if cluster_centers is None or cluster_labels is None:
                raise ValueError("Hybrid mode requires cluster_centers and cluster_labels")
            # Instance loss
            sim_ins = self.cossim(feat1, feat2) / self.temperature
            loss_ins = -torch.log(torch.sigmoid(sim_ins) + 1e-8).mean()
            # Intent loss
            batch_centers = cluster_centers[cluster_labels]
            sim1 = self.cossim(feat1, batch_centers) / self.temperature
            sim2 = self.cossim(feat2, batch_centers) / self.temperature
            loss_intent = - (torch.log(torch.sigmoid(sim1)) + torch.log(torch.sigmoid(sim2))).mean() / 2
            # 加权融合
            loss = self.alpha * loss_ins + (1 - self.alpha) * loss_intent

        else:
            raise ValueError(f"Invalid contrast mode: {self.mode}")

        return loss
def gelu(x):
    """Implementation of the gelu activation function.
        For information: OpenAI GPT's gelu is slightly different
        (and gives slightly different results):
        0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) *
        (x + 0.044715 * torch.pow(x, 3))))
        Also see https://arxiv.org/abs/1606.08415
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class Embeddings(nn.Module):
    """Construct the embeddings from item, position.
    """

    def __init__(self, args):
        super(Embeddings, self).__init__()

        #self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)  # 不要乱用padding_idx
        fused_embed = np.load("/home/qingjiao/wmy/SALC//POI_data/philadelphia/fused_embedding_pca128.npy")  # (num_items, hidden_size)
        assert fused_embed.shape[0] == args.item_size and fused_embed.shape[1] == args.hidden_size
        self.item_embeddings = nn.Embedding.from_pretrained(torch.tensor(fused_embed, dtype=torch.float), freeze=False, padding_idx=0)

        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)

        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

        self.args = args

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        items_embeddings = self.item_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = items_embeddings + position_embeddings
        # 修改属性
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class SelfAttention(nn.Module):
    def __init__(self, args):
        super(SelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads))
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)

        # 做完self-attention 做一个前馈全连接 LayerNorm 输出
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask):
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        # [batch_size heads seq_len seq_len] scores
        # [batch_size 1 1 seq_len]
        attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        # Fixme
        attention_probs = self.attn_dropout(attention_probs)
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        if isinstance(args.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[args.hidden_act]
        else:
            self.intermediate_act_fn = args.hidden_act

        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

    def forward(self, input_tensor):

        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask):
        attention_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attention_output)
        return intermediate_output


class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer)
                                    for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True):
        all_encoder_layers = []
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers
