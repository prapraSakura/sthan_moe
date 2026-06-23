# # # # ==========================================
# # # # Temporal Transformer + Learnable Structure Selection + RevIN + Multi-Task Decoupling
# # # # Mode: Spatiotemporal Fusion (Parallel Stream) with Decoupling Analysis
# # # # ==========================================

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import pandas as pd
# import numpy as np
# import os
# import random
# import math
# import time
# from torch_geometric.data import HeteroData
# from torch_geometric.transforms import AddMetaPaths
# from torch_geometric.nn import GATConv, Linear
# from torch_geometric.utils import dense_to_sparse
# from torch.utils.data import TensorDataset, DataLoader
# import matplotlib
# matplotlib.use('Agg') 
# import matplotlib.pyplot as plt

# # ==========================================
# # 0. 工具类：归一化与指标计算
# # ==========================================

# def set_seed(seed=42):
#     np.random.seed(seed)
#     random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(seed)
#         torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False

# class StandardScaler:
#     def __init__(self, mean=None, std=None):
#         self.mean = mean
#         self.std = std
#     def fit(self, data):
#         self.mean = data.mean()
#         self.std = data.std()
#     def transform(self, data):
#         return (data - self.mean) / (self.std + 1e-7)
#     def inverse_transform(self, data):
#         if isinstance(data, torch.Tensor):
#             return data * (self.std + 1e-7) + self.mean
#         return data * (self.std + 1e-7) + self.mean

# class MinMaxScaler:
#     def __init__(self, min_val=None, max_val=None):
#         self.min = min_val
#         self.max = max_val
#     def fit(self, data):
#         self.min = data.min()
#         self.max = data.max()
#     def transform(self, data):
#         return (data - self.min) / (self.max - self.min + 1e-7)
#     def inverse_transform(self, data):
#         if isinstance(data, torch.Tensor):
#             return data * (self.max - self.min + 1e-7) + self.min
#         return data * (self.max - self.min + 1e-7) + self.min

# def common_part_commuters(pred: torch.Tensor, true: torch.Tensor, eps=1e-9):
#     pred = F.relu(pred)
#     true = F.relu(true)
#     num = 2.0 * torch.min(pred, true).sum(dim=(-2,-1)) 
#     denom = (pred.sum(dim=(-2,-1)) + true.sum(dim=(-2,-1))) + eps
#     return (num / denom).mean().item()

# def r2_score_tensor(pred: torch.Tensor, true: torch.Tensor, eps=1e-9):
#     pred_v = pred.detach().cpu().numpy().ravel()
#     true_v = true.detach().cpu().numpy().ravel()
#     ss_res = np.sum((true_v - pred_v) ** 2)
#     ss_tot = np.sum((true_v - np.mean(true_v)) ** 2)
#     if ss_tot < eps: return float('nan')
#     return float(1.0 - ss_res / (ss_tot + eps))

# def compute_mae(pred: torch.Tensor, true: torch.Tensor):
#     return torch.abs(pred - true).mean().item()

# def compute_rmse(pred: torch.Tensor, true: torch.Tensor):
#     return torch.sqrt(F.mse_loss(pred, true)).item()

# # ==========================================
# # 1. 核心组件 (RevIN, Attention, PosEncoding, OutflowHead)
# # ==========================================

# class RevIN(nn.Module):
#     def __init__(self, num_features: int, eps=1e-5, affine=True):
#         super(RevIN, self).__init__()
#         self.num_features = num_features
#         self.eps = eps
#         self.affine = affine
#         if self.affine:
#             self._init_params()

#     def _init_params(self):
#         self.affine_weight = nn.Parameter(torch.ones(self.num_features))
#         self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

#     def forward(self, x, mode:str):
#         if mode == 'norm':
#             self._get_statistics(x)
#             x = self._normalize(x)
#         elif mode == 'denorm':
#             x = self._denormalize(x)
#         return x

#     def _get_statistics(self, x):
#         dim2reduce = tuple(range(1, x.ndim-1))
#         self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
#         self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

#     def _normalize(self, x):
#         x = x - self.mean
#         x = x / self.stdev
#         if self.affine:
#             x = x * self.affine_weight + self.affine_bias
#         return x

#     def _denormalize(self, x):
#         if self.affine:
#             x = (x - self.affine_bias) / (self.affine_weight + 1e-10)
#         x = x * self.stdev
#         x = x + self.mean
#         return x

# class OutflowHead(nn.Module):
#     """
#     [新增] 总量预测头：用于预测节点的总流出量
#     """
#     def __init__(self, input_dim: int, hidden_dim: int = 64):
#         super().__init__()
#         self.mlp = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1),
#             nn.Softplus()  # 保证输出非负
#         )

#     def forward(self, x: torch.Tensor):
#         # x: (batch, N, input_dim) -> (batch, N)
#         out = self.mlp(x)
#         return out.squeeze(-1)

# class DynamicPathSelector(nn.Module):
#     def __init__(self, in_channels, num_meta_paths):
#         super().__init__()
#         self.gate = nn.Sequential(
#             nn.Linear(in_channels, in_channels // 2),
#             nn.ReLU(),
#             nn.Linear(in_channels // 2, num_meta_paths),
#             nn.Softmax(dim=-1)
#         )

#     def forward(self, x):
#         return self.gate(x) 

# class SemanticAttention(nn.Module):
#     def __init__(self, in_channels, num_meta_paths, attn_size=128):
#         super().__init__()
#         self.attn_linear = Linear(in_channels, attn_size)
#         self.attn_vec = Linear(attn_size, 1, bias=False)

#     def forward(self, node_embeddings_list, path_weights=None):
#         Z = torch.stack(node_embeddings_list, dim=1) 
#         v = torch.tanh(self.attn_linear(Z))
#         vu = self.attn_vec(v).squeeze(-1) 
        
#         if path_weights is not None:
#             alphas = F.softmax(vu + torch.log(path_weights + 1e-9), dim=-1)
#         else:
#             alphas = F.softmax(vu, dim=-1)
            
#         final_embed = torch.sum(Z * alphas.unsqueeze(-1), dim=1)
#         return final_embed, alphas

# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, dropout=0.1, max_len=5000):
#         super().__init__()
#         self.dropout = nn.Dropout(p=dropout)
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer('pe', pe)

#     def forward(self, x):
#         x = x + self.pe[:x.size(1), :]
#         return self.dropout(x)

# class TemporalTransformer(nn.Module):
#     def __init__(self, in_channels, num_heads=2, num_layers=1, dropout=0.1):
#         super().__init__()
#         self.d_model = in_channels
#         self.pos_encoder = PositionalEncoding(in_channels, dropout)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=in_channels, 
#             nhead=num_heads, 
#             dim_feedforward=in_channels * 2, 
#             dropout=dropout, 
#             batch_first=True
#         )
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

#     def forward(self, src):
#         src = src * math.sqrt(self.d_model)
#         src = self.pos_encoder(src)
#         output = self.transformer_encoder(src)
#         return output[:, -1, :]

# # ==========================================
# # 2. ST_CityHAN
# # ==========================================

# class ST_CityHAN(nn.Module):
#     def __init__(self, meta_paths_dict, in_dims, hidden_channels, out_channels, heads=4, attn_size=128):
#         super().__init__()
#         self.han_module = self.DynamicHANSpatialModule(meta_paths_dict, in_dims, hidden_channels, heads, attn_size)
#         self.temporal_dim = hidden_channels * heads
#         self.temporal_encoder = TemporalTransformer(
#             in_channels=self.temporal_dim, 
#             num_heads=2, 
#             num_layers=1, 
#             dropout=0.1
#         )
#         self.final_projection = Linear(self.temporal_dim, out_channels)
#         self.meta_paths = list(meta_paths_dict.keys())
#         self.complex_meta_paths_dict = meta_paths_dict 

#     class DynamicHANSpatialModule(nn.Module):
#         def __init__(self, meta_paths_dict, in_dims, hidden_channels, heads, attn_size):
#             super().__init__()
#             self.lin_dict = nn.ModuleDict({
#                 'city': Linear(in_dims['city'], hidden_channels),
#                 'province': Linear(in_dims['province'], hidden_channels),
#             })
#             self.gnn_dict = nn.ModuleDict()
#             for rel in meta_paths_dict.keys():
#                 src_type, rel_type, dst_type = rel
#                 if src_type == 'city' and dst_type == 'city':
#                     edge_dim = 1 if rel_type in ['flow', 'baidu'] else None
#                     self.gnn_dict[str(rel)] = GATConv(
#                         (-1, -1), hidden_channels, heads=heads, edge_dim=edge_dim, add_self_loops=False
#                     )
            
#             self.path_selector = DynamicPathSelector(hidden_channels, len(meta_paths_dict))
#             self.semantic_attn = SemanticAttention(hidden_channels * heads, len(meta_paths_dict), attn_size)
#             self.meta_paths = list(meta_paths_dict.keys())
            
#         def forward(self, x_dict, edge_index_dict, edge_attr_dict):
#             x_dict_proj = {k: self.lin_dict[k](v).relu() for k, v in x_dict.items()}
#             current_path_weights = self.path_selector(x_dict_proj['city'])

#             city_embeds = []
#             for rel in self.meta_paths:
#                 if rel[0] == 'city' and rel[-1] == 'city':
#                     h = self.gnn_dict[str(rel)](
#                         (x_dict_proj[rel[0]], x_dict_proj[rel[-1]]), 
#                         edge_index_dict[rel], 
#                         edge_attr_dict.get(rel)
#                     )
#                     city_embeds.append(h)
            
#             return self.semantic_attn(city_embeds, path_weights=current_path_weights)

#     def forward(self, x_series_dict, edge_index_dict, edge_attr_series_dict):
#         if x_series_dict['city'].dim() == 4:
#             B, T, N, F = x_series_dict['city'].shape
#         elif x_series_dict['city'].dim() == 3:
#             x_series_dict = {k: v.unsqueeze(0) for k, v in x_series_dict.items()}
#             edge_attr_series_dict = {k: v.unsqueeze(0) for k, v in edge_attr_series_dict.items()}
#             B, T, N, F = x_series_dict['city'].shape
#         else:
#             raise ValueError("Unexpected input dimension")

#         final_embeds = []
#         device = x_series_dict['city'].device
        
#         for b in range(B):
#             x_series_dict_b = {'city': x_series_dict['city'][b], 'province': x_series_dict['province'][b]} 
#             edge_attr_series_dict_b = {k: v[b] for k, v in edge_attr_series_dict.items()}

#             spatial_outputs = []
#             for t in range(T):
#                 x_dict_t = {'city': x_series_dict_b['city'][t, :], 'province': x_series_dict_b['province'][t, :]}
#                 edge_attr_t = {}
#                 for rel_key, rel_name in self.complex_meta_paths_dict.items():
#                     if rel_name in ['C-F-C', 'C-B-C']:
#                         key_name = rel_key[1]
#                         adj_t = edge_attr_series_dict_b[key_name][t]
#                         src, dst = edge_index_dict[rel_key]
#                         edge_attr_t[rel_key] = adj_t[src, dst].unsqueeze(1)
                
#                 h_t, _ = self.han_module(x_dict_t, edge_index_dict, edge_attr_t)
#                 spatial_outputs.append(h_t)

#             spatial_features = torch.stack(spatial_outputs, dim=0) # (T, N, D)
#             spatial_features = spatial_features.permute(1, 0, 2)   # (N, T, D)
            
#             transformer_out = self.temporal_encoder(spatial_features) 
#             final_embeds.append(self.final_projection(transformer_out))

#         return torch.stack(final_embeds, dim=0)

# # ==========================================
# # 3. MoEGravityHead & Wrapper
# # ==========================================

# class MoEGravityHead(nn.Module):
#     def __init__(self, emb_dim: int, pre_len: int = 1, hidden_dims=[256,128],
#                  use_static_feats=False, static_dim=0, dropout=0.3, num_experts=2,
#                  gate_hidden=64, gate_temp=1.0):
#         super().__init__()
#         self.emb_dim = emb_dim
#         self.pre_len = pre_len
#         self.num_experts = num_experts
#         self.gate_temp = gate_temp
#         pair_dim = emb_dim * 2 + 1 
#         self.experts = nn.ModuleList()
#         for _ in range(num_experts):
#             dims = [pair_dim] + hidden_dims + [pre_len]
#             mlp_layers = []
#             for i in range(len(dims) - 1):
#                 mlp_layers.append(nn.Linear(dims[i], dims[i+1]))
#                 if i < len(dims) - 2:
#                     mlp_layers.append(nn.LeakyReLU())
#                     mlp_layers.append(nn.Dropout(dropout))
#             self.experts.append(nn.Sequential(*mlp_layers))
#         self.gate_net = nn.Sequential(
#             nn.Linear(pair_dim, gate_hidden), 
#             nn.ReLU(), 
#             nn.Linear(gate_hidden, num_experts)
#             )

#     def forward(self, node_emb, dist_mat, origin_totals=None):
#         b, N, emb = node_emb.shape
#         device = node_emb.device

#         dist = dist_mat.to(device).unsqueeze(0).unsqueeze(-1).expand(b, N, N, 1)
#         hi = node_emb.unsqueeze(2).expand(-1, -1, N, -1)
#         hj = node_emb.unsqueeze(1).expand(-1, N, -1, -1)

#         pair = torch.cat([hi, hj, dist], dim=-1)
#         pair_flat = pair.reshape(b * N * N, -1)

#         gate_w = F.softmax(self.gate_net(pair_flat) / (self.gate_temp + 1e-9), dim=-1).reshape(b, N, N, self.num_experts)
        
#         expert_logits_list = []
#         for k in range(self.num_experts):
#             out_k = self.experts[k](pair_flat).reshape(b, N, N, self.pre_len).permute(0, 3, 1, 2)
#             expert_logits_list.append(out_k)
#         expert_stack = torch.stack(expert_logits_list, dim=-1)
#         combined_logits = (expert_stack * gate_w.unsqueeze(1)).sum(dim=-1)
#         probs = F.softmax(combined_logits, dim=-1)
#         if origin_totals is not None:
#             totals = origin_totals.unsqueeze(-1) if origin_totals.dim() == 3 else origin_totals.unsqueeze(1).expand(-1, self.pre_len, -1).unsqueeze(-1)
#             return probs * totals
#         return probs

# class ST_CityHAN_Gravity(nn.Module):
#     def __init__(self, st_han_model, gravity_head, num_node_features, hidden_dim_for_outflow=64):
#         super().__init__()
#         self.encoder = st_han_model
#         self.decoder = gravity_head
#         self.revin = RevIN(num_node_features, affine=True)
#         # [新增] 初始化 OutflowHead
#         # 注意：ST_CityHAN 的输出维度是 64 (out_channels)
#         self.outflow_head = OutflowHead(input_dim=64, hidden_dim=hidden_dim_for_outflow)

#     def forward(self, x_series_dict, edge_index_dict, edge_attr_series_dict, dist_mat, origin_totals=None):
#         x_series_dict['city'] = self.revin(x_series_dict['city'], 'norm')
        
#         node_emb = self.encoder(x_series_dict, edge_index_dict, edge_attr_series_dict)
        
#         # [新增] 1. 预测流出总量 (Batch, N)
#         pred_totals = self.outflow_head(node_emb)
        
#         # [修改] 2. 预测分布概率 (不传入 origin_totals, 只返回概率)
#         pred_probs = self.decoder(node_emb, dist_mat, origin_totals=None)
        
#         # [新增] 3. 结合两者生成最终流量
#         # pred_probs: (B, T, N, N) 或 (B, N, N)
#         if pred_probs.dim() == 4: 
#             totals_expanded = pred_totals.unsqueeze(1).unsqueeze(-1) # (B, 1, N, 1)
#         else: 
#             totals_expanded = pred_totals.unsqueeze(-1).unsqueeze(-1) # (B, N, 1)
        
#         pred_flows = pred_probs * totals_expanded
        
#         return pred_flows, pred_totals, pred_probs

# # ==========================================
# # 4. 数据生成与评估函数
# # ==========================================

# def generate_dataset_normalized(node_data, edge_data, baidu_index, seq_len, pre_len, train_ratio=0.8, val_ratio=0.2):
#     T, num_nodes, _ = node_data.shape
#     train_end = int(T * train_ratio)
#     raw_train_node, raw_val_node = node_data[:train_end], node_data[train_end:]
#     raw_train_edge, raw_val_edge = edge_data[:train_end], edge_data[train_end:]
#     raw_train_baidu, raw_val_baidu = baidu_index[:train_end], baidu_index[train_end:]
    
#     scaler_node = StandardScaler()
#     scaler_node.fit(raw_train_node)
#     scaler_flow = MinMaxScaler()
#     scaler_flow.fit(raw_train_edge)
#     scaler_baidu = MinMaxScaler()
#     scaler_baidu.fit(raw_train_baidu)
    
#     norm_train_node, norm_val_node = scaler_node.transform(raw_train_node), scaler_node.transform(raw_val_node)
#     norm_train_edge, norm_val_edge = scaler_flow.transform(raw_train_edge), scaler_flow.transform(raw_val_edge)
#     norm_train_baidu, norm_val_baidu = scaler_baidu.transform(raw_train_baidu), scaler_baidu.transform(raw_val_baidu)
    
#     def create_sequences(node, edge, baidu):
#         X, Y, B, F_in = [], [], [], []
#         for i in range(len(node) - seq_len - pre_len + 1):
#             X.append(node[i : i + seq_len])
#             Y.append(edge[i + seq_len : i + seq_len + pre_len])
#             B.append(baidu[i : i + seq_len])
#             F_in.append(edge[i : i + seq_len])
#         return np.array(X), np.array(Y), np.array(B), np.array(F_in)

#     t_X, t_Y, t_B, t_F = create_sequences(norm_train_node, norm_train_edge, norm_train_baidu)
#     v_X, v_Y, v_B, v_F = create_sequences(norm_val_node, norm_val_edge, norm_val_baidu)
#     return {'train': (t_X, t_Y, t_B, t_F), 'val': (v_X, v_Y, v_B, v_F)}, {'node': scaler_node, 'flow': scaler_flow, 'baidu': scaler_baidu}

# def evaluate_dataset(model, dataloader, device, scalers, edge_index_dict, dist_tensor, prov_tensor, num_provinces):
#     model.eval()
#     all_preds_real, all_trues_real = [], []
#     scaler_flow = scalers['flow']
#     with torch.no_grad():
#         for batch_X, batch_Y, batch_B, batch_F in dataloader:
#             origin_totals = batch_Y.sum(dim=-1)
#             origin_totals_input = origin_totals[:,0,:] if batch_Y.shape[1] == 1 else origin_totals
#             batch_x_series = {'city': batch_X, 'province': prov_tensor[:batch_X.shape[1], :num_provinces, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)}
#             batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
#             # [修改] 解包三个返回值
#             pred_flows, pred_totals, pred_probs = model(
#                 batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                 dist_tensor, origin_totals=None # 评估时也不用真实总量
#             )
            
#             all_preds_real.append(scaler_flow.inverse_transform(pred_flows))
#             all_trues_real.append(scaler_flow.inverse_transform(batch_Y))
            
#     final_pred, final_true = torch.cat(all_preds_real, dim=0), torch.cat(all_trues_real, dim=0)
#     return {'MAE': compute_mae(final_pred, final_true), 
#             'RMSE': compute_rmse(final_pred, final_true), 
#             'R2': r2_score_tensor(final_pred, final_true), 
#             'CPC': common_part_commuters(final_pred, final_true)}, final_pred, final_true

# def save_decoupling_data(model, dataloader, device, scalers, edge_index_dict, dist_tensor, prov_tensor, num_provinces, num_nodes, save_path):
#     """
#     [新增] 保存解耦分析数据的函数
#     """
#     model.eval()
#     results = []
#     scaler_flow = scalers['flow']
    
#     # 获取 Scaler 的参数用于手动反归一化 Total
#     if hasattr(scaler_flow, 'min') and hasattr(scaler_flow, 'max'):
#         sc_min = float(scaler_flow.min)
#         sc_max = float(scaler_flow.max)
#     else:
#         # Fallback for StandardScaler or simple arrays (assuming MinMax logic in generate_dataset)
#         sc_min = 0.0
#         sc_max = 1.0
        
#     with torch.no_grad():
#         batch_idx = 0
#         for batch_X, batch_Y, batch_B, batch_F in dataloader:
#             batch_x_series = {'city': batch_X, 'province': prov_tensor[:batch_X.shape[1], :num_provinces, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)}
#             batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
#             # 1. 模型预测
#             pred_flows_norm, pred_totals_norm, pred_probs = model(
#                 batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                 dist_tensor, origin_totals=None
#             )
            
#             # 2. 反归一化
#             # 真实流量
#             true_flows_real = scaler_flow.inverse_transform(batch_Y) # (B, 1, N, N)
#             if true_flows_real.dim() == 4: true_flows_real = true_flows_real.squeeze(1)
            
#             # 预测流量
#             pred_flows_real = scaler_flow.inverse_transform(pred_flows_norm) # (B, 1, N, N)
#             if pred_flows_real.dim() == 4: pred_flows_real = pred_flows_real.squeeze(1)
            
#             # 真实总量 (对真实流量求和)
#             true_totals_real = true_flows_real.sum(dim=-1) # (B, N)
            
#             # 预测总量 (手动反归一化)
#             # 公式: real_sum = norm_sum * (max - min) + N * min
#             # 这里的 scale_factor 是 scaler_flow 的缩放因子 (max - min)
#             scale_factor = sc_max - sc_min + 1e-7
#             pred_totals_real = pred_totals_norm * scale_factor + (num_nodes * sc_min)
            
#             # 真实概率
#             true_probs = true_flows_real / (true_totals_real.unsqueeze(-1) + 1e-9)
            
#             # 3. 收集数据
#             B_size, N, _ = pred_flows_real.shape
            
#             # CPU numpy conversion
#             p_flow = pred_flows_real.cpu().numpy()
#             t_flow = true_flows_real.cpu().numpy()
#             p_total = pred_totals_real.cpu().numpy()
#             t_total = true_totals_real.cpu().numpy()
#             p_prob = pred_probs.cpu().numpy()
#             t_prob = true_probs.cpu().numpy()
            
#             # 处理 pred_probs 的维度，可能是 (B, 1, N, N)
#             if p_prob.ndim == 4: p_prob = p_prob.squeeze(1)
#             if t_prob.ndim == 4: t_prob = t_prob.squeeze(1)

#             for b in range(B_size):
#                 # 简化的时间步 ID
#                 time_step_id = batch_idx * B_size + b 
#                 for i in range(N):
#                     for j in range(N):
#                         results.append({
#                             'time_step': time_step_id,
#                             'origin_idx': i,
#                             'dest_idx': j,
#                             'true_total': float(t_total[b, i]),
#                             'pred_total': float(p_total[b, i]),
#                             'true_prob': float(t_prob[b, i, j]),
#                             'pred_prob': float(p_prob[b, i, j]),
#                             'true_flow': float(t_flow[b, i, j]),
#                             'pred_flow': float(p_flow[b, i, j])
#                         })
#             batch_idx += 1

#     df = pd.DataFrame(results)
#     df.to_csv(save_path, index=False)
#     print(f"Decoupling analysis data saved to {save_path}")
#     print(f"Data shape: {df.shape}")

# # ==========================================
# # 5. 主程序
# # ==========================================

# if __name__ == "__main__":
#     data_dir = "./data"
#     best_dir = "./data/best_models_sthan_revin_2024"
#     plot_dir = "./data/plots_sthan_revin_2024"
#     os.makedirs(best_dir, exist_ok=True); os.makedirs(plot_dir, exist_ok=True)
#     set_seed(42)

#     try:
#         # df_adj = pd.read_csv(os.path.join(data_dir, "csj_adj.csv"), header=None)
#         # df_edge = pd.read_csv(os.path.join(data_dir, "csj_edge.csv"), header=None)
#         # df_index = pd.read_csv(os.path.join(data_dir, "csj_index.csv"), header=None)
#         # df_node = pd.read_csv(os.path.join(data_dir, "csj_node.csv"), header=None)
#         # df_province = pd.read_csv(os.path.join(data_dir, "csj_province.csv"), header=None)
#         # coords_df = pd.read_csv(os.path.join(data_dir, "csj_coords.csv"), header=None).values.astype(np.float32)
#         df_adj = pd.read_csv(os.path.join(data_dir, "csj_adj_2024.csv"), header=None)
#         df_edge = pd.read_csv(os.path.join(data_dir, "csj_edge_2024.csv"), header=None)
#         df_index = pd.read_csv(os.path.join(data_dir, "csj_index_2024.csv"), header=None)
#         df_node = pd.read_csv(os.path.join(data_dir, "csj_node_2024.csv"), header=None)
#         df_province = pd.read_csv(os.path.join(data_dir, "csj_province_2024.csv"), header=None)
#         coords_df = pd.read_csv(os.path.join(data_dir, "csj_coords_2024.csv"), header=None).values.astype(np.float32)
#     except FileNotFoundError:
#         print("Data files not found, please check path.")
#         exit()

#     NUM_CITIES = df_adj.shape[0]
#     TIME_STEPS = 72
#     NUM_PROVINCES = 4

#     # NumPy Reshape
#     node_data_np = df_node.values.reshape(TIME_STEPS, NUM_CITIES, -1)
#     edge_data_np = df_edge.values.reshape(TIME_STEPS, NUM_CITIES, NUM_CITIES)
#     baidu_index_np = df_index.values.reshape(TIME_STEPS, NUM_CITIES, NUM_CITIES)
    
#     total_prov_rows = df_province.values.shape[0]
#     prov_time_steps = 24
#     province_data_np = df_province.values.reshape(prov_time_steps, NUM_PROVINCES, -1)

#     adj_matrix = torch.from_numpy(df_adj.values).float()
#     flow_edge_index, _ = dense_to_sparse((adj_matrix > 0.01).float())
#     city_to_prov_idx = torch.randint(0, NUM_PROVINCES, (NUM_CITIES,))
#     city_to_prov = torch.stack([torch.arange(NUM_CITIES), city_to_prov_idx], dim=0)
    
#     edge_index_dict = {
#         ('city', 'flow', 'city'): flow_edge_index,
#         ('city', 'baidu', 'city'): flow_edge_index,
#         ('city', 'belongs_to', 'province'): city_to_prov,
#         ('province', 'has', 'city'): city_to_prov.flip([0]),
#     }
    
#     data_tmp = HeteroData()
#     data_tmp['city'].num_nodes = NUM_CITIES 
#     data_tmp['province'].num_nodes = NUM_PROVINCES 
#     for k, v in edge_index_dict.items(): data_tmp[k].edge_index = v
#     transform = AddMetaPaths([[('city', 'belongs_to', 'province'), ('province', 'has', 'city')]])
#     data_tmp = transform(data_tmp)
#     edge_index_dict[('city', 'metapath_0', 'city')] = data_tmp[('city', 'metapath_0', 'city')].edge_index

#     META_PATHS_COMPLEX = {
#         ('city', 'flow', 'city'): 'C-F-C',
#         ('city', 'baidu', 'city'): 'C-B-C',
#         ('city', 'metapath_0', 'city'): 'C-P-C', 
#     }
    
#     def haversine(coords):
#         R = 6371.0; lat, lon = np.radians(coords[:,0]), np.radians(coords[:,1])
#         N = coords.shape[0]; d = np.zeros((N,N), dtype=np.float32)
#         for i in range(N):
#             dlat, dlon = lat - lat[i], lon - lon[i]
#             a = np.sin(dlat/2)**2 + np.cos(lat[i])*np.cos(lat)*np.sin(dlon/2)**2
#             d[i,:] = R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1-a+1e-12)))
#         return d
#     dist_mat = haversine(coords_df)

#     # Dataset
#     SEQ_LEN, PRE_LEN = 4, 1
#     EPOCHS = 500
#     dataset_dict, scalers = generate_dataset_normalized(node_data_np, edge_data_np, baidu_index_np, SEQ_LEN, PRE_LEN)
#     train_X, train_Y, train_B, train_F = dataset_dict['train']
#     val_X, val_Y, val_B, val_F = dataset_dict['val']
#     scaler_flow = scalers['flow']
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     edge_index_dict = {k: v.to(device) for k, v in edge_index_dict.items() if isinstance(v, torch.Tensor)}
#     dist_tensor = torch.from_numpy(dist_mat).float().to(device)
    
#     train_tensors = [torch.from_numpy(arr).float().to(device) for arr in [train_X, train_Y, train_B, train_F]]
#     val_tensors = [torch.from_numpy(arr).float().to(device) for arr in [val_X, val_Y, val_B, val_F]]
    
#     scaler_prov = StandardScaler(); scaler_prov.fit(province_data_np)
#     prov_feat_tensor = torch.from_numpy(scaler_prov.transform(province_data_np)).float().to(device)
#     if prov_feat_tensor.shape[0] < TIME_STEPS: prov_feat_tensor = prov_feat_tensor.repeat(int(TIME_STEPS/prov_feat_tensor.shape[0])+1, 1, 1)

#     # Model
#     st_encoder = ST_CityHAN(META_PATHS_COMPLEX, {'city': train_X.shape[-1], 'province': province_data_np.shape[-1]}, 128, 64, heads=2)
#     gravity_decoder = MoEGravityHead(64, PRE_LEN, [256, 128], num_experts=2)
#     full_model = ST_CityHAN_Gravity(st_encoder, gravity_decoder, num_node_features=train_X.shape[-1]).to(device)
#     optimizer = torch.optim.Adam(full_model.parameters(), lr=0.0004, weight_decay=6e-8)
    
#     train_dataloader = DataLoader(TensorDataset(*train_tensors), batch_size=8, shuffle=True)
#     val_dataloader = DataLoader(TensorDataset(*val_tensors), batch_size=8, shuffle=False)

#     print(f"\n--- 开始训练 (Multi-Task Decoupled Mode) ---")
#     best_val_cpc = -1.0
#     train_loss_history = []
#     val_loss_history = []
#     total_start_time = time.time()
    
#     for epoch in range(1, EPOCHS + 1):
#         # 1. Training Phase
#         epoch_start_time = time.time()
#         full_model.train()
#         train_losses = []
        
#         for batch_X, batch_Y, batch_B, batch_F in train_dataloader:
#             optimizer.zero_grad()
            
#             batch_x_series = {
#                 'city': batch_X, 
#                 'province': prov_feat_tensor[:batch_X.shape[1], :NUM_PROVINCES, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)
#             }
#             batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
#             # [修改] 接收三个输出
#             # pred_flows: 最终预测流量
#             # pred_totals: 预测的流出总量
#             pred_flows, pred_totals, _ = full_model(
#                 batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                 dist_tensor, origin_totals=None
#             )
#             target_norm = batch_Y
            
#             # [修改] 计算真实总量 (Batch, N)
#             # batch_Y 是归一化的，直接求和作为归一化空间下的 target
#             true_totals = batch_Y.sum(dim=-1)
#             if true_totals.dim() == 3: true_totals = true_totals.squeeze(1)
            
#             # [修改] 多任务 Loss
#             # 1. 流量 Loss
#             loss_od = F.mse_loss(pred_flows, target_norm)
#             # 2. 总量 Loss
#             loss_total = F.mse_loss(pred_totals, true_totals)
            
#             train_loss = loss_od + 10.0 * loss_total # 1:1 权重
            
#             train_loss.backward()
#             optimizer.step()
#             train_losses.append(train_loss.item())

#         avg_train_loss = float(np.mean(train_losses))
#         train_loss_history.append(avg_train_loss)

#         # 2. Validation Phase
#         full_model.eval()
#         val_losses = []
#         cpc_list = []
#         r2_list = []
        
#         with torch.no_grad():
#             for batch_X, batch_Y, batch_B, batch_F in val_dataloader:
#                 batch_x_series = {
#                     'city': batch_X, 
#                     'province': prov_feat_tensor[:batch_X.shape[1], :NUM_PROVINCES, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)
#                 }
#                 batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
                
#                 # 预测
#                 pred_flows, _, _ = full_model(
#                     batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                     dist_tensor, origin_totals=None
#                 )
#                 target_norm = batch_Y
                
#                 # 计算 Loss (仅用 OD Loss 评估 Best Model)
#                 val_loss = F.mse_loss(pred_flows, target_norm)
#                 val_losses.append(val_loss.item())
                
#                 # 指标计算
#                 pred_real = scaler_flow.inverse_transform(pred_flows)
#                 target_real = scaler_flow.inverse_transform(target_norm)
                
#                 cpc_list.append(common_part_commuters(pred_real, target_real))
#                 r2_list.append(r2_score_tensor(pred_real, target_real))

#         avg_val_loss = np.mean(val_losses) if val_losses else 0.0
#         avg_val_cpc = np.nanmean(cpc_list) if cpc_list else 0.0
#         avg_val_r2 = np.nanmean([v for v in r2_list if not np.isnan(v)]) if r2_list else 0.0
#         val_loss_history.append(avg_val_loss)
#         epoch_time = time.time() - epoch_start_time
#         print(f"Epoch [{epoch}/{EPOCHS}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Val CPC: {avg_val_cpc:.4f} | Val R2: {avg_val_r2:.4f} | Time: {epoch_time:.2f}s")

#         if avg_val_cpc > best_val_cpc:
#             best_val_cpc = avg_val_cpc
#             torch.save(full_model.state_dict(), os.path.join(best_dir, "best_st_han_decoupled.pth"))
            
#     total_time = time.time() - total_start_time
    
#     # Plotting
#     plt.figure(figsize=(10, 5))
#     plt.plot(range(1, EPOCHS + 1), train_loss_history, label='Train Loss')
#     plt.plot(range(1, EPOCHS + 1), val_loss_history, label='Val Loss')
#     plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
#     plt.savefig(os.path.join(plot_dir, 'loss_curve_decoupled.png'))
#     plt.close()
    
#     print(f"训练完成，最佳验证 CPC: {best_val_cpc:.4f}")

#     # --- Final Evaluation ---
#     print("\n" + "="*40)
#     print("=== 最终模型评估 (Real Scale - Best Model) ===")
#     print("="*40)
    
#     best_model_path = os.path.join(best_dir, "best_st_han_decoupled.pth")
#     if os.path.exists(best_model_path):
#         print(f"加载最佳模型权重: {best_model_path}")
#         full_model.load_state_dict(torch.load(best_model_path, map_location=device))
#     else:
#         print("未找到最佳模型文件，使用当前模型进行评估。")

#     # 1. 评估验证集指标
#     val_metrics, val_preds_real, val_trues_real = evaluate_dataset(
#         full_model, val_dataloader, device, scalers, 
#         edge_index_dict, dist_tensor, prov_feat_tensor, NUM_PROVINCES
#     )
#     print(f"\n[验证集结果 (Real Scale)]:")
#     print(f"MAE : {val_metrics['MAE']:.4f}")
#     print(f"RMSE: {val_metrics['RMSE']:.4f}")
#     print(f"R2  : {val_metrics['R2']:.4f}")
#     print(f"CPC : {val_metrics['CPC']:.4f}")

#     # 2. [新增] 保存解耦分析数据
#     print("\n" + "="*40)
#     print("=== 保存解耦分析数据 (Decoupling Analysis) ===")
#     print("="*40)
#     decoupling_csv_path = os.path.join(plot_dir, 'decoupling_analysis.csv')
    
#     save_decoupling_data(
#         full_model, val_dataloader, device, scalers, 
#         edge_index_dict, dist_tensor, prov_feat_tensor, NUM_PROVINCES,
#         num_nodes=NUM_CITIES, save_path=decoupling_csv_path
#     )

# # # # ==========================================
# # # # Temporal Transformer + Learnable Structure Selection + RevIN + Multi-Task Decoupling
# # # # Mode: Spatiotemporal Fusion (Parallel Stream) with Decoupling Analysis
# # # # Improved: Scheme 2 (Residual Prediction + Historical Prior + Log Loss)
# # # # Output Format: Strictly Preserved
# # # # ==========================================

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import pandas as pd
# import numpy as np
# import os
# import random
# import math
# import time
# from torch_geometric.data import HeteroData
# from torch_geometric.transforms import AddMetaPaths
# from torch_geometric.nn import GATConv, Linear
# from torch_geometric.utils import dense_to_sparse
# from torch.utils.data import TensorDataset, DataLoader
# import matplotlib
# matplotlib.use('Agg') 
# import matplotlib.pyplot as plt

# # ==========================================
# # 0. 工具类：归一化与指标计算
# # ==========================================

# def set_seed(seed=42):
#     np.random.seed(seed)
#     random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(seed)
#         torch.cuda.manual_seed_all(seed)
#     torch.backends.cudnn.deterministic = True
#     torch.backends.cudnn.benchmark = False

# class StandardScaler:
#     def __init__(self, mean=None, std=None):
#         self.mean = mean
#         self.std = std
#     def fit(self, data):
#         self.mean = data.mean()
#         self.std = data.std()
#     def transform(self, data):
#         return (data - self.mean) / (self.std + 1e-7)
#     def inverse_transform(self, data):
#         if isinstance(data, torch.Tensor):
#             return data * (self.std + 1e-7) + self.mean
#         return data * (self.std + 1e-7) + self.mean

# class MinMaxScaler:
#     def __init__(self, min_val=None, max_val=None):
#         self.min = min_val
#         self.max = max_val
#     def fit(self, data):
#         self.min = data.min()
#         self.max = data.max()
#     def transform(self, data):
#         return (data - self.min) / (self.max - self.min + 1e-7)
#     def inverse_transform(self, data):
#         if isinstance(data, torch.Tensor):
#             return data * (self.max - self.min + 1e-7) + self.min
#         return data * (self.max - self.min + 1e-7) + self.min

# def common_part_commuters(pred: torch.Tensor, true: torch.Tensor, eps=1e-9):
#     pred = F.relu(pred)
#     true = F.relu(true)
#     num = 2.0 * torch.min(pred, true).sum(dim=(-2,-1)) 
#     denom = (pred.sum(dim=(-2,-1)) + true.sum(dim=(-2,-1))) + eps
#     return (num / denom).mean().item()

# def r2_score_tensor(pred: torch.Tensor, true: torch.Tensor, eps=1e-9):
#     pred_v = pred.detach().cpu().numpy().ravel()
#     true_v = true.detach().cpu().numpy().ravel()
#     ss_res = np.sum((true_v - pred_v) ** 2)
#     ss_tot = np.sum((true_v - np.mean(true_v)) ** 2)
#     if ss_tot < eps: return float('nan')
#     return float(1.0 - ss_res / (ss_tot + eps))

# def compute_mae(pred: torch.Tensor, true: torch.Tensor):
#     return torch.abs(pred - true).mean().item()

# def compute_rmse(pred: torch.Tensor, true: torch.Tensor):
#     return torch.sqrt(F.mse_loss(pred, true)).item()

# # ==========================================
# # 1. 核心组件 (RevIN, Attention, PosEncoding, ResidualOutflowHead)
# # ==========================================

# class RevIN(nn.Module):
#     def __init__(self, num_features: int, eps=1e-5, affine=True):
#         super(RevIN, self).__init__()
#         self.num_features = num_features
#         self.eps = eps
#         self.affine = affine
#         if self.affine:
#             self._init_params()

#     def _init_params(self):
#         self.affine_weight = nn.Parameter(torch.ones(self.num_features))
#         self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

#     def forward(self, x, mode:str):
#         if mode == 'norm':
#             self._get_statistics(x)
#             x = self._normalize(x)
#         elif mode == 'denorm':
#             x = self._denormalize(x)
#         return x

#     def _get_statistics(self, x):
#         dim2reduce = tuple(range(1, x.ndim-1))
#         self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
#         self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

#     def _normalize(self, x):
#         x = x - self.mean
#         x = x / self.stdev
#         if self.affine:
#             x = x * self.affine_weight + self.affine_bias
#         return x

#     def _denormalize(self, x):
#         if self.affine:
#             x = (x - self.affine_bias) / (self.affine_weight + 1e-10)
#         x = x * self.stdev
#         x = x + self.mean
#         return x

# class ResidualOutflowHead(nn.Module):
#     """
#     [方案二核心修改] 残差预测头
#     不直接预测总量，而是预测 (Current - Prior) 的变化量 Delta
#     """
#     def __init__(self, input_dim: int, hidden_dim: int = 64):
#         super().__init__()
#         # input_dim + 1 是因为拼接了 prior_total
#         self.mlp = nn.Sequential(
#             nn.Linear(input_dim + 1, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1) 
#             # 注意：移除了 Softplus，因为 Delta (变化量) 可能是负数
#         )

#     def forward(self, x: torch.Tensor, prior_total: torch.Tensor):
#         # x: (batch, N, input_dim)
#         # prior_total: (batch, N)
        
#         if prior_total.dim() == 2:
#             prior_total = prior_total.unsqueeze(-1) # (B, N, 1)
            
#         # 拼接特征
#         combined = torch.cat([x, prior_total], dim=-1) 
        
#         # 预测变化量 Delta
#         delta = self.mlp(combined) # (B, N, 1)
        
#         # 最终预测 = 上一时刻总量 + 预测的变化量
#         pred_total = prior_total + delta
        
#         return pred_total.squeeze(-1)

# class DynamicPathSelector(nn.Module):
#     def __init__(self, in_channels, num_meta_paths):
#         super().__init__()
#         self.gate = nn.Sequential(
#             nn.Linear(in_channels, in_channels // 2),
#             nn.ReLU(),
#             nn.Linear(in_channels // 2, num_meta_paths),
#             nn.Softmax(dim=-1)
#         )

#     def forward(self, x):
#         return self.gate(x) 

# class SemanticAttention(nn.Module):
#     def __init__(self, in_channels, num_meta_paths, attn_size=128):
#         super().__init__()
#         self.attn_linear = Linear(in_channels, attn_size)
#         self.attn_vec = Linear(attn_size, 1, bias=False)

#     def forward(self, node_embeddings_list, path_weights=None):
#         Z = torch.stack(node_embeddings_list, dim=1) 
#         v = torch.tanh(self.attn_linear(Z))
#         vu = self.attn_vec(v).squeeze(-1) 
        
#         if path_weights is not None:
#             alphas = F.softmax(vu + torch.log(path_weights + 1e-9), dim=-1)
#         else:
#             alphas = F.softmax(vu, dim=-1)
            
#         final_embed = torch.sum(Z * alphas.unsqueeze(-1), dim=1)
#         return final_embed, alphas

# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model, dropout=0.1, max_len=5000):
#         super().__init__()
#         self.dropout = nn.Dropout(p=dropout)
#         pe = torch.zeros(max_len, d_model)
#         position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
#         pe[:, 0::2] = torch.sin(position * div_term)
#         pe[:, 1::2] = torch.cos(position * div_term)
#         self.register_buffer('pe', pe)

#     def forward(self, x):
#         x = x + self.pe[:x.size(1), :]
#         return self.dropout(x)

# class TemporalTransformer(nn.Module):
#     def __init__(self, in_channels, num_heads=2, num_layers=1, dropout=0.1):
#         super().__init__()
#         self.d_model = in_channels
#         self.pos_encoder = PositionalEncoding(in_channels, dropout)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=in_channels, 
#             nhead=num_heads, 
#             dim_feedforward=in_channels * 2, 
#             dropout=dropout, 
#             batch_first=True
#         )
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

#     def forward(self, src):
#         src = src * math.sqrt(self.d_model)
#         src = self.pos_encoder(src)
#         output = self.transformer_encoder(src)
#         return output[:, -1, :]

# # ==========================================
# # 2. ST_CityHAN
# # ==========================================

# class ST_CityHAN(nn.Module):
#     def __init__(self, meta_paths_dict, in_dims, hidden_channels, out_channels, heads=4, attn_size=128):
#         super().__init__()
#         self.han_module = self.DynamicHANSpatialModule(meta_paths_dict, in_dims, hidden_channels, heads, attn_size)
#         self.temporal_dim = hidden_channels * heads
#         self.temporal_encoder = TemporalTransformer(
#             in_channels=self.temporal_dim, 
#             num_heads=2, 
#             num_layers=1, 
#             dropout=0.1
#         )
#         self.final_projection = Linear(self.temporal_dim, out_channels)
#         self.meta_paths = list(meta_paths_dict.keys())
#         self.complex_meta_paths_dict = meta_paths_dict 

#     class DynamicHANSpatialModule(nn.Module):
#         def __init__(self, meta_paths_dict, in_dims, hidden_channels, heads, attn_size):
#             super().__init__()
#             self.lin_dict = nn.ModuleDict({
#                 'city': Linear(in_dims['city'], hidden_channels),
#                 'province': Linear(in_dims['province'], hidden_channels),
#             })
#             self.gnn_dict = nn.ModuleDict()
#             for rel in meta_paths_dict.keys():
#                 src_type, rel_type, dst_type = rel
#                 if src_type == 'city' and dst_type == 'city':
#                     edge_dim = 1 if rel_type in ['flow', 'baidu'] else None
#                     self.gnn_dict[str(rel)] = GATConv(
#                         (-1, -1), hidden_channels, heads=heads, edge_dim=edge_dim, add_self_loops=False
#                     )
            
#             self.path_selector = DynamicPathSelector(hidden_channels, len(meta_paths_dict))
#             self.semantic_attn = SemanticAttention(hidden_channels * heads, len(meta_paths_dict), attn_size)
#             self.meta_paths = list(meta_paths_dict.keys())
            
#         def forward(self, x_dict, edge_index_dict, edge_attr_dict):
#             x_dict_proj = {k: self.lin_dict[k](v).relu() for k, v in x_dict.items()}
#             current_path_weights = self.path_selector(x_dict_proj['city'])

#             city_embeds = []
#             for rel in self.meta_paths:
#                 if rel[0] == 'city' and rel[-1] == 'city':
#                     h = self.gnn_dict[str(rel)](
#                         (x_dict_proj[rel[0]], x_dict_proj[rel[-1]]), 
#                         edge_index_dict[rel], 
#                         edge_attr_dict.get(rel)
#                     )
#                     city_embeds.append(h)
            
#             return self.semantic_attn(city_embeds, path_weights=current_path_weights)

#     def forward(self, x_series_dict, edge_index_dict, edge_attr_series_dict):
#         if x_series_dict['city'].dim() == 4:
#             B, T, N, F = x_series_dict['city'].shape
#         elif x_series_dict['city'].dim() == 3:
#             x_series_dict = {k: v.unsqueeze(0) for k, v in x_series_dict.items()}
#             edge_attr_series_dict = {k: v.unsqueeze(0) for k, v in edge_attr_series_dict.items()}
#             B, T, N, F = x_series_dict['city'].shape
#         else:
#             raise ValueError("Unexpected input dimension")

#         final_embeds = []
        
#         for b in range(B):
#             x_series_dict_b = {'city': x_series_dict['city'][b], 'province': x_series_dict['province'][b]} 
#             edge_attr_series_dict_b = {k: v[b] for k, v in edge_attr_series_dict.items()}

#             spatial_outputs = []
#             for t in range(T):
#                 x_dict_t = {'city': x_series_dict_b['city'][t, :], 'province': x_series_dict_b['province'][t, :]}
#                 edge_attr_t = {}
#                 for rel_key, rel_name in self.complex_meta_paths_dict.items():
#                     if rel_name in ['C-F-C', 'C-B-C']:
#                         key_name = rel_key[1]
#                         adj_t = edge_attr_series_dict_b[key_name][t]
#                         src, dst = edge_index_dict[rel_key]
#                         edge_attr_t[rel_key] = adj_t[src, dst].unsqueeze(1)
                
#                 h_t, _ = self.han_module(x_dict_t, edge_index_dict, edge_attr_t)
#                 spatial_outputs.append(h_t)

#             spatial_features = torch.stack(spatial_outputs, dim=0) # (T, N, D)
#             spatial_features = spatial_features.permute(1, 0, 2)   # (N, T, D)
            
#             transformer_out = self.temporal_encoder(spatial_features) 
#             final_embeds.append(self.final_projection(transformer_out))

#         return torch.stack(final_embeds, dim=0)

# # ==========================================
# # 3. MoEGravityHead & Wrapper
# # ==========================================

# class MoEGravityHead(nn.Module):
#     def __init__(self, emb_dim: int, pre_len: int = 1, hidden_dims=[256,128],
#                  use_static_feats=False, static_dim=0, dropout=0.3, num_experts=2,
#                  gate_hidden=64, gate_temp=1.0):
#         super().__init__()
#         self.emb_dim = emb_dim
#         self.pre_len = pre_len
#         self.num_experts = num_experts
#         self.gate_temp = gate_temp
#         pair_dim = emb_dim * 2 + 1 
#         self.experts = nn.ModuleList()
#         for _ in range(num_experts):
#             dims = [pair_dim] + hidden_dims + [pre_len]
#             mlp_layers = []
#             for i in range(len(dims) - 1):
#                 mlp_layers.append(nn.Linear(dims[i], dims[i+1]))
#                 if i < len(dims) - 2:
#                     mlp_layers.append(nn.LeakyReLU())
#                     mlp_layers.append(nn.Dropout(dropout))
#             self.experts.append(nn.Sequential(*mlp_layers))
#         self.gate_net = nn.Sequential(
#             nn.Linear(pair_dim, gate_hidden), 
#             nn.ReLU(), 
#             nn.Linear(gate_hidden, num_experts)
#             )

#     def forward(self, node_emb, dist_mat, origin_totals=None):
#         b, N, emb = node_emb.shape
#         device = node_emb.device

#         dist = dist_mat.to(device).unsqueeze(0).unsqueeze(-1).expand(b, N, N, 1)
#         hi = node_emb.unsqueeze(2).expand(-1, -1, N, -1)
#         hj = node_emb.unsqueeze(1).expand(-1, N, -1, -1)

#         pair = torch.cat([hi, hj, dist], dim=-1)
#         pair_flat = pair.reshape(b * N * N, -1)

#         gate_w = F.softmax(self.gate_net(pair_flat) / (self.gate_temp + 1e-9), dim=-1).reshape(b, N, N, self.num_experts)
        
#         expert_logits_list = []
#         for k in range(self.num_experts):
#             out_k = self.experts[k](pair_flat).reshape(b, N, N, self.pre_len).permute(0, 3, 1, 2)
#             expert_logits_list.append(out_k)
#         expert_stack = torch.stack(expert_logits_list, dim=-1)
#         combined_logits = (expert_stack * gate_w.unsqueeze(1)).sum(dim=-1)
#         probs = F.softmax(combined_logits, dim=-1)
#         if origin_totals is not None:
#             totals = origin_totals.unsqueeze(-1) if origin_totals.dim() == 3 else origin_totals.unsqueeze(1).expand(-1, self.pre_len, -1).unsqueeze(-1)
#             return probs * totals
#         return probs

# class ST_CityHAN_Gravity(nn.Module):
#     def __init__(self, st_han_model, gravity_head, num_node_features, hidden_dim_for_outflow=64):
#         super().__init__()
#         self.encoder = st_han_model
#         self.decoder = gravity_head
#         self.revin = RevIN(num_node_features, affine=True)
        
#         # [方案二修改] 使用 ResidualOutflowHead
#         self.outflow_head = ResidualOutflowHead(input_dim=64, hidden_dim=hidden_dim_for_outflow)

#     def forward(self, x_series_dict, edge_index_dict, edge_attr_series_dict, dist_mat, prior_totals):
#         """
#         prior_totals: (Batch, N) 上一个时间步的总流出量，用于残差计算
#         """
#         x_series_dict['city'] = self.revin(x_series_dict['city'], 'norm')
        
#         node_emb = self.encoder(x_series_dict, edge_index_dict, edge_attr_series_dict)
        
#         # [方案二修改] 预测 = prior + delta
#         # 输出的 pred_totals 已经是还原后的绝对值预测 (Norm 空间)
#         pred_totals = self.outflow_head(node_emb, prior_totals)
        
#         # 2. 预测分布概率
#         pred_probs = self.decoder(node_emb, dist_mat, origin_totals=None)
        
#         # 3. 结合两者生成最终流量
#         # 注意: pred_totals 已经是绝对值，需 ReLU 保证非负用于乘积
#         totals_for_prod = F.relu(pred_totals)
        
#         if pred_probs.dim() == 4: 
#             totals_expanded = totals_for_prod.unsqueeze(1).unsqueeze(-1) # (B, 1, N, 1)
#         else: 
#             totals_expanded = totals_for_prod.unsqueeze(-1).unsqueeze(-1) # (B, N, 1)
        
#         pred_flows = pred_probs * totals_expanded
        
#         return pred_flows, pred_totals, pred_probs

# # ==========================================
# # 4. 数据生成与评估函数
# # ==========================================

# def generate_dataset_normalized(node_data, edge_data, baidu_index, seq_len, pre_len, train_ratio=0.8, val_ratio=0.2):
#     T, num_nodes, _ = node_data.shape
#     train_end = int(T * train_ratio)
#     raw_train_node, raw_val_node = node_data[:train_end], node_data[train_end:]
#     raw_train_edge, raw_val_edge = edge_data[:train_end], edge_data[train_end:]
#     raw_train_baidu, raw_val_baidu = baidu_index[:train_end], baidu_index[train_end:]
    
#     scaler_node = StandardScaler()
#     scaler_node.fit(raw_train_node)
#     scaler_flow = MinMaxScaler()
#     scaler_flow.fit(raw_train_edge)
#     scaler_baidu = MinMaxScaler()
#     scaler_baidu.fit(raw_train_baidu)
    
#     norm_train_node, norm_val_node = scaler_node.transform(raw_train_node), scaler_node.transform(raw_val_node)
#     norm_train_edge, norm_val_edge = scaler_flow.transform(raw_train_edge), scaler_flow.transform(raw_val_edge)
#     norm_train_baidu, norm_val_baidu = scaler_baidu.transform(raw_train_baidu), scaler_baidu.transform(raw_val_baidu)
    
#     def create_sequences(node, edge, baidu):
#         X, Y, B, F_in = [], [], [], []
#         for i in range(len(node) - seq_len - pre_len + 1):
#             X.append(node[i : i + seq_len])
#             Y.append(edge[i + seq_len : i + seq_len + pre_len])
#             B.append(baidu[i : i + seq_len])
#             F_in.append(edge[i : i + seq_len])
#         return np.array(X), np.array(Y), np.array(B), np.array(F_in)

#     t_X, t_Y, t_B, t_F = create_sequences(norm_train_node, norm_train_edge, norm_train_baidu)
#     v_X, v_Y, v_B, v_F = create_sequences(norm_val_node, norm_val_edge, norm_val_baidu)
#     return {'train': (t_X, t_Y, t_B, t_F), 'val': (v_X, v_Y, v_B, v_F)}, {'node': scaler_node, 'flow': scaler_flow, 'baidu': scaler_baidu}

# def evaluate_dataset(model, dataloader, device, scalers, edge_index_dict, dist_tensor, prov_tensor, num_provinces):
#     model.eval()
#     all_preds_real, all_trues_real = [], []
#     scaler_flow = scalers['flow']
#     with torch.no_grad():
#         for batch_X, batch_Y, batch_B, batch_F in dataloader:
            
#             # [数据处理] 提取上一时刻的总流出量 (Prior Totals)
#             prior_totals = batch_F[:, -1, :, :].sum(dim=-1) # (B, N)
            
#             batch_x_series = {'city': batch_X, 'province': prov_tensor[:batch_X.shape[1], :num_provinces, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)}
#             batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
#             pred_flows, pred_totals, pred_probs = model(
#                 batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                 dist_tensor, prior_totals=prior_totals 
#             )
            
#             all_preds_real.append(scaler_flow.inverse_transform(pred_flows))
#             all_trues_real.append(scaler_flow.inverse_transform(batch_Y))
            
#     final_pred, final_true = torch.cat(all_preds_real, dim=0), torch.cat(all_trues_real, dim=0)
#     return {'MAE': compute_mae(final_pred, final_true), 
#             'RMSE': compute_rmse(final_pred, final_true), 
#             'R2': r2_score_tensor(final_pred, final_true), 
#             'CPC': common_part_commuters(final_pred, final_true)}, final_pred, final_true

# def save_decoupling_data(model, dataloader, device, scalers, edge_index_dict, dist_tensor, prov_tensor, num_provinces, num_nodes, save_path):
#     """
#     [保留原始输出格式] 保存解耦分析数据的函数
#     """
#     model.eval()
#     results = []
#     scaler_flow = scalers['flow']
    
#     # 获取 Scaler 的参数用于手动反归一化 Total
#     if hasattr(scaler_flow, 'min') and hasattr(scaler_flow, 'max'):
#         sc_min = float(scaler_flow.min)
#         sc_max = float(scaler_flow.max)
#     else:
#         sc_min = 0.0
#         sc_max = 1.0
        
#     with torch.no_grad():
#         batch_idx = 0
#         for batch_X, batch_Y, batch_B, batch_F in dataloader:
#             batch_x_series = {'city': batch_X, 'province': prov_tensor[:batch_X.shape[1], :num_provinces, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)}
#             batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
#             # [数据处理] 提取先验总量
#             prior_totals = batch_F[:, -1, :, :].sum(dim=-1)

#             # 1. 模型预测
#             pred_flows_norm, pred_totals_norm, pred_probs = model(
#                 batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                 dist_tensor, prior_totals=prior_totals
#             )
            
#             # 2. 反归一化
#             # 真实流量
#             true_flows_real = scaler_flow.inverse_transform(batch_Y) # (B, 1, N, N)
#             if true_flows_real.dim() == 4: true_flows_real = true_flows_real.squeeze(1)
            
#             # 预测流量
#             pred_flows_real = scaler_flow.inverse_transform(pred_flows_norm) # (B, 1, N, N)
#             if pred_flows_real.dim() == 4: pred_flows_real = pred_flows_real.squeeze(1)
            
#             # 真实总量 (对真实流量求和)
#             true_totals_real = true_flows_real.sum(dim=-1) # (B, N)
            
#             # 预测总量 (手动反归一化)
#             scale_factor = sc_max - sc_min + 1e-7
#             pred_totals_real = pred_totals_norm * scale_factor + (num_nodes * sc_min)
            
#             # 真实概率
#             true_probs = true_flows_real / (true_totals_real.unsqueeze(-1) + 1e-9)
            
#             # 3. 收集数据
#             B_size, N, _ = pred_flows_real.shape
            
#             # CPU numpy conversion
#             p_flow = pred_flows_real.cpu().numpy()
#             t_flow = true_flows_real.cpu().numpy()
#             p_total = pred_totals_real.cpu().numpy()
#             t_total = true_totals_real.cpu().numpy()
#             p_prob = pred_probs.cpu().numpy()
#             t_prob = true_probs.cpu().numpy()
            
#             # 处理 pred_probs 的维度，可能是 (B, 1, N, N)
#             if p_prob.ndim == 4: p_prob = p_prob.squeeze(1)
#             if t_prob.ndim == 4: t_prob = t_prob.squeeze(1)

#             for b in range(B_size):
#                 # 简化的时间步 ID
#                 time_step_id = batch_idx * B_size + b 
#                 for i in range(N):
#                     for j in range(N):
#                         results.append({
#                             'time_step': time_step_id,
#                             'origin_idx': i,
#                             'dest_idx': j,
#                             'true_total': float(t_total[b, i]),
#                             'pred_total': float(p_total[b, i]),
#                             'true_prob': float(t_prob[b, i, j]),
#                             'pred_prob': float(p_prob[b, i, j]),
#                             'true_flow': float(t_flow[b, i, j]),
#                             'pred_flow': float(p_flow[b, i, j])
#                         })
#             batch_idx += 1

#     df = pd.DataFrame(results)
#     df.to_csv(save_path, index=False)
#     print(f"Decoupling analysis data saved to {save_path}")
#     print(f"Data shape: {df.shape}")

# # ==========================================
# # 5. 主程序
# # ==========================================

# if __name__ == "__main__":
#     data_dir = "./data"
#     best_dir = "./data/best_models_sthan_scheme2"
#     plot_dir = "./data/plots_sthan_scheme2"
#     os.makedirs(best_dir, exist_ok=True); os.makedirs(plot_dir, exist_ok=True)
#     set_seed(42)

#     try:
#         df_adj = pd.read_csv(os.path.join(data_dir, "csj_adj_2024.csv"), header=None)
#         df_edge = pd.read_csv(os.path.join(data_dir, "csj_edge_2024.csv"), header=None)
#         df_index = pd.read_csv(os.path.join(data_dir, "csj_index_2024.csv"), header=None)
#         df_node = pd.read_csv(os.path.join(data_dir, "csj_node_2024.csv"), header=None)
#         df_province = pd.read_csv(os.path.join(data_dir, "csj_province_2024.csv"), header=None)
#         coords_df = pd.read_csv(os.path.join(data_dir, "csj_coords_2024.csv"), header=None).values.astype(np.float32)
#     except FileNotFoundError:
#         print("Data files not found, please check path.")
#         exit()

#     NUM_CITIES = df_adj.shape[0]
#     TIME_STEPS = 72
#     NUM_PROVINCES = 4

#     node_data_np = df_node.values.reshape(TIME_STEPS, NUM_CITIES, -1)
#     edge_data_np = df_edge.values.reshape(TIME_STEPS, NUM_CITIES, NUM_CITIES)
#     baidu_index_np = df_index.values.reshape(TIME_STEPS, NUM_CITIES, NUM_CITIES)
    
#     total_prov_rows = df_province.values.shape[0]
#     prov_time_steps = 24
#     province_data_np = df_province.values.reshape(prov_time_steps, NUM_PROVINCES, -1)

#     adj_matrix = torch.from_numpy(df_adj.values).float()
#     flow_edge_index, _ = dense_to_sparse((adj_matrix > 0.01).float())
#     city_to_prov_idx = torch.randint(0, NUM_PROVINCES, (NUM_CITIES,))
#     city_to_prov = torch.stack([torch.arange(NUM_CITIES), city_to_prov_idx], dim=0)
    
#     edge_index_dict = {
#         ('city', 'flow', 'city'): flow_edge_index,
#         ('city', 'baidu', 'city'): flow_edge_index,
#         ('city', 'belongs_to', 'province'): city_to_prov,
#         ('province', 'has', 'city'): city_to_prov.flip([0]),
#     }
    
#     data_tmp = HeteroData()
#     data_tmp['city'].num_nodes = NUM_CITIES 
#     data_tmp['province'].num_nodes = NUM_PROVINCES 
#     for k, v in edge_index_dict.items(): data_tmp[k].edge_index = v
#     transform = AddMetaPaths([[('city', 'belongs_to', 'province'), ('province', 'has', 'city')]])
#     data_tmp = transform(data_tmp)
#     edge_index_dict[('city', 'metapath_0', 'city')] = data_tmp[('city', 'metapath_0', 'city')].edge_index

#     META_PATHS_COMPLEX = {
#         ('city', 'flow', 'city'): 'C-F-C',
#         ('city', 'baidu', 'city'): 'C-B-C',
#         ('city', 'metapath_0', 'city'): 'C-P-C', 
#     }
    
#     def haversine(coords):
#         R = 6371.0; lat, lon = np.radians(coords[:,0]), np.radians(coords[:,1])
#         N = coords.shape[0]; d = np.zeros((N,N), dtype=np.float32)
#         for i in range(N):
#             dlat, dlon = lat - lat[i], lon - lon[i]
#             a = np.sin(dlat/2)**2 + np.cos(lat[i])*np.cos(lat)*np.sin(dlon/2)**2
#             d[i,:] = R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1-a+1e-12)))
#         return d
#     dist_mat = haversine(coords_df)

#     SEQ_LEN, PRE_LEN = 4, 1
#     EPOCHS = 500
#     dataset_dict, scalers = generate_dataset_normalized(node_data_np, edge_data_np, baidu_index_np, SEQ_LEN, PRE_LEN)
#     train_X, train_Y, train_B, train_F = dataset_dict['train']
#     val_X, val_Y, val_B, val_F = dataset_dict['val']
#     scaler_flow = scalers['flow']
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     edge_index_dict = {k: v.to(device) for k, v in edge_index_dict.items() if isinstance(v, torch.Tensor)}
#     dist_tensor = torch.from_numpy(dist_mat).float().to(device)
    
#     train_tensors = [torch.from_numpy(arr).float().to(device) for arr in [train_X, train_Y, train_B, train_F]]
#     val_tensors = [torch.from_numpy(arr).float().to(device) for arr in [val_X, val_Y, val_B, val_F]]
    
#     scaler_prov = StandardScaler(); scaler_prov.fit(province_data_np)
#     prov_feat_tensor = torch.from_numpy(scaler_prov.transform(province_data_np)).float().to(device)
#     if prov_feat_tensor.shape[0] < TIME_STEPS: prov_feat_tensor = prov_feat_tensor.repeat(int(TIME_STEPS/prov_feat_tensor.shape[0])+1, 1, 1)

#     st_encoder = ST_CityHAN(META_PATHS_COMPLEX, {'city': train_X.shape[-1], 'province': province_data_np.shape[-1]}, 128, 64, heads=2)
#     gravity_decoder = MoEGravityHead(64, PRE_LEN, [256, 128], num_experts=2)
#     full_model = ST_CityHAN_Gravity(st_encoder, gravity_decoder, num_node_features=train_X.shape[-1]).to(device)
#     optimizer = torch.optim.Adam(full_model.parameters(), lr=0.0004, weight_decay=6e-8)
    
#     train_dataloader = DataLoader(TensorDataset(*train_tensors), batch_size=8, shuffle=True)
#     val_dataloader = DataLoader(TensorDataset(*val_tensors), batch_size=8, shuffle=False)

#     print(f"\n--- 开始训练 (Scheme 2: Prior + Residual + Log Loss) ---")
#     best_val_cpc = -1.0
#     train_loss_history = []
#     val_loss_history = []
#     total_start_time = time.time()
    
#     for epoch in range(1, EPOCHS + 1):
#         epoch_start_time = time.time()
#         full_model.train()
#         train_losses = []
        
#         for batch_X, batch_Y, batch_B, batch_F in train_dataloader:
#             optimizer.zero_grad()
            
#             # [关键修改] 从 batch_F 中提取上一时刻总流量
#             prior_totals = batch_F[:, -1, :, :].sum(dim=-1) # (B, N)
            
#             batch_x_series = {
#                 'city': batch_X, 
#                 'province': prov_feat_tensor[:batch_X.shape[1], :NUM_PROVINCES, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)
#             }
#             batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
#             pred_flows, pred_totals, _ = full_model(
#                 batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                 dist_tensor, prior_totals=prior_totals # 传入先验
#             )
            
#             true_totals = batch_Y.sum(dim=-1)
#             if true_totals.dim() == 3: true_totals = true_totals.squeeze(1)
            
#             # [关键修改] Loss计算
#             # 1. 流量矩阵 Loss (MSE)
#             loss_od = F.mse_loss(pred_flows, batch_Y)
            
#             # 2. 总量 Loss (Log-Space MSE)
#             # 使用 ReLU 保护防止负数导致 log 报错，虽然残差大概率为正
#             # 这种组合 (Residual + Log Loss) 能最好地平衡量级差异
#             loss_total = F.mse_loss(torch.log1p(F.relu(pred_totals)), torch.log1p(true_totals))
            
#             # 3. 组合 Loss (建议适当加大 Total 权重)
#             train_loss = loss_od * 100.0 + loss_total * 1.0
            
#             train_loss.backward()
#             optimizer.step()
#             train_losses.append(train_loss.item())

#         avg_train_loss = float(np.mean(train_losses))
#         train_loss_history.append(avg_train_loss)

#         # Validation Phase
#         full_model.eval()
#         val_losses = []
#         cpc_list = []
#         r2_list = []
        
#         with torch.no_grad():
#             for batch_X, batch_Y, batch_B, batch_F in val_dataloader:
                
#                 prior_totals = batch_F[:, -1, :, :].sum(dim=-1)
                
#                 batch_x_series = {
#                     'city': batch_X, 
#                     'province': prov_feat_tensor[:batch_X.shape[1], :NUM_PROVINCES, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)
#                 }
#                 batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
                
#                 pred_flows, _, _ = full_model(
#                     batch_x_series, edge_index_dict, batch_edge_attr_series, 
#                     dist_tensor, prior_totals=prior_totals
#                 )
                
#                 val_loss = F.mse_loss(pred_flows, batch_Y)
#                 val_losses.append(val_loss.item())
                
#                 pred_real = scaler_flow.inverse_transform(pred_flows)
#                 target_real = scaler_flow.inverse_transform(batch_Y)
                
#                 cpc_list.append(common_part_commuters(pred_real, target_real))
#                 r2_list.append(r2_score_tensor(pred_real, target_real))

#         avg_val_loss = np.mean(val_losses) if val_losses else 0.0
#         avg_val_cpc = np.nanmean(cpc_list) if cpc_list else 0.0
#         avg_val_r2 = np.nanmean([v for v in r2_list if not np.isnan(v)]) if r2_list else 0.0
#         val_loss_history.append(avg_val_loss)
#         epoch_time = time.time() - epoch_start_time
#         print(f"Epoch [{epoch}/{EPOCHS}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Val CPC: {avg_val_cpc:.4f} | Val R2: {avg_val_r2:.4f} | Time: {epoch_time:.2f}s")

#         if avg_val_cpc > best_val_cpc:
#             best_val_cpc = avg_val_cpc
#             torch.save(full_model.state_dict(), os.path.join(best_dir, "best_st_han_scheme2.pth"))
            
#     total_time = time.time() - total_start_time
    
#     # Plotting
#     plt.figure(figsize=(10, 5))
#     plt.plot(range(1, EPOCHS + 1), train_loss_history, label='Train Loss')
#     plt.plot(range(1, EPOCHS + 1), val_loss_history, label='Val Loss')
#     plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
#     plt.savefig(os.path.join(plot_dir, 'loss_curve_decoupled.png'))
#     plt.close()
    
#     print(f"训练完成，最佳验证 CPC: {best_val_cpc:.4f}")

#     # --- Final Evaluation ---
#     print("\n" + "="*40)
#     print("=== 最终模型评估 (Real Scale - Best Model) ===")
#     print("="*40)
    
#     best_model_path = os.path.join(best_dir, "best_st_han_scheme2.pth")
#     if os.path.exists(best_model_path):
#         print(f"加载最佳模型权重: {best_model_path}")
#         full_model.load_state_dict(torch.load(best_model_path, map_location=device))
#     else:
#         print("未找到最佳模型文件，使用当前模型进行评估。")

#     # 1. 评估验证集指标
#     val_metrics, val_preds_real, val_trues_real = evaluate_dataset(
#         full_model, val_dataloader, device, scalers, 
#         edge_index_dict, dist_tensor, prov_feat_tensor, NUM_PROVINCES
#     )
#     print(f"\n[验证集结果 (Real Scale)]:")
#     print(f"MAE : {val_metrics['MAE']:.4f}")
#     print(f"RMSE: {val_metrics['RMSE']:.4f}")
#     print(f"R2  : {val_metrics['R2']:.4f}")
#     print(f"CPC : {val_metrics['CPC']:.4f}")

#     # 2. 保存解耦分析数据
#     print("\n" + "="*40)
#     print("=== 保存解耦分析数据 (Decoupling Analysis) ===")
#     print("="*40)
#     decoupling_csv_path = os.path.join(plot_dir, 'decoupling_analysis.csv')
    
#     save_decoupling_data(
#         full_model, val_dataloader, device, scalers, 
#         edge_index_dict, dist_tensor, prov_feat_tensor, NUM_PROVINCES,
#         num_nodes=NUM_CITIES, save_path=decoupling_csv_path
#     )

# # # ==========================================
# # # Temporal Transformer + Learnable Structure Selection + RevIN + Multi-Task Decoupling
# # # Mode: Spatiotemporal Fusion (Parallel Stream) with Decoupling Analysis
# # # Optimization: Scheme 2 (Residual) + Scheme 1 (MoE) -> MoE-Residual Prediction
# # # Fix: Correct Time Step ID Calculation for all samples
# # # ==========================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import os
import random
import math
import time
from torch_geometric.data import HeteroData
from torch_geometric.transforms import AddMetaPaths
from torch_geometric.nn import GATConv, Linear
from torch_geometric.utils import dense_to_sparse
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

# ==========================================
# 0. 工具类：归一化与指标计算
# ==========================================

def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class StandardScaler:
    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std
    def fit(self, data):
        self.mean = data.mean()
        self.std = data.std()
    def transform(self, data):
        return (data - self.mean) / (self.std + 1e-7)
    def inverse_transform(self, data):
        if isinstance(data, torch.Tensor):
            return data * (self.std + 1e-7) + self.mean
        return data * (self.std + 1e-7) + self.mean

class MinMaxScaler:
    def __init__(self, min_val=None, max_val=None):
        self.min = min_val
        self.max = max_val
    def fit(self, data):
        self.min = data.min()
        self.max = data.max()
    def transform(self, data):
        return (data - self.min) / (self.max - self.min + 1e-7)
    def inverse_transform(self, data):
        if isinstance(data, torch.Tensor):
            return data * (self.max - self.min + 1e-7) + self.min
        return data * (self.max - self.min + 1e-7) + self.min

def common_part_commuters(pred: torch.Tensor, true: torch.Tensor, eps=1e-9):
    pred = F.relu(pred)
    true = F.relu(true)
    num = 2.0 * torch.min(pred, true).sum(dim=(-2,-1)) 
    denom = (pred.sum(dim=(-2,-1)) + true.sum(dim=(-2,-1))) + eps
    return (num / denom).mean().item()

def r2_score_tensor(pred: torch.Tensor, true: torch.Tensor, eps=1e-9):
    pred_v = pred.detach().cpu().numpy().ravel()
    true_v = true.detach().cpu().numpy().ravel()
    ss_res = np.sum((true_v - pred_v) ** 2)
    ss_tot = np.sum((true_v - np.mean(true_v)) ** 2)
    if ss_tot < eps: return float('nan')
    return float(1.0 - ss_res / (ss_tot + eps))

def compute_mae(pred: torch.Tensor, true: torch.Tensor):
    return torch.abs(pred - true).mean().item()

def compute_rmse(pred: torch.Tensor, true: torch.Tensor):
    return torch.sqrt(F.mse_loss(pred, true)).item()

# ==========================================
# 1. 核心组件 (RevIN, Attention, PosEncoding)
# ==========================================

class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self._init_params()

    def _init_params(self):
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x, mode:str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        return x

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim-1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + 1e-10)
        x = x * self.stdev
        x = x + self.mean
        return x

# ==========================================
# [MoE-Residual Head]
# ==========================================

class MoEResidualOutflowHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_experts: int = 3, dropout: float = 0.1):
        super().__init__()
        self.num_experts = num_experts
        actual_input_dim = input_dim + 1
        
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(actual_input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1) 
            ) for _ in range(num_experts)
        ])
        
        self.gate = nn.Sequential(
            nn.Linear(actual_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1) 
        )

    def forward(self, x: torch.Tensor, prior_total: torch.Tensor):
        if prior_total.dim() == 2:
            prior_total = prior_total.unsqueeze(-1) 
            
        combined = torch.cat([x, prior_total], dim=-1) 
        gate_weights = self.gate(combined)
        
        expert_outputs = []
        for expert in self.experts:
            out = expert(combined)
            expert_outputs.append(out)
            
        expert_stack = torch.cat(expert_outputs, dim=-1) 
        delta = torch.sum(gate_weights * expert_stack, dim=-1, keepdim=True)
        pred_total = prior_total + delta
        
        return pred_total.squeeze(-1)

# ==========================================
# 其他 GNN 组件
# ==========================================

class DynamicPathSelector(nn.Module):
    def __init__(self, in_channels, num_meta_paths):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.ReLU(),
            nn.Linear(in_channels // 2, num_meta_paths),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.gate(x) 

class SemanticAttention(nn.Module):
    def __init__(self, in_channels, num_meta_paths, attn_size=128):
        super().__init__()
        self.attn_linear = Linear(in_channels, attn_size)
        self.attn_vec = Linear(attn_size, 1, bias=False)

    def forward(self, node_embeddings_list, path_weights=None):
        Z = torch.stack(node_embeddings_list, dim=1) 
        v = torch.tanh(self.attn_linear(Z))
        vu = self.attn_vec(v).squeeze(-1) 
        
        if path_weights is not None:
            alphas = F.softmax(vu + torch.log(path_weights + 1e-9), dim=-1)
        else:
            alphas = F.softmax(vu, dim=-1)
            
        final_embed = torch.sum(Z * alphas.unsqueeze(-1), dim=1)
        return final_embed, alphas

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :]
        return self.dropout(x)

class TemporalTransformer(nn.Module):
    def __init__(self, in_channels, num_heads=2, num_layers=1, dropout=0.1):
        super().__init__()
        self.d_model = in_channels
        self.pos_encoder = PositionalEncoding(in_channels, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_channels, 
            nhead=num_heads, 
            dim_feedforward=in_channels * 2, 
            dropout=dropout, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, src):
        src = src * math.sqrt(self.d_model)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        return output[:, -1, :]

# ==========================================
# 2. ST_CityHAN
# ==========================================

class ST_CityHAN(nn.Module):
    def __init__(self, meta_paths_dict, in_dims, hidden_channels, out_channels, heads=4, attn_size=128):
        super().__init__()
        self.han_module = self.DynamicHANSpatialModule(meta_paths_dict, in_dims, hidden_channels, heads, attn_size)
        self.temporal_dim = hidden_channels * heads
        self.temporal_encoder = TemporalTransformer(
            in_channels=self.temporal_dim, 
            num_heads=2, 
            num_layers=1, 
            dropout=0.1
        )
        self.final_projection = Linear(self.temporal_dim, out_channels)
        self.meta_paths = list(meta_paths_dict.keys())
        self.complex_meta_paths_dict = meta_paths_dict 

    class DynamicHANSpatialModule(nn.Module):
        def __init__(self, meta_paths_dict, in_dims, hidden_channels, heads, attn_size):
            super().__init__()
            self.lin_dict = nn.ModuleDict({
                'city': Linear(in_dims['city'], hidden_channels),
                'province': Linear(in_dims['province'], hidden_channels),
            })
            self.gnn_dict = nn.ModuleDict()
            for rel in meta_paths_dict.keys():
                src_type, rel_type, dst_type = rel
                if src_type == 'city' and dst_type == 'city':
                    edge_dim = 1 if rel_type in ['flow', 'baidu'] else None
                    self.gnn_dict[str(rel)] = GATConv(
                        (-1, -1), hidden_channels, heads=heads, edge_dim=edge_dim, add_self_loops=False
                    )
            
            self.path_selector = DynamicPathSelector(hidden_channels, len(meta_paths_dict))
            self.semantic_attn = SemanticAttention(hidden_channels * heads, len(meta_paths_dict), attn_size)
            self.meta_paths = list(meta_paths_dict.keys())
            
        def forward(self, x_dict, edge_index_dict, edge_attr_dict):
            x_dict_proj = {k: self.lin_dict[k](v).relu() for k, v in x_dict.items()}
            current_path_weights = self.path_selector(x_dict_proj['city'])

            city_embeds = []
            for rel in self.meta_paths:
                if rel[0] == 'city' and rel[-1] == 'city':
                    h = self.gnn_dict[str(rel)](
                        (x_dict_proj[rel[0]], x_dict_proj[rel[-1]]), 
                        edge_index_dict[rel], 
                        edge_attr_dict.get(rel)
                    )
                    city_embeds.append(h)
            
            return self.semantic_attn(city_embeds, path_weights=current_path_weights)

    def forward(self, x_series_dict, edge_index_dict, edge_attr_series_dict):
        if x_series_dict['city'].dim() == 4:
            B, T, N, F = x_series_dict['city'].shape
        elif x_series_dict['city'].dim() == 3:
            x_series_dict = {k: v.unsqueeze(0) for k, v in x_series_dict.items()}
            edge_attr_series_dict = {k: v.unsqueeze(0) for k, v in edge_attr_series_dict.items()}
            B, T, N, F = x_series_dict['city'].shape
        else:
            raise ValueError("Unexpected input dimension")

        final_embeds = []
        
        for b in range(B):
            x_series_dict_b = {'city': x_series_dict['city'][b], 'province': x_series_dict['province'][b]} 
            edge_attr_series_dict_b = {k: v[b] for k, v in edge_attr_series_dict.items()}

            spatial_outputs = []
            for t in range(T):
                x_dict_t = {'city': x_series_dict_b['city'][t, :], 'province': x_series_dict_b['province'][t, :]}
                edge_attr_t = {}
                for rel_key, rel_name in self.complex_meta_paths_dict.items():
                    if rel_name in ['C-F-C', 'C-B-C']:
                        key_name = rel_key[1]
                        adj_t = edge_attr_series_dict_b[key_name][t]
                        src, dst = edge_index_dict[rel_key]
                        edge_attr_t[rel_key] = adj_t[src, dst].unsqueeze(1)
                
                h_t, _ = self.han_module(x_dict_t, edge_index_dict, edge_attr_t)
                spatial_outputs.append(h_t)

            spatial_features = torch.stack(spatial_outputs, dim=0) # (T, N, D)
            spatial_features = spatial_features.permute(1, 0, 2)   # (N, T, D)
            
            transformer_out = self.temporal_encoder(spatial_features) 
            final_embeds.append(self.final_projection(transformer_out))

        return torch.stack(final_embeds, dim=0)

# ==========================================
# 3. MoEGravityHead & Wrapper
# ==========================================

class MoEGravityHead(nn.Module):
    def __init__(self, emb_dim: int, pre_len: int = 1, hidden_dims=[256,128],
                 use_static_feats=False, static_dim=0, dropout=0.3, num_experts=2,
                 gate_hidden=64, gate_temp=1.0):
        super().__init__()
        self.emb_dim = emb_dim
        self.pre_len = pre_len
        self.num_experts = num_experts
        self.gate_temp = gate_temp
        pair_dim = emb_dim * 2 + 1 
        self.experts = nn.ModuleList()
        for _ in range(num_experts):
            dims = [pair_dim] + hidden_dims + [pre_len]
            mlp_layers = []
            for i in range(len(dims) - 1):
                mlp_layers.append(nn.Linear(dims[i], dims[i+1]))
                if i < len(dims) - 2:
                    mlp_layers.append(nn.LeakyReLU())
                    mlp_layers.append(nn.Dropout(dropout))
            self.experts.append(nn.Sequential(*mlp_layers))
        self.gate_net = nn.Sequential(
            nn.Linear(pair_dim, gate_hidden), 
            nn.ReLU(), 
            nn.Linear(gate_hidden, num_experts)
            )

    def forward(self, node_emb, dist_mat, origin_totals=None):
        b, N, emb = node_emb.shape
        device = node_emb.device

        dist = dist_mat.to(device).unsqueeze(0).unsqueeze(-1).expand(b, N, N, 1)
        hi = node_emb.unsqueeze(2).expand(-1, -1, N, -1)
        hj = node_emb.unsqueeze(1).expand(-1, N, -1, -1)

        pair = torch.cat([hi, hj, dist], dim=-1)
        pair_flat = pair.reshape(b * N * N, -1)

        gate_w = F.softmax(self.gate_net(pair_flat) / (self.gate_temp + 1e-9), dim=-1).reshape(b, N, N, self.num_experts)
        
        expert_logits_list = []
        for k in range(self.num_experts):
            out_k = self.experts[k](pair_flat).reshape(b, N, N, self.pre_len).permute(0, 3, 1, 2)
            expert_logits_list.append(out_k)
        expert_stack = torch.stack(expert_logits_list, dim=-1)
        combined_logits = (expert_stack * gate_w.unsqueeze(1)).sum(dim=-1)
        probs = F.softmax(combined_logits, dim=-1)
        if origin_totals is not None:
            totals = origin_totals.unsqueeze(-1) if origin_totals.dim() == 3 else origin_totals.unsqueeze(1).expand(-1, self.pre_len, -1).unsqueeze(-1)
            return probs * totals
        return probs

class ST_CityHAN_Gravity(nn.Module):
    def __init__(self, st_han_model, gravity_head, num_node_features, hidden_dim_for_outflow=64):
        super().__init__()
        self.encoder = st_han_model
        self.decoder = gravity_head
        self.revin = RevIN(num_node_features, affine=True)
        self.outflow_head = MoEResidualOutflowHead(input_dim=64, hidden_dim=hidden_dim_for_outflow, num_experts=3)

    def forward(self, x_series_dict, edge_index_dict, edge_attr_series_dict, dist_mat, prior_totals):
        x_series_dict['city'] = self.revin(x_series_dict['city'], 'norm')
        node_emb = self.encoder(x_series_dict, edge_index_dict, edge_attr_series_dict)
        pred_totals = self.outflow_head(node_emb, prior_totals)
        pred_probs = self.decoder(node_emb, dist_mat, origin_totals=None)
        
        totals_for_prod = F.relu(pred_totals)
        if pred_probs.dim() == 4: 
            totals_expanded = totals_for_prod.unsqueeze(1).unsqueeze(-1) 
        else: 
            totals_expanded = totals_for_prod.unsqueeze(-1).unsqueeze(-1) 
        
        pred_flows = pred_probs * totals_expanded
        
        return pred_flows, pred_totals, pred_probs

# ==========================================
# 4. 数据生成与评估函数
# ==========================================

def generate_dataset_normalized(node_data, edge_data, baidu_index, seq_len, pre_len, train_ratio=0.8, val_ratio=0.2):
    T, num_nodes, _ = node_data.shape
    train_end = int(T * train_ratio)
    raw_train_node, raw_val_node = node_data[:train_end], node_data[train_end:]
    raw_train_edge, raw_val_edge = edge_data[:train_end], edge_data[train_end:]
    raw_train_baidu, raw_val_baidu = baidu_index[:train_end], baidu_index[train_end:]
    
    scaler_node = StandardScaler()
    scaler_node.fit(raw_train_node)
    scaler_flow = MinMaxScaler()
    scaler_flow.fit(raw_train_edge)
    scaler_baidu = MinMaxScaler()
    scaler_baidu.fit(raw_train_baidu)
    
    norm_train_node, norm_val_node = scaler_node.transform(raw_train_node), scaler_node.transform(raw_val_node)
    norm_train_edge, norm_val_edge = scaler_flow.transform(raw_train_edge), scaler_flow.transform(raw_val_edge)
    norm_train_baidu, norm_val_baidu = scaler_baidu.transform(raw_train_baidu), scaler_baidu.transform(raw_val_baidu)
    
    def create_sequences(node, edge, baidu):
        X, Y, B, F_in = [], [], [], []
        for i in range(len(node) - seq_len - pre_len + 1):
            X.append(node[i : i + seq_len])
            Y.append(edge[i + seq_len : i + seq_len + pre_len])
            B.append(baidu[i : i + seq_len])
            F_in.append(edge[i : i + seq_len])
        return np.array(X), np.array(Y), np.array(B), np.array(F_in)

    t_X, t_Y, t_B, t_F = create_sequences(norm_train_node, norm_train_edge, norm_train_baidu)
    v_X, v_Y, v_B, v_F = create_sequences(norm_val_node, norm_val_edge, norm_val_baidu)
    return {'train': (t_X, t_Y, t_B, t_F), 'val': (v_X, v_Y, v_B, v_F)}, {'node': scaler_node, 'flow': scaler_flow, 'baidu': scaler_baidu}

def evaluate_dataset(model, dataloader, device, scalers, edge_index_dict, dist_tensor, prov_tensor, num_provinces):
    model.eval()
    all_preds_real, all_trues_real = [], []
    scaler_flow = scalers['flow']
    with torch.no_grad():
        for batch_X, batch_Y, batch_B, batch_F in dataloader:
            
            prior_totals = batch_F[:, -1, :, :].sum(dim=-1) 
            
            batch_x_series = {'city': batch_X, 'province': prov_tensor[:batch_X.shape[1], :num_provinces, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)}
            batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
            pred_flows, pred_totals, pred_probs = model(
                batch_x_series, edge_index_dict, batch_edge_attr_series, 
                dist_tensor, prior_totals=prior_totals 
            )
            
            all_preds_real.append(scaler_flow.inverse_transform(pred_flows))
            all_trues_real.append(scaler_flow.inverse_transform(batch_Y))
            
    final_pred, final_true = torch.cat(all_preds_real, dim=0), torch.cat(all_trues_real, dim=0)
    return {'MAE': compute_mae(final_pred, final_true), 
            'RMSE': compute_rmse(final_pred, final_true), 
            'R2': r2_score_tensor(final_pred, final_true), 
            'CPC': common_part_commuters(final_pred, final_true)}, final_pred, final_true

def save_decoupling_data(model, dataloader, device, scalers, edge_index_dict, dist_tensor, prov_tensor, num_provinces, num_nodes, save_path):
    """
    [修复] 使用累积计数器生成 time_step，确保所有样本（包括最后一个不完整批次）都有正确的 ID
    """
    model.eval()
    results = []
    scaler_flow = scalers['flow']
    
    if hasattr(scaler_flow, 'min') and hasattr(scaler_flow, 'max'):
        sc_min = float(scaler_flow.min)
        sc_max = float(scaler_flow.max)
    else:
        sc_min = 0.0
        sc_max = 1.0
        
    global_time_step_counter = 0 # 初始化全局计数器

    with torch.no_grad():
        for batch_X, batch_Y, batch_B, batch_F in dataloader:
            batch_x_series = {'city': batch_X, 'province': prov_tensor[:batch_X.shape[1], :num_provinces, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)}
            batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
            prior_totals = batch_F[:, -1, :, :].sum(dim=-1)

            pred_flows_norm, pred_totals_norm, pred_probs = model(
                batch_x_series, edge_index_dict, batch_edge_attr_series, 
                dist_tensor, prior_totals=prior_totals
            )
            
            true_flows_real = scaler_flow.inverse_transform(batch_Y)
            if true_flows_real.dim() == 4: true_flows_real = true_flows_real.squeeze(1)
            
            pred_flows_real = scaler_flow.inverse_transform(pred_flows_norm)
            if pred_flows_real.dim() == 4: pred_flows_real = pred_flows_real.squeeze(1)
            
            true_totals_real = true_flows_real.sum(dim=-1)
            scale_factor = sc_max - sc_min + 1e-7
            pred_totals_real = pred_totals_norm * scale_factor + (num_nodes * sc_min)
            true_probs = true_flows_real / (true_totals_real.unsqueeze(-1) + 1e-9)
            
            B_size, N, _ = pred_flows_real.shape
            
            p_flow = pred_flows_real.cpu().numpy()
            t_flow = true_flows_real.cpu().numpy()
            p_total = pred_totals_real.cpu().numpy()
            t_total = true_totals_real.cpu().numpy()
            p_prob = pred_probs.cpu().numpy()
            t_prob = true_probs.cpu().numpy()
            
            if p_prob.ndim == 4: p_prob = p_prob.squeeze(1)
            if t_prob.ndim == 4: t_prob = t_prob.squeeze(1)

            for b in range(B_size):
                # 使用全局计数器，并在每次循环后递增
                current_time_step = global_time_step_counter
                global_time_step_counter += 1
                
                for i in range(N):
                    for j in range(N):
                        results.append({
                            'time_step': current_time_step,
                            'origin_idx': i,
                            'dest_idx': j,
                            'true_total': float(t_total[b, i]),
                            'pred_total': float(p_total[b, i]),
                            'true_prob': float(t_prob[b, i, j]),
                            'pred_prob': float(p_prob[b, i, j]),
                            'true_flow': float(t_flow[b, i, j]),
                            'pred_flow': float(p_flow[b, i, j])
                        })

    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)
    print(f"Decoupling analysis data saved to {save_path}")
    print(f"Data shape: {df.shape}")

# ==========================================
# 5. 主程序
# ==========================================

if __name__ == "__main__":
    data_dir = "./data"
    best_dir = "./data/best_models_sthan_final_2024"
    plot_dir = "./data/plots_sthan_final_2024"
    os.makedirs(best_dir, exist_ok=True); os.makedirs(plot_dir, exist_ok=True)
    set_seed(42)

    try:
        df_adj = pd.read_csv(os.path.join(data_dir, "csj_adj_2024.csv"), header=None)
        df_edge = pd.read_csv(os.path.join(data_dir, "csj_edge_2024.csv"), header=None)
        df_index = pd.read_csv(os.path.join(data_dir, "csj_index_2024.csv"), header=None)
        df_node = pd.read_csv(os.path.join(data_dir, "csj_node_2024.csv"), header=None)
        df_province = pd.read_csv(os.path.join(data_dir, "csj_province_2024.csv"), header=None)
        coords_df = pd.read_csv(os.path.join(data_dir, "csj_coords_2024.csv"), header=None).values.astype(np.float32)
    except FileNotFoundError:
        print("Data files not found, please check path.")
        exit()

    NUM_CITIES = df_adj.shape[0]
    TIME_STEPS = 72
    NUM_PROVINCES = 4

    node_data_np = df_node.values.reshape(TIME_STEPS, NUM_CITIES, -1)
    edge_data_np = df_edge.values.reshape(TIME_STEPS, NUM_CITIES, NUM_CITIES)
    baidu_index_np = df_index.values.reshape(TIME_STEPS, NUM_CITIES, NUM_CITIES)
    
    total_prov_rows = df_province.values.shape[0]
    prov_time_steps = 24
    province_data_np = df_province.values.reshape(prov_time_steps, NUM_PROVINCES, -1)

    adj_matrix = torch.from_numpy(df_adj.values).float()
    flow_edge_index, _ = dense_to_sparse((adj_matrix > 0.01).float())
    city_to_prov_idx = torch.randint(0, NUM_PROVINCES, (NUM_CITIES,))
    city_to_prov = torch.stack([torch.arange(NUM_CITIES), city_to_prov_idx], dim=0)
    
    edge_index_dict = {
        ('city', 'flow', 'city'): flow_edge_index,
        ('city', 'baidu', 'city'): flow_edge_index,
        ('city', 'belongs_to', 'province'): city_to_prov,
        ('province', 'has', 'city'): city_to_prov.flip([0]),
    }
    
    data_tmp = HeteroData()
    data_tmp['city'].num_nodes = NUM_CITIES 
    data_tmp['province'].num_nodes = NUM_PROVINCES 
    for k, v in edge_index_dict.items(): data_tmp[k].edge_index = v
    transform = AddMetaPaths([[('city', 'belongs_to', 'province'), ('province', 'has', 'city')]])
    data_tmp = transform(data_tmp)
    edge_index_dict[('city', 'metapath_0', 'city')] = data_tmp[('city', 'metapath_0', 'city')].edge_index

    META_PATHS_COMPLEX = {
        ('city', 'flow', 'city'): 'C-F-C',
        ('city', 'baidu', 'city'): 'C-B-C',
        ('city', 'metapath_0', 'city'): 'C-P-C', 
    }
    
    def haversine(coords):
        R = 6371.0; lat, lon = np.radians(coords[:,0]), np.radians(coords[:,1])
        N = coords.shape[0]; d = np.zeros((N,N), dtype=np.float32)
        for i in range(N):
            dlat, dlon = lat - lat[i], lon - lon[i]
            a = np.sin(dlat/2)**2 + np.cos(lat[i])*np.cos(lat)*np.sin(dlon/2)**2
            d[i,:] = R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1-a+1e-12)))
        return d
    dist_mat = haversine(coords_df)

    SEQ_LEN, PRE_LEN = 3, 1
    EPOCHS = 1000
    dataset_dict, scalers = generate_dataset_normalized(node_data_np, edge_data_np, baidu_index_np, SEQ_LEN, PRE_LEN)
    train_X, train_Y, train_B, train_F = dataset_dict['train']
    val_X, val_Y, val_B, val_F = dataset_dict['val']
    scaler_flow = scalers['flow']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_index_dict = {k: v.to(device) for k, v in edge_index_dict.items() if isinstance(v, torch.Tensor)}
    dist_tensor = torch.from_numpy(dist_mat).float().to(device)
    
    train_tensors = [torch.from_numpy(arr).float().to(device) for arr in [train_X, train_Y, train_B, train_F]]
    val_tensors = [torch.from_numpy(arr).float().to(device) for arr in [val_X, val_Y, val_B, val_F]]
    
    scaler_prov = StandardScaler(); scaler_prov.fit(province_data_np)
    prov_feat_tensor = torch.from_numpy(scaler_prov.transform(province_data_np)).float().to(device)
    if prov_feat_tensor.shape[0] < TIME_STEPS: prov_feat_tensor = prov_feat_tensor.repeat(int(TIME_STEPS/prov_feat_tensor.shape[0])+1, 1, 1)

    st_encoder = ST_CityHAN(META_PATHS_COMPLEX, {'city': train_X.shape[-1], 'province': province_data_np.shape[-1]}, 128, 64, heads=2)
    gravity_decoder = MoEGravityHead(64, PRE_LEN, [256, 128], num_experts=2)
    full_model = ST_CityHAN_Gravity(st_encoder, gravity_decoder, num_node_features=train_X.shape[-1]).to(device)
    optimizer = torch.optim.Adam(full_model.parameters(), lr=0.0004, weight_decay=6e-8)
    
    train_dataloader = DataLoader(TensorDataset(*train_tensors), batch_size=8, shuffle=True)
    val_dataloader = DataLoader(TensorDataset(*val_tensors), batch_size=8, shuffle=False)

    print(f"\n--- 开始训练 (MoE-Residual + Prior + Log Loss + Fix ID) ---")
    best_val_cpc = -1.0
    train_loss_history = []
    val_loss_history = []
    total_start_time = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
        full_model.train()
        train_losses = []
        
        for batch_X, batch_Y, batch_B, batch_F in train_dataloader:
            optimizer.zero_grad()
            prior_totals = batch_F[:, -1, :, :].sum(dim=-1) 
            
            batch_x_series = {
                'city': batch_X, 
                'province': prov_feat_tensor[:batch_X.shape[1], :NUM_PROVINCES, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)
            }
            batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
            
            pred_flows, pred_totals, _ = full_model(
                batch_x_series, edge_index_dict, batch_edge_attr_series, 
                dist_tensor, prior_totals=prior_totals 
            )
            
            true_totals = batch_Y.sum(dim=-1)
            if true_totals.dim() == 3: true_totals = true_totals.squeeze(1)
            
            loss_od = F.mse_loss(pred_flows, batch_Y)
            loss_total = F.mse_loss(torch.log1p(F.relu(pred_totals)), torch.log1p(true_totals))
            train_loss = loss_od * 100.0 + loss_total * 1.0
            
            train_loss.backward()
            optimizer.step()
            train_losses.append(train_loss.item())

        avg_train_loss = float(np.mean(train_losses))
        train_loss_history.append(avg_train_loss)

        # Validation Phase
        full_model.eval()
        val_losses = []
        cpc_list = []
        r2_list = []
        
        with torch.no_grad():
            for batch_X, batch_Y, batch_B, batch_F in val_dataloader:
                prior_totals = batch_F[:, -1, :, :].sum(dim=-1)
                
                batch_x_series = {
                    'city': batch_X, 
                    'province': prov_feat_tensor[:batch_X.shape[1], :NUM_PROVINCES, :].unsqueeze(0).expand(batch_X.shape[0], -1, -1, -1)
                }
                batch_edge_attr_series = {'flow': batch_F, 'baidu': batch_B}
                
                pred_flows, _, _ = full_model(
                    batch_x_series, edge_index_dict, batch_edge_attr_series, 
                    dist_tensor, prior_totals=prior_totals
                )
                
                val_loss = F.mse_loss(pred_flows, batch_Y)
                val_losses.append(val_loss.item())
                
                pred_real = scaler_flow.inverse_transform(pred_flows)
                target_real = scaler_flow.inverse_transform(batch_Y)
                
                cpc_list.append(common_part_commuters(pred_real, target_real))
                r2_list.append(r2_score_tensor(pred_real, target_real))

        avg_val_loss = np.mean(val_losses) if val_losses else 0.0
        avg_val_cpc = np.nanmean(cpc_list) if cpc_list else 0.0
        avg_val_r2 = np.nanmean([v for v in r2_list if not np.isnan(v)]) if r2_list else 0.0
        val_loss_history.append(avg_val_loss)
        epoch_time = time.time() - epoch_start_time
        print(f"Epoch [{epoch}/{EPOCHS}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Val CPC: {avg_val_cpc:.4f} | Val R2: {avg_val_r2:.4f} | Time: {epoch_time:.2f}s")

        if avg_val_cpc > best_val_cpc:
            best_val_cpc = avg_val_cpc
            torch.save(full_model.state_dict(), os.path.join(best_dir, "best_st_han_final.pth"))
            
    total_time = time.time() - total_start_time
    
    # Plotting
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, EPOCHS + 1), train_loss_history, label='Train Loss')
    plt.plot(range(1, EPOCHS + 1), val_loss_history, label='Val Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(plot_dir, 'loss_curve_decoupled.png'))
    plt.close()
    
    print(f"训练完成，最佳验证 CPC: {best_val_cpc:.4f}")

    # --- Final Evaluation ---
    print("\n" + "="*40)
    print("=== 最终模型评估 (Real Scale - Best Model) ===")
    print("="*40)
    
    best_model_path = os.path.join(best_dir, "best_st_han_final.pth")
    if os.path.exists(best_model_path):
        print(f"加载最佳模型权重: {best_model_path}")
        full_model.load_state_dict(torch.load(best_model_path, map_location=device))
    else:
        print("未找到最佳模型文件，使用当前模型进行评估。")

    # 1. 评估验证集指标
    val_metrics, val_preds_real, val_trues_real = evaluate_dataset(
        full_model, val_dataloader, device, scalers, 
        edge_index_dict, dist_tensor, prov_feat_tensor, NUM_PROVINCES
    )
    print(f"\n[验证集结果 (Real Scale)]:")
    print(f"MAE : {val_metrics['MAE']:.4f}")
    print(f"RMSE: {val_metrics['RMSE']:.4f}")
    print(f"R2  : {val_metrics['R2']:.4f}")
    print(f"CPC : {val_metrics['CPC']:.4f}")

    # 2. 保存解耦分析数据
    print("\n" + "="*40)
    print("=== 保存解耦分析数据 (Decoupling Analysis) ===")
    print("="*40)
    decoupling_csv_path = os.path.join(plot_dir, 'decoupling_analysisZX.csv')
    
    save_decoupling_data(
        full_model, val_dataloader, device, scalers, 
        edge_index_dict, dist_tensor, prov_feat_tensor, NUM_PROVINCES,
        num_nodes=NUM_CITIES, save_path=decoupling_csv_path
    )