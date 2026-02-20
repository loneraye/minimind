from transformers import PretrainedConfig, GenerationMixin 
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers import PreTrainedModel

class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.1,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 4,
                "beta_slow": 1,
                "factor": 4,
                "original_max_position_embeddings": 2048,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )




import torch
import torch.nn as nn
from torch.nn import functional as F

# 继承nn.Module类
class RMSNorm(nn.Module):    
# __init__初始化
    def __init__(self,dim:int,eps:float=1e-5):
        super().__init__() #执行父类的初始化功能
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
# _norm
    def _norm(self,x):
        return torch.rsqrt(x.pow(2).mean(-1,keepdim=True) + self.eps) * x
# forward
    def forward(self,x):
        return self.weight * self._norm(x.float()).type_as(x)


from typing import Optional, Tuple, List, Union
import math
# 完成了RoPE和YaRN
def precompute_freqs(
        dim:int,
        end:int=int(32*1024), #end 代表了模型能够处理的最大序列长度 函数会预先算好从第 0 个位置到第 32767 个位置的所有旋转角度
        rope_base:float=1e6,
        rope_scaling:Optional[dict]=None #Optional[X] 等同于 X | None rope_scaling 这个参数：可以是一个 字典 (dict)。也可以是 None（如果不传这个参数，默认就是 None）
):
#写出最初的RoPE式子
    freqs = 1.0 / (rope_base ** (torch.arange(0,dim,2)[:dim//2].float() / dim))

    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow = (
            rope_scaling.get("original_max_position_embeddings",2048),
            rope_scaling.get("factor", 4),
            rope_scaling.get("beta_fast", 4),
            rope_scaling.get("beta_slow", 1)      
        )
    
        if end / orig_max > 1.0:
        #计算corr_dim
            corr_dim = next((i for i in range(dim//2) if 2*math.pi/freqs[i] > orig_max), dim//2)
        #计算power
            power = torch.arange(0,dim//2,device=freqs.device).float() / max(dim//2-1,1)
        #计算beta
            beta = beta_slow + (beta_fast - beta_slow) * power
        #计算scale
            scale = torch.where(
                torch.arange(0,dim//2,device=freqs.device) < corr_dim,
                (beta * factor - beta + 1) / (beta * factor),
                1.0 / factor
            )
        #应用scale
            freqs = freqs * scale
    #生成位置索引 与频率相乘
    t = torch.arange(0,end,device=freqs.device)
    freqs = torch.outer(t,freqs).float()  #[end, dim//2]
#返回一个cos和sin
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)],dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)],dim=-1)
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q,k,cos,sin,unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat([-x[..., x.shape[-1] // 2 :], x[...,: x.shape[-1] // 2]], dim=-1)
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed, k_embed




#输入的x通常代表K或V
def repeat_kv(x:torch.Tensor,n_rep:int)->torch.Tensor:
    batch_size, sentence_len, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (x[:, :, :, None, :]
           .expand(batch_size, sentence_len, num_key_value_heads, n_rep, head_dim)
           .reshape(batch_size, sentence_len, num_key_value_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    def __init__(self,args:MokioMindConfig):
        super().__init__()
        self.num_key_value_heads = (
            args.num_attention_heads
            if args.num_key_value_heads is None
            else args.num_key_value_heads
        )

        assert args.num_attention_heads % args.num_key_value_heads == 0, \
        "num_attention_heads must be devisible by num_key_value_heads"

        self.n_local_heads = args.num_attention_heads
        self.local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.local_kv_heads
        self.head_dim = args.hidden_size // args.num_attention_heads

        # x:[bs,seq_len,hidden_size] -> [bs,seq_len,num_attention_heads*head_dim]
        self.q_proj = nn.Linear(
            args.hidden_size, args.num_attention_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            args.num_attention_heads * self.head_dim, args.hidden_size, bias=False
        )

        self.dropout = args.dropout
        self.attn_dropout = nn.Dropout(p=self.dropout) #发生在 Softmax 之后，与 Value 相乘之前
        self.resid_dropout = nn.Dropout(p=self.dropout) #发生在 Wo 线性投影之后，与残差（Residual）相加之前。
        
        self.flash = (
            hasattr(torch.nn.functional, "scaled_dot_product_attention")
            and args.flash_attention
        )

    def forward(
        self, 
        x: torch.Tensor, 
        position_embedding: Tuple[torch.Tensor,torch.Tensor], #RoPE计算好的cos和sin
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  #KV-cache 存储了之前已经生成过的k和v 训练时通常是 None（因为是一次性看到全句），推理时则会传入
        use_cache=False,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # x: [bs, seq_len, hidden_size]
        # 投影 在Linear计算q,k,v
        bs,seq_len,_ = x.shape
        xq,xk,xv = self.q_proj(x),self.k_proj(x),self.v_proj(x)
        # 把输入拆分成多个头，用view
        xq = xq.view(bs, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bs, seq_len, self.num_key_value_heads, self.head_dim)
        xv = xv.view(bs, seq_len, self.num_key_value_heads, self.head_dim)
        # q和k，使用RoPE
        cos,sin = position_embedding
        xq,xk = apply_rotary_pos_emb(xq,xk,cos[:seq_len],sin[:seq_len])
        # xq xk xv -> [bs, seq_len, heads, heads_dim]
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)

        past_kv = (xk,xv) if use_cache else None
        # 对于k和v，使用repeat(注意KV-cache)
        xq = xq.transpose(1,2) # [bs, heads, seq_len, heads_dim]
        xk = repeat_kv(xk, self.n_rep).transpose(1,2) # [bs, heads, seq_len, heads_dim]
        xv = repeat_kv(xv, self.n_rep).transpose(1,2) # [bs, heads, seq_len, heads_dim]
        # 进行attention计算 softmax(QK^T/sqrt(dk))
        if(
            self.flash
            and seq_len > 1
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            attn_mask = (
                None
                if attention_mask is None
                else attention_mask.view(bs, 1, 1, -1)
                .expand(bs, self.n_local_heads, seq_len, -1)
                .bool()
            )

            output = F.scaled_dot_product_attention(
                xq,
                xk,
                xv,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True # 这是一个解码器（Decoder）任务，请帮我自动屏蔽掉未来的信息，并且尽可能用最快的方式去算
                # 同时传入了 attn_mask=attn_mask 和 is_causal=True 如果 attn_mask 是 None：模型将只应用因果遮罩（适合普通的文本生成）
                # 如果 attn_mask 不是 None：PyTorch 会将你传入的掩码（通常是处理 Padding 填充位置的）与因果遮罩进行 “或（OR）”操作。这意味着：一个 Token 既不能看未来的，也不能看那些无意义的填充占位符
            )
        else:
            scores = (xq @ xk.transpose(-2,-1)) / math.sqrt(self.head_dim) # xq,xk -> [bs, heads, seq_len, heads_dim]
            # scores -> [bs, heads, seq_len, seq_len]
            causal_mask = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
                diagonal=-1
            )

            scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)

            # attention_mask -> (bs, seq_len)
            if attention_mask is not None:
                extend_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extend_attention_mask = (1.0 - extend_attention_mask) * -1e9
                scores = scores + extend_attention_mask

            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = scores @ xv #output -> [bs, heads, seq_len, head_dim]
            # scores -> [bs, heads, seq_len, seq_len]    xv -> [bs, heads, seq_len, heads_dim]       
        # 最后拼接头，输出投影，返回值
        output = output.transpose(1,2).reshape(bs, seq_len, -1) # origin->[bs,seq_len,heads,heads_dim]->[bs,seq_len,heads*heads_dim]
        output = self.resid_dropout(self.o_proj(output))

        return output,past_kv

from transformers.activations import ACT2FN
class FeedForward(nn.Module):
    # 初始化
    def __init__(self, args:MokioMindConfig):
        super().__init__()
        if args.intermediate_size is None:
            intermediate_size = int(args.hidden_size * 8 / 3)
            args.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64) #如果矩阵维度为64，128，256这种 GPU运算效率高
        # 升维 
        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        # 降维
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
        # 门控
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        # dropout
        self.dropout = nn.Dropout(p=args.dropout)
        # 激活函数
        self.act_fn = ACT2FN[args.hidden_act] # 按照激活函数的名字返回对应的真实函数 这里的args.hidden_act其实就是一个字符串名字

    def forward(self,x):
        gated = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.dropout(self.down_proj(gated))


class MokioMindBlock(nn.Module):
    def __init__(self, layer_id:int, config:MokioMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.self_attn = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_laternorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config)  # 多层感知机 和FFN是一个东西

        
    def forward(self, hidden_states, position_embedding, past_key_value=None,
                use_cache=False, attetion_mask=None):
        # 从物理意义上讲，hidden_states是一个形状通常为 (batch_size, seq_len, hidden_size) 的三维张量。
        # 输入端：它是词向量（Embeddings）。
        # 中间层：它是经过一层层注意力机制和 FFN 转换后的特征表示。
        # 输出端：它是最终交给分类头（Head）去预测下一个词的原始素材。
        residual = hidden_states
        hidden_states,present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embedding,
            past_key_value,
            use_cache,
            attetion_mask
        )

        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(hidden_states)

        return hidden_states, present_key_value
    
class MokioMindModel(nn.Module):
    def __init__(self, config:MokioMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size,self.num_hidden_layer=(
            config.vocab_size,
            config.num_hidden_layers
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)  #词嵌入矩阵

        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            MokioMindBlock(i,config) for i in range(self.num_hidden_layer)
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # PoPE预计算
        freqs_sin, freqs_cos = precompute_freqs(
            dim=config.hidden_size // config.num_attention_heads,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling
        )

        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
            self,
            input_ids: Optional[torch.Tensor]=None,  #[bs, seq_len]
            attention_mask: Optional[torch.Tensor]=None,
            past_key_values: Optional[Tuple[Tuple[torch.Tensor]]]=None,
            use_cache: bool=False,
            **kwargs
    ):
        batch_size, seq_len, = input_ids.shape
        
        if hasattr(past_key_values, 'layers'):
            past_key_values = None

        past_key_values = past_key_values or ([None] * len(self.layers)) 

        start_pos = (  # start_pos是Start Position（起始位置）
            past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        )

        hidden_states = self.dropout(self.embed_tokens(input_ids)) # 得到inputs_id经过词嵌入矩阵的结果[bs,seq_len,hidden_size]

        position_embeddings = (
            self.freqs_cos[start_pos : start_pos + seq_len],
            self.freqs_sin[start_pos : start_pos + seq_len]
        )

        presents = []

        for layer_idx, (layer, past_key_value) in enumerate(
            zip(self.layers, past_key_values)
        ):
            hidden_states, present = layer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)

        return hidden_states,presents


class MokioMindForCausalLM(PreTrainedModel,GenerationMixin):
    config_class = MokioMindConfig
    def __init__(self,config:MokioMindConfig):
        self.config = config
        super().__init__(config)
        self.model = MokioMindModel(self.config)
        self.lm_head = nn.Linear(
            self.config.hidden_size, self.config.vocab_size, bias=False    # hidden_states [bs,seq_len,hidden_size]
            )                                                              # -> logits [bs, seq_len, vocab_size] 
        
        # 权重共享
        # 输出层和嵌入层的权重共享
        self.model.embed_tokens.weight = self.lm_head.weight

    
    def forward(
            self, 
            input_ids:Optional[torch.Tensor]=None,
            attention_mask:Optional[torch.Tensor]=None,
            past_key_values:Optional[Tuple[Tuple[torch.Tensor]]]=None,
            use_cache:bool=False,
            Logit_to_keep:Union[int,torch.Tensor]=0, # 一个变量可以是多种指定类型中的任意一种 默认值是0 也就是全保留 一般用于训练
            **args
        ):
        
        hidden_states,past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        # Logit_to_keep是整数，那就保留最后n个位置
        # 生成的时候只需要最后的logit来预测下一个token
        # slice(-Logit_to_keep, None)：
        # 这是一个 Python 切片对象。例如，如果 Logit_to_keep = 1，
        # 那么切片就是 slice(-1, None)，对应 Python 语法里的 [-1:]。
        slices_indices = (
            slice(-Logit_to_keep, None)
            if isinstance(Logit_to_keep, int)
            else Logit_to_keep
        )
        logits = self.lm_head(hidden_states[:, slices_indices, :])   # [bs, -logit_to_keep:, vocab_size] if train logit_to_keep=0 else 1
        # 训练时把所有seq_len位置上的logit都输出是为了一次性把所有seq_len位 也就是到了每一个词的输出保留 加上因果掩码的作用 我们就可以一次性
        # 完成训练的“并行推理” 从而快速的和label进行loss的计算
        return CausalLMOutputWithPast(
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states
        )