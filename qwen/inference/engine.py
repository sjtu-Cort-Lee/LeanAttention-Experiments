"""One request, no padding. Explicit six decode attention boundaries."""
from pathlib import Path
import json, time
import torch
from torch.nn import functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers import Qwen3_5TextConfig
from safetensors import safe_open

WEIGHTS = Path(__file__).resolve().parents[1]/"model"/"Qwen3.5-0.8B"
FULL = (3, 7, 11, 15, 19, 23)

def load(device="cuda"):
    cfg = Qwen3_5TextConfig.from_pretrained(WEIGHTS, local_files_only=True)
    assert (cfg.num_hidden_layers,cfg.head_dim,cfg.num_attention_heads,cfg.num_key_value_heads)==(24,256,8,2)
    assert tuple(i for i,t in enumerate(cfg.layer_types) if t=="full_attention")==FULL
    cfg._attn_implementation="sdpa"
    # Initialize directly from the text weights. Do not cast the F32 tensors.
    with torch.device("meta"):
        model=hf.Qwen3_5ForCausalLM(cfg)
    with safe_open(next(WEIGHTS.glob("*.safetensors")),framework="pt",device="cpu") as f:
        state={"model."+k.removeprefix("model.language_model."):f.get_tensor(k)
               for k in f.keys() if k.startswith("model.language_model.")}
        state["lm_head.weight"]=state["model.embed_tokens.weight"]
        model.load_state_dict(state,strict=True,assign=True)
        model.tie_weights()
    model.model.rotary_emb=hf.Qwen3_5TextRotaryEmbedding(cfg)
    model.to(device)
    assert model.lm_head.weight.data_ptr()==model.model.embed_tokens.weight.data_ptr()
    return model.eval()

def project(attn,x,rope):
    n=x.shape[1]
    q,gate=attn.q_proj(x).view(1,n,-1,2*attn.head_dim).chunk(2,-1)
    k=attn.k_proj(x).view(1,n,-1,attn.head_dim)
    v=attn.v_proj(x).view(1,n,-1,attn.head_dim).transpose(1,2)
    q,k=hf.apply_rotary_pos_emb(attn.q_norm(q).transpose(1,2),
                                attn.k_norm(k).transpose(1,2),*rope)
    return q,k,v,gate.reshape(1,n,-1)

def finish(layer,x,gate,y):
    z=x+layer.self_attn.o_proj(y.reshape(1,x.size(1),-1)*gate.sigmoid())
    return z+layer.mlp(layer.post_attention_layernorm(z))

def linear_prefill(layer,x,cache,positions):
    """HF 5.3's multi-token path assumes an empty cache. Supply both states on continuation."""
    mod=layer.linear_attn
    i=mod.layer_idx
    prev_conv,prev_state=cache.conv_states[i],cache.recurrent_states[i]
    if prev_conv is None or x.shape[1]==1:
        return layer(x,past_key_values=cache,cache_position=positions,position_embeddings=None)
    old_conv,old_rule=mod.causal_conv1d_fn,mod.chunk_gated_delta_rule
    def conv(x,weight,bias,**kw):
        result=hf.torch_causal_conv1d_update(x,prev_conv,weight,bias)
        cache.conv_states[i]=prev_conv
        return result
    def cont(*args,**kw):
        kw["initial_state"]=prev_state
        return old_rule(*args,**kw)
    mod.causal_conv1d_fn,mod.chunk_gated_delta_rule=conv,cont
    try:
        return layer(x,past_key_values=cache,cache_position=positions,position_embeddings=None)
    finally:
        mod.causal_conv1d_fn,mod.chunk_gated_delta_rule=old_conv,old_rule

def causal(q,k,v):
    # Compute in short strips on builds where Flash SDPA is unavailable.
    n=q.size(2)
    offset=k.size(2)-n
    if q.is_cuda and torch.backends.cuda.is_flash_attention_available():
        from torch.nn.attention.bias import causal_lower_right
        return F.scaled_dot_product_attention(q,k,v,attn_mask=causal_lower_right(n,n+offset),enable_gqa=True)
    ys=[]
    for a in range(0,n,128):
        b=min(n,a+128)
        end=offset+b
        idx=torch.arange(end,device=q.device)
        mask=idx[None,:]<=idx[offset+a:end,None]
        # Collapse GQA query heads into the query-position dimension.
        qq=q[:,:,a:b].reshape(1,k.size(1),-1,k.size(3))
        y=F.scaled_dot_product_attention(qq,k[:,:,:end],v[:,:,:end],
                attn_mask=mask.repeat(q.size(1)//k.size(1),1))
        ys.append(y.reshape(1,q.size(1),b-a,q.size(3)))
    return torch.cat(ys,dim=2)

class Session:
    def __init__(self,model,capacity):
        self.model=model
        self.net=model.model
        self.device=self.net.embed_tokens.weight.device
        self.cfg=model.config
        self.ids=torch.arange(capacity,device=self.device)
        self.cache=hf.Qwen3_5DynamicCache(self.cfg)
        self.full=tuple(self.cache.transformer_layers)
        self.pos=0
        self.kv={i:torch.empty((2,self.cfg.num_key_value_heads,capacity,self.cfg.head_dim),
                          device=self.device,dtype=model.lm_head.weight.dtype) for i in self.full}

    def prefill(self,ids,chunk,checkpoint=lambda:None,save=None):
        assert ids and chunk>1
        for a in range(0,len(ids),chunk):
            idx=torch.as_tensor(ids[a:a+chunk],device=self.device).view(1,-1)
            start=self.pos
            end=self.pos+idx.size(1)
            assert end<=len(self.ids)
            x=self.net.embed_tokens(idx)
            pos=self.ids[start:end]
            rope=self.net.rotary_emb(x,pos[None,:])
            for i,layer in enumerate(self.net.layers):
                if i not in self.full:
                    x=linear_prefill(layer,x,self.cache,pos)
                else:
                    q,k,v,gate=project(layer.self_attn,layer.input_layernorm(x),rope)
                    kv=self.kv[i]
                    kv[0,:,start:end].copy_(k[0])
                    kv[1,:,start:end].copy_(v[0])
                    ks,vs=kv[0:1,:,:end],kv[1:2,:,:end]
                    if save and a+idx.size(1)==len(ids):
                        save(i,q[0,:,-1],ks[0],vs[0])
                    y=causal(q,ks,vs)
                    x=finish(layer,x,gate,y.transpose(1,2))
                    if x.is_cuda:
                        torch.cuda.current_stream().synchronize()
                        checkpoint()
            self.pos=end
        return self.model.lm_head(self.net.norm(x[:,-1:]))

    def save(self):
        self.snap=[(i,c.clone(),r.clone()) for i,(c,r) in enumerate(
            zip(self.cache.conv_states,self.cache.recurrent_states)) if c is not None]
        self.start=self.pos

    def restore(self):
        for i,c,r in self.snap:
            self.cache.conv_states[i].copy_(c)
            self.cache.recurrent_states[i].copy_(r)
        self.pos=self.start

class Decoder:
    """Seven CUDA graphs around the six dynamically sized core attention calls.
    Gated DeltaNet state and convolution buffers keep stable addresses."""
    def __init__(self,s,first,graphs):
        self.s=s
        self.token=first.clone().reshape(1,1)
        self.position=s.ids[s.pos:s.pos+1].clone()
        self.out=[torch.empty((1,1,s.cfg.num_attention_heads,s.cfg.head_dim),
                      dtype=s.model.lm_head.weight.dtype,device=s.device) for i in s.full]
        self.q=[None]*len(s.full)
        self.graphs=[]
        s.save()
        if graphs:
            for _ in range(2):
                s.restore()
                self.step(None)
            s.restore()
            self.position.fill_(s.pos)
            self.token.copy_(first.view(1,1))
            for j in range(len(s.full)+1):
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=torch.cuda.current_stream()), torch.device("cuda"):
                    self.segment(j)
                self.graphs.append(g)
        s.restore()

    def segment(self,j):
        s=self.s
        if j==0:
            self.x=s.net.embed_tokens(self.token)
            self.rope=s.net.rotary_emb(self.x,self.position.view(1,1))
        else:
            self.x=finish(s.net.layers[s.full[j-1]],self.x,self.gate,self.out[j-1])
        if j==len(s.full):
            self.logits=s.model.lm_head(s.net.norm(self.x))
            self.pred=self.logits.argmax(-1)
            return
        i=s.full[j]
        for a in range(0 if not j else s.full[j-1]+1,i):
            prev=s.cache.recurrent_states[a]
            self.x=s.net.layers[a](self.x,past_key_values=s.cache,cache_position=self.position,
                                  position_embeddings=None)
            prev.copy_(s.cache.recurrent_states[a])
            s.cache.recurrent_states[a]=prev
        layer=s.net.layers[i]
        q,k,v,self.gate=project(layer.self_attn,layer.input_layernorm(self.x),self.rope)
        self.q[j]=q[0,:,0]
        s.kv[i][0].index_copy_(1,self.position,k[0])
        s.kv[i][1].index_copy_(1,self.position,v[0])

    def step(self,fn,events=None,forced=None):
        s=self.s
        self.position.fill_(s.pos)
        if forced is not None:
            self.token.copy_(forced)
        L=s.pos+1
        for j,i in enumerate(s.full):
            if self.graphs: self.graphs[j].replay()
            else: self.segment(j)
            q=self.q[j]
            k,v=s.kv[i].unbind(0)
            if events: events[2*j].record()
            if fn is None:
                y=F.scaled_dot_product_attention(q.reshape(1,k.size(0),-1,k.size(2)),
                       k[None,:,:L],v[None,:,:L]).reshape_as(q)
            else:
                y=fn(q,k,v,L)
            if events: events[2*j+1].record()
            self.out[j].copy_(y.view_as(self.out[j]))
        if self.graphs: self.graphs[-1].replay()
        else: self.segment(len(s.full))
        self.token.copy_(self.pred)
        s.pos=L
        return self.pred,self.logits
