import torch
from .engine import *
@torch.inference_mode()
def test():
    torch.manual_seed(4)
    c=Qwen3_5TextConfig(vocab_size=128,hidden_size=64,head_dim=32,linear_key_head_dim=16,
            linear_value_head_dim=16,linear_num_key_heads=2,linear_num_value_heads=2,
            num_hidden_layers=8,num_attention_heads=4,num_key_value_heads=2,intermediate_size=96,
            rope_parameters=dict(rope_type="default",rope_theta=10000,partial_rotary_factor=1.,
                                 mrope_section=[5,5,6]))
    c._attn_implementation="sdpa"
    m=hf.Qwen3_5ForCausalLM(c).eval()
    for layer in m.model.layers:
        if hasattr(layer,'linear_attn'):
            layer.linear_attn.A_log.zero_()
    ids=torch.randint(0,128,(1,146))
    ref=m(ids[:,:132],use_cache=True,logits_to_keep=1)
    s=Session(m,146)
    yp=s.prefill(ids[0,:132].tolist(),64)
    print((ref.logits-yp).abs().max())
    torch.testing.assert_close(ref.logits,yp,atol=1.e-5,rtol=1.e-4)
    d=Decoder(s,ids[:,132:133],False)
    for i in range(132,146):
        ref=m(ids[:,i:i+1],past_key_values=ref.past_key_values,use_cache=True)
        yp=d.step(None,forced=ids[:,i:i+1])[1]
        print(i,(ref.logits-yp).abs().max())
        torch.testing.assert_close(ref.logits,yp,atol=1.e-5,rtol=1.e-4)
if __name__=="__main__":
    torch.set_num_threads(1)
    test()
