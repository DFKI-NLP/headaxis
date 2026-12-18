"""HeadAxis extraction, preserving the reference attention recomputation."""
import torch


class HeadAxisExtractor:
    """Extract response-pooled current-value vectors from a causal language model."""

    def __init__(self, model, tokenizer, prompt_character_limit=12000):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.prompt_character_limit = prompt_character_limit

    def format_prompt(self, case):
        messages = case.get('rag_prompt_messages')
        if messages:
            try:
                return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass  # Preserve the reference formatter's raw-prompt fallback.
        raw = case.get('prompt', '')
        # Prepared inputs already follow the shared dataset budget.
        if self.prompt_character_limit and not case.get('input_policy'):
            raw = raw[:self.prompt_character_limit]
        if not raw:
            return ''
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template([{'role':'user','content':raw}], tokenize=False, add_generation_prompt=True)
        return raw

    @torch.inference_mode()
    def extract(self, case):
        prompt = self.format_prompt(case)
        p = self.tokenizer(prompt, return_tensors='pt')['input_ids']
        ids = self.tokenizer(prompt+' '+case['response'], return_tensors='pt')['input_ids'].to(self.model.device)
        prompt_length = p.shape[1]
        response_length = ids.shape[1] - prompt_length
        end = ids.shape[1] - 1
        start = prompt_length
        config = self.model.config
        heads = config.num_attention_heads
        kv_heads = getattr(config,'num_key_value_heads',heads)
        head_dim = (getattr(config,'head_dim',None) or config.hidden_size//heads)
        base = self.model.model
        states = base(ids, output_hidden_states=True, use_cache=False).hidden_states
        positions = torch.arange(start,max(start,end),device=ids.device)
        vectors = []
        for index, layer in enumerate(base.layers):
            hidden = states[index][0]
            value = layer.self_attn.v_proj(layer.input_layernorm(hidden[None])[0])
            value = value.view(-1,kv_heads,head_dim).repeat_interleave(heads//kv_heads,dim=1).float()
            attention = recompute_attention(self.model,hidden,index).float()
            current = attention[:,positions,positions].T[...,None] * value[positions]
            denominator = max(response_length,1)
            vectors.append((current.sum(0)/denominator).half().cpu())
            del attention, value, current
        return torch.stack(vectors).numpy(), {'prompt_tokens':prompt_length,'response_tokens':response_length}

@torch.no_grad()
def recompute_attention(model, x_prev, l):
    """recompute post-softmax attention (H,S,S) at layer l from its input residual x_prev (S,D)."""
    import importlib as _il
    try:
        apply_rotary_pos_emb = getattr(_il.import_module(type(model).__module__), "apply_rotary_pos_emb")
    except Exception:
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    dev = x_prev.device
    lyr = getattr(model.model,'language_model',model.model).layers[l]; sa = lyr.self_attn
    x_prev = x_prev.to(sa.q_proj.weight.dtype)          # match model dtype (fp16 GPU / fp32 CPU)
    cfg = model.config
    H = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", H)
    hd = (getattr(cfg, "head_dim", None) or cfg.hidden_size // H)
    S = x_prev.shape[0]
    xl = lyr.input_layernorm(x_prev.unsqueeze(0))           # (1,S,D)
    q = torch.nn.functional.linear(xl, sa.q_proj.weight, getattr(sa.q_proj, "bias", None))
    k = torch.nn.functional.linear(xl, sa.k_proj.weight, getattr(sa.k_proj, "bias", None))
    _qph = sa.q_proj.weight.shape[0] // H            # per-head q width
    q = q.view(1, S, H, _qph)
    if _qph != hd: q = q[..., :hd]                   # gated attn (Qwen3.5): keep query, drop gate
    q = q.transpose(1, 2)                            # (1,H,S,hd)
    k = k.view(1, S, n_kv, hd).transpose(1, 2)              # (1,n_kv,S,hd)
    if getattr(sa, "q_norm", None) is not None: q = sa.q_norm(q)
    if getattr(sa, "k_norm", None) is not None: k = sa.k_norm(k)
    pos = torch.arange(S, device=dev).unsqueeze(0)
    cos, sin = getattr(model.model,'language_model',model.model).rotary_emb(x_prev.unsqueeze(0), pos)
    cos = cos.to(q.device); sin = sin.to(q.device)   # multi-GPU: rotary may live on another shard
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    if n_kv != H:
        k = k.repeat_interleave(H // n_kv, dim=1)
    # Match native eager arithmetic, including its multiplication order in FP16.
    scores = torch.matmul(q, k.transpose(-1, -2)) * getattr(sa, 'scaling', hd ** -0.5)
    mask = torch.full((S, S), float("-inf"), device=dev, dtype=scores.dtype).triu(1)
    # Match native local attention. Mistral stores the window on its config;
    # hybrid models may override it per layer (including None for full attention).
    window = getattr(sa, 'sliding_window', getattr(cfg, 'sliding_window', None))
    if window is not None:
        query_positions = torch.arange(S, device=dev)[:, None]
        key_positions = torch.arange(S, device=dev)[None, :]
        mask.masked_fill_(query_positions - key_positions >= window, float('-inf'))
    scores = scores + mask
    return torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)[0]
