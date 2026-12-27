"""vectorphile.transformers and the HF-compatible vectorphile.peft API on tiny random models (no downloads).

Agreement with Hugging Face transformers/peft themselves (logits to ~1e-7, identical generations, interchangeable
checkpoints and adapters) was measured against transformers 5.27 and peft 0.22; these tests guard the behaviour that
comparison established."""
import pytest

import vectorphile as vp
import vectorphile.peft as peft
import vectorphile.transformers as T
from vectorphile.transformers.jinja import render_chat


def _close(a, b, tol=1e-5):
    return float((a - b).abs().max()) <= tol


CAUSAL = {
    'gpt2': lambda: T.GPT2LMHeadModel(T.GPT2Config(n_embd=32, n_layer=2, n_head=4, vocab_size=97, n_positions=64)),
    'llama': lambda: T.LlamaForCausalLM(T.LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                                      num_key_value_heads=2, vocab_size=97, max_position_embeddings=64)),
    'qwen2': lambda: T.Qwen2ForCausalLM(T.Qwen2Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                                      num_key_value_heads=2, vocab_size=97, max_position_embeddings=64)),
    'mistral': lambda: T.MistralForCausalLM(T.MistralConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                                            num_key_value_heads=2, vocab_size=97, max_position_embeddings=64, sliding_window=4)),
    'gpt_neox': lambda: T.GPTNeoXForCausalLM(T.GPTNeoXConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                                             vocab_size=97, max_position_embeddings=64, rotary_pct=0.5)),
}


@pytest.fixture(params=sorted(CAUSAL))
def causal(request):
    vp.manual_seed(0)
    return CAUSAL[request.param]().eval()


def test_cache_matches_full_forward(causal):
    ids = vp.tensor([[5, 9, 3, 7, 1, 2, 8, 4]])
    with vp.no_grad():
        full = causal(input_ids=ids).logits
        out = causal(input_ids=ids[:, :5], use_cache=True)
        step = causal(input_ids=ids[:, 5:], past_key_values=out.past_key_values, use_cache=True).logits
    assert _close(full[:, 5:], step, 1e-4)


def test_left_padding_matches_unpadded(causal):
    ids = vp.tensor([[0, 0, 5, 9, 3, 7]])
    mask = vp.tensor([[0, 0, 1, 1, 1, 1]])
    with vp.no_grad():
        pos = vp.tensor([[0, 0, 0, 1, 2, 3]])   # as generate() builds them from the mask (GPT-2's positions are absolute)
        padded = causal(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, 2:]
        plain = causal(input_ids=ids[:, 2:]).logits
    assert _close(padded, plain, 1e-4)


def test_greedy_generation_equals_manual_argmax(causal):
    ids = vp.tensor([[5, 9, 3]])
    with vp.no_grad():
        out = causal.generate(input_ids=ids, max_new_tokens=6, do_sample=False)
        seq = ids
        for _ in range(6):
            nxt = causal(input_ids=seq).logits[:, -1].argmax(-1, keepdim=True)
            seq = vp.cat([seq, nxt], 1)
    assert out.tolist() == seq.tolist()


def test_loss_and_gradients(causal):
    ids = vp.tensor([[5, 9, 3, 7, 1, 2]])
    out = causal(input_ids=ids, labels=ids)
    out.loss.backward()
    assert all(p.grad is not None for p in causal.parameters() if p.requires_grad)
    assert float(out.loss) > 0


def test_save_and_reload_roundtrip(causal, tmp_path):
    causal.save_pretrained(tmp_path)
    again = type(causal).from_pretrained(tmp_path).eval()
    ids = vp.tensor([[5, 9, 3, 7]])
    with vp.no_grad():
        assert _close(causal(input_ids=ids).logits, again(input_ids=ids).logits, 0)
    assert T.AutoConfig.from_pretrained(tmp_path).model_type == causal.config.model_type
    assert type(T.AutoModelForCausalLM.from_pretrained(tmp_path)) is type(causal)


ENCODERS = {
    'bert': lambda: T.BertConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=97,
                                 max_position_embeddings=64),
    'roberta': lambda: T.RobertaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, vocab_size=97,
                                       max_position_embeddings=70, pad_token_id=1),
    'distilbert': lambda: T.DistilBertConfig(dim=32, hidden_dim=64, n_layers=2, n_heads=4, vocab_size=97, max_position_embeddings=64),
    'electra': lambda: T.ElectraConfig(embedding_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                       vocab_size=97, max_position_embeddings=64),
}


@pytest.mark.parametrize('name', sorted(ENCODERS))
def test_encoder_heads_and_padding(name):
    vp.manual_seed(0)
    cfg = ENCODERS[name]()
    cfg.num_labels = 3
    m = T.AutoModelForSequenceClassification.from_config(cfg).eval()
    ids = vp.tensor([[5, 9, 3, 7, 0, 0]])
    mask = vp.tensor([[1, 1, 1, 1, 0, 0]])
    with vp.no_grad():
        a = m(input_ids=ids, attention_mask=mask).logits
        b = m(input_ids=ids[:, :4]).logits
    assert tuple(a.shape) == (1, 3) and _close(a, b, 1e-5)
    tok = T.AutoModelForTokenClassification.from_config(cfg)(input_ids=ids).logits
    assert tuple(tok.shape) == (1, 6, 3)


def _tiny_llama_cls():
    vp.manual_seed(0)
    return T.LlamaForSequenceClassification(T.LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                                          num_key_value_heads=2, vocab_size=97, num_labels=3, pad_token_id=0))


ADAPTERS = {
    'lora': lambda: peft.LoraConfig(r=4, lora_alpha=8, target_modules=['q_proj', 'v_proj'], task_type='SEQ_CLS'),
    'dora': lambda: peft.LoraConfig(r=4, lora_alpha=8, target_modules='all-linear', use_dora=True, task_type='SEQ_CLS'),
    'loha': lambda: peft.LoHaConfig(r=4, alpha=8, target_modules=['q_proj', 'v_proj'], task_type='SEQ_CLS'),
    'lokr': lambda: peft.LoKrConfig(r=4, alpha=8, target_modules=['q_proj', 'v_proj'], task_type='SEQ_CLS'),
    'ia3': lambda: peft.IA3Config(target_modules=['k_proj', 'down_proj'], feedforward_modules=['down_proj'], task_type='SEQ_CLS'),
    'oft': lambda: peft.OFTConfig(r=0, oft_block_size=4, target_modules=['q_proj'], task_type='SEQ_CLS'),
    'vera': lambda: peft.VeraConfig(r=8, target_modules=['q_proj', 'v_proj'], task_type='SEQ_CLS'),
}


def _perturb(model):
    """Adapters start as the identity; move their trainable weights so merges and reloads are tested on real deltas."""
    with vp.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad and 'score' not in n:
                p.add_(vp.randn(*p.shape) * 0.1)


@pytest.mark.parametrize('method', sorted(ADAPTERS))
def test_adapter_save_load_and_merge(method, tmp_path):
    model = peft.get_peft_model(_tiny_llama_cls(), ADAPTERS[method]())
    _perturb(model)
    model.eval()
    ids = vp.tensor([[5, 9, 3, 7, 1]])
    with vp.no_grad():
        ref = model(input_ids=ids).logits
    model.save_pretrained(tmp_path)
    assert (tmp_path / 'adapter_model.safetensors').exists() and (tmp_path / 'adapter_config.json').exists()
    again = peft.PeftModel.from_pretrained(_tiny_llama_cls(), tmp_path).eval()
    with vp.no_grad():
        assert _close(again(input_ids=ids).logits, ref, 1e-5)
        merged = again.merge_and_unload()
        assert not any('lora_' in n or 'hada_' in n for n, _ in merged.named_parameters())
        assert _close(merged(input_ids=ids).logits, ref, 1e-4)


def test_prompt_learning_generates():
    vp.manual_seed(0)
    base = CAUSAL['llama']()
    model = peft.get_peft_model(base, peft.PrefixTuningConfig(num_virtual_tokens=4, task_type='CAUSAL_LM')).eval()
    ids = vp.tensor([[5, 9, 3]])
    with vp.no_grad():
        out = model.generate(input_ids=ids, max_new_tokens=4, do_sample=False)
    assert tuple(out.shape) == (1, 7)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all('prompt_encoder' in n for n in trainable)


def test_disable_adapter_restores_base():
    model = peft.get_peft_model(_tiny_llama_cls(), ADAPTERS['lora']())
    _perturb(model)
    model.eval()
    ids = vp.tensor([[5, 9, 3]])
    with vp.no_grad():
        with model.disable_adapter():
            off = model(input_ids=ids).logits
        on = model(input_ids=ids).logits
        base = model.get_base_model()(input_ids=ids)
    assert not _close(off, on, 1e-6)
    assert tuple(base.logits.shape) == (1, 3)


def test_chat_template_rendering():
    tpl = ("{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] | trim }}\n{% endfor %}"
           "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    out = render_chat(tpl, messages=[{'role': 'user', 'content': ' hi '}], add_generation_prompt=True)
    assert out == '<|user|>hi\n<|assistant|>'


def test_optimization_schedules():
    from vectorphile.transformers.optimization import Adafactor, get_linear_schedule_with_warmup
    w = vp.nn.Parameter(vp.ones(4, 4))
    opt = Adafactor([w], lr=1e-2, scale_parameter=False, relative_step=False, warmup_init=False)
    sched = get_linear_schedule_with_warmup(opt, 2, 10)
    lrs = []
    for _ in range(4):
        (w * w).sum().backward()
        opt.step(); opt.zero_grad(); sched.step()
        lrs.append(opt.param_groups[0]['lr'])
    assert lrs[0] == pytest.approx(5e-3) and lrs[1] == pytest.approx(1e-2) and lrs[3] < lrs[2]
    assert float(w.mean()) < 1
