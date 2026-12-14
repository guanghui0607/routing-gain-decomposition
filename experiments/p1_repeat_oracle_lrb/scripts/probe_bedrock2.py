"""Probe 2: R1 inference profile + limit; GPT-5.4 reasoning_effort validation; GLM-4.7 thinking toggles; LRB gpt-5 cap."""
import boto3, botocore, json, time, pickle, collections
br = boto3.client('bedrock-runtime', region_name='us-west-2', config=botocore.config.Config(read_timeout=900, retries={'max_attempts': 2}))
P = 'How many positive divisors does 2^4 * 3^3 * 5 have? Give the final answer as \\boxed{N}.'
def call(mid, inf, extra=None):
    kw = dict(modelId=mid, messages=[{'role': 'user', 'content': [{'text': P}]}], inferenceConfig=inf)
    if extra is not None: kw['additionalModelRequestFields'] = extra
    t = time.time(); r = br.converse_stream(**kw); txt, rs, stop, use = '', '', None, {}
    for ev in r['stream']:
        if 'contentBlockDelta' in ev:
            d = ev['contentBlockDelta']['delta']; txt += d.get('text', '')
            if 'reasoningContent' in d: rs += d['reasoningContent'].get('text', '')
        elif 'messageStop' in ev: stop = ev['messageStop'].get('stopReason')
        elif 'metadata' in ev: use = ev['metadata'].get('usage', {})
    return dict(ok=True, text_len=len(txt), text_tail=txt[-80:], reasoning_len=len(rs), reasoning_head=rs[:60], stop=stop, usage=use, lat=round(time.time() - t, 1))
T = [('us.deepseek.r1-v1:0', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 4096}, None),
     ('us.deepseek.r1-v1:0', {'temperature': 0.2, 'maxTokens': 1000000}, None),
     ('us.deepseek.r1-v1:0', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 32768}, None),
     ('us.deepseek.r1-v1:0', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 32778}, None),
     ('us.openai.gpt-5.4', {'maxTokens': 4096}, None),
     ('us.openai.gpt-5.4', {'maxTokens': 4096, 'topP': 1.0}, None),
     ('us.openai.gpt-5.4', {'maxTokens': 4096}, {'reasoning_effort': 'medium'}),
     ('us.openai.gpt-5.4', {'maxTokens': 4096}, {'reasoning_effort': 'high'}),
     ('us.openai.gpt-5.4', {'maxTokens': 4096}, {'reasoning_effort': 'bogus'}),
     ('us.openai.gpt-5.4', {'maxTokens': 4096}, {'reasoning': {'effort': 'bogus'}}),
     ('us.openai.gpt-5.4', {'maxTokens': 4096}, {'totally_unknown_field': 1}),
     ('zai.glm-4.7', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, {'thinking': {'type': 'enabled'}}),
     ('zai.glm-4.7', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, {'enable_thinking': True}),
     ('zai.glm-4.7', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, {'chat_template_kwargs': {'enable_thinking': True}}),
     ('zai.glm-4.7', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, {'reasoning_effort': 'medium'}),
     ('zai.glm-4.7', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, {'totally_unknown_field': 1}),
     ('zai.glm-4.7', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, None),
     ('deepseek.v3-v1:0', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, None),
     ('qwen.qwen3-235b-a22b-2507-v1:0', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, {'top_k': -1}),
     ('deepseek.v3-v1:0', {'temperature': 0.2, 'topP': 1.0, 'maxTokens': 8192}, {'totally_unknown_field': 1}),
     ]
out = []
for mid, inf, ex in T:
    try: r = call(mid, inf, ex)
    except Exception as e: r = dict(ok=False, err=f'{type(e).__name__}: {str(e)[:260]}')
    out.append(dict(model=mid, inf=inf, extra=ex, **r)); print(mid, inf, ex, json.dumps(r)[:330], flush=True)
json.dump(out, open('probe_bedrock2.json', 'w'), indent=1)
recs = pickle.load(open('/tmp/lrbaud_rel/recs.pkl', 'rb'))
for m in ['gpt-5', 'kimi-k2-0905']:
    ct = [int(r.get('completion_tokens') or 0) for t in ['aime', 'gpqa', 'mmlupro', 'livemathbench'] for r in recs.get((t, m), [])]
    mx = max(ct); print('LRB', m, 'n', len(ct), 'max', mx, 'n>=0.98max', sum(c >= 0.98 * mx for c in ct), 'top', sorted(ct)[-6:])
