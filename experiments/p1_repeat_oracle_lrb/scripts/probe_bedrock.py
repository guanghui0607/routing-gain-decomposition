"""Amendment 3 step 1: probe each Bedrock model: accepted sampling params, max output (via an oversized maxTokens
ValidationException), reasoning blocks, streaming. Writes probe_bedrock.json."""
import boto3, botocore, json, re, time, sys
br = boto3.client('bedrock-runtime', region_name='us-west-2', config=botocore.config.Config(read_timeout=900, retries={'max_attempts': 2}))
MODELS = ['qwen.qwen3-235b-a22b-2507-v1:0', 'deepseek.r1-v1:0', 'deepseek.v3-v1:0', 'zai.glm-4.7',
          'us.anthropic.claude-sonnet-4-5-20250929-v1:0', 'us.openai.gpt-5.4']
P = 'What is 17*23? Think briefly, then give the final answer as \\boxed{N}.'
def call(mid, inf, extra=None, stream=True):
    kw = dict(modelId=mid, messages=[{'role': 'user', 'content': [{'text': P}]}], inferenceConfig=inf)
    if extra: kw['additionalModelRequestFields'] = extra
    t = time.time()
    if stream:
        r = br.converse_stream(**kw); txt, rs, stop, use = '', '', None, {}
        for ev in r['stream']:
            if 'contentBlockDelta' in ev:
                d = ev['contentBlockDelta']['delta']; txt += d.get('text', '')
                if 'reasoningContent' in d: rs += d['reasoningContent'].get('text', '')
            elif 'messageStop' in ev: stop = ev['messageStop'].get('stopReason')
            elif 'metadata' in ev: use = ev['metadata'].get('usage', {})
        return dict(ok=True, text=txt[-120:], reasoning_len=len(rs), reasoning_head=rs[:80], stop=stop, usage=use, lat=round(time.time() - t, 1))
    r = br.converse(**kw)
    return dict(ok=True, out=json.dumps(r['output'])[:300], stop=r.get('stopReason'), usage=r.get('usage'))
res = {}
for mid in MODELS:
    R = res[mid] = {}
    tests = {'t0.2_p1.0_mt4096': ({'temperature': 0.2, 'topP': 1.0, 'maxTokens': 4096}, None),
             't0.2_mt4096': ({'temperature': 0.2, 'maxTokens': 4096}, None),
             'mt_oversize_1000000': ({'temperature': 0.2, 'maxTokens': 1000000}, None),
             'mt_32768': ({'temperature': 0.2, 'maxTokens': 32768}, None),
             'mt_65536': ({'temperature': 0.2, 'maxTokens': 65536}, None)}
    if 'gpt' in mid:
        tests['reasoning_effort_medium'] = ({'temperature': 0.2, 'maxTokens': 4096}, {'reasoning_effort': 'medium'})
        tests['reasoning_effort_medium_notemp'] = ({'maxTokens': 4096}, {'reasoning_effort': 'medium'})
        tests['reasoning_obj_medium'] = ({'maxTokens': 4096}, {'reasoning': {'effort': 'medium'}})
    for name, (inf, extra) in tests.items():
        try: R[name] = call(mid, inf, extra)
        except Exception as e: R[name] = dict(ok=False, err=f'{type(e).__name__}: {str(e)[:300]}')
        print(mid, name, json.dumps(R[name])[:400], flush=True)
json.dump(res, open('probe_bedrock.json', 'w'), indent=1)
