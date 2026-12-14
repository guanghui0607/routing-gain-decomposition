"""Resumable generation client for T1 (PLAN.md, Review 1). One process per model.

Writes one JSON line per (qid, draw): text (graded content), reasoning (separate, if the server splits it), finish_reason,
prompt/completion tokens, latency, seed, attempts, status ('ok' | 'missing'). Never truncates inputs; a single user
turn = LRB's query verbatim, no system message. Sampling per MODEL_SETTINGS.md.

usage (vLLM):    python gen_client.py --backend vllm --model <tag> --url http://127.0.0.1:8000/v1 --questions questions.jsonl
                   --out gen_<tag>.jsonl [--qids pilot_qids.txt] [--draws 10] [--max-tokens N|none] [--concurrency 128]
usage (Bedrock): python gen_client.py --backend bedrock --model claude-sonnet-4 --bedrock-id global.anthropic... --region us-west-2 ...
"""
import argparse, asyncio, hashlib, json, os, random, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument('--backend', choices=['vllm', 'bedrock'], required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--url', default='http://127.0.0.1:8000/v1')
ap.add_argument('--bedrock-id'); ap.add_argument('--region', default='us-west-2')
ap.add_argument('--questions', required=True); ap.add_argument('--qids')
ap.add_argument('--out', required=True)
ap.add_argument('--draws', type=int, default=10)
ap.add_argument('--max-tokens', default='none')
ap.add_argument('--concurrency', type=int, default=128)
ap.add_argument('--no-top-p', action='store_true', help='Bedrock: do not send topP (rejected by the model)')
ap.add_argument('--no-temperature', action='store_true', help='Bedrock: do not send temperature (rejected by the model)')
ap.add_argument('--extra-json', default=None, help='Bedrock additionalModelRequestFields (JSON)')
ap.add_argument('--max-retries', type=int, default=5)
ap.add_argument('--log', default=None)
ap.add_argument('--skip-from', nargs='*', default=[], help='other output files whose ok/missing rows count as done (pilot reuse / multi-server split)')
ap.add_argument('--server-tag', default=None, help='which server/box served this row (recorded per row)')
a = ap.parse_args()
MAXTOK = None if a.max_tokens == 'none' else int(a.max_tokens)
EXTRA = json.loads(a.extra_json) if a.extra_json else None
TEMP, TOP_P, TOP_K, MIN_P, REP = 0.2, 1.0, -1, 0.0, 1.0
import socket
SERVER = a.server_tag or f'local|{a.url if a.backend == "vllm" else a.bedrock_id}'

def log(msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    if a.log:
        with open(a.log, 'a') as f: f.write(line + '\n')

def seed_of(qid, model, draw):
    return int(hashlib.sha256(f'{qid}|{model}|{draw}'.encode()).hexdigest()[:8], 16) & 0x7fffffff

Q = [json.loads(l) for l in open(a.questions)]
if a.qids:
    keep = [l.strip() for l in open(a.qids) if l.strip()]
    pos = {q: i for i, q in enumerate(keep)}
    Q = sorted([q for q in Q if q['qid'] in pos], key=lambda q: pos[q['qid']])
done = set()
for _f in [a.out] + a.skip_from:
  if os.path.exists(_f):
    for l in open(_f):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get('status') in ('ok', 'missing'): done.add((r['qid'], r['draw']))
# draw-major order: complete draws first, so any time cut leaves whole draws; questions shuffled within a draw (seed 0)
jobs = []
for d in range(a.draws):
    qs = list(Q); random.Random(1000 + d).shuffle(qs)
    jobs += [(q, d) for q in qs if (q['qid'], d) not in done]
log(f'START model={a.model} backend={a.backend} questions={len(Q)} draws={a.draws} todo={len(jobs)} already_done={len(done)} '
    f'max_tokens={MAXTOK} temperature={None if a.no_temperature else TEMP} top_p={None if a.no_top_p else TOP_P} extra={EXTRA} top_k={TOP_K} min_p={MIN_P} rep={REP} conc={a.concurrency}')
outf = open(a.out, 'a')
stats = {'ok': 0, 'missing': 0, 'retries': 0, 'throttles': 0, 'ctoks': 0}
T0 = time.time()

def write(rec):
    outf.write(json.dumps(rec, ensure_ascii=False) + '\n'); outf.flush()

# ---------------- vLLM ----------------
async def call_vllm(client, q, d, seed):
    kw = dict(model=a.model, messages=[{'role': 'user', 'content': q['prompt']}], temperature=TEMP, top_p=TOP_P, seed=seed,
              extra_body={'top_k': TOP_K, 'min_p': MIN_P, 'repetition_penalty': REP})
    if MAXTOK is not None: kw['max_tokens'] = MAXTOK
    r = await client.chat.completions.create(**kw)
    ch = r.choices[0]; msg = ch.message
    reasoning = getattr(msg, 'reasoning_content', None)
    if reasoning is None: reasoning = getattr(msg, 'reasoning', None)
    if reasoning is None and getattr(msg, 'model_extra', None):
        reasoning = msg.model_extra.get('reasoning_content') or msg.model_extra.get('reasoning')
    return dict(text=msg.content or '', reasoning=reasoning, finish_reason=ch.finish_reason,
                prompt_tokens=r.usage.prompt_tokens, completion_tokens=r.usage.completion_tokens,
                request={'temperature': TEMP, 'top_p': TOP_P, 'top_k': TOP_K, 'min_p': MIN_P, 'repetition_penalty': REP,
                         'seed': seed, 'max_tokens': MAXTOK})

# ---------------- Bedrock (streaming Converse, no cache points) ----------------
_br = None
def make_bedrock():
    # created ONCE in the main thread with credentials resolved up front (a lazy per-thread init raced on IMDS and
    # produced NoCredentialsError under concurrency in the first pilot launch)
    global _br
    import boto3, botocore
    sess = boto3.Session(region_name=a.region)
    assert sess.get_credentials().get_frozen_credentials().access_key
    _br = sess.client('bedrock-runtime', config=botocore.config.Config(read_timeout=3600, connect_timeout=30, retries={'max_attempts': 1},
                                                                       max_pool_connections=a.concurrency + 8))
def bedrock_sync(q, seed):
    inf = {'maxTokens': MAXTOK}
    if not a.no_temperature: inf['temperature'] = TEMP
    if not a.no_top_p: inf['topP'] = TOP_P
    kw = dict(modelId=a.bedrock_id, messages=[{'role': 'user', 'content': [{'text': q['prompt']}]}], inferenceConfig=inf)
    if EXTRA: kw['additionalModelRequestFields'] = EXTRA
    resp = _br.converse_stream(**kw)
    text, reasoning, stop, usage = [], [], None, {}
    for ev in resp['stream']:
        if 'contentBlockDelta' in ev:
            dl = ev['contentBlockDelta']['delta']
            if 'text' in dl: text.append(dl['text'])
            if 'reasoningContent' in dl and 'text' in dl['reasoningContent']: reasoning.append(dl['reasoningContent']['text'])
        elif 'messageStop' in ev: stop = ev['messageStop'].get('stopReason')
        elif 'metadata' in ev: usage = ev['metadata'].get('usage', {})
    return dict(text=''.join(text), reasoning=''.join(reasoning) or None, finish_reason=stop,
                prompt_tokens=usage.get('inputTokens'), completion_tokens=usage.get('outputTokens'),
                cache_read=usage.get('cacheReadInputTokens'), cache_write=usage.get('cacheWriteInputTokens'),
                request={'temperature': None if a.no_temperature else TEMP, 'top_p': None if a.no_top_p else TOP_P, 'max_tokens': MAXTOK, 'seed': None, 'additionalModelRequestFields': EXTRA,
                         'note': 'Bedrock Converse has no seed/top_k/min_p/repetition_penalty; provider defaults'})

def is_throttle(e):
    s = repr(e)
    return any(k in s for k in ('ThrottlingException', 'TooManyRequests', 'ServiceUnavailable', 'Too many tokens', 'rate limit',
                                'NoCredentialsError', 'ModelNotReady', 'EndpointConnectionError'))

async def worker(qd, sem, client):
    q, d = qd
    seed = seed_of(q['qid'], a.model, d)
    attempts = 0; throttles = 0; errs = []
    async with sem:
        while True:
            t = time.time()
            try:
                if a.backend == 'vllm':
                    res = await call_vllm(client, q, d, seed)
                else:
                    res = await asyncio.to_thread(bedrock_sync, q, seed)
                attempts += 1
                rec = dict(qid=q['qid'], task=q['task'], model=a.model, draw=d, seed=seed, status='ok', attempts=attempts, server=SERVER,
                           throttles=throttles, latency_s=round(time.time() - t, 2), errors=errs[-3:], ts=time.time(), **res)
                write(rec); stats['ok'] += 1; stats['ctoks'] += res.get('completion_tokens') or 0
                return
            except Exception as e:
                if a.backend == 'bedrock' and is_throttle(e) and throttles < 60:
                    throttles += 1; stats['throttles'] += 1
                    await asyncio.sleep(min(60, 2 ** min(throttles, 6)) + random.random() * 3); continue
                attempts += 1; stats['retries'] += 1
                errs.append(repr(e)[:300])
                if attempts > a.max_retries:
                    write(dict(qid=q['qid'], task=q['task'], model=a.model, draw=d, seed=seed, status='missing', attempts=attempts,
                               throttles=throttles, errors=errs, ts=time.time()))
                    stats['missing'] += 1; log(f'MISSING {q["qid"]} d={d} {errs[-1]}')
                    return
                await asyncio.sleep(5 * attempts)

async def reporter(n):
    while True:
        await asyncio.sleep(120)
        el = time.time() - T0; k = stats['ok'] + stats['missing']
        log(f'PROGRESS {k}/{n} ok={stats["ok"]} missing={stats["missing"]} retries={stats["retries"]} throttles={stats["throttles"]} '
            f'elapsed={el/60:.1f}min out_tok/s={stats["ctoks"]/max(el,1):.0f}')

async def main():
    from concurrent.futures import ThreadPoolExecutor
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(a.concurrency + 4))
    client = None
    if a.backend == 'bedrock': make_bedrock()
    if a.backend == 'vllm':
        import httpx
        from openai import AsyncOpenAI
        client = AsyncOpenAI(base_url=a.url, api_key='x', max_retries=0,
                             timeout=httpx.Timeout(6 * 3600, connect=30),
                             http_client=httpx.AsyncClient(limits=httpx.Limits(max_connections=a.concurrency + 8), timeout=6 * 3600))
    sem = asyncio.Semaphore(a.concurrency)
    rep = asyncio.create_task(reporter(len(jobs)))
    await asyncio.gather(*[worker(j, sem, client) for j in jobs])
    rep.cancel()
    el = time.time() - T0
    log(f'END model={a.model} ok={stats["ok"]} missing={stats["missing"]} retries={stats["retries"]} throttles={stats["throttles"]} '
        f'elapsed={el/60:.1f}min out_tok/s={stats["ctoks"]/max(el,1):.0f}')

asyncio.run(main())
