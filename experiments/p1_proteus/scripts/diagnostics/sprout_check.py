from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
for rid in ['CARROT-LLM-Routing/SPROUT', 'carrot-llm-routing/SPROUT']:
    try:
        info = api.dataset_info(rid, files_metadata=True)
        print(rid, 'last modified', info.last_modified, 'sha', info.sha)
        for s in info.siblings: print('   ', s.rfilename, s.size)
        break
    except Exception as e: print(rid, 'ERR', str(e)[:120])
import pyarrow.parquet as pq
p = hf_hub_download(rid, [s.rfilename for s in info.siblings if s.rfilename.endswith('.parquet')][0], repo_type='dataset', cache_dir='/root/spcache')
t = pq.read_schema(p); print('columns', [n for n in t.names][:60])
