#!/bin/bash
# usage: run_bedrock.sh <pilot|full> <conc>   — launches one gen_client per model (Amendment 3 settings, MODEL_SETTINGS.md)
MODE=$1; C=${2:-48}; cd /opt/t1; mkdir -p genb
Q="--questions questions.jsonl --draws 10 --region us-west-2 --backend bedrock --concurrency $C"
[ "$MODE" = pilot ] && Q="$Q --qids pilot_qids.txt"
PY="/opt/pr8x3/venv/bin/python -I gen_client.py"
go(){ M=$1; shift; [ -n "$ONLY" ] && ! echo " $ONLY " | grep -q " $M " && return; setsid nohup $PY $Q --model $M --out genb/gen_$M.jsonl --log genb/log_$M.txt "$@" > genb/stdout_${M}_$MODE.txt 2>&1 < /dev/null & }
go qwen3-235b-a22b-2507 --bedrock-id qwen.qwen3-235b-a22b-2507-v1:0 --max-tokens 32768
go deepseek-r1 --bedrock-id us.deepseek.r1-v1:0 --max-tokens 32768
go deepseek-v3.1 --bedrock-id deepseek.v3-v1:0 --max-tokens 32768
go glm-4.7 --bedrock-id zai.glm-4.7 --max-tokens 65536
go claude-sonnet-4.5 --bedrock-id us.anthropic.claude-sonnet-4-5-20250929-v1:0 --max-tokens 32768 --no-top-p
go gpt-5.4 --bedrock-id us.openai.gpt-5.4 --max-tokens 32768 --no-top-p --no-temperature --extra-json '{"reasoning": {"effort": "medium"}}'
sleep 45; for f in genb/log_*.txt; do tail -1 $f | cut -c1-260; done; ps aux | grep -c "[g]en_client"; for f in genb/stdout_*_$MODE.txt; do grep -l -i error $f; done; wc -l genb/gen_*.jsonl
