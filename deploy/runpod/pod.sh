#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
root=$1
source_sha=$2
deadline=$3
run_id=$4
cd "$root"
mkdir -p evidence
ENGINES=${5:-${ENGINES:-vllm,sglang}}
PHASES=${6:-${PHASES:-control,pilot}}
expected_gpus=1
[[ "$ENGINES:$PHASES" != vllm:c[56] ]] || expected_gpus=2
exec >evidence/workload.log 2>&1
server=
timestamp() { date -u +'%FT%TZ'; }
engine_live_count() {
  local processes
  processes=$(ps -eo pid=,pgid=,stat=) || return 1
  awk -v engine="$server" '($1 == engine || $2 == engine) && $3 !~ /^Z/ { count++ }
    END { print count+0 }' <<<"$processes"
}
stop_engine() {
  [[ -n "$server" ]] || return 0
  local live
  kill -TERM -- "-$server" 2>/dev/null || kill -TERM -- "$server" 2>/dev/null || true
  for _ in {1..30}; do
    live=$(engine_live_count) || return 1
    (( live == 0 )) && break
    sleep 1
  done
  if (( live != 0 )); then
    printf 'Engine process group did not stop after TERM; escalating to KILL\n' >&2
    kill -KILL -- "-$server" 2>/dev/null || kill -KILL -- "$server" 2>/dev/null || true
    for _ in {1..5}; do
      sleep 1
      live=$(engine_live_count) || return 1
      (( live == 0 )) && break
    done
  fi
  if (( live != 0 )); then
    printf 'Engine process group remained live after KILL\n' >&2
    return 1
  fi
  wait "$server" 2>/dev/null || true
  server=
}
finish() {
  local code=$?
  trap - EXIT
  trap '' TERM INT
  set +e
  if ! stop_engine; then
    printf 'Engine shutdown could not be verified during finalization\n' >&2
    (( code != 0 )) || code=1
  fi
  timestamp >evidence/ended-utc.txt
  printf '%s\n' "$code" >evidence/workload-exit.txt
  if tar -czf bundle.tmp.tar.gz evidence &&
     mv bundle.tmp.tar.gz evidence.tar.gz &&
     sha256sum evidence.tar.gz >bundle.sha256 &&
     mv bundle.sha256 bundle.ready; then
    exit "$code"
  fi
  printf 'Evidence archive finalization failed; raw evidence retained for partial export\n' >&2
  (( code != 0 )) || code=1
  printf '%s\n' "$code" >evidence/workload-exit.txt
  exit "$code"
}
trap finish EXIT
trap 'touch "$root/STOP"; exit 124' TERM INT
timestamp >evidence/started-utc.txt

nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader > evidence/gpu.csv
free -h > evidence/host-memory.txt
df -h . > evidence/disk.txt
python3 - "$expected_gpus" <<'PY' > evidence/base-runtime.txt
import platform, shutil, sys
from pathlib import Path
import torch

mem = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
               if line.startswith('MemAvailable:'))) * 1024
print(sys.version, platform.machine(), platform.libc_ver(), torch.__version__, torch.version.cuda)
assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
assert sys.version_info[:2] == (3, 12)
assert torch.cuda.device_count() == int(sys.argv[1])
for i in range(torch.cuda.device_count()):
    gpu = torch.cuda.get_device_properties(i)
    total_free, _ = torch.cuda.mem_get_info(i)
    print('GPU:', gpu.name, 'VRAM bytes:', gpu.total_memory, 'GPU free bytes:', total_free, 'RAM free bytes:', mem)
    assert gpu.name == 'NVIDIA A40' and (gpu.major, gpu.minor) == (8, 6)
    assert gpu.total_memory >= 44 * 2**30 and total_free >= 8 * 2**30
assert mem >= 8 * 2**30 and shutil.disk_usage('.').free >= 20 * 2**30
PY
python3 -m venv .venv
py=$PWD/.venv/bin/python
vllm=$PWD/.venv/bin/vllm
wheel='https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl#sha256=9918be806fb2808c406547ff4f9f43870ac6ff28dc4b179291fcf532145bb50b'
c4_pins=()
if [[ "$ENGINES:$PHASES" == vllm:c[456] ]]; then
  c4_pins=('fastapi==0.136.3' 'starlette==1.10.0' 'uvicorn==0.56.0')
fi
"$py" -m pip --disable-pip-version-check install --no-cache-dir --retries 0 \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  'torch==2.13.0+cu129' 'torchvision==0.28.0+cu129' \
  'torchaudio==2.11.0+cu129' 'torchcodec==0.16.0+cu129' 'httpx==0.29.0' 'huggingface_hub==2.7.0' \
  "vllm @ $wheel" "${c4_pins[@]}" >evidence/install.log 2>&1
"$py" -m pip freeze >evidence/pip-freeze.txt
"$py" - <<'PY' >evidence/gpu-runtime.json
import importlib.metadata as md
import json, sys
import torch

assert md.version('vllm') == '0.32.0+cu129'
assert torch.__version__ == '2.13.0+cu129' and torch.version.cuda == '12.9'
assert torch.cuda.is_bf16_supported(including_emulation=False)
a = torch.ones((32,32), device='cuda', dtype=torch.bfloat16)
assert ((a @ a) == 32).all().item()
import torchcodec.decoders
print(json.dumps({'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                  'vllm': md.version('vllm'), 'torchcodec': md.version('torchcodec'),
                  'gpu': torch.cuda.get_device_name(0), 'bf16_smoke': 'PASS'}))
PY
"$vllm" serve --help=all > serve-help.txt
for flag in --host --port --revision --tokenizer-revision --dtype --max-model-len --max-num-seqs --enforce-eager --no-enable-prefix-caching --kv-cache-memory-bytes; do
  grep -Fq -- "$flag" serve-help.txt
done
"$vllm" download-kernels > evidence/kernels.log 2>&1
rev=c1899de289a04d12100db370d81485cdf75e47ca
model=Qwen/Qwen3-0.6B
kv_bytes=1073741824
if [[ "$ENGINES:$PHASES" == vllm:c[456] ]]; then
  model=Qwen/Qwen3-4B
  rev=1cfa9a7208912126459214e8b04321603b3df60c
  kv_bytes=1380188160
  # The experiment uses disconnect cancellation and never mounts dev interfaces.
  export VLLM_SERVER_DEV_MODE=0
  "$py" -m pip check >evidence/c4-pip-check.txt
fi
export HF_HOME="$root/huggingface"
deadline_epoch=$(date -u -d "$deadline" +%s)
admitted() { [[ ! -e "$root/STOP" ]] && (( $(date +%s) < deadline_epoch )); }
download_model() {
  local name=$1 revision=$2 suffix=${3:-}
  admitted
  timestamp >"evidence/model-download-started-utc$suffix.txt"
  MODEL_NAME="$name" MODEL_REVISION="$revision" MODEL_EVIDENCE_SUFFIX="$suffix" HF_HUB_OFFLINE=0 \
    timeout 600 "$py" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
import json
revision = os.environ["MODEL_REVISION"]
model = os.environ["MODEL_NAME"]
cached = Path(os.environ["HF_HOME"]) / "hub" / ("models--"+model.replace("/", "--")) / "snapshots" / revision
before = cached.is_dir() and any(cached.glob("*.safetensors"))
snapshot = Path(snapshot_download(model, revision=revision, max_workers=4, local_files_only=before))
assert snapshot.name == revision and any(snapshot.glob("*.safetensors"))
if model == "Qwen/Qwen3-4B":
    weights = sorted(path.stat().st_size for path in snapshot.glob("*.safetensors"))
    assert weights == [99630640, 3957900840, 3987450520], "Unexpected 4B weight shards"
    config = json.loads((snapshot / "config.json").read_bytes())
    assert tuple(config[k] for k in ("num_hidden_layers", "num_key_value_heads", "head_dim")) == (36, 8, 128)
suffix = os.environ["MODEL_EVIDENCE_SUFFIX"]
Path(f"evidence/model-file-cache{suffix}.json").write_text(json.dumps({
    "model": model, "revision": revision, "files_cached_before_download_step": before,
    "engine_starts_reuse_local_files": True, "download_attempted": not before
}))
print(snapshot.name)
PY
  timestamp >"evidence/model-download-ended-utc$suffix.txt"
  admitted
}
if [[ "$ENGINES:$PHASES" == vllm:c[456] ]]; then
  df -B1 --output=avail "$root" | tail -n 1 | awk '$1 >= 30*1024^3 {ok=1} END {exit !ok}'
fi
download_model "$model" "$rev"
export HF_HUB_OFFLINE=1
lifecycle_event() {
  "$py" - "$run_id-$1" "$2" "${3:-}" <<'PY'
import json, re, sys, time
row = {"run_id": sys.argv[1], "event": sys.argv[2], "mono_ms": time.monotonic_ns()/1e6}
if sys.argv[2] == "LOG_WEIGHTS_LOADED":
    from pathlib import Path
    found = re.search(r"Model loading took .*? and ([\d.]+) seconds", Path(sys.argv[3]).read_text(errors="replace"))
    if found:
        row["duration_ms"] = float(found.group(1)) * 1000
print(json.dumps(row))
PY
}
start_engine() {
  local arm=$1 seqs=$2 cache=$3 cache_flag=--no-enable-prefix-caching
  shift 3
  admitted || return 1
  [[ "$cache" == false ]] || cache_flag=--enable-prefix-caching
  local args=(serve "$model" --revision "$rev" --tokenizer-revision "$rev" --dtype bfloat16
    --max-model-len 4096 --max-num-seqs "$seqs" --kv-cache-memory-bytes "$kv_bytes"
    --enforce-eager "$cache_flag" --host 127.0.0.1 --port 8000 "$@")
  printf '%q ' "$vllm" "${args[@]}" >"evidence/$arm.command.txt"
  printf '\n' >>"evidence/$arm.command.txt"
  lifecycle_event "$arm" ENGINE_START >"evidence/$arm.lifecycle.jsonl"
  setsid "$vllm" "${args[@]}" >"evidence/$arm.server.log" 2>&1 &
  server=$!
  local ready_limit=$((SECONDS+240)) seen_start=0 seen_loaded=0
  while admitted && (( SECONDS < ready_limit )) && kill -0 "$server" 2>/dev/null; do
    if (( seen_start == 0 )) && grep -Fq 'Starting to load model' "evidence/$arm.server.log"; then
      lifecycle_event "$arm" LOG_MODEL_LOAD_START >>"evidence/$arm.lifecycle.jsonl"
      seen_start=1
    fi
    if (( seen_loaded == 0 )) && grep -Fq 'Model loading took' "evidence/$arm.server.log"; then
      lifecycle_event "$arm" LOG_WEIGHTS_LOADED "evidence/$arm.server.log" >>"evidence/$arm.lifecycle.jsonl"
      seen_loaded=1
    fi
    if curl --noproxy '*' --silent --fail --max-time 2 http://127.0.0.1:8000/health >/dev/null; then
      lifecycle_event "$arm" READY >>"evidence/$arm.lifecycle.jsonl"
      "$py" - "$seqs" "$cache" "${1:-}" "$model" "$rev" "$kv_bytes" >"evidence/$arm.runtime.json" <<'PY'
import importlib.metadata as md, json, platform, subprocess, sys
import torch
driver = subprocess.check_output(["nvidia-smi","--query-gpu=driver_version,memory.total","--format=csv,noheader,nounits"], text=True).strip().split(",")
model, rev, kv_bytes = sys.argv[4:7]
out = dict(template_id="runpod-torch-v280",image="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
    gpu=torch.cuda.get_device_name(0),gpu_vram_mib=int(driver[1]),driver_version=driver[0],
    python_version=platform.python_version(),torch_version=torch.__version__,cuda_version=torch.version.cuda,
    vllm_version=md.version("vllm"),model=model,model_revision=rev,tokenizer_revision=rev,
    dtype="bfloat16",max_model_len=4096,max_num_seqs=int(sys.argv[1]),kv_cache_memory_bytes=int(kv_bytes),
    enforce_eager=True,thinking=False,prefix_caching=(sys.argv[2]=="true"))
if sys.argv[3] == "--block-size":
    out["block_size"]=16
print(json.dumps(out))
PY
      return $?
    fi
    sleep 1
  done
  return 1
}
install_sglang() {
  sgl_dir="$root/.venv-sglang"
  python3 -m venv "$sgl_dir"
  sgl_py="$sgl_dir/bin/python"
  "$sgl_py" - <<'PY'
import io, pathlib, tarfile, urllib.request, hashlib
recipe=pathlib.Path("sglang-cu129.txt").read_text().splitlines()
commit=next(line.split()[2] for line in recipe if line.startswith("# commit "))
data=urllib.request.urlopen("https://codeload.github.com/sgl-project/sglang/tar.gz/"+commit,timeout=30).read(80_000_001)
if len(data)>80_000_000: raise SystemExit("SGLang source archive exceeds approved preparation bound")
with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as archive:
    assert all(m.name.split("/")[0]=="sglang-"+commit for m in archive.getmembers())
    archive.extractall(".",filter="data")
build=pathlib.Path("sglang-"+commit)/"python"
requirements=build/"pyproject.toml"
text=requirements.read_text()
patches=[line[8:].split(" => ") for line in recipe if line.startswith("# patch ")]
assert len(patches)==4
for old,new in patches:
    if text.count(old)!=1: raise SystemExit("Unexpected tagged metadata pattern: "+old)
    text=text.replace(old,new)
requirements.write_text(text)
pathlib.Path("evidence/sglang-source-sha256.txt").write_text(hashlib.sha256(data).hexdigest()+"\n")
PY
  cp sglang-cu129.txt evidence/sglang-cu129-requirements.txt
  local tagdir="$root/sglang-$(awk '/^# commit / {print $3}' sglang-cu129.txt)/python"
  sed -n 's/^# lock //p' sglang-cu129.txt >evidence/sglang-constraints.txt
  test -s evidence/sglang-constraints.txt
  local torch_wheel
  torch_wheel=$(grep '^torch @ https://' sglang-cu129.txt)
  export PIP_CONFIG_FILE=/dev/null
  local options=(--isolated --disable-pip-version-check --retries 0 --timeout 20 --no-cache-dir
    --index-url https://pypi.org/simple --only-binary=:all: -c evidence/sglang-constraints.txt)
  "$sgl_py" -m pip install "${options[@]}" 'setuptools>=61' 'setuptools-scm>=8' 'setuptools-rust>=1.11' wheel "$torch_wheel" >evidence/sglang-build.log 2>&1
  export SGLANG_BUILD_RUST_EXTS=none SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.19
  "$sgl_py" -m pip install "${options[@]}" --no-build-isolation \
      --dry-run --report evidence/sglang-resolver.json -r evidence/sglang-cu129-requirements.txt "$tagdir" >>evidence/sglang-build.log 2>&1
  "$sgl_py" - <<'PY'
import json, re
from pathlib import Path
plan=json.loads(Path("evidence/sglang-resolver.json").read_text())
locked=dict(line.split("==", 1) for line in Path("evidence/sglang-constraints.txt").read_text().splitlines())
locked["sglang"]="0.5.19"
for item in plan["install"]:
    metadata=item["metadata"]
    name=re.sub(r"[-_.]+", "-", metadata["name"].lower())
    if ("-cu13" in name or name in {"nvidia-cuda-runtime","nvidia-cuda-cccl","nvidia-cuda-nvcc","nvidia-cuda-nvrtc"}):
        raise SystemExit("CUDA 13 dependency rejected: "+name)
    if locked.get(name) != metadata["version"]:
        raise SystemExit("Unexpected dependency or version: "+name+"=="+metadata["version"])
PY
  "$sgl_py" -m pip install "${options[@]}" --no-build-isolation \
      -r evidence/sglang-cu129-requirements.txt "$tagdir" >>evidence/sglang-build.log 2>&1
  "$sgl_py" -m pip check >evidence/sglang-pip-check.txt
  "$sgl_py" -m pip freeze >evidence/sglang-pip-freeze.txt
  "$sgl_py" - <<'PY' >evidence/sglang-abi-smoke.txt
import importlib.metadata as md, torch, sglang, sgl_kernel
from pathlib import Path
from torchcodec import decoders
locked=dict(line.split("==", 1) for line in Path("evidence/sglang-constraints.txt").read_text().splitlines())
for name, version in locked.items():
    assert md.version(name) == version, (name, md.version(name), version)
assert md.version("sglang")=="0.5.19" and md.version("sglang-kernel")=="0.4.6.post1+cu129"
assert torch.__version__=="2.13.0+cu129" and torch.version.cuda=="12.9"
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)=="NVIDIA A40"
assert torch.cuda.get_device_capability(0)==(8,6) and torch.cuda.is_bf16_supported(including_emulation=False)
x=torch.ones((16,16),device="cuda",dtype=torch.bfloat16)
assert ((x@x)==16).all().item()
print("A40 CUDA 12.9 imports and BF16 matmul passed.")
PY
}

disk_guard() {
  local required=$1 free
  free=$(df -B1 --output=avail "$root" | tail -n 1 | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ ]] && (( free >= required * 1024 * 1024 * 1024 )) || {
    printf 'Temporary disk headroom refused; expected at least %s GiB free\n' "$required"
    return 1
  }
}
assert_idle() {
  local original free
  original=$(awk -F',' 'NR==1 {print int($4)}' evidence/gpu.csv)
  for _ in {1..25}; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
    [[ "$free" =~ ^[0-9]+$ ]] && (( free >= original - 512 )) && return 0
    sleep 1
  done
  printf 'Engine handoff refused: GPU memory did not return to baseline\n'
  return 1
}
sample() {
  local py_exec=$1 exp=$2 label=$3 arm=$4 config=$5
  shift 5
  local comparison=()
  [[ "$exp" == E05 ]] || comparison=(--comparison-session "$run_id")
  admitted
  PYTHONPATH="$root/source/src" "$py_exec" -B -m inferencelab run-cloud \
     --config "$root/source/experiments/plans/$config" --out "$root/evidence/$label" \
     --runtime "$root/evidence/$arm.runtime.json" --git-head "$source_sha" \
     --deadline "$deadline" --stop-file "$root/STOP" "${comparison[@]}" "$@"
}
require_samples() {
  "$py" - "$1" "$2" "$3" <<'PY'
import json,sys
from pathlib import Path
label,expected,warm=sys.argv[1:]
data=json.loads(Path("evidence",label,"manifest.json").read_text())
a=data["aggregate"]
assert data["status"]=="complete" and int(expected)==a["measured"]==a["completed"]
assert int(warm)==a["warmups"]==a["warmup_errors"]["OK"]
PY
}
verify_overlap() {
  "$py" - "$1" <<'PY'
import itertools,json,sys
from pathlib import Path
rows=[json.loads(s) for s in Path("evidence",sys.argv[1],"raw.jsonl").read_text().splitlines()]
for group in {r["tags"].get("sampling_block") for r in rows}:
    subset=[r for r in rows if r["phase"]=="measured" and r["tags"].get("sampling_block")==group]
    for width in (1,2):
        cohort=[r for r in subset if r["tags"]["client_concurrency"]==width]
        assert len(cohort)==6
        pairs=[(a["request_id"],b["request_id"]) for a,b in itertools.combinations(cohort,2)
               if min(a["t_end_ns"],b["t_end_ns"])>max(a["t0_ns"],b["t0_ns"])]
        if width==1: assert not pairs
        else: assert len(pairs)==3 and len(set(sum(pairs,())))==6
PY
}
start_sglang() {
  local arm=$1 width=$2 cache=${3:-false}
  admitted
  local snapshot="$HF_HOME/hub/models--${model//\//--}/snapshots/$rev"
  [[ -f "$snapshot/config.json" && -f "$snapshot/tokenizer.json" ]]
  local args=(-m sglang.launch_server --host 127.0.0.1 --port 8000 --model-path "$snapshot" --tokenizer-path "$snapshot"
    --served-model-name "$model" --dtype bfloat16 --context-length 4096 --max-running-requests "$width"
    --max-total-tokens 9360 --kv-cache-dtype bfloat16 --cuda-graph-backend-decode=disabled
    --cuda-graph-backend-prefill=disabled --skip-server-warmup --attention-backend triton --sampling-backend pytorch
    --enable-metrics --enable-cache-report)
  [[ "$cache" == true ]] || args+=(--disable-radix-cache)
  printf '%q ' "$sgl_py" "${args[@]}" >"evidence/$arm.command.txt"
  printf '\n' >>"evidence/$arm.command.txt"
  local log="$root/evidence/$arm.server.log"
  lifecycle_event "$arm" ENGINE_START >"evidence/$arm.lifecycle.jsonl"
  SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false PATH="$sgl_path" setsid "$sgl_py" "${args[@]}" >"$log" 2>&1 &
  server=$!
  local finish_at=$((SECONDS+240))
  until curl --noproxy '*' --silent --fail --max-time 2 http://127.0.0.1:8000/health >/dev/null; do
    kill -0 "$server"
    admitted || return 1
    (( SECONDS < finish_at )) || return 1
    sleep 1
  done
  lifecycle_event "$arm" READY >>"evidence/$arm.lifecycle.jsonl"
  "$sgl_py" - "$width" "$cache" "$model" "$rev" >"evidence/$arm.runtime.json" <<'PY'
import importlib.metadata as md,json,platform,subprocess,sys,torch
driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version,memory.total","--format=csv,noheader,nounits"],text=True).strip().split(",")
model,rev=sys.argv[3:5]
print(json.dumps(dict(template_id="runpod-torch-v280",image="runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404",
    gpu=torch.cuda.get_device_name(0),gpu_vram_mib=int(driver[1]),driver_version=driver[0],
    python_version=platform.python_version(),torch_version=torch.__version__,cuda_version=torch.version.cuda,
    sglang_version=md.version("sglang"),sglang_kernel_version=md.version("sglang-kernel"),
    model=model,model_revision=rev,tokenizer_revision=rev,dtype="bfloat16",
    max_model_len=4096,max_num_seqs=int(sys.argv[1]),kv_capacity_tokens=9360,kv_cache_dtype="bfloat16",
    thinking=False,prefix_caching=(sys.argv[2]=="true"),cuda_graph_disabled=True,health_generation_disabled=True)))
PY
}
verify_vllm_kv_capacity() {
  "$py" - "$1" <<'PY'
import json,re,sys
from pathlib import Path
p=Path("evidence",sys.argv[1]+".runtime.json")
text=Path("evidence",sys.argv[1]+".server.log").read_text()
found=re.search(r"GPU KV cache size: ([0-9,]+) tokens",text)
assert found and int(found.group(1).replace(",",""))==9360
data=json.loads(p.read_text());data["kv_capacity_tokens"]=9360;p.write_text(json.dumps(data))
PY
}
run_control() {
  cp source/workloads/historical-workloads.json historical-workloads.json
  control="vllm-control"
  start_engine "$control" 2 false
  verify_vllm_kv_capacity "$control"
  PYTHONPATH="$root/source/src" "$py" -B -m inferencelab run-cloud \
       --config "$root/source/experiments/plans/E04_vllm_same_pod.toml" --out "$root/matched-workloads.json" \
       --runtime "$root/evidence/$control.runtime.json" --git-head "$source_sha" \
       --deadline "$deadline" --stop-file "$root/STOP" --comparison-session "$run_id" \
       --attest-workloads "$root/historical-workloads.json"
  cp "$root/matched-workloads.json" evidence/matched-workloads.json
  sample "$py" E04 "$control" "$control" E04_vllm_same_pod.toml --matched-workloads "$root/matched-workloads.json"
  require_samples "$control" 12 4
  verify_overlap "$control"
  stop_engine
  assert_idle
}

prepare_sglang() {
  admitted
  # Bound the installer as a child process; it never changes the vLLM environment or system CUDA.
  export root
  disk_guard 35
  "$py" - <<'PY'
from pathlib import Path
driver = Path("evidence/gpu.csv").read_text().split(",")[1].strip()
if tuple(map(int, driver.split("."))) < (575, 51, 3):
    raise SystemExit("SGLang CUDA 12.9 lane requires NVIDIA driver 575.51.03 or newer")
PY
  export -f install_sglang
  timeout --signal=TERM --kill-after=15s 840 bash -e -u -o pipefail -c install_sglang
  disk_guard 20
  admitted
  sgl_py="$root/.venv-sglang/bin/python"
  sgl_path="${sgl_py%/*}:$PATH"
  timestamp >evidence/sglang-dependencies-accepted-utc.txt
}

smoke_sglang() {
  local suffix=${2:-} config_variant=${3:-}
  local report="evidence/sglang-jit-smoke$suffix.json"
  export SGLANG_JIT_CACHE_DIR="$root/sglang-jit$suffix"
  export SGLANG_JIT_CACHE_DEBUG=1
  mkdir -p "$SGLANG_JIT_CACHE_DIR"
  {
    local ninja version
    ninja=$(PATH="$sgl_path" command -v ninja) || {
      printf '%s\n' 'Missing JIT tool: ninja'
      return 1
    }
    [[ "$ninja" == "${sgl_py%/*}/ninja" ]] || {
      printf 'Ninja resolved outside the SGLang venv: %s\n' "$ninja"
      return 1
    }
    version=$(timeout 10 "$ninja" --version)
    printf '%s %s\n' "$ninja" "$version"
    [[ "$version" == 1.13.2 || "$version" == 1.13.2.* ]] || {
      printf '%s\n' 'Expected Ninja 1.13.2'
      return 1
    }
    PATH="$sgl_path" "$sgl_py" - <<'PY'
import os, shutil, subprocess, sysconfig, tempfile
from pathlib import Path
from sglang.kernels.jit.utils.compile.toolchain import cuda_home

for tool in ("gcc", os.environ.get("CXX", "c++")):
    binary = shutil.which(tool)
    if not binary:
        raise SystemExit("Missing JIT tool: " + tool)
    print(binary, subprocess.check_output([binary, "--version"], text=True, timeout=10).splitlines()[0])
cuda = Path(cuda_home())
nvcc = cuda / "bin/nvcc"
version = subprocess.check_output([nvcc, "--version"], text=True, timeout=10)
print(version)
if "release 12." not in version:
    raise SystemExit("JIT compiler is outside CUDA 12")
for path in (cuda / "include/cuda_runtime.h", cuda / "lib64/libcudart.so",
             Path(sysconfig.get_path("include")) / "Python.h"):
    print(path)
    if not path.is_file():
        raise SystemExit("Missing JIT prerequisite: " + str(path))
for directory in (os.environ["SGLANG_JIT_CACHE_DIR"], tempfile.gettempdir()):
    with tempfile.NamedTemporaryFile(dir=directory):
        print("Writable:", directory)
print("SM target: A40 sm_86 (runtime selected)")
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH", ""))
PY
  } >"evidence/sglang-jit-toolchain$suffix.txt" 2>&1
  printf '%s\n' "$SGLANG_JIT_CACHE_DIR" >"evidence/sglang-jit-cache-location$suffix.txt"
  find "$SGLANG_JIT_CACHE_DIR" -type f -printf '%P %s %T@\n' | sort >"evidence/sglang-jit-before$suffix.txt"
  start_sglang "jit-smoke$suffix" 1 "${1:-false}"
  local remaining=$((deadline_epoch-$(date +%s)))
  (( remaining > 0 ))
  (( remaining <= 180 )) || remaining=180
  local started
  started=$(date +%s)
  curl --noproxy '*' --silent --show-error --fail --max-time "$remaining" \
    -H 'Content-Type: application/json' --output "$report" \
    --data '{"model":"'"$model"'","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"seed":42,"max_tokens":8,"ignore_eos":true,"chat_template_kwargs":{"enable_thinking":false}}' \
    http://127.0.0.1:8000/v1/chat/completions
  printf '%s\n' "$(( $(date +%s)-started ))" >"evidence/sglang-jit-smoke-elapsed-seconds$suffix.txt"
  "$sgl_py" - "$report" <<'PY'
import json
import sys
from pathlib import Path
reply = json.loads(Path(sys.argv[1]).read_text())
choice, = reply["choices"]
usage = reply["usage"]
if not (choice["message"]["content"].strip() and choice["finish_reason"] == "length"
        and usage["prompt_tokens"] > 0 and usage["completion_tokens"] == 8
        and usage["total_tokens"] == usage["prompt_tokens"] + 8):
    raise SystemExit("SGLang generation smoke rejected response")
PY
  curl --noproxy '*' --silent --fail --max-time 2 http://127.0.0.1:8000/health >/dev/null
  find "$SGLANG_JIT_CACHE_DIR" -type f -printf '%P %s %T@\n' | sort >"evidence/sglang-jit-after-smoke$suffix.txt"
  if [[ "${1:-false}" == true ]]; then
    sample "$sgl_py" E05 "sglang-e05-token-attestation$suffix.json" "jit-smoke$suffix" "E05_sglang${config_variant}_formal.toml" \
      --cache-workloads "$root/source/workloads/e05-workloads.json" --attest-cache-workloads
  fi
  stop_engine
  assert_idle
  admitted
}

run_cache_experiment() {
  local suffix=${1:-} config_variant=${2:-}
  local workloads="$root/source/workloads/e05-workloads.json"
  local vllm_arm="vllm-e05$suffix" sglang_arm="sglang-e05$suffix" comparison="evidence/e05-comparison$suffix.json"
  smoke_sglang true "$suffix" "$config_variant"
  start_engine "$vllm_arm" 1 true --block-size 16 --enable-prompt-tokens-details
  verify_vllm_kv_capacity "$vllm_arm"
  sample "$py" E05 "$vllm_arm" "$vllm_arm" "E05_cloud${config_variant}_formal.toml" --cache-workloads "$workloads"
  stop_engine
  assert_idle
  start_sglang "$sglang_arm" 1 true
  sample "$sgl_py" E05 "$sglang_arm" "$sglang_arm" "E05_sglang${config_variant}_formal.toml" --cache-workloads "$workloads"
  stop_engine
  assert_idle
  PYTHONPATH="$root/source/src" "$py" -B -m inferencelab compare "evidence/$vllm_arm" "evidence/$sglang_arm" >"$comparison"
  for arm in "$vllm_arm" "$sglang_arm"; do require_samples "$arm" 40 6; done
  "$py" - "$comparison" <<'PY'
import json
import sys
from pathlib import Path
results = json.loads(Path(sys.argv[1]).read_text())["conditions"]
assert len(results) == 2 and all(group["paired"] == 10 for group in results.values())
PY
  find "$SGLANG_JIT_CACHE_DIR" -type f -printf '%P %s %T@\n' | sort >"evidence/sglang-jit-after-e05$suffix.txt"
  printf 'PASS: E05 cache isolation and verified reuse\n' >"evidence/e05-acceptance$suffix.txt"
}

run_scaling_experiment() {
  local model_4b=Qwen/Qwen3-4B revision_4b=1cfa9a7208912126459214e8b04321603b3df60c
  prepare_sglang
  disk_guard 30
  download_model "$model_4b" "$revision_4b" -4b
  disk_guard 20
  run_cache_experiment
  local free
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 24 * 1024 )) || {
    printf '%s\n' '4B admission requires 24 GiB free VRAM'
    return 1
  }
  printf '%s\n' "$free" >evidence/r35-4b-free-mib.txt
  model=$model_4b rev=$revision_4b kv_bytes=$(( 9360 * 2 * 36 * 8 * 128 * 2 ))
  run_cache_experiment -4b _4b
  PYTHONPATH="$root/source/src" "$py" -B -m inferencelab compare-scaling "$root/evidence" >evidence/r35-comparison.json
  printf '%s\n' 'PASS: R3.5 matched model scaling' >evidence/r35-acceptance.txt
}

c4_resources() {
  local free
  admitted && disk_guard 20 && assert_idle || return 1
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 24 * 1024 ))
}

c4_start() {
  local arm=$1 seqs=$2
  c4_resources
  start_engine "$arm" "$seqs" false --block-size 16
  verify_vllm_kv_capacity "$arm"
}

c4_run() {
  local arm=$1 mode=$2
  shift 2
  admitted || return 124
  PYTHONPATH="$root/source/src" "$py" -B -m inferencelab.serving_c4 "$mode" "$@" \
    --out "$root/evidence/$arm" --deadline "$deadline_epoch" --stop-file "$root/STOP" --generation "$arm-$server"
}

run_c4() {
  local probe arm measurement_status=0
  disk_guard 20
  "$py" - <<'PY' >evidence/c4-scheduler-pin.json
from dataclasses import fields
from hashlib import sha256
from importlib.metadata import distribution
import json, sys
from vllm.config import VllmConfig

wheel = distribution("vllm")
assert wheel.version == "0.32.0+cu129" and sys.version_info[:3] == (3, 12, 3)
source = wheel.locate_file("vllm/v1/core/sched/scheduler.py").read_bytes()
assert next(f.default for f in fields(VllmConfig) if f.name == "kv_transfer_config") is None
assert all(marker in source for marker in (
    b"self.defer_block_free = False", b"if kv_transfer_config is not None:",
    b"if multiple_inflight_batches and kv_transfer_config.is_kv_consumer:",
))
print(json.dumps({"wheel": wheel.version, "scheduler_sha256": sha256(source).hexdigest(),
                  "kv_transfer_config_default": None, "defer_block_free_expected": False,
                  "basis": "pinned source, default config and no connector in launch arguments"}))
PY
  for probe in early mid race; do
    arm=c4-direct-$probe
    c4_start "$arm" 2
    c4_run "$arm" direct-probe --probe "$probe"
    stop_engine
    timestamp >"evidence/$arm.exit-verified.txt"
  done
  c4_start c4-overhead 2
  c4_run c4-overhead measure || measurement_status=$?
  stop_engine
  timestamp >evidence/c4-overhead.exit-verified.txt
  for probe in mid deadline race; do
    arm=c4-gateway-$probe
    c4_start "$arm" 2
    c4_run "$arm" gateway-probe --probe "$probe"
    stop_engine
    timestamp >"evidence/$arm.exit-verified.txt"
  done
  if (( measurement_status != 0 )); then
    return "$measurement_status"
  fi
  if (( deadline_epoch - $(date +%s) >= 420 )) && c4_resources; then
    c4_start c4-sweep 8
    c4_run c4-sweep sweep
    stop_engine
    timestamp >evidence/c4-sweep.exit-verified.txt
  else
    printf '%s\n' 'SKIP: optional sweep requires resource admission and seven minutes before cutoff' >evidence/c4-sweep.status
  fi
  printf '%s\n' 'C4 required commands completed' >evidence/c4-acceptance.txt
}

run_c5() {
  local status=0
  local extra=()
  admitted && disk_guard 20 || return 124
  if [[ "$PHASES" == c6 ]]; then
    local manifest="$root/source/workloads/e05-workloads.json"
    [[ -f "$manifest" && ! -L "$manifest" ]] || return 1
    extra=(--cache-workloads "$manifest")
  fi
  PYTHONPATH="$root/source/src" setsid "$py" -B -m inferencelab.serving_c5_run \
    --vllm "$vllm" --deadline "$deadline_epoch" --stop-file "$root/STOP" --out "$root/evidence/$PHASES" "${extra[@]}" &
  server=$!
  wait "$server" || status=$?
  stop_engine || return 1
  return "$status"
}

run_pilot() {
  local phase=pilot
  start_sglang "$phase-serial" 1
  for exp in E01 E02 E03; do
    args=(--matched-workloads "$root/matched-workloads.json")
    if [[ "$exp" == E01 ]]; then
      args+=(--lifecycle "$root/evidence/$phase-serial.lifecycle.jsonl" --lifecycle-run-id "$run_id-$phase-serial")
    fi
    sample "$sgl_py" "$exp" "sglang-$phase-$exp" "$phase-serial" "${exp}_sglang_$phase.toml" "${args[@]}"
  done
  require_samples sglang-pilot-E01 2 0
  require_samples sglang-pilot-E02 3 3
  require_samples sglang-pilot-E03 3 3
  stop_engine
  assert_idle
  start_sglang "$phase-concurrency" 2
  sample "$sgl_py" E04 sglang-pilot-E04 "$phase-concurrency" E04_sglang_pilot.toml --matched-workloads "$root/matched-workloads.json"
  require_samples sglang-pilot-E04 12 4
  verify_overlap sglang-pilot-E04
  PYTHONPATH="$root/source/src" "$py" -B -m inferencelab compare evidence/vllm-control evidence/sglang-pilot-E04 >evidence/same-pod-comparison.json
  "$py" - <<'PY'
import json
from pathlib import Path
r=json.loads(Path("evidence/same-pod-comparison.json").read_text())
assert len(r["conditions"])==2 and all(x["matched"] for x in r["conditions"])
PY
  stop_engine
  find "$SGLANG_JIT_CACHE_DIR" -type f -printf '%P %s %T@\\n' | sort >evidence/sglang-jit-after-pilot.txt
  printf 'PASS: E01–E04 SGLang validation and matched E04 control\n' >evidence/pilot-acceptance.txt
}

run_sglang_formal() {
  # Formal authorization also requires a successful pilot in this session.
  test -f evidence/pilot-acceptance.txt
  assert_idle
  for start in 1 2 3 4 5; do
    arm="sglang-formal-engine-$start"
    start_sglang "$arm" 1
    sample "$sgl_py" E01 "sglang-formal-E01-$start" "$arm" E01_sglang_formal.toml \
      --matched-workloads "$root/matched-workloads.json" \
      --lifecycle "$root/evidence/$arm.lifecycle.jsonl" --lifecycle-run-id "$run_id-$arm"
    require_samples "sglang-formal-E01-$start" 6 0
    if (( start == 5 )); then
      for exp in E02 E03; do
        sample "$sgl_py" "$exp" "sglang-formal-$exp" "$arm" "${exp}_sglang_formal.toml" \
          --matched-workloads "$root/matched-workloads.json"
        require_samples "sglang-formal-$exp" 90 9
      done
    fi
    stop_engine
    assert_idle
  done
  start_sglang sglang-formal-concurrency 2
  sample "$sgl_py" E04 sglang-formal-E04 sglang-formal-concurrency E04_sglang_formal.toml \
    --matched-workloads "$root/matched-workloads.json"
  require_samples sglang-formal-E04 60 20
  verify_overlap sglang-formal-E04
  PYTHONPATH="$root/source/src" "$py" -B -m inferencelab compare evidence/vllm-control evidence/sglang-formal-E04 >evidence/formal-same-pod-E04-block1.json
  PYTHONPATH="$root/source/src" "$py" -B - <<'PY'
import json
from pathlib import Path
from inferencelab.analysis import engine_start_summary
manifests=[json.loads(p.read_text()) for p in sorted(Path("evidence").glob("sglang-formal-E01-*/manifest.json"))]
Path("evidence/formal-engine-start-summary.json").write_text(json.dumps(engine_start_summary(manifests),indent=2)+"\n")
PY
  stop_engine
}

formal_sample() {
  local experiment=$1 arm=$2
  shift 2
  local status=0
  admitted || { printf '%s\t%s\t%s\n' "$experiment" "$arm" 'DEADLINE' >>evidence/formal-sampling.tsv; return 0; }
  PYTHONPATH="$root/source/src" "$py" -B -m inferencelab run-cloud \
    --config "$root/source/experiments/plans/${experiment}_cloud_formal.toml" \
    --out "$root/evidence/$experiment-$arm" --git-head "$source_sha" \
    --runtime "$root/evidence/$arm.runtime.json" --deadline "$deadline" --stop-file "$root/STOP" \
    "$@" || status=$?
  printf '%s\t%s\t%s\n' "$experiment" "$arm" "$status" >>evidence/formal-sampling.tsv
}

run_vllm_formal() {
  for start in 1 2 3 4 5; do
    arm="engine-$start"
    if start_engine "$arm" 1 false; then
      formal_sample E01 "$arm" --lifecycle "$root/evidence/$arm.lifecycle.jsonl" --lifecycle-run-id "$run_id-$arm"
      if (( start == 5 )); then
        formal_sample E02 "$arm"
        formal_sample E03 "$arm"
      fi
    else
      printf 'E01\t%s\tENGINE_UNAVAILABLE\n' "$arm" >>evidence/formal-sampling.tsv
      if (( start == 5 )); then
        printf 'E02\t%s\tENGINE_UNAVAILABLE\nE03\t%s\tENGINE_UNAVAILABLE\n' "$arm" "$arm" >>evidence/formal-sampling.tsv
      fi
    fi
    stop_engine
    assert_idle
  done
  if start_engine concurrency 2 false; then
    formal_sample E04 concurrency
  else
    printf 'E04\tconcurrency\tENGINE_UNAVAILABLE\n' >>evidence/formal-sampling.tsv
  fi
  stop_engine
  printf 'E05\tconditional\tEXCLUDED_OFFLINE_TOKENIZER_UNAVAILABLE\n' >>evidence/formal-sampling.tsv
}

case "$ENGINES:$PHASES" in
  vllm:c4) run_c4 ;;
  vllm:c5) run_c5 ;;
  vllm:c6) run_c5 ;;
  vllm:formal) run_vllm_formal ;;
  vllm:control) run_control ;;
  vllm,sglang:cache) prepare_sglang; run_cache_experiment ;;
  vllm,sglang:scale) run_scaling_experiment ;;
  vllm,sglang:control,pilot|vllm,sglang:control,pilot,formal)
    prepare_sglang
    smoke_sglang
    run_control
    run_pilot
    if [[ "$PHASES" == control,pilot,formal ]]; then
      run_sglang_formal
    fi
    ;;
  *) printf 'Unsupported engine and phase selection\n' >&2; exit 2 ;;
esac
