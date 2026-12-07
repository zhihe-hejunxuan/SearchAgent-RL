#!/usr/bin/env bash
# E05: Search-R1-compatible GiGPO. smoke and train share one adapter.
# Usage:
#   bash scripts/run_e05_gigpo.sh smoke configs/e05_aligned_runtime.json
#   bash scripts/run_e05_gigpo.sh train configs/e05_aligned_runtime.json
set -euo pipefail
MODE=${1:?usage: run_e05_gigpo.sh smoke|train CONFIG.json}
CONFIG=${2:?runtime config JSON required}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERL_AGENT="${PROJECT_ROOT}/third_party/verl-agent"
export PROJECT_ROOT
export PYTHONPATH="${PROJECT_ROOT}/src:${VERL_AGENT}${PYTHONPATH:+:${PYTHONPATH}}"
python -c 'import e05_adapter.apply_patches'

exec python - "$MODE" "$CONFIG" <<'PYLAUNCH'
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

mode, config_path = sys.argv[1:]
if mode not in ('smoke', 'train'):
    raise SystemExit('invalid mode')
c = json.loads(Path(config_path).read_text())
repo = Path(c['upstream_dir']).resolve(strict=True)
e04_cfg = Path(c['e04_config']).resolve(strict=True)
adapter = Path(c['adapter_config']).resolve(strict=True)
root = Path(c['output_dir'])
if not root.is_absolute():
    raise ValueError('output_dir must be absolute')
run = root / mode
ids = [str(x) for x in c['gpu_ids']]
if not ids or len(set(ids)) != len(ids) or not all(x.isdigit() for x in ids):
    raise ValueError('invalid authorized GPU list')
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
if commit != '20bd331bdbc9026a5668e11362178e10ab7400c8':
    raise RuntimeError('unexpected verl-agent commit')

# Explicit E04-derived mappings: no fallback to historical planned values.
def parse_args(values):
    result = {}
    for value in values:
        key, sep, val = value.partition('=')
        if not sep or not key or key in result or key.startswith(('+', '~')):
            raise ValueError(f'invalid or duplicate override: {value}')
        result[key] = val
    return result

mapped = parse_args(c['mapped_overrides'])
required = {
    'data.train_files', 'data.val_files', 'data.train_batch_size',
    'data.val_batch_size', 'data.max_prompt_length', 'data.max_response_length',
    'data.return_raw_chat', 'data.filter_overlong_prompts', 'data.truncation',
    'actor_rollout_ref.model.path', 'actor_rollout_ref.actor.optim.lr',
    'actor_rollout_ref.actor.ppo_mini_batch_size',
    'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu',
    'actor_rollout_ref.actor.use_kl_loss',
    'actor_rollout_ref.actor.kl_loss_coef', 'actor_rollout_ref.actor.kl_loss_type',
    'actor_rollout_ref.actor.entropy_coeff', 'actor_rollout_ref.actor.clip_ratio',
    'actor_rollout_ref.rollout.temperature', 'actor_rollout_ref.rollout.top_p',
    'actor_rollout_ref.rollout.top_k',
    'actor_rollout_ref.rollout.tensor_model_parallel_size',
    'actor_rollout_ref.rollout.gpu_memory_utilization',
    'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu',
    'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu',
    'algorithm.use_kl_in_reward', 'env.rollout.n', 'env.max_steps',
    'env.seed', 'env.search.search_url', 'env.search.topk', 'trainer.total_epochs',
}
missing = required - mapped.keys()
if missing:
    raise ValueError(f'missing explicit E04 mapping: {sorted(missing)}')
if mapped['data.return_raw_chat'].lower() != 'true':
    raise ValueError('adapter requires original prompt messages')

# Algorithm settings are fixed; separate validation is executed by E04 evaluator.
fixed = {
    'algorithm.adv_estimator': 'gigpo',
    'algorithm.gamma': '0.95',
    'algorithm.gigpo.step_advantage_w': '1.0',
    'algorithm.gigpo.mode': 'mean_std_norm',
    'algorithm.gigpo.enable_similarity': 'True',
    'algorithm.gigpo.similarity_thresh': '0.9',
    'algorithm.filter_groups.enable': 'False',
    'actor_rollout_ref.actor.use_invalid_action_penalty': 'False',
    'actor_rollout_ref.actor.invalid_action_penalty_coef': '0.0',
    'actor_rollout_ref.model.lora_rank': '0',
    'actor_rollout_ref.rollout.n': '1',
    'actor_rollout_ref.rollout.name': 'vllm',
    'reward_model.enable': 'False',
    'reward_model.reward_manager': 'episode',
    'env.env_name': 'search',
    'trainer.critic_warmup': '0',
    'trainer.n_gpus_per_node': str(len(ids)),
    'trainer.nnodes': '1',
    'trainer.total_training_steps': '2' if mode == 'smoke' else '200',
    'trainer.save_freq': '2' if mode == 'smoke' else '5',
    'trainer.test_freq': '-1',
    'trainer.val_before_train': 'False',
    'trainer.resume_mode': 'disable',
    'trainer.project_name': 'SearchAgent-RL',
    'trainer.experiment_name': f'e05_gigpo_aligned_{mode}',
    'trainer.default_local_dir': json.dumps(str(run / 'checkpoints')),
    'trainer.logger': '[console]',
}
conflicts = fixed.keys() & mapped.keys()
if conflicts:
    raise ValueError(f'remove duplicate fixed keys from mapped_overrides: {sorted(conflicts)}')

if mode == 'smoke':
    smoke = parse_args(c['smoke_overrides'])
    allowed = {
        'data.train_batch_size', 'data.val_batch_size',
        'actor_rollout_ref.actor.ppo_mini_batch_size',
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu',
        'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu',
        'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu',
    }
    if smoke.keys() - allowed:
        raise ValueError('smoke may only reduce batch-related engineering settings')
    if 'data.train_batch_size' not in smoke:
        raise ValueError('provide explicit small smoke question batch')
    if not (0 < int(smoke['data.train_batch_size']) <= int(mapped['data.train_batch_size'])):
        raise ValueError('invalid smoke batch')
    mapped.update(smoke)
args = [f'{k}={v}' for k, v in {**mapped, **fixed}.items()]

# The caller must verify GPU authorization and E04/retriever isolation first.
run.mkdir(parents=True, exist_ok=False)
shutil.copy2(config_path, run / 'runtime.json')
shutil.copy2(e04_cfg, run / 'e04_resolved_config.yaml')
shutil.copy2(adapter, run / 'adapter_config.snapshot')
(run / 'commit.txt').write_text(commit + '\n')
(run / 'overrides.json').write_text(json.dumps(args, indent=2))
project_root = os.environ.get('PROJECT_ROOT')
if not project_root:
    raise RuntimeError('PROJECT_ROOT is not set')
pythonpath_parts = []
for piece in (
    str(Path(project_root) / 'src'),
    str(repo),
    os.environ.get('PYTHONPATH', ''),
):
    for item in piece.split(os.pathsep):
        if item and item not in pythonpath_parts:
            pythonpath_parts.append(item)
pythonpath = os.pathsep.join(pythonpath_parts)
env = dict(os.environ)
env.update(
    CUDA_VISIBLE_DEVICES=','.join(ids),
    E05_ADAPTER_CONFIG=str(adapter),
    PYTHONPATH=pythonpath,
    PROJECT_ROOT=project_root,
    VERL_ATTN_IMPLEMENTATION=os.environ.get('VERL_ATTN_IMPLEMENTATION', 'flash_attention_2'),
)
with (run / 'upstream_diff.patch').open('w') as f:
    subprocess.run(['git', 'diff', 'HEAD'], cwd=repo, stdout=f, check=True)
with (run / 'requirements.txt').open('w') as f:
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=f, check=True)
# Fail before starting trainer if imports or authorized visible GPU count are wrong.
probe = """import e05_adapter.apply_patches
import pathlib, sys, torch, verl, gigpo.core_gigpo as core
repo = pathlib.Path(sys.argv[1]).resolve()
for mod in (verl, core):
    assert pathlib.Path(mod.__file__).resolve().is_relative_to(repo), mod.__file__
assert torch.cuda.device_count() == int(sys.argv[2])
"""
subprocess.run([sys.executable, '-c', probe, str(repo), str(len(ids))],
               cwd=repo, env=env, check=True)
# Hydra config package lives under verl.trainer; must launch that module
# (not e05_adapter.launch_ppo) so primary config resolves. Patches load via
# E05_ADAPTER_CONFIG in TaskRunner / preflight import above.
base = [sys.executable, '-m', 'verl.trainer.main_ppo']
with (run / 'resolved_config.yaml').open('w') as f:
    subprocess.run(base + ['--cfg', 'job', '--resolve'] + args,
                   cwd=repo, env=env, stdout=f, check=True)
# Do not launch if preflight has not been independently completed.
with (run / 'train.log').open('w') as log:
    proc = subprocess.Popen(base + args, cwd=repo, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    raise SystemExit(proc.wait())
PYLAUNCH
