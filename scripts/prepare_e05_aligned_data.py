import argparse
import hashlib
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    src, dst = Path(args.source), Path(args.output)
    if dst.exists():
        raise FileExistsError(dst)
    table = pq.read_table(src)
    rows = table.to_pylist()
    if not rows:
        raise ValueError('empty dataset')
    envs, extras = [], []
    for i, row in enumerate(rows):
        q = row['question']
        source = row['data_source']
        prompt = row['prompt']
        gt = row['reward_model']['ground_truth']
        target = gt['target']
        assert isinstance(q, str) and q.strip(), i
        assert isinstance(prompt, list) and prompt, i
        assert all(isinstance(m['content'], str) for m in prompt), i
        assert isinstance(target, str) or (
            isinstance(target, list) and target and
            all(isinstance(a, str) for a in target)), i
        env = {'ground_truth': gt, 'question': q, 'data_source': source}
        extra = dict(row.get('extra_info') or {})
        extra.update({'e04_row_index': i, 'question': q,
                      'need_tools_kwargs': True,
                      'tools_kwargs': {'search': {'create_kwargs': env}}})
        envs.append(env)
        extras.append(extra)
    for name, values in [('env_kwargs', envs), ('extra_info', extras)]:
        col = pa.array(values)
        pos = table.schema.get_field_index(name)
        table = (table.set_column(pos, name, col) if pos >= 0
                 else table.append_column(name, col))
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    result = pq.read_table(dst)
    for name in ('question', 'prompt', 'reward_model', 'data_source'):
        assert result[name].equals(table[name]), name
    assert result.num_rows == len(rows)
    h = hashlib.sha256()
    with src.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    dst.with_suffix('.manifest.json').write_text(json.dumps({
        'source': str(src.resolve()), 'source_sha256': h.hexdigest(),
        'rows': len(rows), 'output': str(dst.resolve())
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
