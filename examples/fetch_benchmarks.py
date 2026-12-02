"""Download the pinned public benchmark snapshots; never load credentials from files."""
import argparse
import json
from pathlib import Path


def main():
    from huggingface_hub import snapshot_download
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='data');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    for row in json.loads((root/'benchmark_revisions.json').read_text()):
        if not row.get('revision'):raise RuntimeError('A pinned revision is required.')
        snapshot_download(repo_id=row['repository'],repo_type='dataset',revision=row['revision'],local_dir=Path(args.output)/('m'+str(row['module'])))
    print('Pinned public snapshots downloaded. Compare input hashes before exact numerical replication.')


if __name__=='__main__':main()
