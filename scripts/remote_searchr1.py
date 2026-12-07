#!/usr/bin/env python3
"""Run a bash script on the Search-R1 CPU retriever server via SSH key."""
import subprocess, sys, os, tempfile

HOST = os.environ.get('SEARCHR1_HOST', '211.159.225.178')
USER = os.environ.get('SEARCHR1_USER', 'ubuntu')
KEY = os.environ.get('SEARCHR1_KEY', os.path.expanduser('~/.ssh/searchr1_cpu'))

def run(script: str, timeout: int = 3600) -> int:
    cmd = [
        'ssh', '-i', KEY, '-o', 'IdentitiesOnly=yes',
        '-o', 'StrictHostKeyChecking=accept-new',
        '-o', 'ServerAliveInterval=30',
        f'{USER}@{HOST}', 'bash -s'
    ]
    p = subprocess.run(cmd, input=script, text=True, timeout=timeout)
    return p.returncode

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '-c':
        script = sys.argv[2]
    elif len(sys.argv) > 1:
        script = open(sys.argv[1]).read()
    else:
        script = sys.stdin.read()
    sys.exit(run(script))
