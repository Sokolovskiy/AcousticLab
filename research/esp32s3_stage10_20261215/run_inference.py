"""Run independent reference executors on fixed contiguous shards."""
import subprocess

from experiment import HERE, ROOT, write


def main():
    python = ROOT / 'research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe'
    processes, streams, commands = [], [], []
    for scheme in ['w8a16', 'w16a16']:
        for shard in range(3):
            command = [str(python), str(HERE / 'experiment.py'), scheme, '--shard', str(shard), '--shards', '3']
            stream = (HERE / f'{scheme}-shard{shard}.log').open('x', encoding='utf-8')
            streams.append(stream)
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT))
            commands.append(command)
    codes = [process.wait() for process in processes]
    for stream in streams:
        stream.close()
    write(HERE / 'inference-processes.json', dict(commands=commands, exit_codes=codes,
          method='Six isolated CPU processes; three contiguous shards per immutable reference; one Torch thread per process'))
    assert all(code == 0 for code in codes), codes
    subprocess.run([str(python), str(HERE / 'experiment.py'), 'merge', '--shards', '3'], check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
