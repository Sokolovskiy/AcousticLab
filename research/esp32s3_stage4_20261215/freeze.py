"""Freeze reproducibility and provenance without changing scientific results."""
import platform
import subprocess
from common import HERE, ROOT, read, sha, write


def git(directory, *arguments):
    return subprocess.check_output(['git', '-C', str(directory), *arguments], text=True).strip()


def main():
    from importlib.metadata import version
    state = read(HERE / 'final-device-state.json')
    assert state['restored'] and state['full_readback_match']
    assert state['before_sha256'] == sha(HERE / 'pre-stage4-flash.bin')
    assert state['after_sha256'] == sha(HERE / 'post-restore-flash.bin')
    sources = {}
    for label, path in [('esp-dl', ROOT / 'research/esp32s3_stage3_20261214/deps/esp-dl'),
                        ('esp-ppq', ROOT / 'research/esp32s3_stage3_20261214/deps/esp-ppq'),
                        ('esp-idf', ROOT.__class__('C:/esp/v6.1/esp-idf'))]:
        sources[label] = dict(path=str(path), head=git(path, 'rev-parse', 'HEAD'),
                              status=git(path, 'status', '--porcelain', '--untracked-files=no'),
                              untracked_status=git(path, 'status', '--porcelain', '--untracked-files=all'))
        sources[label]['untracked_files'] = {name: sha(path / name) for name in git(path, 'ls-files', '--others', '--exclude-standard').splitlines()}
        assert sources[label]['status'] == '', sources[label]
    write(HERE / 'source-manifest.json', dict(initial_head='b54711cdc373bf93c7ad272af0709563fb411633',
        initial_branch='main', initial_tree_clean=True, stage3_final_commit_verified=True,
        python=platform.python_version(), packages={n: version(n) for n in ['numpy', 'torch', 'onnx', 'onnxruntime', 'esp-ppq']},
        sources=sources, frontend='Canonical TensorFlow YAMNet log-mel on PC; model input NHWC 1x96x64x1 on MCU',
        runtime=dict(param_copy=False, internal_budget_bytes=131072, cores=1, cpu_mhz=240, flash_mhz=80, psram_mhz=80),
        official_references=[
          'https://github.com/tensorflow/models/tree/master/research/audioset/yamnet',
          'https://storage.googleapis.com/audioset/yamnet.h5',
          'https://github.com/espressif/esp-dl/blob/e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a/operator_support_state.md',
          'https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html']))
    provenance = []
    for path in HERE.rglob('*'):
        if not path.is_file() or any(part in {'build', 'managed_components', 'prepared', 'attempts', '__pycache__'} for part in path.relative_to(HERE).parts):
            continue
        if path.suffix not in {'.txt', '.log', '.info', '.lock', '.json', '.csv', '.defaults'} and path.name != 'sdkconfig' and not path.name.endswith('LICENSE'):
            continue
        raw = path.read_bytes()
        normalized = ('\n'.join(line.rstrip() for line in raw.decode('utf-8-sig').splitlines())).rstrip()
        normalized += '\n' if normalized else ''
        if normalized.encode() != raw:
            original = path.with_suffix(path.suffix + '.raw')
            if not original.exists():
                original.write_bytes(raw)
            path.write_text(normalized, encoding='utf-8', newline='\n')
            provenance.append(dict(path=str(path.relative_to(HERE)), original=str(original.relative_to(HERE)),
                original_sha256=sha(original), normalized_sha256=sha(path),
                bench_events_equal=[line for line in raw.decode('utf-8-sig').splitlines() if line.startswith('BENCH ')] ==
                                   [line for line in normalized.splitlines() if line.startswith('BENCH ')]))
    assert all(r['bench_events_equal'] for r in provenance)
    write(HERE / 'normalization-provenance.json', provenance)
    excluded = []
    for path in HERE.rglob('*'):
        if not path.is_file() or any(part in {'build', 'managed_components', '__pycache__'} for part in path.parts):
            continue
        if path.suffix in {'.bin', '.elf', '.map', '.raw'} or any(part in {'prepared', 'attempts'} for part in path.relative_to(HERE).parts):
            excluded.append(dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=sha(path),
                purpose='Full-size model, exact input/output evidence, abandoned export diagnostic, firmware, or previous board state',
                recovery='Re-run pinned scripts with exact source audio; verify SHA256. Previous Flash/UART raw bytes require this local file.',
                backup='Local only; independent backup not established'))
    write(HERE / 'excluded-artifacts.json', excluded)
    write(HERE / 'evidence-manifest.json', {str(p.relative_to(HERE)): dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in HERE.rglob('*') if p.is_file() and not any(part in {'build', 'managed_components', '__pycache__', 'prepared', 'attempts'} for part in p.relative_to(HERE).parts)
        and p.suffix not in {'.bin', '.elf', '.map', '.raw'} and p.name != 'evidence-manifest.json'})


if __name__ == '__main__':
    main()
