"""Freeze critical payload/build/source identities after a completed run."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(path):
    if path.name == 'preexisting-flash.bin':
        return ('Original 16 MiB board firmware/data before this task',
                'Retain exact bytes and SHA; historical board contents cannot be regenerated; restore at flash offset 0')
    if path.suffix == '.tflite':
        return ('Exact immutable model used for Stage 1 or desktop FP32 reference',
                'Retain exact bytes at recorded source path or an independently verified archive; retraining/re-export does not guarantee identity')
    if path.suffix == '.wav':
        return ('Pinned ESC-50 source audio, CC BY-NC 3.0, for prepared tensors',
                'Use the exact URL and SHA in prepared manifest if still available; verify attribution and SHA before use')
    if path.name == 'inputs.bin' or path.suffix == '.npy':
        return ('Frozen quantized device inputs or raw desktop expected outputs',
                'Run prepare.py into a new directory using the exact model, WAV, frontend and dependency versions; verify recorded SHA')
    if path.suffix == '.log':
        return ('Historical build, flash verification or pre-flash backup diagnostic log',
                'Retain exact local log; rerunning commands creates a new observation, not the historical evidence')
    return ('Built ESP32-S3 firmware or ELF/MAP memory and payload audit evidence',
            'Retain exact bytes; rebuild with recorded IDF/component/toolchain/configuration and validate model/input payload hashes; build timestamps may change binary SHA')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    prepared = HERE / 'prepared-05'
    manifest = json.loads((prepared / 'manifest.json').read_text(encoding='utf-8'))
    model = manifest['models']['Extended_INT16x8']
    assert digest(ROOT / model['source']) == model['sha256']
    paths = [ROOT / model['source'], ROOT / manifest['fp32_comparison']['fp32_source'],
             prepared / 'Extended_INT16x8/model.tflite', prepared / 'Extended_INT16x8/inputs.bin',
             prepared / 'Extended_INT16x8/desktop-outputs.npy',
             HERE / 'run-01/preexisting-flash.bin']
    paths += [ROOT / sample['path'] for sample in manifest['samples']]
    paths += [run / name for name in ('acousticlab_benchmark.bin', 'acousticlab_benchmark.elf',
        'acousticlab_benchmark.map', 'bootloader.bin', 'partition-table.bin')]
    paths += list((HERE / 'run-02').glob('acousticlab_benchmark.*'))
    paths += [HERE / 'run-02' / name for name in ('bootloader.bin', 'partition-table.bin')]
    paths += [HERE / 'prepared-04/Extended_INT16x8' / name for name in ('model.tflite', 'inputs.bin', 'desktop-outputs.npy')]
    paths += list(run.glob('*.log'))
    paths += list((HERE / 'run-01').glob('*.log'))
    paths += list((HERE / 'run-02').glob('*.log'))
    artifacts = []
    for path in paths:
        purpose, recovery = describe(path)
        artifacts.append(dict(path=str(path.relative_to(ROOT)).replace('\\', '/'), bytes=path.stat().st_size,
                              sha256=digest(path), purpose=purpose,
                              backup_status='Local only; independent external backup not confirmed',
                              recovery=recovery))
    source_paths = list(HERE.glob('*.py')) + list(HERE.glob('*.ps1')) + [HERE / 'sdkconfig.defaults',
        ROOT / 'requirements-lock.txt', ROOT / 'models/registry.json']
    source_paths += [ROOT / name for name in ('src/dsp.py', 'src/models/yamnet.py',
        'vendor/yamnet/features.py', 'vendor/yamnet/params.py',
        'research/esp32s3_benchmark_20261212/prepare.py',
        'research/esp32s3_benchmark_20261212/collect.py',
        'research/esp32s3_benchmark_20261212/verify_elf.py',
        'research/extended_formats_20261212/runs/extended-04/artifact_manifest.json',
        'research/quantization_formats_20261212/runs/household-fold5-01/plan.json',
        'research/yamnet_extended/models/yamnet_extended_class_map.csv')]
    firmware = ROOT / 'research/esp32s3_benchmark_20261212/firmware'
    source_paths += [firmware / name for name in ('CMakeLists.txt', 'partitions.csv',
        'main/CMakeLists.txt', 'main/benchmark.cc', 'main/idf_component.yml', 'main/assets.S.in')]
    source_paths += [run / name for name in ('sdkconfig', 'dependencies.lock', 'build-python-lock.txt', 'desktop-python-lock.txt',
                                           'device.txt', 'device-results.json', 'embedded-integrity.json', 'size.json', 'build-summary.json')]
    source_paths += [HERE / name for name in ('desktop-revalidation.json', 'desktop-reference-revalidation.json', 'README.uk.md', 'REPORT.uk.md')]
    source_paths += [prepared / 'manifest.json', prepared / 'Extended_INT16x8/bench_data.h']
    source_paths += [ROOT / record['path'] for record in json.loads((HERE / 'operator-audit.json').read_text(encoding='utf-8'))['files']]
    source_paths += list((firmware / 'managed_components/espressif__esp-tflite-micro/tensorflow/lite/micro/kernels/internal/reference/integer_ops').glob('*.h'))
    sources = {str(path.relative_to(ROOT)).replace('\\', '/'): digest(path) for path in source_paths}
    evidence = dict(initial_head='14a8c8543d5b095b2679320e7b0f8a3ad0bac996',
        branch=subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip(),
        idf_commit=subprocess.check_output(['git', '-C', 'C:/esp/v6.1/esp-idf', 'rev-parse', 'HEAD'], text=True).strip(),
        environment=dict(idf='6.1.0', build_python='3.14.6', desktop_python=manifest['python'],
                         tensorflow=manifest['tensorflow'], numpy=manifest['numpy'],
                         compiler='xtensa-esp-elf GCC 15.2.0 esp-15.2.0_20251204', cmake='4.0.3',
                         tflm='espressif/esp-tflite-micro 1.4.4', esp_nn='1.6.0', esptool='5.6.0'),
        source_sha256=sources, excluded_artifacts=artifacts)
    with (HERE / 'evidence-manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(evidence, stream, indent=2)


if __name__ == '__main__':
    main()
