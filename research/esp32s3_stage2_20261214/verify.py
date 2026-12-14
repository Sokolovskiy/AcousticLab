"""Check completed hardware evidence and reproducibility invariants."""
import json
from pathlib import Path
import hashlib

HERE=Path(__file__).resolve().parent

def read(path): return json.loads((HERE/path).read_text(encoding='utf-8-sig'))

def main():
    baseline=read('run-02/results.json');controls=read('run-08/results.json');reuse=read('run-09/results.json');small=read('run-07/results.json')
    from tensorflow.lite.python import schema_py_generated as schema
    graph=schema.Model.GetRootAsModel((HERE/'controls-02/model.tflite').read_bytes(),0).Subgraphs(0)
    inputs=set(int(x) for x in graph.InputsAsNumpy())
    outputs={int(tensor) for i in range(graph.OperatorsLength()) for tensor in graph.Operators(i).OutputsAsNumpy()}
    assert len(inputs)==5 and graph.OperatorsLength()==5 and not inputs.intersection(outputs)
    assert baseline['hardware_measured'] and baseline['invocations']==18 and baseline['node_observations']==612
    assert baseline['numerical']['all_outputs_bit_exact_to_correct_input_desktop']
    assert all(x['first_divergent_node'] is None for x in baseline['comparisons'])
    assert baseline['intermediate_hashes_repeatable'] and baseline['outputs_bit_exact_between_repeats']
    assert controls['invocations']==6 and controls['node_observations']==30
    assert all(x['first_divergent_node'] is None for x in controls['comparisons'])
    assert all(x['bit_exact'] for x in controls['full_tensor_snapshots'])
    assert len(controls['full_tensor_snapshots'])==6
    assert reuse['comparisons'][0]['first_divergent_node'] is None
    assert all(x['first_divergent_node']==3 for x in reuse['comparisons'][1:])
    assert reuse['input_hash_events'][0]['before']!=reuse['input_hash_events'][0]['after']
    assert all(current['before']==previous['after'] for previous,current in zip(reuse['input_hash_events'],reuse['input_hash_events'][1:]))
    assert all(x['desktop_replay_of_captured_actual_input_bit_exact'] for x in reuse['captured_input_desktop_replay'])
    assert reuse['invocations']==4
    assert reuse['matches_stage1_door_output_by_repeat'][-1]['bit_exact_to_stage1']
    assert small['numerical']['all_outputs_bit_exact_to_correct_input_desktop']
    allocation=next(x for x in small['memory'] if x['event']=='allocated')
    assert allocation['reserved']==524288 and allocation['used']==388044 and allocation['arena_external']
    for run in ['run-05','run-06']:
        value=read(run+'/results.json')
        assert value['invocations']==12 and value['outputs_bit_exact_between_repeats']
        assert value['node_observations']==12*(31 if run=='run-05' else 34)
        assert value['numerical']['all_outputs_bit_exact_to_correct_input_desktop']
        paths=read(run+'/desktop-path-comparison.json')['desktop_paths']
        assert paths['reference']['all_outputs_bit_exact'] and not paths['reference']['node_differences']
        assert paths['builtin']['max_lsb']==(1 if run=='run-05' else 4)
    for run in ['run-10','run-11']:
        value=read(run+'/results.json')
        a=next(x for x in value['memory'] if x['event']=='allocated')
        assert a['reserved']==262144 and not a['arena_external']
        assert value['invocations']==12 and value['outputs_bit_exact_between_repeats']
        assert value['numerical']['all_outputs_bit_exact_to_correct_input_desktop']
    for run in ['run-02','run-03','run-04','run-05','run-06','run-07','run-08','run-09','run-10','run-11']:
        integrity=read(run+'/embedded-integrity.json');value=read(run+'/results.json')
        assert all(x['aligned16'] for x in integrity.values())
        assert hashlib.sha256((HERE/run/'device.txt').read_bytes()).hexdigest()==value['device_log_sha256']
    final=read('final-device-state.json')
    assert final['flash_verification_exit']==0 and final['app_sha256']==read('run-07/build-summary.json')['app_sha256']
    for run in ['run-05','run-10']:
        note=read(run+'/transcript-manifest.json')
        original=(HERE/run/'device.txt').read_bytes()
        transcript=(HERE/run/'device-transcript.txt').read_bytes()
        assert hashlib.sha256(original).hexdigest()==note['original_sha256']
        assert hashlib.sha256(transcript).hexdigest()==note['canonical_sha256']
        def events(blob):
            return [json.loads(line[6:]) for line in blob.decode('utf-8',errors='replace').splitlines() if line.startswith('BENCH ')]
        assert events(original)==events(transcript)
    print('PASS: hardware capture integrity, operator controls, input-reuse causal replay, integer formats and arena experiment')

if __name__=='__main__': main()
