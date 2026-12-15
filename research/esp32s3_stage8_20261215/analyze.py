"""Strict binary UART decoding, per-stage errors and measured hardware summaries."""
import hashlib
import io
import json
from pathlib import Path
import zlib
import numpy as np
HERE=Path(__file__).resolve().parent
SHAPES=dict(normalization=(15600,),windowing=(96,400),fft=(96,257,2),magnitude=(96,257),mel=(96,64),logmel=(96,64))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


def decode(data):
    stream=io.BytesIO(data)
    arrays={}
    times=[]
    profiles=[]
    memory=[]
    init=[]
    done=False
    ready=0
    while line:=stream.readline():
        if line.startswith(b'ARRAY '):
            _,index,name,size=line.strip().split()
            key=(int(index),name.decode('ascii'))
            assert key not in arrays and key[1] in SHAPES,'Duplicate/unknown array'
            size=int(size)
            assert size==np.prod(SHAPES[key[1]])*4,'Invalid array dimensions'
            payload=stream.read(size)
            assert len(payload)==size and stream.readline() in [b'\n',b'\r\n'],'Truncated/corrupt payload'
            values=np.frombuffer(payload,dtype='<f4').reshape(SHAPES[key[1]])
            assert np.isfinite(values).all(),'Nonfinite device output'
            arrays[key]=values.copy()
        elif line.startswith(b'TIME '): times.append(json.loads(line[5:]))
        elif line.startswith(b'PROFILE '): profiles.append(json.loads(line[8:]))
        elif line.startswith(b'MEM '): memory.append(json.loads(line[4:]))
        elif line.startswith(b'INIT '): init.append(int(line[5:]))
        elif b'READY stage8' in line: ready+=1
        elif line.startswith(b'DONE stage8'): done=True
        elif b'Guru Meditation' in line or b'assert failed' in line or b'abort()' in line: raise AssertionError(repr(line))
    assert done and ready==1 and len(init)==1,'Incomplete/duplicate boot'
    assert len(times)==180 and {(x['input'],x['run']) for x in times}=={(i,r) for i in range(18) for r in range(10)},'Missing/repeated timing'
    assert len(profiles)==18 and {x['input'] for x in profiles}==set(range(18)),'Missing profiles'
    for input in range(18):
        assert len({x['crc32'] for x in times if x['input']==input})==1,'Unstable patch'
    return arrays,dict(init_us=init[0],times=times,profiles=profiles,memory=memory)


def metrics(reference,actual):
    reference=np.asarray(reference,dtype=np.float64)
    actual=np.asarray(actual,dtype=np.float64)
    assert reference.shape==actual.shape and np.isfinite(reference).all() and np.isfinite(actual).all()
    delta=actual-reference
    mask=reference!=0
    relative=np.abs(delta[mask]/reference[mask])
    norm=np.linalg.norm(reference.ravel())
    return dict(count=delta.size,mae=float(np.mean(np.abs(delta))),rmse=float(np.sqrt(np.mean(delta**2))),max_abs=float(np.max(np.abs(delta))),relative_nonzero_count=int(mask.sum()),relative_zero_excluded=int((~mask).sum()),relative_mae=float(relative.mean()) if relative.size else None,relative_max=float(relative.max()) if relative.size else None,relative_l2=float(np.linalg.norm(delta.ravel())/norm) if norm else None,bit_exact=bool(reference.tobytes()==actual.tobytes()))


def stats(values):
    x=np.asarray(values,dtype=np.float64)
    return dict(n=x.size,minimum=float(x.min()),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.percentile(x,95,method='linear')),maximum=float(x.max()))


def main():
    assert not (HERE/'summary.json').exists(),'Completed analysis already exists'
    manifest=read_json(HERE/'input-manifest.json')
    captures=[decode((HERE/f'boot{boot}.uart').read_bytes()) for boot in [1,2,3]]
    arrays=captures[0][0]
    assert set(arrays)=={(i,stage) for i in range(18) for stage in SHAPES},'Incomplete stage coverage'
    assert not captures[1][0] and not captures[2][0]
    results={}
    for name,spec in manifest['signals'].items():
        index=spec['index']
        path=HERE/'prepared'/spec['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256']
        reference=np.load(HERE/'prepared'/f'{index:02d}-reference.npz')
        results[name]={stage:metrics(reference[stage],arrays[index,stage]) for stage in SHAPES}
        assert results[name]['normalization']['bit_exact'],'PCM mismatch'
        assert results[name]['windowing']['bit_exact'],'Window/indices mismatch'
        crc=zlib.crc32(arrays[index,'logmel'].astype('<f4').tobytes())
        assert all(x['crc32']==crc for _,capture in captures for x in capture['times'] if x['input']==index),'Boot output mismatch'
        np.savez(HERE/'prepared'/f'{index:02d}-device.npz',**{stage:arrays[index,stage] for stage in SHAPES})
    boot_results=[]
    names=list(SHAPES)
    for boot,(_,capture) in enumerate(captures,1):
        boot_results.append(dict(boot=boot,init_us=capture['init_us'],latency_us=stats([x['us'] for x in capture['times']]),by_input_us={name:stats([x['us'] for x in capture['times'] if x['input']==spec['index']]) for name,spec in manifest['signals'].items()},profile_us={stage:stats([x['us'][k] for x in capture['profiles']]) for k,stage in enumerate(names)},memory=capture['memory']))
    aggregate={stage:metrics(np.concatenate([np.load(HERE/'prepared'/f'{i:02d}-reference.npz')[stage].ravel() for i in range(18)]),np.concatenate([arrays[i,stage].ravel() for i in range(18)])) for stage in SHAPES}
    summary=dict(initialization_us=stats([capture['init_us'] for _,capture in captures]),bit_exact_policy='IEEE bytes, including signed zero; zero numerical error alone is not bit identity',aggregate_comparison=aggregate,status='physical device measured',boots=boot_results,pooled_latency_us=stats([x['us'] for _,capture in captures for x in capture['times']]),comparison=results,all_boot_patch_crc32_match=True,relative_error_policy='pointwise only where reference != 0, no epsilon mask; relative L2 undefined for all-zero reference',profile_policy='one separate instrumented patch per input; timer overhead included in profiles, excluded from uninstrumented total',timing_policy='10 timed patches after one warmup per input per reset; UART/validation/diagnostic copies excluded; interrupts and scheduling included',firmware_bytes=(HERE/'build/acousticlab_stage8.bin').stat().st_size)
    write_json(HERE/'summary.json',summary)
    write_json(HERE/'capture-metadata.json',[capture for _,capture in captures])
    plot(manifest)
    print(json.dumps(dict(latency_us=summary['pooled_latency_us'],firmware_bytes=summary['firmware_bytes'],max_logmel_abs=max(x['logmel']['max_abs'] for x in results.values())),indent=2))


def plot(manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=HERE/'plots'
    output.mkdir(exist_ok=False)
    for name,spec in manifest['signals'].items():
        index=spec['index']
        reference=np.load(HERE/'prepared'/f'{index:02d}-reference.npz')['logmel']
        actual=np.load(HERE/'prepared'/f'{index:02d}-device.npz')['logmel']
        error=np.abs(actual-reference)
        fig,axes=plt.subplots(1,3,figsize=(12,3.4),constrained_layout=True)
        low,high=min(reference.min(),actual.min()),max(reference.max(),actual.max())
        if low==high: high=low+1e-6
        for ax,value,title in zip(axes,[reference,actual,error],['TensorFlow FP32','ESP32-S3 FP32','Absolute error']):
            im=ax.imshow(value.T,origin='lower',aspect='auto',extent=[0,.96,0,64],vmin=0 if title=='Absolute error' else low,vmax=max(float(error.max()),1e-12) if title=='Absolute error' else high)
            ax.set(title=title,xlabel='STFT time (s)',ylabel='Mel band index')
            fig.colorbar(im,ax=ax)
        fig.suptitle(name)
        fig.savefig(output/f'{index:02d}-{name}.png',dpi=140)
        plt.close(fig)

if __name__=='__main__': main()
