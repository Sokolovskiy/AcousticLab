"""Read-only, source-grouped evaluation of existing YAMNet artifacts."""
from __future__ import annotations
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / 'run-01'
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
import csv
import hashlib
import io
import json
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
from scripts.fsd50k_data import DATA, open_eval, digest
from src.models.manager import sha256

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, value):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def pcmhash(x, sr):
    return hashlib.sha256(str((sr, x.shape)).encode() + x.tobytes()).hexdigest()

def history():
    """Inventory record identities in manifests, not unused corpus metadata."""
    ids, hashes, evidence = set(), set(), []
    def walk(x):
        if isinstance(x, dict):
            for key in ('src_file', 'source_id', 'recording_id', 'video_id'):
                if key in x:
                    ids.add(str(x[key]))
            # Bare score dictionaries are also evidence of prior source use.
            if 'path' in x or 'filename' in x or 'source_id' in x:
                for key in ('sha256', 'decoded_pcm_sha256'):
                    if key in x: hashes.add(x[key])
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    for folder in ('research', 'reports', 'models/validation'):
        for p in sorted((ROOT/folder).rglob('*.json')):
            if HERE in p.parents or any(a in p.parts for a in ('deps', 'deps-qat075', 'node_modules', 'managed_components', 'build', 'FSD50K.metadata', 'FSD50K.ground_truth')):
                continue
            if p.name in ('source-tree.json', 'ontology.json', 'zenodo-record.json'): continue
            try: data = read(p)
            except (ValueError, UnicodeError): continue
            before = len(ids)
            walk(data)
            if len(ids) > before: evidence.append(dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)))
    # CSV manifests often contain sources absent from JSON plans.
    for folder in ('research/yamnet_extended/datasets', 'reports'):
        for p in (ROOT/folder).rglob('*.csv'):
            if p.stat().st_size > 40_000_000: continue
            try:
                with p.open(encoding='utf-8-sig') as f:
                    for row in csv.DictReader(f):
                        for key in ('src_file', 'source_id', 'recording_id', 'video_id'):
                            if row.get(key): ids.add(row[key])
            except (UnicodeError, csv.Error): pass
    return ids, hashes, evidence

def snapshot():
    paths = list((ROOT/'src').rglob('*.py')) + list((ROOT/'vendor/yamnet').glob('*.py'))
    paths += list((ROOT/'models').rglob('*.tflite')) + list((ROOT/'models').glob('*.h5'))
    paths += [ROOT/'models/registry.json', ROOT/'models/yamnet_class_map.csv', Path(os.environ['LOCALAPPDATA'])/'AcousticModelLab/settings.json']
    for folder in ('research', 'reports'):
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.tflite', '.h5')]
    return {str(p):sha256(p) for p in sorted(set(paths))}

GROUPS = {
    'speech':['Speech','Conversation','Whispering','Chatter','Female_speech_and_woman_speaking','Male_speech_and_man_speaking'],
    'music':['Music','Musical_instrument','Singing','Guitar','Piano'],
    'animals':['Dog','Cat','Bark','Meow','Cricket','Frog','Livestock_and_farm_animals_and_working_animals'],
    'birds':['Bird','Chirp_and_tweet','Bird_vocalization_and_bird_call_and_bird_song','Crow'],
    'nature':['Wind','Thunder','Fire','Rustle'],
    'water_rain':['Water','Rain','Raindrop','Drip','Pour','Stream','Waves_and_surf','Water_tap_and_faucet'],
    'appliances':['Mechanical_fan','Microwave_oven','Printer','Vacuum_cleaner','Blender'],
    'transport':['Vehicle','Car','Bus','Truck','Train','Aircraft','Traffic_noise_and_roadway_noise'],
    'power_tools':['Power_tool','Drill','Sawing'],
    'doors':['Door','Sliding_door','Slam','Knock','Cupboard_open_or_close','Drawer_open_or_close'],
    'keyboard':['Computer_keyboard','Typing','Typewriter'],
    'footsteps':['Walk_and_footsteps','Run'],
    'other':['Clapping','Cough','Sneeze','Laughter','Clock','Tick-tock','Glass','Shatter','Dishes_and_pots_and_pans','Keys_jangling']}

def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    write(OUT/'integrity-before.json', snapshot())
    registry = read(ROOT/'models/registry.json')['models']
    old = read(ROOT/'research/final_baseline_20261212/run-01/plan.json')
    models = {k:v for k,v in old['models'].items()}
    for r in registry:
        if r['model_id'] in ('extended_fp32','extended_int8','extended_fp16','extended_int16x8','extended_qat_int8'):
            models[r['model_id']] = dict(path=str(ROOT/r['model_path']), sha256=r['sha256'])
    for r in models.values():
        assert sha256(Path(r['path'])) == r['sha256']
    ext = read(ROOT/'research/yamnet_extended/models/model_metadata.json')
    fmt = read(ROOT/'research/extended_formats_20261212/runs/extended-04/artifact_manifest.json')
    for m in (ext, fmt):
        base = ROOT/('research/yamnet_extended/models' if m is ext else 'research/extended_formats_20261212/runs/extended-04')
        assert sha256(base/'yamnet_extended_class_map.csv') == m['class_map_sha256']
    labels = list(csv.DictReader((ROOT/'models/yamnet_class_map.csv').open(encoding='utf-8')))
    elabels = list(csv.DictReader((ROOT/'research/yamnet_extended/models/yamnet_extended_class_map.csv').open(encoding='utf-8')))
    assert labels == elabels[:521] and len(elabels) == 522
    ids, hashes, evidence = history()
    vocab = list(csv.reader((DATA/'FSD50K.ground_truth/vocabulary.csv').open(encoding='utf-8')))
    mid_ix = {r['mid']:int(r['index']) for r in labels}
    groups = {g:{m for _,n,m in vocab if n in names} for g,names in GROUPS.items()}
    rows = list(csv.DictReader((DATA/'FSD50K.ground_truth/eval.csv').open(encoding='utf-8')))
    info = read(DATA/'FSD50K.metadata/eval_clips_info_FSD50K.json')
    # Allocate scarce categories first; source selection never reads model scores.
    priority = sorted(groups, key=lambda g:sum(bool(set(r['mids'].split(',')) & groups[g]) and r['fname'] not in ids for r in rows))
    chosen, used, users = [], set(), set()
    for group in priority:
        candidates = sorted(rows,key=lambda r:hashlib.sha256(('independent-extended-20261212:'+r['fname']).encode()).hexdigest())
        count = 0
        for r in candidates:
            user = str(info[r['fname']]['uploader'])
            if r['fname'] in ids|used or user in users or not set(r['mids'].split(','))&groups[group]: continue
            chosen.append(dict(dataset='FSD50K',source_id=r['fname'],group=group,uploader=user,
                expected=[mid_ix[m] for m in r['mids'].split(',') if m in mid_ix],
                license=info[r['fname']]['license'],source_url='https://freesound.org/s/'+r['fname']+'/',
                history='FSD eval previously evaluated globally; not a blind test'))
            used.add(r['fname']); users.add(user); count += 1
            if count == 40: break
    # Keep all rare-group examples and fill the predeclared 520-source FSD target.
    for r in sorted(rows,key=lambda r:hashlib.sha256(('fill:'+r['fname']).encode()).hexdigest()):
        if len(chosen)>=520: break
        user = str(info[r['fname']]['uploader'])
        expected = [mid_ix[m] for m in r['mids'].split(',') if m in mid_ix]
        if r['fname'] in ids|used or user in users or not expected: continue
        chosen.append(dict(dataset='FSD50K',source_id=r['fname'],group='other',uploader=user,expected=expected,
            license=info[r['fname']]['license'],source_url='https://freesound.org/s/'+r['fname']+'/',history='Previously evaluated FSD eval'))
        used.add(r['fname']); users.add(user)
    assert len(chosen)==520
    print('FSD selection',dict(Counter(r['group'] for r in chosen)),flush=True)
    sys.path.insert(0,str(ROOT/'research/quantization_formats_20261212'))
    from run_study import MAPPING, BASE, fetch
    mapping = dict(MAPPING,**read(ROOT/'research/quantization_formats_20261212/mapping-amendment-before-results.json')['mapping_overrides'])
    esc_rows = list(csv.DictReader((ROOT/'models/validation/holdout-fold4/esc50.csv').open(encoding='utf-8')))
    tree = read(ROOT/'models/validation/holdout-fold4/source-tree.json')
    blobs = {r['path']:r['sha'] for r in tree['tree'] if r['type']=='blob'}
    (OUT/'audio').mkdir()
    esc = []
    for cat in sorted(mapping):
        count=0
        for r in sorted(esc_rows,key=lambda r:hashlib.sha256(('new:'+r['filename']).encode()).hexdigest()):
            if r['category']!=cat or r['src_file'] in ids|used: continue
            used.add(r['src_file'])
            esc.append(dict(dataset='ESC-50',source_id=r['src_file'],group=cat,expected=mapping[cat],filename=r['filename'],
                source_url=f"{BASE}/audio/{r['filename']}",license='ESC-50 attribution and individual source licenses; see upstream LICENSE',history='No known prior manifest source ID'))
            count+=1
            if count==3: break
    def download(r):
        raw=fetch(r['source_url'])
        assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==blobs['audio/'+r['filename']]
        p=OUT/'audio'/r['filename']; p.write_bytes(raw)
        return dict(r,path=str(p))
    with ThreadPoolExecutor(max_workers=6) as pool: esc=list(pool.map(download,esc))
    # Strong labels are a separate diagnostic, since these sources were tested before.
    strong_data = read(ROOT/'reports/live-thresholds/dataset.json')['test']
    strong=[]
    for r in sorted(strong_data,key=lambda r:hashlib.sha256(('strong:'+r['video_id']).encode()).hexdigest())[:30]:
        expected=sorted({mid_ix[e['mid']] for e in r['events'] if e['mid'] in mid_ix})
        strong.append(dict(r,dataset='AudioSetStrong',source_id=r['video_id'],group='temporal',expected=expected,
            source_url='https://www.youtube.com/watch?v='+r['video_id'],history='Previously evaluated test shard; diagnostic only'))
    checks={}
    zrecord=read(DATA/'zenodo-record.json')
    for name in ('FSD50K.eval_audio.z01','FSD50K.eval_audio.zip','FSD50K.ground_truth.zip','FSD50K.metadata.zip'):
        checks[name]=digest(DATA/name)
        assert checks[name]==next(e['checksum'].split(':')[1] for e in zrecord['files'] if e['key']==name)
    for kind,names in [('ground_truth',['eval.csv','vocabulary.csv']),('metadata',['eval_clips_info_FSD50K.json'])]:
        with zipfile.ZipFile(DATA/f'FSD50K.{kind}.zip') as z:
            for name in names: assert z.read(f'FSD50K.{kind}/{name}')==(DATA/f'FSD50K.{kind}'/name).read_bytes()
    archive, stream=open_eval(); seen=set()
    for r in chosen+esc+strong:
        raw=archive.read(f"FSD50K.eval_audio/{r['source_id']}.wav") if r['dataset']=='FSD50K' else Path(r['path']).read_bytes()
        x,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
        h=pcmhash(x,sr)
        assert h not in seen
        if r['dataset']!='AudioSetStrong': assert hashlib.sha256(raw).hexdigest() not in hashes
        seen.add(h)
        r.update(sha256=hashlib.sha256(raw).hexdigest(),decoded_pcm_sha256=h,rate=sr,duration_seconds=len(x)/sr)
    archive.close(); stream.close()
    settings=read(Path(os.environ['LOCALAPPDATA'])/'AcousticModelLab/settings.json')
    assert settings['window_seconds']==.975 and settings['hop_seconds']==.5
    write(OUT/'plan.json',dict(models=models,records=chosen+esc+strong,labels=elabels,
        vocabulary=[dict(name=n,mid=m,index=mid_ix[m]) for _,n,m in vocab if m in mid_ix],
        historical_excluded_source_ids=sorted(ids),historical_evidence=evidence,archive_md5=checks,
        settings=settings,script_sha256=sha256(Path(__file__)),
        protocol=dict(window_seconds=.975,hop_seconds=.5,rate=16000,frontend='Unchanged src.models.yamnet.patches on each live window; same float mel for all models',
            clip='Mean of all full windows; one zero-padded window for short clips; discard trailing incomplete window',
            threshold=settings['threshold'],bootstrap_draws=2000,seed=20261212,
            incomplete_labels='ESC only positive Top-k; FSD P/R/F1/AP restricted to documented exhaustive FSD vocabulary intersection',
            strong='Positive temporal Top-k only; any strict temporal overlap, direct labels; absent labels not negative',
            versions='V1 and V2 use the same FP32 and PTQ hashes (v2/integrity_before.json and verification.json); evaluate once')))
    print('Frozen plan:',len(chosen),len(esc),len(strong),flush=True)

def run():
    import tensorflow as tf
    from src.models.yamnet import patches,quantize,dequantize
    from src.models.yamnet_fp32 import YamnetFP32Adapter
    from src.dsp import resample
    plan=read(OUT/'plan.json')
    assert sha256(Path(__file__))==plan['script_sha256']
    for r in plan['models'].values(): assert sha256(Path(r['path']))==r['sha256']
    fp=YamnetFP32Adapter(ROOT/'models')
    objects={}
    for n,r in plan['models'].items():
        if n=='Original_FP32': continue
        obj=tf.lite.Interpreter(model_path=r['path'],num_threads=2,
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        obj.allocate_tensors(); objects[n]=(obj,obj.get_input_details()[0],obj.get_output_details()[0])
        assert list(obj.get_input_details()[0]['shape'])==[1,96,64]
        assert list(obj.get_output_details()[0]['shape'])==[1,522 if n.startswith('extended') else 521]
    archive,stream=open_eval()
    (OUT/'windows').mkdir(exist_ok=True)
    started=time.monotonic()
    for i,r in enumerate(plan['records']):
        dest=OUT/'windows'/f'{i:04d}.npz'
        if dest.exists(): continue
        raw=archive.read(f"FSD50K.eval_audio/{r['source_id']}.wav") if r['dataset']=='FSD50K' else Path(r['path']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        x,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
        assert pcmhash(x,sr)==r['decoded_pcm_sha256']
        # Match the live application capture rate before its unchanged frontend.
        x=resample(x,sr,48000)
        starts=np.arange(0,max(0,len(x)-46800)+1,24000,dtype=np.int64)
        mel=np.stack([patches(x[s:s+46800],48000)[0][0] for s in starts])
        assert mel.shape==(len(starts),96,64) and np.isfinite(mel).all()
        scores={'Original_FP32':fp.forward(mel).numpy()}
        native={}
        for n,(obj,inp,out) in objects.items():
            values=[]; integers=[]
            for patch in mel:
                value=patch[None]
                if np.issubdtype(inp['dtype'],np.integer): value=quantize(value,inp)
                obj.set_tensor(inp['index'],value); obj.invoke()
                y=obj.get_tensor(out['index'])[0]
                if np.issubdtype(out['dtype'],np.integer):
                    integers.append(y.copy()); y=dequantize(y,out)
                values.append(y)
            scores[n]=np.asarray(values)
            if integers: native['native_'+n]=np.asarray(integers)
        with dest.open('xb') as f:
            np.savez_compressed(f,**scores,**native,starts=starts/48000,
                mel=mel,mel_sha256=np.array(hashlib.sha256(mel.tobytes()).hexdigest()),plan_sha256=np.array(sha256(OUT/'plan.json')))
        print(f"{i+1}/{len(plan['records'])}: {r['dataset']}/{r['group']} windows={len(starts)} elapsed={(time.monotonic()-started)/60:.1f}min",flush=True)
    archive.close(); stream.close()
    after=snapshot(); before=read(OUT/'integrity-before.json')
    assert before==after
    write(OUT/'inference-complete.json',dict(protected_files_unchanged=True,files=len(before),tensorflow=tf.__version__,sources=len(plan['records']),elapsed_seconds=time.monotonic()-started))

if __name__=='__main__':
    {'prepare':prepare,'run':run}[sys.argv[1]]()
