"""Locate integer input-boundary sensitivity without altering the frontend."""
from diagnose import *

def main():
    inputs=json.loads((OUT/'inputs.json').read_text());x=np.load(OUT/'identical-mel.npy')
    scores=np.load(OUT/'scores.npz');official_scores=np.load(OUT/'int8-official-frontend-scores.npy')
    adapter=YamnetFP32Adapter(ROOT/'models');it=interpreter(ROOT/'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite')
    det={d['index']:d for d in it.get_tensor_details()};ops=[o for o in it._get_ops_details() if o['op_name'] in ('CONV_2D','DEPTHWISE_CONV_2D')]
    ind=it.get_input_details()[0];rows=[];ys=[]
    for j,r in enumerate(inputs):
        audio,sr=sf.read(r['path'],dtype='float32',always_2d=True);audio=resample(audio,sr,48000)
        start=r['start'];chunk=audio[round(start*48000):round((start+.975)*48000)]
        y=adapter.preprocess(chunk,48000)[0].numpy();ys.append(y[0])
        a=quantize(x[j:j+1],ind).astype(int);b=quantize(y,ind).astype(int)
        rows.append(dict(patch=j,integer_input_changed_elements=int(np.count_nonzero(a!=b)),
            max_integer_input_difference=int(np.abs(a-b).max()),mel_max_difference=float(np.abs(x[j]-y[0]).max()),
            output_max_difference=float(np.abs(scores['int8'][j]-official_scores[j]).max())))
    worst=max(rows,key=lambda r:r['output_max_difference']);j=worst['patch']
    run(it,x[j:j+1]);left=[it.get_tensor(int(o['outputs'][0])).copy() for o in ops]
    run(it,np.array(ys)[j:j+1]);right=[it.get_tensor(int(o['outputs'][0])).copy() for o in ops]
    trace=[dict(layer=k,changed_fraction=float(np.mean(a!=b)),max_integer_difference=int(np.abs(a.astype(int)-b.astype(int)).max())) for k,(a,b) in enumerate(zip(left,right))]
    reference=interpreter(ROOT/'models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite',True)
    ra=run(reference,x[j:j+1]);rb=run(reference,np.array(ys)[j:j+1])
    c=int(np.argmax(np.abs(scores['int8'][j]-official_scores[j])))
    labels=list(csv.DictReader((ROOT/'models/yamnet_class_map.csv').open(encoding='utf-8')))
    backend=dict(class_index=c,class_name=labels[c]['display_name'],
        builtin_numpy=float(scores['int8'][j,c]),builtin_official=float(official_scores[j,c]),
        reference_numpy=float(ra[c]),reference_official=float(rb[c]),
        reference_max_change=float(np.abs(ra-rb).max()))
    save('frontend-sensitivity.json',dict(patches=rows,worst=worst,input=inputs[j],layer_trace=trace,backend=backend))
    print(json.dumps(dict(worst=worst,input=inputs[j],trace=trace),indent=2),flush=True)

if __name__=='__main__':main()
