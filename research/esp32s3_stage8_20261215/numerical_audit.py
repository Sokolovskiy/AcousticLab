"""Independent FP64 FFT context and observed error conditioning; no fitted pass tolerance."""
import json
import numpy as np
from analyze import HERE,metrics,read_json,write_json

def main():
    output={}
    u=2.**-24
    for name,spec in read_json(HERE/'input-manifest.json')['signals'].items():
        i=spec['index']
        ref=np.load(HERE/'prepared'/f'{i:02d}-reference.npz')
        device=np.load(HERE/'prepared'/f'{i:02d}-device.npz')
        oracle=np.fft.rfft(ref['windowing'].astype(np.float64),n=512,axis=1)
        oracle=np.stack([oracle.real,oracle.imag],axis=-1)
        scale=u*np.abs(ref['windowing'].astype(np.float64)).sum(axis=1)
        denominator=np.broadcast_to(scale[:,None],(96,257))
        fft_delta=np.linalg.norm(device['fft'].astype(np.float64)-oracle,axis=-1)
        nonzero=denominator!=0
        where=np.unravel_index(np.abs(device['logmel']-ref['logmel']).argmax(),(96,64))
        output[name]=dict(tensorflow_vs_fp64_fft=metrics(oracle,ref['fft']),device_vs_fp64_fft=metrics(oracle,device['fft']),max_fft_complex_error_over_u_l1=float(np.max(fft_delta[nonzero]/denominator[nonzero])) if nonzero.any() else None,max_logmel_location=list(map(int,where)),reference_logmel=float(ref['logmel'][where]),device_logmel=float(device['logmel'][where]),reference_mel=float(ref['mel'][where]),device_mel=float(device['mel'][where]),log_lipschitz_local_bound=float(1/(min(float(ref['mel'][where]),float(device['mel'][where]))+.001)))
    write_json(HERE/'numerical-audit.json',dict(unit_roundoff=u,policy='FP64 FFT is an independent diagnostic of the same quantized window; no arbitrary global pass tolerance; not a replacement for canonical TensorFlow reference',inputs=output))
    print('Recorded independent FFT diagnostic and log sensitivity for all 18 inputs')
if __name__=='__main__': main()
