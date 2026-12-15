"""Model-independent FP32 vs exact integer Conv counterexample; no external data."""
import numpy as np
import torch
from common import HERE, write


def controls():
    results = []
    for mixed, weight, shift in [(True,127,12),(False,32767,19)]:
        total = 8 * 32767 * weight
        divisor = 1 << shift
        bias = (divisor//2 - 1 - total%divisor + divisor) % divisor
        x = torch.full((1,8,1,1),32767,dtype=torch.float32)
        w = torch.full((8,8,1,1),weight,dtype=torch.float32)
        b = torch.full((8,),bias,dtype=torch.float32)
        y = torch.nn.functional.conv2d(x,w,b)
        fp32 = torch.floor(y/divisor+.5).to(torch.int32).flatten().tolist()
        y64 = torch.nn.functional.conv2d(x.double(),w.double(),b.double())
        fp64 = torch.floor(y64/divisor+.5).to(torch.int32).flatten().tolist()
        exact = (total+bias+divisor//2)//divisor
        assert fp64 == [exact]*8
        results.append(dict(mixed=mixed,weight=weight,input=32767,channels=8,shift=shift,
            sum=total,bias=bias,accumulator=total+bias,exact=exact,fp32=fp32,fp64=fp64,
            fp32_accumulator=y.flatten().tolist(),numpy=np.__version__,torch=torch.__version__))
    return results


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = controls()
    write(HERE / 'minimal-desktop.json',result)
    print(result)
