"""Measure repeated waveform excerpts in quarantined audio; no perceptual labels or models."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def correlation(search, template):
    """Gain/polarity-invariant full-template NCC; stationary tone similarity is not provenance."""
    search = np.asarray(search, dtype=np.float64)
    centered = np.asarray(template, dtype=np.float64) - np.mean(template)
    n = len(centered)
    if not n or n > len(search) or np.dot(centered,centered) < 1e-12:
        raise ValueError("Invalid or silent comparison template")
    sums = np.r_[0., np.cumsum(search)]
    squares = np.r_[0., np.cumsum(search**2)]
    variance = np.maximum(squares[n:]-squares[:-n]-(sums[n:]-sums[:-n])**2/n, 0.)
    dot = signal.correlate(search,centered,mode="valid",method="fft")
    return np.abs(dot)/np.maximum(np.sqrt(variance*np.dot(centered,centered)),1e-12)


def decode(source, path):
    if not path.exists():
        subprocess.run([shutil.which("ffmpeg"),"-nostdin","-v","error","-i",str(source),"-vn","-ac","1","-ar","8000","-c:a","pcm_s16le",str(path)],check=True)
    pcm,rate=sf.read(path,dtype="float32")
    if rate != 8000 or pcm.ndim != 1:
        raise ValueError("Unexpected analysis audio contract")
    return pcm


def scan(search, template, excluded_start=None):
    values=correlation(search,template)
    peaks,_=signal.find_peaks(values,height=.8,distance=8000)
    order=sorted(peaks,key=lambda p:values[p],reverse=True)
    if excluded_start is not None:
        order=[p for p in order if abs(p/1000-excluded_start)>8]
    return [dict(start_seconds=float(p/1000),ncc_1khz=float(values[p])) for p in sorted(order[:100])]


def main():
    output=HERE/"loop-analysis.json"
    if output.exists():
        raise FileExistsError("Completed loop analysis must not be overwritten")
    private=HERE/"private";private.mkdir(exist_ok=True)
    import yt_dlp
    with yt_dlp.YoutubeDL(dict(format="bestaudio[ext=m4a]/bestaudio",outtmpl=str(private/"gA7-gb7l3Fc.%(ext)s"),
         quiet=True,no_warnings=True,socket_timeout=30,retries=2,continuedl=True,max_filesize=150*1024*1024,noplaylist=True)) as downloader:
        info=downloader.extract_info("https://www.youtube.com/watch?v=gA7-gb7l3Fc",download=True)
        source=Path(downloader.prepare_filename(info))
    long_audio=decode(source,private/"long-8khz.wav")
    short_source=ROOT/"reports/yamnet_extended/youtube-DUTQkbuzxtk/source.m4a"
    short_audio=decode(short_source,private/"short-8khz.wav")
    down=signal.resample_poly(long_audio,1,8)
    short_down=signal.resample_poly(short_audio,1,8)
    self_scans=[]
    for start in (627.,1200.,2400.):
        template=down[round(start*1000):round((start+8)*1000)]
        matches=scan(down,template,excluded_start=start)
        for item in matches:
            position=round(item["start_seconds"]*8000)
            target=long_audio[position:position+64000]
            reference=long_audio[round(start*8000):round((start+8)*8000)]
            item["ncc_8khz"]=float(correlation(target,reference)[0]) if len(target)==len(reference) else None
        self_scans.append(dict(template_start_seconds=start,template_seconds=8,matches=matches))
    cross=[]
    for start in (10.,35.,55.):
        template=short_down[round(start*1000):round((start+8)*1000)]
        matches=scan(down,template)
        cross.append(dict(short_video_template_start=start,matches=matches))
    data=dict(audio_sources=[dict(path=source.relative_to(ROOT).as_posix(),sha256=sha(source)),
                            dict(path=short_source.relative_to(ROOT).as_posix(),sha256=sha(short_source))],
              long_duration_seconds=len(long_audio)/8000,short_duration_seconds=len(short_audio)/8000,
              method="8-second gain/polarity-invariant waveform NCC; 1kHz discovery >=0.8, 8kHz verification at returned offsets; no listening or classifier",
              same_video_scans=self_scans,cross_video_scans=cross,
              label="unknown",training_used=False,license_resolved=False,
              limitation="Sampled templates only; negative matches cannot prove independence; stationary tones may correlate without shared recording")
    with output.open("x",encoding="utf-8") as stream:json.dump(data,stream,indent=2,allow_nan=False)
    print(json.dumps({"same_video_matches":[len(x["matches"]) for x in self_scans],"cross_video_matches":[len(x["matches"]) for x in cross]}))


if __name__ == "__main__":
    main()
