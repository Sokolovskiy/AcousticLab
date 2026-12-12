"""Acquire bounded, pinned public data with explicit source-level Drone evidence."""
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import requests
import soundfile as sf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_only_v3.protocol import LAB, digest, write_json, validate_annotations, assign_splits

DATA = LAB / "data"
SOURCES = LAB / "sources"
HF_REPO = "ahlab-drone-project/DroneAudioSet"
HF_REV = "e794007062e2d2ad29262a5795b60d09f2b345c4"
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))


class RangeFile(io.RawIOBase):
    """Seekable bounded HTTP range reader; never silently download a whole archive."""
    def __init__(self, url, size):
        self.url, self.size, self.position = url, size, 0
        self.cached = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0:
            raise ValueError("Negative archive position")
        return self.position

    def fetch(self, start, end):
        response = SESSION.get(self.url, headers={"Range": f"bytes={start}-{end-1}"}, timeout=(20, 90))
        response.raise_for_status()
        expected = f"bytes {start}-{end-1}/{self.size}"
        if response.status_code != 206 or response.headers.get("Content-Range") != expected or len(response.content) != end-start:
            raise ValueError("Server did not honor the exact requested byte range")
        return response.content

    def prefetch(self, start, end):
        self.cached = [(start, self.fetch(start, end))]

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        start = self.position
        if end <= start:
            return b""
        for offset, data in self.cached:
            if offset <= start and end <= offset + len(data):
                self.position = end
                return data[start-offset:end-offset]
        data = self.fetch(start, end)
        self.position = end
        return data


def recording(path, source, family, label, group, url, license_name, evidence, **extra):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not np.isfinite(audio).all() or len(audio) < rate * .975:
        raise ValueError("Invalid or too short public recording")
    import hashlib
    row = dict(id=path.stem, path=path.relative_to(ROOT).as_posix(), sha256=digest(path),
        pcm_sha256=hashlib.sha256(audio.tobytes()).hexdigest(), source=source, source_url=url,
        license=license_name, family=family, group_id=group, duration=len(audio)/rate,
        sample_rate=rate, channels=audio.shape[1], verification="controlled_recording", evidence=evidence,
        independent_session=False, previously_reviewed=False,
        intervals=[dict(start=0.0, end=len(audio)/rate, label=label, verified=True)])
    row.update(extra)
    return row


def ddl_recordings():
    metadata = SESSION.get("https://zenodo.org/api/records/6459183", timeout=30).json()
    write_json(SOURCES / "ddl_record.json", metadata)
    entry = next(f for f in metadata["files"] if f["key"] == "MLSP_2022_Real_Data.zip")
    remote = RangeFile(entry["links"]["self"], entry["size"])
    archive = zipfile.ZipFile(remote)
    pattern = re.compile(r"^(\d{14})(MINI|PRO4)(\d{3})(\d{3})(\d{3})(\d{4})R(\d{6})-(T\d{3})-(\d{6})\.wav$")
    groups = defaultdict(list)
    for info in archive.infolist():
        match = pattern.match(Path(info.filename).name)
        if match and int(match[4]) >= 10 and int(match[5]) >= 10:
            groups[(match[7], match[8], match[2])].append((int(match[9]), info))
    rows, extracted, excluded = [], [], []
    for (day, flight, model), entries in sorted(groups.items()):
        entries.sort()
        runs, run = [], []
        for seq, info in entries:
            if run and seq != run[-1][0] + 1:
                runs.append(run)
                run = []
            run.append((seq, info))
        runs.append(run)
        run = next((r for r in runs if len(r) >= 50), None)
        if run is None:
            continue
        chunk = run[:50]
        path = DATA / "audio" / f"ddl-{day}-{flight}-{model}.wav"
        provenance = []
        if not path.exists():
            start = chunk[0][1].header_offset
            last = chunk[-1][1]
            remote.prefetch(start, min(entry["size"], last.header_offset + 30 + len(last.filename.encode()) + 1024 + last.compress_size))
            pieces, rates, invalid = [], set(), None
            for seq, info in chunk:
                raw = archive.read(info)
                pcm, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
                if len(pcm) != round(rate * .1):
                    invalid = dict(member=info.filename, frames=len(pcm), rate=rate,
                                   reason="Not a complete 100 ms frame; uncertain concatenation excluded")
                    break
                pieces.append(pcm)
                rates.add(rate)
                provenance.append(dict(member=info.filename, crc32=info.CRC, sequence=seq))
            if invalid is not None:
                excluded.append(invalid)
                print("DDL excluded", invalid, flush=True)
                continue
            if len(rates) != 1:
                raise ValueError("DDL sample rate discontinuity")
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, np.concatenate(pieces), rates.pop(), subtype="FLOAT")
        else:
            provenance = [dict(member=info.filename, crc32=info.CRC, sequence=seq) for seq, info in chunk]
        rows.append(recording(path, "DDL real", "drone", 1, f"ddl-day-{day}",
            "https://zenodo.org/records/6459183", "CC-BY-4.0",
            "Publisher field-recording metadata: MINI/PRO4, real frames, altitude and range >=10 m; 50 consecutive 100 ms frames.",
            session_id=f"ddl-day-{day}", source_recording_id=f"ddl-{day}-{flight}"))
        extracted.append(dict(path=path.relative_to(ROOT).as_posix(), archive_md5=entry["checksum"], members=provenance))
        print("DDL prepared", path.name, flush=True)
    write_json(SOURCES / "ddl_extracted_members.json", extracted)
    write_json(SOURCES / "ddl_exclusions.json", excluded)
    return rows


def source_only_recordings():
    import pyarrow.parquet as pq
    filename = "source-only/train_001-00000-of-00001.parquet"
    url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REV}/{filename}"
    path = DATA / "downloads" / "source-only-train001.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with SESSION.get(url, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with path.with_suffix(".part").open("wb") as target:
                for block in response.iter_content(1024 * 1024):
                    target.write(block)
        path.with_suffix(".part").replace(path)
    card = SESSION.get(f"https://huggingface.co/datasets/{HF_REPO}/raw/{HF_REV}/README.md", timeout=30)
    card.raise_for_status()
    (SOURCES / "droneaudioset_README.md").write_text(card.text, encoding="utf-8")
    write_json(SOURCES / "droneaudioset_download.json", dict(repository=HF_REPO, revision=HF_REV,
              file=filename, sha256=digest(path), bytes=path.stat().st_size))
    table = pq.read_table(path)
    aud = table["audio"].combine_chunks()
    arrays = aud.field("array")
    offsets = arrays.offsets.to_numpy()
    rows = []
    for index, source_path in enumerate(table["file_path"].to_pylist()):
        if "soundskrit" not in source_path and "mic3_8array-up-File" not in source_path:
            continue
        if "silence" in source_path:
            continue
        nested = arrays.values.slice(int(offsets[index]), int(offsets[index+1]-offsets[index]))
        inner = nested.offsets.to_numpy()
        if len(set(np.diff(inner))) != 1:
            raise ValueError("Irregular multichannel source-only audio")
        pcm = nested.values.slice(int(inner[0]), int(inner[-1]-inner[0])).to_numpy().reshape(len(nested), int(inner[1]-inner[0]))
        if pcm.shape[0] <= 32 and pcm.shape[1] > 32:
            pcm = pcm.T
        rate = aud.field("sampling_rate")[index].as_py()
        # Retain a bounded unmodified time span; the adapter still performs the original mono conversion.
        pcm = pcm[:rate*30].astype(np.float32)
        output = DATA / "audio" / f"source-only-{index:02d}.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.exists():
            sf.write(output, pcm, rate, subtype="FLOAT")
        rows.append(recording(output, "DroneAudioSet source-only", "speech_and_ambient", 0,
            "droneaudioset-source-only-room1", url, "MIT dataset; underlying source attributions in paper",
            "Controlled source-only recording with drone not operating; NeurIPS 2025 paper Table 2 and Section 3.1.",
            session_id="droneaudioset-source-only-room1", original_member=source_path,
            source_revision=HF_REV))
        print("Source-only prepared", output.name, source_path, pcm.shape, flush=True)
    return rows


def dads_negatives():
    """Use explicit published no-drone labels; keep anonymous origins in one development group."""
    import pyarrow.parquet as pq
    repo, revision = "geronimobasso/drone-audio-detection-samples", "981b832c35b45a57518c989f0f79101adb4ae91f"
    member = "data/train-00000-of-00039.parquet"
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{member}"
    response = SESSION.get(url, headers={"Range": "bytes=0-0"}, timeout=(20, 90))
    response.raise_for_status()
    size = int(response.headers["Content-Range"].split("/")[-1])
    remote = RangeFile(url, size)
    parquet = pq.ParquetFile(remote)
    metadata = parquet.metadata.row_group(0)
    starts = [min(c.dictionary_page_offset or c.data_page_offset, c.data_page_offset)
              for c in (metadata.column(i) for i in range(metadata.num_columns))]
    ends = [s + metadata.column(i).total_compressed_size for i, s in enumerate(starts)]
    remote.prefetch(min(starts), max(ends))
    table = parquet.read_row_group(0)
    card = SESSION.get(f"https://huggingface.co/datasets/{repo}/raw/{revision}/README.md", timeout=30)
    card.raise_for_status()
    (SOURCES / "dads_README.md").write_text(card.text, encoding="utf-8")
    rows = []
    for index, item in enumerate(table.to_pylist()):
        if item["label"] != 0:
            continue
        pcm, rate = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32", always_2d=True)
        if len(pcm) < round(rate * .975) or not np.isfinite(pcm).all():
            continue
        output = DATA / "audio" / f"dads-negative-{index:03d}.wav"
        output.parent.mkdir(parents=True, exist_ok=True)
        if not output.exists():
            sf.write(output, pcm[:rate*30], rate, subtype="FLOAT")
        rows.append(recording(output, "DADS explicit no-drone", "unresolved_non_drone", 0,
            "dads-anonymous-negative-origins", url, "Mixed source licenses; research-only, individual attribution unresolved",
            "Pinned dataset card explicitly defines label 0 as audio without drone; selected row label is 0. No label inferred from missing categories.",
            verification="explicit_binary_annotation", source_revision=revision,
            original_member=item["audio"]["path"], source_row=index,
            session_id="dads-anonymous-negative-origins"))
    write_json(SOURCES / "dads_selection.json", dict(repository=repo, revision=revision, file=member,
        row_group=0, selection="All label-0 rows with at least one complete app window; cap each recording at 30 s; no score-based selection",
        selected=len(rows), original_sources_not_recoverable=True))
    print("DADS explicit negatives prepared", len(rows), flush=True)
    return rows


def main():
    SOURCES.mkdir(parents=True, exist_ok=True)
    rows = ddl_recordings() + source_only_recordings() + dads_negatives()
    validate_annotations(rows)
    split = assign_splits(rows)
    annotation_path = LAB / "annotations.json"
    if annotation_path.exists() and json.loads(annotation_path.read_text(encoding="utf-8")) != rows:
        raise ValueError("Existing annotations differ; preserve reviewed annotations and prepare a separate dataset version")
    write_json(annotation_path, rows)
    write_json(LAB / "data_summary.json", dict(split=split, independent_holdout=False,
        notes=["DDL recordings grouped by acquisition day to avoid overlapping-flight leakage.",
               "All source-only captures from one unknown session remain in one group.",
               "No session-independent negative validation/test is asserted for this bounded subset."]))
    print(json.dumps(split, indent=2), flush=True)


if __name__ == "__main__":
    main()
