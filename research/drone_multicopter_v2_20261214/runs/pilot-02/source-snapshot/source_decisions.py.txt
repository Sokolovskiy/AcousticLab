"""Freeze source decisions separately from target annotations and model predictions."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_v2_20261214.core import digest, save


def main():
    decisions = [
        dict(source='NASA Small UAS Flyover', url='https://data.nasa.gov/dataset/small-uas-flyover-acoustics-data',
             decision='quarantine', license='License not specified in primary catalog',
             reason='Public access is not a documented training grant; metadata API timed out; no audio admitted'),
        dict(source='ITU ARIS', url='https://zenodo.org/records/22682339',
             decision='candidate_not_admitted', license='CC-BY-4.0',
             reason='Single continuous 3.12 h session; aircraft subtype absent from captured primary metadata. Background is described as unlabelled stretches. Need target and interval confirmation',
             conservative_group='itu-aris:single-session', independent_sessions=1,
             revision='c17df31a416412b245f371f127716de3db679c0f'),
        dict(source='Poland outdoor UAV', url='https://zenodo.org/records/15190811',
             decision='controlled_recording_development', license='CC-BY-4.0',
             documentation='sources/15190811-description.txt',
             reason='Physical X4/X6 multicopters, named recorder and explicit dates/locations. Merge aircraft on same day and site; channel 0 and bounded first 30 s',
             limitation='Publisher presence protocol does not establish independent human audibility or physical onset'),
        dict(source='Fraunhofer IDMT Berne 2022', url='https://zenodo.org/records/17525810',
             decision='review_pending', license='CC-BY-4.0',
             reason='Real flights, but includes Align helicopters. Only confirmed electric multicopters may be admitted; all campaign segments stay together until finer independence is documented'),
        dict(source='UaVirBASE', url='https://zenodo.org/records/15391924', decision='metadata_only',
             license='CC-BY-4.0', reason='13.8 GB microphone archive; prioritize smaller documented flight corpora; possible shared author/source ancestry with Poland corpus requires examination'),
        dict(source='ESC-50 human negatives',
             url='https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6',
             decision='admit_scoped_human_negatives', license='Per-record CC0 / CC-BY / CC-BY-NC',
             reason='Eight exact audio hashes, per-record original attribution retained; dataset is noncommercial; no background categories inferred'),
        dict(source='TUT Sound Events 2016 human negative', url='https://zenodo.org/records/45759',
             decision='admit_internal_noncommercial_research_only',
             license='TUT EULA, internal noncommercial scientific research',
             reason='One exact human Negative; no redistribution or commercial rights inferred'),
        dict(source='Pixabay FPV masters', url='https://pixabay.com/service/terms/',
             decision='quarantine_redistributed_chunks', license='Primary pages advertise Pixabay Content License',
             reason='All four primary master pages identified. Local chunks came from a third-party archive with no reliable source-time map. Direct primary acquisition returned HTTP 403. Permission for redistribution of substantially unchanged audio is restricted; archive disclaimer is not an additional grant',
             primary_pages=[
                 'https://pixabay.com/sound-effects/technology-dji-avata-sound-237674/',
                 'https://pixabay.com/sound-effects/technology-overfly-dji-avata-audio-237675/',
                 'https://pixabay.com/sound-effects/technology-dji-fpv-370961/',
                 'https://pixabay.com/sound-effects/technology-drone-fly-amp-crash-200744/']),
        dict(source='Freesound diesel review', decision='human_review_pending',
             url='https://freesound.org/s/423606/', primary_license='CC-BY-NC-4.0',
             archived_FSD50K_license='CC-BY-3.0',
             reason='License disagreement retained; conservatively restrict to internal noncommercial research, do not train until human absence review',
             other_sources=[dict(url='https://freesound.org/s/241756/', license='CC0'),
                            dict(url='https://freesound.org/s/332850/', license='CC0')]),
    ]
    eula = ROOT/'research/independent_audio_dataset_expansion_20261213/sources/tut2016/TUT-sound-events-2016-development/EULA.pdf'
    if not eula.exists():
        raise FileNotFoundError(eula)
    save(HERE/'source-decisions.json', dict(checked_date='2026-12-14', decisions=decisions,
        local_license_evidence={eula.relative_to(ROOT).as_posix():digest(eula),
            'research/independent_audio_dataset_20261213/ESC50-LICENSE.txt':digest(ROOT/'research/independent_audio_dataset_20261213/ESC50-LICENSE.txt')}))
    prior = json.loads((ROOT/'research/drone_review_intake_20261213/waveform-video-candidates.json').read_text())
    for video in prior:
        video.update(training_admitted=False, test_admitted=False, split='auxiliary_development',
                     inherited_evidence=True)
    prior.append(dict(id='QO91wfmHPMo', source_url='https://www.youtube.com/watch?v=QO91wfmHPMo',
        sha256=digest(HERE/'private/QO91wfmHPMo.mp4'), duration=69.07936507936508,
        group_id='youtube:QO91wfmHPMo', previous_use='Baseline first 30 s, reports/baseline-real-audio-20261212/youtube/drone',
        previously_reviewed=True, license_resolved=False, training_admitted=False, test_admitted=False,
        split='auxiliary_development', visual_labels=[
            dict(label='DJI FPV Drone', confirmed_samples=[0.,5.906,11.778,14.014,15.,16.], next_cut_bracket=[16.,17.]),
            dict(label='DJI Avata', confirmed_samples=[17.,23.557,29.429,31.031], next_cut_bracket=[31.031,32.]),
            dict(label='DJI Mavic 3', confirmed_samples=[32.,35.302,41.208,44.011], next_cut_bracket=[44.011,45.]),
            dict(label='DJI Air 2S', confirmed_samples=[45.,47.080,52.953,58.825], next_cut_bracket=[58.825,61.027]),
            dict(label='black frames', confirmed_samples=[61.027,62.,63.,64.,65.])],
        temporal_precision='Visual boundaries bracketed by inspected frames; not sample-accurate acoustic intervals',
        audible_intervals=[], speech_intervals=[], acoustic_state='Unknown',
        acoustic_review='Pending human GUI review: tool audio was returned but active session cannot perceive audio',
        independent_session_count=1))
    save(HERE/'videos.json', prior)


if __name__ == '__main__':
    main()
