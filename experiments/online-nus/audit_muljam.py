"""Independent cohort identity/duplicate audit using metadata, not test labels."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from inventory_muljam import normalized,track_id,known_exclusions
from prepare_muljam import HERE,atomic_json,sha256


def audit(cohort,inventory):
    plan=json.loads((cohort/'selection.json').read_text())
    receipts=json.loads((cohort/'mirror/audio-receipts.json').read_text())
    metadata=inventory/'metadata'
    with (metadata/'raw.meta.tsv').open(encoding='utf-8',newline='') as source:
        names={track_id(row['TRACK_ID']):row for row in csv.DictReader(source,delimiter='\t')}
    with (metadata/'raw.tsv').open(encoding='utf-8',newline='') as source:
        raw={track_id(row['TRACK_ID']):row for row in csv.DictReader(source,delimiter='\t')}
    with (metadata/'test.meta').open(encoding='utf-8',newline='') as source:
        # Explicitly interpret ONLY file identities. Never use other columns.
        test_ids={track_id(row['file']) for row in csv.DictReader(source)}
    test_artists={raw[identity]['ARTIST_ID'] for identity in test_ids}
    test_names={normalized(names[identity]['ARTIST_NAME']) for identity in test_ids}
    prior_ids,prior_names,_=known_exclusions()
    identities,artists,artist_names,words,payloads=set(),set(),set(),defaultdict(list),defaultdict(list)
    if receipts.get('status')!='complete' or receipts['selection_sha256']!=sha256(cohort/'selection.json'):
        raise ValueError('Cohort acquisition is incomplete or changed')
    for song in plan['songs']:
        identity,artist=song['track_id'],song['artist_id']
        name=normalized(song['artist'])
        if (identity in identities or artist in artists or name in artist_names or identity in test_ids|prior_ids
                or artist in test_artists or name in test_names|prior_names or not name):
            raise ValueError(f'Invalid cohort identity separation: {song["id"]}')
        identities.add(identity); artists.add(artist); artist_names.add(name)
        words[normalized(song['lyrics'])].append(song['id'])
        receipt=receipts['songs'][song['id']]
        directory=cohort/'audio'/song['id']
        if (sha256(directory/'audio.opus')!=receipt['opus_sha256'] or sha256(directory/'audio.wav')!=receipt['wav_sha256']
                or sha256(directory/'lyrics.txt')!=song['lyrics_sha256']):
            raise ValueError('Training audio/text payload changed')
        payloads[receipt['opus_sha256']].append(song['id'])
    if any(len(group)>1 for group in list(words.values())+list(payloads.values())):
        raise ValueError('Duplicate whole transcript or exact audio payload')
    if len(identities)!=74 or len(artists)!=74 or len(test_ids)!=74:
        raise ValueError('Fixed cohort identity counts changed')
    return {'passed':True,'songs':74,'distinct_artist_ids':74,'distinct_normalized_artist_names':74,
            'official_test_identities_excluded':len(test_ids),'prior_benchmark_identities_excluded':len(prior_ids),
            'duplicate_whole_transcripts':0,'duplicate_audio_payloads':0,'all_audio_and_lyrics_checksums_verified':True,
            'normalization':'Unicode NFKD casefold alphanumeric; preserves nonLatin names',
            'human_test_text_and_timestamps_used':False,'selection_sha256':sha256(cohort/'selection.json'),
            'audio_receipts_sha256':sha256(cohort/'mirror/audio-receipts.json'),'audit_source_sha256':sha256(__file__)}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',type=Path,default=HERE/'results/muljam-cohort-v1')
    parser.add_argument('--inventory',type=Path,default=HERE/'results/muljam-inventory-v1')
    args=parser.parse_args()
    result=audit(args.cohort,args.inventory)
    atomic_json(args.cohort/'identity-audit-maintained.json',result)
    print(json.dumps(result),flush=True)
