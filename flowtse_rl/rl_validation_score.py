"""Existing full 11-metric scorer plus the RL enrollment similarity diagnostic."""
import argparse
import csv
import json
from pathlib import Path

from .scoring.runner import Options,score_directory,write_json
from .scoring.wespeaker_similarity import WeSpeakerSimilarity


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    args=parser.parse_args();folder=args.folder
    options=Options(**json.loads((folder/'options.json').read_text()))
    records=json.loads((folder/'inference.json').read_text())
    expected=[r['filename'] for r in records]
    report=score_directory(folder/'audio',folder/'scores',options,expected_filenames=expected)
    model=WeSpeakerSimilarity(options.wespeaker_model,device=options.device,batch_size=options.wespeaker_batch_size,
                              max_batch_frames=options.wespeaker_max_batch_frames)
    with (folder/'scores/_results.csv').open() as stream:rows=list(csv.DictReader(stream))
    predictions=[str(folder/'audio'/r['filename'].replace('_ref.wav','_pred.wav')) for r in rows]
    references=[str(folder/'enrollment'/r['filename'].replace('_ref.wav','_enr.wav')) for r in rows]
    values=list(model.score_pairs(predictions,references,workers=options.wespeaker_workers))
    import math
    if len(values)!=len(rows) or not all(math.isfinite(v) for v in values):
        raise RuntimeError('Incomplete enrollment similarity coverage')
    for row,value in zip(rows,values):row['enrollment_similarity']=value
    with (folder/'scores/_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report['metrics']['enrollment_similarity']=sum(values)/len(values)
    report['finite_counts']['enrollment_similarity']=len(values)
    report['coverage']['enrollment_similarity']=dict(eligible=len(values),finite=len(values),failed=0,skipped=0)
    write_json(folder/'scores/summary.json',report)
    write_json(folder/'scores/coverage.json',report)
    write_json(folder/'scores/RL_COMPLETE.json',dict(items=len(rows),full_metrics=11,enrollment_diagnostic=True))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
