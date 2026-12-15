"""Create SageMaker model archive and verify every member against fixed pins."""
import argparse
import hashlib
from pathlib import Path
import tarfile
from inference import PINS, verified

def pack(project, target):
    paths = [verified(project/'E018_inference_artifacts','net1d.py'),
             verified(project/'E018_inference_artifacts','12_lead_ECGFounder.pth'),
             verified(project/'fevi/E026','e022_model.npz')]
    notice = Path(__file__).with_name('LICENSE-ECGFounder.txt')
    with target.open('xb') as stream, tarfile.open(fileobj=stream,mode='w:gz',compresslevel=4) as archive:
        for item in [*paths,notice]:
            archive.add(item,arcname=item.name,recursive=False)
    with tarfile.open(target) as archive:
        entries=archive.getmembers()
        assert {x.name for x in entries}==set(PINS)|{notice.name} and all(x.isfile() for x in entries)
        for name,digest in PINS.items():
            with archive.extractfile(name) as f: assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    with target.open('rb') as f: print(hashlib.file_digest(f,'sha256').hexdigest())

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    pack(args.project,args.output)
