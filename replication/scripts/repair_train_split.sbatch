#!/bin/bash
#SBATCH --account=glab
#SBATCH --job-name=iwb_repair
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=/burg-archive/home/mck2199/ML-Project/replication/logs/repair_%j.out
#SBATCH --error=/burg-archive/home/mck2199/ML-Project/replication/logs/repair_%j.err
# Repairs the training split (audit 2026-10-15, replication/results/pipeline_gap_audit.md): the original unzip was
# killed and left 6,269 of 26,300 train files missing, so sorted-adjacent files were not 6 h apart and 42 % of the
# training windows had a wrong lead. Builds a new root indibench_h5_full: train = existing _ori files (hardlinks) +
# the missing files extracted from the archive, val/test = hardlinks to _ori, norm_params.json = the archive original.
# The existing indibench_h5_ori tree is left untouched because the trained checkpoints depend on its norm_params.
set -euo pipefail
ROOT=/burg/glab/users/mck2199/IndiaWeatherBench
ZIP=$ROOT/indiaweatherbench_h5.zip
ORI=$ROOT/indibench_h5_ori
FULL=$ROOT/indibench_h5_full
STAGE=$ROOT/_staging_repair
mkdir -p $FULL/train $FULL/val $FULL/test $STAGE
echo "START $(date)"

# 1. missing list from the archive listing (reproducible, does not rely on any earlier file)
unzip -Z1 $ZIP | grep -E '^indibench_h5/train/.*\.h5$' | xargs -n1 basename | sort > $STAGE/archive_train.txt
ls $ORI/train | grep '\.h5$' | sort > $STAGE/disk_train.txt
comm -23 $STAGE/archive_train.txt $STAGE/disk_train.txt > $STAGE/missing_train.txt
comm -13 $STAGE/archive_train.txt $STAGE/disk_train.txt > $STAGE/extra_train.txt
echo "archive train: $(wc -l < $STAGE/archive_train.txt)  disk: $(wc -l < $STAGE/disk_train.txt)  missing: $(wc -l < $STAGE/missing_train.txt)  extra: $(wc -l < $STAGE/extra_train.txt)"
[ "$(wc -l < $STAGE/extra_train.txt)" = "0" ] || { echo "unexpected extra files on disk"; exit 1; }

# 2. extract the missing files (archive paths), in chunks to keep the command line short
sed 's#^#indibench_h5/train/#' $STAGE/missing_train.txt > $STAGE/missing_paths.txt
split -l 500 $STAGE/missing_paths.txt $STAGE/chunk_
for c in $STAGE/chunk_*; do
  unzip -q -o $ZIP $(cat $c) -d $STAGE/extract
done
echo "extracted: $(ls $STAGE/extract/indibench_h5/train | wc -l)  at $(date)"
[ "$(ls $STAGE/extract/indibench_h5/train | wc -l)" = "$(wc -l < $STAGE/missing_train.txt)" ] || { echo "extraction incomplete"; exit 1; }

# 3. assemble the full tree with hardlinks (same filesystem; no copies)
for f in $ORI/train/*.h5; do ln -f "$f" $FULL/train/; done
for f in $STAGE/extract/indibench_h5/train/*.h5; do ln -f "$f" $FULL/train/; done
for s in val test; do for f in $ORI/$s/*.h5; do ln -f "$f" $FULL/$s/; done; done
cp $ROOT/indibench_h5/norm_params_original.json $FULL/norm_params.json
md5sum $FULL/norm_params.json
echo "counts: train $(ls $FULL/train | wc -l) val $(ls $FULL/val | wc -l) test $(ls $FULL/test | wc -l)"

# 4. time-gap census: every consecutive pair must be 6 h apart (HH suffix 00..03 = 00/06/12/18 UTC)
python3 - <<'PY'
import os, re, collections, datetime as dt
root='/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full'
for split in ['train','val','test']:
    names=sorted(f for f in os.listdir(f'{root}/{split}') if f.endswith('.h5'))
    ts=[]
    for n in names:
        m=re.match(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})\.h5',n); y,mo,d,h=map(int,m.groups())
        ts.append(dt.datetime(y,mo,d)+dt.timedelta(hours=6*h))
    gaps=collections.Counter(int((b-a).total_seconds()//3600) for a,b in zip(ts,ts[1:]))
    print(split, len(names), 'gap histogram (hours: count):', dict(sorted(gaps.items())))
    assert set(gaps)=={6}, f'{split} still has gaps'
print('CENSUS OK: all splits strictly 6-hourly')
PY

# 5. spot check: a newly extracted file has the 39 training variables with the right shape
source /burg-archive/home/mck2199/ML-Project/venv/bin/activate
HDF5_USE_FILE_LOCKING=FALSE python - <<'PY'
import h5py, glob, json
f=sorted(open('/burg/glab/users/mck2199/IndiaWeatherBench/_staging_repair/missing_train.txt').read().split())[0]
h=h5py.File(f'/burg/glab/users/mck2199/IndiaWeatherBench/indibench_h5_full/train/{f}','r',locking=False)
need=['TMP','UGRD','VGRD','PRMSL']+[f'{v}{l}' for v in ['HGT','RH'] for l in [925,850,700,600,500,250,50]]+[f'{v}_prl{l}' for v in ['TMP','UGRD','VGRD'] for l in [925,850,700,600,500,250,50]]
missing=[v for v in need if v not in h]; shapes={h[v].shape for v in need if v in h}
print('spot file', f, 'missing vars', missing, 'shapes', shapes)
assert not missing and shapes=={(256,256)}
PY
rm -rf $STAGE/extract $STAGE/chunk_*
echo "REPAIR OK $(date)"
