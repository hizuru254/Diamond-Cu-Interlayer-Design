#!/usr/bin/env bash
cd /home/cc/interlayer_nemd
LOG=/tmp/auto12.log
exec >> $LOG 2>&1
echo "=========== chain start $(date) ==========="
for i in $(seq 1 600); do
  [ "$(pgrep -c lmp_mpi || true)" = "0" ] && break
  sleep 60
done
echo "--- v007 (TiC 40A, 0.1 eV/ps) finished ---"
python3 tools/accept_run.py --run-dir workspace/run_v007 > /tmp/acc7.txt 2>&1
ACC=$?
cat /tmp/acc7.txt
if [ $ACC -ne 0 ]; then
  echo "V007 REJECTED - stopping (no second run)"
  exit 0
fi
echo "--- v007 accepted: launching TiC 60A at the same conditions ---"
grep -q "^TIC60_LOW," scan.csv || printf 'TIC60_LOW,pair,0,0,0,60,0,single,pending,TiC 60A 300K 0.1 eV/ps\n' >> scan.csv
RUN=$(python3 tools/new_run.py --config config/params.low01.json --scan-id TIC60_LOW \
  --geom structures/TIC60.geom.json --structure structures/TIC60.data \
  --potentials potentials/potentials.in --scan-csv scan.csv 2>&1 | grep -oE "RUN_DIR=\S+" | cut -d= -f2)
echo "RUN60=$RUN"
MPIRUN_EXTRA="--cpu-set 0-23" bash tools/run_seed.sh "$RUN" 1001
echo "--- v008 finished ---"
python3 tools/accept_run.py --run-dir "$RUN" > /tmp/acc8.txt 2>&1
ACC2=$?
cat /tmp/acc8.txt
echo "--- thickness series ---"
python3 tools/thickness_series.py --points 40:workspace/run_v007 60:"$RUN" 2>&1 | tail -n 6
if [ $ACC2 -eq 0 ]; then echo "BOTH ACCEPTED"; else echo "SECOND RUN REJECTED"; fi
echo "=========== chain end $(date) ==========="
