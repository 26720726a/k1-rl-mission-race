#!/usr/bin/env bash
# CMU 킥 최종 참조 CSV -> 50 fps NPZ (cyclo_lab 컨테이너의 soma_retargeter_csv_converter.py 사용).
# 컨테이너를 시작/중지하지 않는다. cyclo_lab 이 실행 중일 때 호스트에서: bash convert_cmu_npz.sh
# 입력은 컨테이너의 새 /tmp 폴더로 복사하고 결과만 motion_clip 으로 가져온다 (cyclo_lab 저장소에는 아무것도 쓰지 않음).
#   NPZ                  -> npz/<이름>.npz
#   50 fps CSV, 변환 로그 -> analysis/logs/npz_e154_k34/
set -euo pipefail
MC="$(cd "$(dirname "$0")" && pwd)"
N=cmu_kick_right_74_06_e154_k34
SRC="$MC/csv/$N.csv"
NPZ="$MC/npz/$N.npz"
LOGD="$MC/analysis/logs/npz_e154_k34"
CSV50="$LOGD/${N}_50fps.csv"
LOG="$LOGD/$N.convert.log"

[ -f "$SRC" ] || { echo "입력 없음: $SRC"; exit 1; }
for f in "$NPZ" "$CSV50"; do
  if [ -e "$f" ]; then echo "이미 있음, 덮어쓰지 않음: $f"; exit 1; fi
done
docker ps --format '{{.Names}}' | grep -qx cyclo_lab || { echo "cyclo_lab 컨테이너가 실행 중이 아닙니다."; exit 1; }
mkdir -p "$MC/npz" "$LOGD"

W="/tmp/cmu_kick_npz_$(date +%Y%m%d_%H%M%S)"
docker exec cyclo_lab bash -lc "mkdir $W"
docker cp "$SRC" "cyclo_lab:$W/${N}_soma.csv"
docker exec cyclo_lab bash -lc "cd /workspace/cyclo_lab && ./third_party/IsaacLab/isaaclab.sh -p scripts/tools/motion/soma_retargeter_csv_converter.py -f $W/${N}_soma.csv --output_name $W/$N.npz --headless" > "$LOG" 2>&1 \
  || { tail -40 "$LOG"; exit 1; }
docker cp "cyclo_lab:$W/$N.npz" "$NPZ"
docker cp "cyclo_lab:$W/$N.csv" "$CSV50"
# 변환기가 os._exit 로 끝나 로그의 마지막 줄이 빠질 수 있으므로 grep 실패는 오류로 보지 않는다.
grep -E "Motion loaded|Motion interpolated|saved to" "$LOG" || true
ls -l "$NPZ" "$CSV50" "$LOG"
echo "검증: python cmu_kick_verify.py --csv csv/$N.csv --meta analysis/variants/stretch/e154_k34_cubic/meta.json --npz npz/$N.npz"
