#!/usr/bin/env bash
# Push the runtime + model packages + test data of this repository to an
# A2000 board and build the demo natively on it.
#
# Usage:
#   bash tools/deploy_to_board.sh <board-ip> <root-password> [a2000u|a2000l]
#
# Board layout created under /userdata/sesamex-nx7-yolov9/:
#   model/<chip>/<variant>/   the compiled packages
#   runtime/{cpp,python}/     demos
#   test_data/                test images
# The script uses sshpass + scp/ssh (apt install sshpass on the host).
set -euo pipefail
IP=${1:?usage: deploy_to_board.sh <board-ip> <root-password> [chip]}
PWD_BOARD=${2:?missing board password}
CHIP=${3:-}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
REMOTE=/userdata/sesamex-nx7-yolov9

SSHOPT="sshpass -p $PWD_BOARD ssh -o StrictHostKeyChecking=no root@$IP"
SCPOPT="sshpass -p $PWD_BOARD scp -o StrictHostKeyChecking=no"

if [ -z "$CHIP" ]; then
    CHIP=$($SSHOPT "grep -qi a2000l /proc/device-tree/compatible /proc/device-tree/model 2>/dev/null && echo a2000l || echo a2000u")
fi
echo "[deploy] board=$IP chip=$CHIP -> $REMOTE"

$SSHOPT "rm -rf $REMOTE && mkdir -p $REMOTE/model/$CHIP $REMOTE/runtime $REMOTE/test_data"

# model packages of this chip
tar czf /tmp/y9_models_$CHIP.tgz -C "$REPO/model/$CHIP" .
$SCPOPT /tmp/y9_models_$CHIP.tgz root@$IP:/tmp/
$SSHOPT "tar xzf /tmp/y9_models_$CHIP.tgz -C $REMOTE/model/$CHIP && rm /tmp/y9_models_$CHIP.tgz"

# runtime + test data
tar czf /tmp/y9_rt.tgz -C "$REPO" runtime test_data
$SCPOPT /tmp/y9_rt.tgz root@$IP:/tmp/
$SSHOPT "tar xzf /tmp/y9_rt.tgz -C $REMOTE && rm /tmp/y9_rt.tgz"

# native build + smoke test
$SSHOPT "cd $REMOTE/runtime/cpp && bash build.sh > /tmp/y9_build.log 2>&1 && tail -2 /tmp/y9_build.log"
echo "[deploy] done. On the board:"
echo "  cd $REMOTE/runtime/cpp && sh run_demo.sh $CHIP"
