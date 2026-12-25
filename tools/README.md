# tools/ — helper scripts

| script | purpose |
|---|---|
| `verify_models.py` | recompute every package's file set + SHA256 and check against `manifest.yaml` |
| `download_assets.sh` | verify in-repo `conversion/assets/` (pt/onnx) against `MANIFEST.txt` (size + SHA256) |
| `deploy_to_board.sh <ip> <pwd> [chip]` | push packages + runtime to a board over ssh, build natively |
| `benchmark_all.sh [chip] [loops]` | run `bsnn-sampbench` over every package (run on the board) |

Typical flow:

```bash
python3 verify_models.py                     # integrity of the checked-out packages
bash download_assets.sh                    # verify conversion/assets integrity (host)
bash deploy_to_board.sh 10.x.x.x <pwd>       # deploy to board
# on the board:
bash benchmark_all.sh a2000l 100
```
