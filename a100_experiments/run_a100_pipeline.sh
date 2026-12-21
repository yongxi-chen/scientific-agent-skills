#!/usr/bin/env bash
# =============================================================================
# A100 实验流水线（统一编排脚本；所有评测都走干净的离线评测器，绝不改上游源码）
#
# 前置条件：
#   1) 你已经把整个仓库（含 a100_experiments/ 和 skills/zentropy-mcr2/）拷到服务器，并设置了 SKILL_REPO_DIR。
#   2) 已经运行过 setup_a100_env_data.sh（或者用已有的 MCR2 环境 + 数据目录），并激活了对应 Python 环境。
#
# 用法示例：
#   # 0) 真实数据上的快速冒烟（不是合成随机数！跑 1~2 epoch 小批量验证 GPU/数据/评测链路，几分钟完成）：
#   SMOKE=1 bash run_a100_pipeline.sh
#
#   # 1) 正式跑默认主力部分（冻结 Step1+Step2 层级 MM、监督噪声训练 MCR2 + CE 基线对比）：
#   bash run_a100_pipeline.sh
#
#   # 2) 打开自监督 MCR2-CTRL 长跑（计算量大！100 epoch, bs=1000, aug=50 -> 约25万步，每步1000张增广图）：
#   RUN_UPSTREAM_SELF_SUP=1 bash run_a100_pipeline.sh
# =============================================================================
set -euo pipefail

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_REPO_DIR="${SKILL_REPO_DIR:-$(cd "$HERE_DIR/.." && pwd)}"
PY="${PY:-python}"

# setup 脚本中默认路径（可用环境变量覆盖）
WORK_DIR="${WORK_DIR:-$HOME/mcr2_a100_work}"
UPSTREAM_DIR="${UPSTREAM_DIR:-$WORK_DIR/MCR2}"
UPSTREAM_DATA_DIR="${UPSTREAM_DATA_DIR:-$WORK_DIR/data_upstream}"
SKILL_DATA_DIR="${SKILL_DATA_DIR:-$WORK_DIR/data_skill}"

DEVICE="${DEVICE:-cuda}"
SMOKE="${SMOKE:-0}"

# 各模块开关（默认：冻结层级 MM + 监督噪声 MCR2 + CE 基线开启；很耗时的自监督默认关闭，避免误跑几十万步）
RUN_FROZEN="${RUN_FROZEN:-1}"
RUN_UPSTREAM_SUP_NOISE="${RUN_UPSTREAM_SUP_NOISE:-1}"
RUN_CE_BASELINE="${RUN_CE_BASELINE:-1}"
RUN_SKILL_GPU="${RUN_SKILL_GPU:-0}"
RUN_UPSTREAM_SELF_SUP="${RUN_UPSTREAM_SELF_SUP:-0}"
RUN_BRIDGE_UPSTREAM_FEAT_MM="${RUN_BRIDGE_UPSTREAM_FEAT_MM:-0}"

OUT_ROOT="${OUT_ROOT:-$WORK_DIR/results_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_ROOT"
echo "============================================================"
echo "所有实验与评测产物根目录 OUT_ROOT = $OUT_ROOT"
echo "解释器 PY=$PY | DEVICE=$DEVICE | SMOKE=$SMOKE"
echo "上游源码目录 UPSTREAM_DIR=$UPSTREAM_DIR（全程只读不改）"
echo "============================================================"

# SMOKE 模式下的步数/批量设置（SMOKE=1 用真实 CIFAR 图像、1 epoch 小批量，只验证链路能跑通，数值不具学术意义）
if [ "$SMOKE" = "1" ]; then
  SUP_EPO="${SUP_EPO:-1}"
  SUP_BS="${SUP_BS:-128}"
  CE_EPO="${CE_EPO:-1}"
  CE_BS="${CE_BS:-128}"
  CE_MILESTONES="${CE_MILESTONES:-none}"
  CE_PRESET="${CE_PRESET:-custom}"
  SELF_SUP_EPO="${SELF_SUP_EPO:-1}"
  SELF_SUP_BS="${SELF_SUP_BS:-200}"
  SELF_SUP_AUG="${SELF_SUP_AUG:-10}"
  SKILL_EPO="${SKILL_EPO:-2}"
  MM_SWEEPS="${MM_SWEEPS:-1}"
  MM_ITERS="${MM_ITERS:-3}"
  DEFAULT_MM_LCR="0.2"
else
  SUP_EPO="${SUP_EPO:-500}"         # 官方 README 监督复现参数 --epo 500
  SUP_BS="${SUP_BS:-1000}"          # 官方 README 监督复现参数 --bs 1000
  CE_EPO="${CE_EPO:-400}"           # 论文 App B.2 CE 默认 400 epoch (paper_ce preset)
  CE_BS="${CE_BS:-1000}"
  CE_MILESTONES="${CE_MILESTONES:-}" # 空串 -> 用 preset 默认 milestones
  CE_PRESET="${CE_PRESET:-paper_ce}"
  SELF_SUP_EPO="${SELF_SUP_EPO:-100}"
  SELF_SUP_BS="${SELF_SUP_BS:-1000}"
  SELF_SUP_AUG="${SELF_SUP_AUG:-50}"
  SKILL_EPO="${SKILL_EPO:-100}"
  MM_SWEEPS="${MM_SWEEPS:-3}"
  MM_ITERS="${MM_ITERS:-10}"
  DEFAULT_MM_LCR="0.0,0.2,0.4"
fi

# 自监督 MCR2-CTRL 的 gam1 默认取组数 k = SELF_SUP_BS / SELF_SUP_AUG（论文: bs=1000, aug=50 -> k=20 -> gam1=20）
SELF_SUP_GAM1="${SELF_SUP_GAM1:-$((SELF_SUP_BS / SELF_SUP_AUG))}"
FROZEN_WEIGHTS_ARGS=()
if [ -n "${FROZEN_WEIGHTS_PATH:-}" ]; then
  FROZEN_WEIGHTS_ARGS+=(--weights-path "$FROZEN_WEIGHTS_PATH")
fi

MM_LCR_LIST="${MM_LCR_LIST:-$DEFAULT_MM_LCR}"
SUP_LCR_LIST="${SUP_LCR_LIST:-0.0,0.1,0.2,0.3,0.4,0.5}"
SUP_DATA="${SUP_DATA:-cifar10}"     # 论文 Table 1 标签腐蚀实验在 CIFAR-10 fine-10 上；也可改 cifar100
CORRUPT_MODE="${CORRUPT_MODE:-default}"  # 对应论文默认 default_corrupt（均匀重抽，实际改变率 = lcr*(K-1)/K）
MM_NOISE_MODE="${MM_NOISE_MODE:-mcr2_uniform}"
EXTRA_SEED_TAG="${EXTRA_SEED_TAG:-}"

# 用 Python 按唯一 --tail 找到上游保存的 model_dir（避免浮点数格式化猜字符串出错）
find_model_dir_by_tail () {
  local search_root="$1" tail_str="$2"
  "$PY" - "$search_root" "$tail_str" <<'PYEOF'
import json, sys
from pathlib import Path
root, tail = Path(sys.argv[1]), sys.argv[2]
hits = []
for p in root.rglob("params.json"):
    if p.parent.name and tail in p.parent.name and (p.parent / "checkpoints").is_dir():
        try:
            params = json.loads(p.read_text())
            if p.parent.name.endswith(tail) or params.get("tail", "") == tail or tail in p.parent.name:
                hits.append((p.parent.stat().st_mtime, p.parent))
        except Exception:
            pass
if not hits:
    raise SystemExit(f"Could not find model_dir with tail={tail!r} under {root}")
hits.sort(key=lambda x: x[0])
print(str(hits[-1][1]))
PYEOF
}

clean_eval_ckpt () {
  local md="$1" eval_lv="$2" tag="$3" ro_level="${4:-fine}"
  echo ">>> 干净离线评测: $(basename "$md") | clustering label level=$eval_lv"
  "$PY" -u "$HERE_DIR/eval_upstream_ckpt.py" \
    --model-dir "$md" \
    --mcr2-repo "$UPSTREAM_DIR" \
    --data-dir "$UPSTREAM_DATA_DIR" \
    --device "$DEVICE" \
    --eval-labels "$eval_lv" \
    --readout-label-level "$ro_level" \
    --kmeans-n-init 10 \
    --ns-n-comp 30 \
    --out-dir "$OUT_ROOT/clean_offline_eval/${tag}" \
    --save-features-pt "$OUT_ROOT/saved_clean_features/${tag}.pt"
}

# =============================================================================
# A. 冻结 ImageNet 特征 Step 1 -> 层级 MM/BA Step 2（skill 主战场）
# =============================================================================
if [ "$RUN_FROZEN" = "1" ]; then
  echo -e "\n\n==================== [A] 冻结特征 Step 1 -> 层级 MM Step 2 ===================="
  FEAT_DIR="$OUT_ROOT/frozen_features"
  mkdir -p "$FEAT_DIR"
  for ds in cifar100 cifar10; do
    if [ "$SMOKE" = "1" ]; then
      MAX_ARGS=(--max-train 2000 --max-test 500)
    else
      MAX_ARGS=(--max-train 0 --max-test 0)
    fi
    "$PY" -u "$HERE_DIR/extract_frozen_features.py" \
      --dataset "$ds" --data-root "$SKILL_DATA_DIR" --device "$DEVICE" \
      --pca-dim 64 --img-size 96 --batch-size 256 "${MAX_ARGS[@]}" "${FROZEN_WEIGHTS_ARGS[@]}" \
      --out-dir "$FEAT_DIR"

    PT="$FEAT_DIR/frozen_${ds}.pt"
    for lcr in ${MM_LCR_LIST//,/ }; do
      echo ">>> 冻结特征层级 MM: dataset=$ds, lcr=$lcr, noise=$MM_NOISE_MODE (inits=label_free,noisy_labels, label_cost=none,soft)"
      "$PY" -u "$HERE_DIR/run_frozen_hier_mm.py" \
        --features-pt "$PT" --dataset "$ds" --feat-space Zmm --device "$DEVICE" \
        --trees flat,hier --inits label_free,noisy_labels --label-costs none,soft \
        --noise-mode "$MM_NOISE_MODE" --lcr "$lcr" \
        --n-sweeps "$MM_SWEEPS" --n-iters-per-node "$MM_ITERS" \
        --out-dir "$OUT_ROOT/frozen_hier_mm/${ds}_Zmm_lcr${lcr}_sep"
    done
    # 纯 label_free 初始化矩阵（不受标签污染影响的对照：即使在 lcr>0 下，label_free 初始化和 MM 本身也不读标签）
    "$PY" -u "$HERE_DIR/run_frozen_hier_mm.py" \
      --features-pt "$PT" --dataset "$ds" --feat-space Zmm --device "$DEVICE" \
      --trees flat,hier --inits label_free --label-costs none,soft \
      --noise-mode "$MM_NOISE_MODE" --lcr 0.0 --flat-k-sweep 5,10,20,40 \
      --n-sweeps "$MM_SWEEPS" --n-iters-per-node "$MM_ITERS" \
      --out-dir "$OUT_ROOT/frozen_hier_mm/${ds}_Zmm_label_free_flatKsweep"
    # 单独的 greedy 结构分裂实验（在独立 fresh root 副本上 split，不污染上面的 flat 星树基准 -> 所以基准行的 m2 仍是 N/A）
    "$PY" -u "$HERE_DIR/run_frozen_hier_mm.py" \
      --features-pt "$PT" --dataset "$ds" --feat-space Zmm --device "$DEVICE" \
      --trees flat --inits label_free --label-costs none \
      --noise-mode "$MM_NOISE_MODE" --lcr 0.0 --structure-moves split --max-moves 5 \
      --n-sweeps "$MM_SWEEPS" --n-iters-per-node "$MM_ITERS" \
      --out-dir "$OUT_ROOT/frozen_hier_mm/${ds}_Zmm_structure_split"
  done
fi

# =============================================================================
# B. 不修改的上游 train_sup.py 监督噪声训练（MCR² 监督目标） + 干净离线评估
# =============================================================================
SUP_MCR2_MD_LIST=()
if [ "$RUN_UPSTREAM_SUP_NOISE" = "1" ]; then
  echo -e "\n\n==================== [B] 未修改上游 train_sup.py (MCR², 监督标签噪声) ===================="
  SUP_RUN_ROOT="$OUT_ROOT/upstream_train_sup_mcr2"
  mkdir -p "$SUP_RUN_ROOT"
  for lcr in ${SUP_LCR_LIST//,/ }; do
    tag="supmcr2_${SUP_DATA}_lcr${lcr}_lcs10"
    echo ">>> Unmodified train_sup.py: data=$SUP_DATA, arch=resnet18, fd=128, epo=$SUP_EPO, bs=$SUP_BS, eps=0.5, lcr=$lcr, corrupt=$CORRUPT_MODE"
    "$PY" -u "$UPSTREAM_DIR/train_sup.py" \
      --arch resnet18 --fd 128 --data "$SUP_DATA" \
      --epo "$SUP_EPO" --bs "$SUP_BS" --lr 0.01 \
      --eps 0.5 --gam1 1 --gam2 1 --lcr "$lcr" --lcs 10 --corrupt "$CORRUPT_MODE" \
      --transform default \
      --save_dir "$SUP_RUN_ROOT" --data_dir "$UPSTREAM_DATA_DIR" \
      --tail "_a100_pipe_${tag}"

    MD="$(find_model_dir_by_tail "$SUP_RUN_ROOT" "_a100_pipe_${tag}")"
    echo "    Found upstream model_dir: $MD"
    SUP_MCR2_MD_LIST+=("$MD|$lcr")
    ro_lv="fine"
    if [ "$SUP_DATA" = "cifar100coarse" ]; then ro_lv="coarse"; fi
    clean_eval_ckpt "$MD" "$ro_lv" "${tag}_eval${ro_lv}" "$ro_lv"
    if [ "$SUP_DATA" = "cifar100" ] || [ "$SUP_DATA" = "cifar100coarse" ]; then
      # CIFAR-100 额外同时报告 官方 coarse-20 (K=20 vs clean coarse labels, coarse_is_official=True)
      # 与 fine-100 (K=100 vs clean fine labels)。两者分开跑、分开看，绝不对不上！
      # 监督读出 readout 保持在训练标签层级 ro_lv（--train-label-level 的 auto 也是它，重建 yn 级别精确一致）。
      other_lv="coarse"; if [ "$ro_lv" = "coarse" ]; then other_lv="fine"; fi
      clean_eval_ckpt "$MD" "$other_lv" "${tag}_eval${other_lv}" "$ro_lv"
    fi

    # 可选桥接实验：把上游 MCR2 学出的干净特征拿来跑我们的层级 MM（在 --lcr 0.0 或任一 lcr 的特征上，标签仅离线评分）
    if [ "$RUN_BRIDGE_UPSTREAM_FEAT_MM" = "1" ]; then
      "$PY" -u "$HERE_DIR/run_frozen_hier_mm.py" \
        --features-pt "$OUT_ROOT/saved_clean_features/${tag}_eval${ro_lv}.pt" \
        --feat-space z --device "$DEVICE" \
        --trees flat,hier --inits label_free --label-costs none,soft \
        --noise-mode "$MM_NOISE_MODE" --lcr "$lcr" \
        --n-sweeps "$MM_SWEEPS" --n-iters-per-node "$MM_ITERS" \
        --out-dir "$OUT_ROOT/bridge_upstream_feat_mm/${tag}"
    fi
  done
fi

# =============================================================================
# C. CE 基线（外部独立 train_ce_gpu.py；上游 repo 本 commit 无 CE 训练脚本）
# =============================================================================
if [ "$RUN_CE_BASELINE" = "1" ]; then
  echo -e "\n\n==================== [C] CE 基线 (train_ce_gpu.py) + 同一干净离线评测器 ===================="
  CE_OUT_ROOT="$OUT_ROOT/ce_baseline_models"
  for lcr in ${SUP_LCR_LIST//,/ }; do
    tag="ce_${SUP_DATA}_lcr${lcr}_lcs10"
    CE_ARGS=(--schedule-preset "$CE_PRESET" --epo "$CE_EPO" --bs "$CE_BS")
    if [ -n "$CE_MILESTONES" ]; then
      CE_ARGS+=(--milestones "$CE_MILESTONES")
    fi
    echo ">>> CE baseline: data=$SUP_DATA, lcr=$lcr, corrupt=$CORRUPT_MODE, preset=$CE_PRESET"
    "$PY" -u "$HERE_DIR/train_ce_gpu.py" \
      --mcr2-repo "$UPSTREAM_DIR" --data-dir "$UPSTREAM_DATA_DIR" \
      --device "$DEVICE" --data "$SUP_DATA" --transform default \
      --lcr "$lcr" --corrupt "$CORRUPT_MODE" --lcs 10 \
      "${CE_ARGS[@]}" --save-every 20 \
      --out-root "$CE_OUT_ROOT" --run-name "$tag" \
      --skip-post-eval

    MD="$CE_OUT_ROOT/$tag"
    ro_lv="fine"
    if [ "$SUP_DATA" = "cifar100coarse" ]; then ro_lv="coarse"; fi
    clean_eval_ckpt "$MD" "$ro_lv" "${tag}_eval${ro_lv}" "$ro_lv"
    if [ "$SUP_DATA" = "cifar100" ] || [ "$SUP_DATA" = "cifar100coarse" ]; then
      other_lv="coarse"; if [ "$ro_lv" = "coarse" ]; then other_lv="fine"; fi
      clean_eval_ckpt "$MD" "$other_lv" "${tag}_eval${other_lv}" "$ro_lv"
    fi
  done
fi

# =============================================================================
# D. Skill 端到端 GPU 训练：ConvEncoder(in_channels=3) + HierarchicalRouter
# =============================================================================
if [ "$RUN_SKILL_GPU" = "1" ]; then
  echo -e "\n\n==================== [D] Skill GPU 训练 (train_skill_hier_gpu.py) ===================="
  for ttype in flat balanced; do
    for lcost in none soft; do
      echo ">>> skill GPU training tree=$ttype label_cost=$lcost ce_weight=0 (labels NOT used in loss!)"
      "$PY" -u "$HERE_DIR/train_skill_hier_gpu.py" \
        --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device "$DEVICE" \
        --tree-type "$ttype" --label-cost "$lcost" --ce-weight 0 \
        --epochs "$SKILL_EPO" --bs 256 --fd 64 --width 32 --num-workers 4 \
        --eval-every "$SKILL_EPO" \
        --out-dir "$OUT_ROOT/skill_gpu_training"
    done
  done
fi

# =============================================================================
# E. 未修改的上游自监督 train_selfsup.py (MCR²-CTRL 复现方向) + 干净聚类评估
# =============================================================================
if [ "$RUN_UPSTREAM_SELF_SUP" = "1" ]; then
  echo -e "\n\n==================== [E] 未修改上游 train_selfsup.py (自监督) ===================="
  SS_RUN_ROOT="$OUT_ROOT/upstream_train_selfsup"
  mkdir -p "$SS_RUN_ROOT"
  for ss_data in cifar10 cifar100; do
    tag="selfsup_${ss_data}_readme"
    echo ">>> Unmodified train_selfsup.py: $ss_data (AugmentLoader: bs=$SELF_SUP_BS 张总图含增广, aug=$SELF_SUP_AUG 增广/原图 -> k_groups=bs/aug=$((SELF_SUP_BS / SELF_SUP_AUG)), gam1=$SELF_SUP_GAM1)"
    "$PY" -u "$UPSTREAM_DIR/train_selfsup.py" \
      --arch resnet18ctrl --fd 128 --data "$ss_data" \
      --epo "$SELF_SUP_EPO" --bs "$SELF_SUP_BS" --aug "$SELF_SUP_AUG" \
      --eps 0.5 --gam1 "$SELF_SUP_GAM1" --gam2 0.05 --lr 0.1 \
      --transform cifar \
      --save_dir "$SS_RUN_ROOT" --data_dir "$UPSTREAM_DATA_DIR" \
      --tail "_a100_pipe_${tag}"

    MD="$(find_model_dir_by_tail "$SS_RUN_ROOT" "_a100_pipe_${tag}")"
    if [ "$ss_data" = "cifar10" ]; then
      clean_eval_ckpt "$MD" "fine" "${tag}_fineK10" "fine"
    else
      # 论文 Yu et al. 2020 App B.2 明写: CIFAR100 自监督聚类在 20 个官方超类、K=20 上评估！
      # 同时也单独给 fine-100 (K=100) 指标，两者各自清楚标明，绝不混同！
      clean_eval_ckpt "$MD" "coarse" "${tag}_coarseK20" "fine"
      clean_eval_ckpt "$MD" "fine" "${tag}_fineK100" "fine"
    fi
  done
fi

echo -e "\n============================================================"
echo "全部所选模块执行完毕。产物根目录: $OUT_ROOT"
echo "查看干净离线评测 JSON: $OUT_ROOT/clean_offline_eval/<每个run独立子目录>/"
echo "查看冻结层级 MM 结果:   $OUT_ROOT/frozen_hier_mm/"
echo "提醒："
echo "  - *_class_acc 是有监督读出分类准确率，绝不是聚类 ACC/NMI；"
echo "  - m2_soft / m2_hard 在纯 flat 星树上是 None (N/A)，不是 0；"
echo "  - SMOKE=$SMOKE 下只跑了极短轮数，不能当成论文精度复现。"
echo "============================================================"
