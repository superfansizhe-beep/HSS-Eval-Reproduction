#!/usr/bin/env bash
# 全量 522 题跑批启动脚本（抽 4 帧拼接口径 —— 基线对照，非正式口径）
#
# ⚠️ 正式跑全量请用 ./跑全量_v2.sh（整段视频，论文口径）。
#    本脚本保留是为了做 A/B 对照，两条口径必须同 A_i 才可比。
#
# 学生：mcode-tools connector describe_images（MiniMax 订阅积分）
# 老师：DeepSeek deepseek-flash
#
# A_i=3：与 full_v2 对齐，才能做 A/B。实测 A_i=1 的图/视频差距不可用
# （+0.10~+0.30 乱跳，40 题里 22% 三次结论不一致）。
#
# 密钥来源（按优先级）：
#   1. 环境变量 DEEPSEEK_KEY
#   2. 本地文件 .env.local（已 gitignore，仅本机留存）
#   两者都没有则报错退出——密钥不落进版本库。
#
# 用法:
#   ./跑全量.sh              # 启动（断点续跑，同 run-id 跳过已完成）
#   ./跑全量.sh --status     # 查看进度
#   ./跑全量.sh --report     # 重新生成报告
#
# run-id 固定为 full_a3，中断后重跑同一命令即可续跑。
# （旧的 full_a1 是 Step14 改判分 prompt 之前的 17 条早期记录，只作历史留档，
#   判分 prompt 与现版本不同，不能与新记录混在一份 JSONL 里。）
set -u
cd "$(dirname "$0")"

RUN_ID="full_a3"
TEACHER_BASE="https://api.deepseek.com/v1"
TEACHER_MODEL="deepseek-flash"
LOG="results/${RUN_ID}/run.log"
JSONL="results/${RUN_ID}/judge_results.jsonl"

# 取密钥：环境变量优先，其次 .env.local
if [ -z "${DEEPSEEK_KEY:-}" ] && [ -f ".env.local" ]; then
  # .env.local 形如 DEEPSEEK_KEY=sk-xxx
  DEEPSEEK_KEY="$(grep -E '^DEEPSEEK_KEY=' .env.local | head -1 | cut -d= -f2- | tr -d '"'"'"' \r')"
  export DEEPSEEK_KEY
fi
if [ -z "${DEEPSEEK_KEY:-}" ]; then
  echo "缺少 DeepSeek 密钥。请设置环境变量 DEEPSEEK_KEY，或在项目目录建 .env.local 写："
  echo "  DEEPSEEK_KEY=sk-xxxx"
  echo "（.env.local 已在 .gitignore 中，不会进版本库）"
  exit 2
fi
TEACHER="${TEACHER_BASE}|${DEEPSEEK_KEY}|${TEACHER_MODEL}"

case "${1:-}" in
  --status)
    if [ -f "$JSONL" ]; then
      n=$(wc -l < "$JSONL" | tr -d ' ')
      ok=$(grep -c '"ok": true' "$JSONL" 2>/dev/null || echo 0)
      echo "已完成 $n / 522 题，其中判对 $ok"
      [ -f "$LOG" ] && tail -5 "$LOG"
    else
      echo "尚无运行记录"
    fi
    exit 0
    ;;
  --report)
    python3 12_全量跑批.py --teacher "$TEACHER" --tasks all --attempts 3 --run-id "$RUN_ID" 2>&1 | tail -20
    exit 0
    ;;
esac

mkdir -p "results/${RUN_ID}"
echo "启动全量跑批 run_id=${RUN_ID}"
echo "日志: $LOG"
nohup python3 12_全量跑批.py \
  --teacher "$TEACHER" \
  --tasks all \
  --attempts 3 \
  --run-id "$RUN_ID" > "$LOG" 2>&1 &

echo "PID=$!"
echo "查看进度: ./跑全量.sh --status"
