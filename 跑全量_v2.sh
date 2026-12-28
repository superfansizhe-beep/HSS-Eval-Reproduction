#!/usr/bin/env bash
# 全量 522 题跑批（整段口径）
#
# 学生：视频走 mcode-tools connector videos_understand（整段视频，论文口径）
#       图片走 describe_images（每图带自己的 prompt，8 题/次）
# 老师：DeepSeek deepseek-flash
#
# A_i=3：论文附录 C.4 主表口径（扫描实验才是 A_i=1）。
# 实测 40 题 A_i=1 的图/视频差距在 +0.10~+0.30 之间乱跳、40 题里 22% 三次结论不一致，
# 单次作答的数字不可用——所以全量必须跑 3 次作答。
# 预计 7~10 小时（视频 4.5~7.5h + 图片 2.2h）。
#
# 密钥来源（按优先级）：
#   1. 环境变量 DEEPSEEK_KEY
#   2. 本地文件 .env.local（已 gitignore，仅本机留存）
#   两者都没有则报错退出——密钥不落进版本库。
#
# 用法:
#   ./跑全量_v2.sh              # 启动（断点续跑，同 run-id 跳过已完成）
#   ./跑全量_v2.sh --status     # 查看进度
#   ./跑全量_v2.sh --report     # 重新生成报告
#
# run-id 固定为 full_v2，中断后重跑同一命令即可续跑。
set -u
cd "$(dirname "$0")"

RUN_ID="full_v2"
TEACHER_BASE="https://api.deepseek.com/v1"
TEACHER_MODEL="deepseek-flash"
LOG="results/${RUN_ID}/run.log"
JSONL="results/${RUN_ID}/judge_results.jsonl"

if [ -z "${DEEPSEEK_KEY:-}" ] && [ -f ".env.local" ]; then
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
      err=$(grep -c '"error": "student' "$JSONL" 2>/dev/null || echo 0)
      echo "已完成 $n / 522 题，判对 $ok，学生报错 $err"
      [ -f "$LOG" ] && tail -6 "$LOG"
    else
      echo "尚无运行记录"
    fi
    exit 0
    ;;
  --report)
    python3 13_视频整段.py --teacher "$TEACHER" --tasks all --attempts 3 --run-id "$RUN_ID" 2>&1 | tail -20
    exit 0
    ;;
esac

mkdir -p "results/${RUN_ID}"
echo "启动全量跑批(整段口径) run_id=${RUN_ID}"
echo "日志: $LOG"
nohup python3 13_视频整段.py \
  --teacher "$TEACHER" \
  --tasks all \
  --attempts 3 \
  --run-id "$RUN_ID" > "$LOG" 2>&1 &

echo "PID=$!"
echo "查看进度: ./跑全量_v2.sh --status"
