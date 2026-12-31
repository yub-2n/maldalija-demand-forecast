#!/bin/bash
# PlanCast 더블클릭 실행 (맥)
# 처음 한 번은 오른쪽 클릭 → 열기 (확인되지 않은 개발자 경고가 뜨면)
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3 python "$HOME/opt/anaconda3/bin/python3" "$HOME/anaconda3/bin/python3" "$HOME/miniconda3/bin/python3" /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo ""
  echo "  [문제] 앱에 필요한 프로그램이 깔린 파이썬을 못 찾았어요."
  echo "  터미널에서 이 폴더로 가서 한 번만 실행해 주세요:"
  echo "    python3 -m pip install -r requirements.txt"
  echo ""
  read -n 1 -s -r -p "  아무 키나 누르면 닫혀요"
  exit 1
fi
echo "  파이썬: $PY"
echo "  앱 창이 떠요. 앱 창을 닫으면 앱도 꺼져요. 처음 켜면 예측 계산에 1분쯤 걸릴 수 있어요."
"$PY" desktop.py "$@"
