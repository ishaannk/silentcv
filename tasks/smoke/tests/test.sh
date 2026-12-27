#!/bin/bash
if [ "$(cat /app/answer.txt)" = "ok" ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
