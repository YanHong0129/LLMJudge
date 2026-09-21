"""Lifecycle states for a Run.

Its own module so that app.regression can stay free of any DB dependency while
still agreeing with app.models on the vocabulary.

中文：獨立成一個模組，讓純函式的 regression 不用依賴 DB model 也能共用同一套狀態。
"""

# queued -> running -> completed | failed
#                \-> queued again, when a retry is scheduled
# 中文：失敗但還有重試次數時，會退回 queued 並排定下次嘗試時間。
RUN_QUEUED = "queued"
RUN_RUNNING = "running"
RUN_COMPLETED = "completed"
RUN_FAILED = "failed"
