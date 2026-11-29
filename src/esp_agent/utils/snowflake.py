"""应用侧 BIGINT UNSIGNED 雪花 ID 生成器（适配 TDSQL 分布式表主键规范）."""

from __future__ import annotations

import threading
import time

# 纪元起点: 2025-01-01 00:00:00 UTC (毫秒)
EPOCH_MS = 1735689600000


class SnowflakeGenerator:
    """线程安全的 64-bit 无符号整型雪花 ID 生成器."""

    def __init__(self, datacenter_id: int = 1, worker_id: int = 1) -> None:
        if not (0 <= datacenter_id <= 31):
            raise ValueError("datacenter_id 必须在 [0, 31] 范围内")
        if not (0 <= worker_id <= 31):
            raise ValueError("worker_id 必须在 [0, 31] 范围内")
        self.datacenter_id = datacenter_id
        self.worker_id = worker_id
        self._sequence = 0
        self._last_timestamp = -1
        self._lock = threading.Lock()

    @staticmethod
    def _current_ms() -> int:
        return int(time.time() * 1000)

    def next_id(self) -> int:
        """生成下一个唯一 BIGINT UNSIGNED 主键."""
        with self._lock:
            timestamp = self._current_ms()
            if timestamp < self._last_timestamp:
                # 若发生轻微时钟回拨，等待追平上一毫秒以防主键冲突
                timestamp = self._wait_until(self._last_timestamp)

            if timestamp == self._last_timestamp:
                self._sequence = (self._sequence + 1) & 0xFFF
                if self._sequence == 0:
                    timestamp = self._wait_until(self._last_timestamp + 1)
            else:
                self._sequence = 0

            self._last_timestamp = timestamp
            return (
                ((timestamp - EPOCH_MS) << 22)
                | (self.datacenter_id << 17)
                | (self.worker_id << 12)
                | self._sequence
            )

    def _wait_until(self, target_ms: int) -> int:
        now = self._current_ms()
        while now < target_ms:
            time.sleep(0.0005)
            now = self._current_ms()
        return now
