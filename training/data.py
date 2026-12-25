"""顺序读取原始 SlimPajama parquet 分片，行内标签由模型右移。"""
from __future__ import annotations

import bisect
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from torch.utils.data import Dataset


class ChunkDataset(Dataset):
    """加载预切分 parquet chunk 的数据集。

    在每个分片内按行取 input_ids。逻辑下标 0 对应 start_global。
    训练器按全局步数恢复分片位置。
    """

    # 受控数量的 parquet 表缓存（顺序读取命中率高，内存有界）
    _TABLE_CACHE_SIZE = 16

    def __init__(
        self,
        data_path: str | Path,
        split: str = "train",
        meta: dict | None = None,
        seq_len: int | None = None,
        start_global: int = 0,
    ):
        """
        Args:
            data_path: process_dataset() 的输出目录（含 {split}/ 子目录）。
            split: 数据集划分名（"train" / "validation" / "test"）。
            meta: 可选，直接传入 meta dict 避免重复读取 meta.json。
            seq_len: 可选，期望的序列长度。如果 chunk 长度 ≠ seq_len + 1，
                     则自动截断/报错。为 None 时使用 meta.json 中的值。
            start_global: 逻辑 index 0 映射到的全局样本下标（断点续跑用；
                      与 checkpoint 物理游标等价，逻辑 index i 对应全局样本
                      start_global + i）。为 0 时从头遍历。
        """
        data_path = Path(data_path)
        self._data_path = data_path
        self._split_dir = data_path / split
        split_dir = self._split_dir

        if not split_dir.is_dir():
            raise NotADirectoryError(f"Split directory not found: {split_dir}")

        # 收集所有 parquet 文件
        self._parquet_files = sorted(split_dir.glob("*.parquet"))
        if not self._parquet_files:
            raise FileNotFoundError(f"No parquet files in {split_dir}")

        # 读取 meta 信息
        if meta is None:
            meta_path = data_path / "meta.json"
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
        self.meta = meta or {}

        # 懒加载：只记录文件路径和行数索引，不读入数据页
        self._file_lengths: list[int] | None = None
        self._cumulative_rows: list[int] | None = None
        self._total_rows: int | None = None
        self._seq_len = seq_len

        # 断点续跑起点：逻辑 index 0 = 全局样本 start_global
        self._start_global = int(start_global)
        if self._start_global > 0:
            # 游标越界必须显式报错，禁止静默回卷（handoff §2.2）
            if self._start_global > self.total_rows:
                raise IndexError(
                    f"start_global={self._start_global} 超过数据集总行数 "
                    f"{self.total_rows}（游标越界，无法恢复）"
                )

        # 受控数量的 parquet 表缓存（顺序读取时命中率高，内存有界）
        self._table_cache: dict[int, Any] = {}

    @property
    def start_global(self) -> int:
        """逻辑 index 0 对应的全局样本下标。"""
        return self._start_global

    @property
    def seq_len(self) -> int:
        """实际使用的序列长度。"""
        if self._seq_len is not None:
            return self._seq_len
        # 从 meta 推断
        chunk_size = self.meta.get("chunk_size") or self.meta.get("seq_len", 1024) + 1
        return chunk_size - 1

    @property
    def total_rows(self) -> int:
        """数据集总行数（chunk 数量）。"""
        if self._total_rows is not None:
            return self._total_rows
        self._build_index()
        return self._total_rows  # type: ignore

    def _build_index(self):
        """预扫描每个 parquet 文件的行数，建立文件级索引 + 累计偏移。"""
        if self._file_lengths is not None:
            return
        self._file_lengths = []
        for pf in self._parquet_files:
            with pq.ParquetFile(pf) as pf_reader:
                self._file_lengths.append(pf_reader.metadata.num_rows)
        self._total_rows = sum(self._file_lengths)
        # cumulative_rows[i] = 文件 i 的起始全局行号；长度 = len(files)
        cum = [0]
        for n in self._file_lengths:
            cum.append(cum[-1] + n)
        self._cumulative_rows = cum[:-1]

    def _locate(self, global_index: int) -> tuple[int, int]:
        """将全局样本下标映射到 (文件索引, 文件内行号)，O(log N_files)。

        使用累计行数数组 + bisect；禁止线性扣减（handoff §2.2/§5.1）。
        """
        self._build_index()
        assert self._cumulative_rows is not None
        file_idx = bisect.bisect_right(self._cumulative_rows, global_index) - 1
        if file_idx < 0:
            file_idx = 0
        row = global_index - self._cumulative_rows[file_idx]
        if file_idx >= len(self._file_lengths) or row >= self._file_lengths[file_idx]:
            raise IndexError(f"Global sample index {global_index} out of range")
        return file_idx, row

    def _get_table(self, file_idx: int):
        """读取 parquet 表，带受控缓存（顺序读取只换一次缓存）。"""
        cached = self._table_cache.get(file_idx)
        if cached is not None:
            return cached
        table = pq.read_table(str(self._parquet_files[file_idx]))
        if len(self._table_cache) >= self._TABLE_CACHE_SIZE:
            self._table_cache.clear()
        self._table_cache[file_idx] = table
        return table

    def manifest_hash(self) -> str:
        """数据集清单 hash：(排序后相对文件路径, 行数) 的 SHA-256。

        恢复时先验证清单未变化；文件缺失/行数改变时由调用方显式报错
        （handoff §2.2）。
        """
        self._build_index()
        parts = [
            f"{self._parquet_files[i].relative_to(self._data_path).as_posix()}:{n}"
            for i, n in enumerate(self._file_lengths)
        ]
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

    def manifest_prefix_hash(self, up_to_global: int) -> str:
        """对『已消费前缀』（全局样本 < up_to_global）做清单 hash。

        用于后台持续追加数据 + 训练并行的断点续跑：只校验已消费部分未变化，
        允许后续新追加文件/行（后缀增长）而不阻断训练。
        up_to_global 为下一个未消费样本的全局下标。
        """
        self._build_index()
        assert self._cumulative_rows is not None and self._file_lengths is not None
        if up_to_global >= self.total_rows:
            file_idx = len(self._parquet_files) - 1
            row_idx = self._file_lengths[-1]
        else:
            file_idx, row_idx = self._locate(up_to_global)
        parts = [
            f"{self._parquet_files[i].relative_to(self._data_path).as_posix()}:{n}"
            for i, n in enumerate(self._file_lengths[:file_idx])
        ]
        # 游标所在文件只计入已消费的 row_idx 行（该文件之后可能被追加，不影响前缀）
        parts.append(
            f"{self._parquet_files[file_idx].relative_to(self._data_path).as_posix()}:{row_idx}"
        )
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


    def global_index_to_cursor(self, global_index: int) -> dict:
        """把全局样本下标映射为物理游标 (file_idx, row_idx, relative_file_path)。"""
        file_idx, row_idx = self._locate(global_index)
        return {
            "file_idx": int(file_idx),
            "row_idx": int(row_idx),
            "relative_file_path": self._parquet_files[file_idx]
            .relative_to(self._data_path)
            .as_posix(),
        }

    def cursor_to_global_index(self, cursor: dict) -> int:
        """把物理游标 (file_idx, row_idx) 映射回全局样本下标（恢复用；越界显式报错）。"""
        self._build_index()
        assert self._cumulative_rows is not None
        file_idx = int(cursor["file_idx"])
        row_idx = int(cursor["row_idx"])
        if file_idx < 0 or file_idx >= len(self._file_lengths):
            raise IndexError(
                f"cursor file_idx={file_idx} 越界（文件数={len(self._file_lengths)}）"
            )
        if row_idx < 0 or row_idx >= self._file_lengths[file_idx]:
            raise IndexError(
                f"cursor row_idx={row_idx} 越界（文件 {file_idx} 共 {self._file_lengths[file_idx]} 行）"
            )
        return self._cumulative_rows[file_idx] + row_idx

    @property
    def total_rows(self) -> int:
        """数据集总行数（chunk 数量）。"""
        if self._total_rows is not None:
            return self._total_rows
        self._build_index()
        return self._total_rows  # type: ignore

    def __len__(self) -> int:
        return self.total_rows - self._start_global

    def __getitem__(self, index: int) -> dict[str, Any]:
        """返回一个训练样本。

        Returns:
            {"input_ids": list[int], "labels": list[int]}
            input_ids: chunk[0:seq_len]   (seq_len tokens)
            labels:    chunk[0:seq_len]   (与 input_ids 相同；shift 由
                       model forward 内部完成，避免数据层 + model 层
                       双重 shift 导致 CE 错位一个 token)
        """
        file_idx, row = self._locate(self._start_global + index)

        table = self._get_table(file_idx)
        chunk = table.column("input_ids")[row].as_py()

        sl = self.seq_len
        if len(chunk) < sl + 1:
            raise ValueError(
                f"chunk[{row}] 长度 {len(chunk)} < seq_len+1 ({sl + 1})。"
                "请用更大的 chunk_size 重新处理数据。"
            )

        return {
            "input_ids": chunk[:sl],    # 前 seq_len 个
            "labels": chunk[:sl],       # 与 input_ids 相同；shift 由 model forward 内部完成（避免双重 shift 错位）
        }
