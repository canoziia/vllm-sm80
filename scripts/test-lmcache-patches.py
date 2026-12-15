#!/usr/bin/env python3
"""Offline regression gates; run inside BOTH built images, no GPU/model needed.

Uses real official native FS extensions and a temporary directory. This is not
an end-to-end DeepSeek GPU/L1/L2 acceptance test.
"""
import inspect
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
import lmcache.cuda_ops  # Explicitly check native ABI, not just import lmcache.
import lmcache.lmcache_fs
import lmcache.lmcache_native
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector  # noqa: F401
from lmcache.integration.vllm.lmcache_mp_metadata import LMCacheMPRequestTracker
from lmcache.v1.distributed.api import AttnWindowDesc, MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
    NativeConnectorL2Adapter, _object_key_to_string,
)
from lmcache.v1.distributed.l2_adapters.fs_key_codec import object_key_to_filename
from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import _make_adapter_class
from lmcache.v1.distributed.storage_controllers.store_controller import _group_keys_by_shape
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.group_view import slice_block_ids_per_group


def key(n, rank=0, group=0, salt="fixture"):
    return ObjectKey(model_name="fixture", chunk_hash=n.to_bytes(32, "big"),
                     kv_rank=rank, object_group_id=group, cache_salt=salt)


def wait_for(fn):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = fn()
        if result is not None:
            return result
        time.sleep(0.02)
    raise TimeoutError("native fixture completion exceeded 10 seconds")


class RegressionTests(unittest.TestCase):
    def test_patch_series_landed_in_the_connector(self):
        """Guard against `patch --forward` silently skipping a whole file.

        apply-lmcache-patches.sh uses `patch --batch --forward`, which reports
        success even when it decides a file's patch is "previously applied" and
        skips every hunk in it. The MTP/Mamba relocation patch is order
        dependent, so a skipped connector file would ship a tracker that takes
        a relocation window while the connector never passes one. Assert the
        connector side of that patch directly from the shipped source.
        """
        connector = sys.modules[LMCacheMPConnector.__module__]
        src = inspect.getsource(connector)
        self.assertGreaterEqual(
            src.count("_mamba_relocation_window"),
            4,
            "expected the relocation window field, its assignment and two "
            "append_block_ids call sites in the shipped connector",
        )
        self.assertNotIn(
            "require max_num_batched_tokens == block_size",
            src,
            "the superseded fail-closed guard is back in the shipped connector",
        )

    def test_mtp_mamba_relocation(self):
        tracker = object.__new__(LMCacheMPRequestTracker)
        tracker.allocated_block_ids = {}
        tracker.append_block_ids(([10, 11, 12, 13, 14],), relocation_window=4)
        tracker.append_block_ids(([15],), relocation_window=4)
        tracker.append_block_ids(([12, 16],), relocation_window=4)
        self.assertEqual(
            tracker.allocated_block_ids[0],
            [10, 11, 0, 13, 14, 15, 12, 16],
        )

    def test_salt_and_shape_boundaries(self):
        a = key(1)
        self.assertEqual(len(_object_key_to_string(a).split("@")), 4)
        self.assertNotEqual(_object_key_to_string(a),
                            _object_key_to_string(replace(a, cache_salt="other")))
        self.assertEqual(len(_group_keys_by_shape([
            a, key(2), key(3, group=1), key(4, rank=1)])), 3)

    def test_zero_span_scratch_group_is_skipped(self):
        self.assertEqual(
            slice_block_ids_per_group({0: [10, 11], 1: [99]}, [1600, 0], 0, 3200),
            [[10, 11], []],
        )

    def test_six_rank_layout_lifecycle(self):
        registry = LayoutDescRegistry()
        ranks = [ObjectKey.ComputeKVRank(6, r, 6, r) for r in range(6)]
        descs = []
        for i, rank in enumerate(ranks):
            groups = {g: MemoryLayoutDesc(
                shapes=[torch.Size([7 if i < 5 else 5, 1024, g + 1])],
                dtypes=[torch.uint8]) for g in range(2)}
            descs.append(groups)
            registry.register("fixture", 6, groups[0],
                              AttnWindowDesc(num_chunks_in_sw=[-1, -1]),
                              groups, kv_rank=rank)
        layouts = registry.find_group_layout_descs("fixture", 6)
        for rank, groups in zip(ranks, descs):
            for gid, desc in groups.items():
                self.assertEqual(layouts[(rank, gid)], desc)
        registry.register("fixture", 6, descs[0][0],
                          AttnWindowDesc(num_chunks_in_sw=[-1, -1]),
                          descs[0], kv_rank=ranks[0])
        registry.unregister("fixture", 6, ranks[0])
        self.assertIn((ranks[0], 0), registry.find_group_layout_descs("fixture", 6))
        registry.unregister("fixture", 6, ranks[0])
        self.assertNotIn((ranks[0], 0), registry.find_group_layout_descs("fixture", 6))
        for rank in ranks[1:]:
            registry.unregister("fixture", 6, rank)
        self.assertIsNone(registry.find_group_layout_descs("fixture", 6))

    def test_real_native_fs_mixed_sizes(self):
        with tempfile.TemporaryDirectory(prefix="lmcache-native-fixture-") as directory:
            client = lmcache.lmcache_fs.LMCacheFSClient(directory, 2, "", False, 0)
            adapter = NativeConnectorL2Adapter(client)
            try:
                keys = [key(1), key(2, group=1), key(3, rank=1)]
                data = [bytearray([i + 1]) * n for i, n in enumerate([4096, 8192, 6144])]
                objs = [SimpleNamespace(byte_array=memoryview(b), get_size=lambda b=b: len(b))
                        for b in data]
                tid = adapter.submit_store_task(keys, objs)
                result = wait_for(lambda: adapter.pop_completed_store_tasks().get(tid))
                self.assertGreaterEqual(result, 0, result)
                out = [bytearray(len(b)) for b in data]
                tid = adapter.submit_load_task(keys, [
                    SimpleNamespace(byte_array=memoryview(b)) for b in out])
                result = wait_for(lambda: adapter.query_load_result(tid))
                self.assertEqual(out, data)
            finally:
                adapter.close()

    def test_native_fs_adopts_completed_files(self):
        with tempfile.TemporaryDirectory(prefix="lmcache-adopt-fixture-") as directory:
            keys = [key(11, salt=""), key(12, rank=1, group=1, salt="")]
            for i, obj_key in enumerate(keys):
                with open(f"{directory}/{object_key_to_filename(obj_key)}", "wb") as f:
                    f.write(bytes([i + 1]) * (4096 + i * 1024))
            with open(f"{directory}/unfinished.tmp", "wb") as f:
                f.write(b"not an object")
            client = lmcache.lmcache_fs.LMCacheFSClient(directory, 1, "", False, 0)
            cls = _make_adapter_class(NativeConnectorL2Adapter)
            adapter = cls(client, base_path=directory, adopt_existing=True)
            try:
                self.assertEqual(adapter.adopt_existing_keys(), 2)
                # Native delete completions look sizes up here; adopted files
                # must be in it or deleting them never releases their bytes.
                self.assertEqual(sorted(adapter._key_sizes.values()), [4096, 5120])
            finally:
                adapter.close()


    def test_register_payload_keeps_mp_worker_rank(self):
        # 0008: REGISTER_KV_CACHE decodes layout hints into LayoutHints; an
        # undeclared mp_worker_rank was silently dropped (server saw hint=None).
        import msgspec
        from lmcache.v1.gpu_connector.utils import LayoutHints
        raw = msgspec.msgpack.encode({"kv_layout": "NHD", "mp_worker_rank": 3})
        self.assertEqual(msgspec.msgpack.decode(raw, type=LayoutHints),
                         {"kv_layout": "NHD", "mp_worker_rank": 3})

    def test_exact_chunk_multiple_swa_fix_in_connector(self):
        # 0011: exact chunk-multiple hits must drop the final chunk and release
        # its lookup lock instead of returning len(all_token_ids) - 1.
        connector = sys.modules[LMCacheMPConnector.__module__]
        src = inspect.getsource(connector)
        self.assertIn("free_lookup_locks", src)
        self.assertIn("ret == len(request.all_token_ids)", src)

    def test_failed_retrieve_reports_transfer_results(self):
        # 0012: retrieve failures must be surfaced via
        # KVConnectorTransferResults.failed_recving (and NOT invalid_block_ids)
        # on vLLM builds that provide KVConnectorTransferResults.
        from lmcache.integration.vllm import lmcache_mp_connector as conn_mod
        from lmcache.integration.vllm.vllm_multi_process_adapter import (
            LMCacheMPWorkerAdapter,
        )

        adapter = object.__new__(LMCacheMPWorkerAdapter)
        adapter.error_block_ids = {10, 11}
        adapter.failed_retrieve_req_ids = {"req-failed"}

        connector = object.__new__(LMCacheMPConnector)
        connector.worker_adapter = adapter
        connector.get_finished = lambda finished_req_ids: ({"req-send"}, {"req-ok"})

        if conn_mod.KVConnectorTransferResults is not None:
            res = connector.get_transfer_results(set())
            self.assertEqual(res.finished_sending, {"req-send"})
            self.assertEqual(res.finished_recving, {"req-ok", "req-failed"})
            self.assertEqual(res.failed_recving, {"req-failed"})
            # Drained after first read
            self.assertEqual(adapter.get_failed_retrieve_req_ids(), set())
            # Must drain error_block_ids and return empty set to avoid
            # multi-KV-group RuntimeError in vLLM scheduler.
            self.assertEqual(connector.get_block_ids_with_load_errors(), set())
            self.assertEqual(adapter.error_block_ids, set())
        else:
            # Older vLLM in official lmcache-server image: fallback preserves
            # block-level errors while worker adapter still tracks/drains reqs.
            self.assertEqual(adapter.get_failed_retrieve_req_ids(), {"req-failed"})
            self.assertEqual(adapter.get_failed_retrieve_req_ids(), set())
            self.assertEqual(connector.get_block_ids_with_load_errors(), {10, 11})

    def test_host_shm_kv_group_patch(self):
        # 0013: externally owned POSIX-SHM registration + mixed {"cuda", "cpu"}
        # device detection + connector injection hook must be present.
        from lmcache.v1.platform.cache_context import _detect_device_type
        from lmcache.v1.platform.cpu.shm import (
            CpuShmTensorWrapper,
            migrate_to_shm_and_wrap,
            register_external_shm_storage,
        )

        t = torch.zeros((4, 1, 8, 288), dtype=torch.uint8)
        register_external_shm_storage(t, "/vllm_test_ext_shm.bin", segment_nbytes=t.nbytes)
        w = migrate_to_shm_and_wrap(t)
        self.assertIsInstance(w, CpuShmTensorWrapper)
        self.assertEqual(w.shm_name, "/vllm_test_ext_shm.bin")
        self.assertEqual(w.nbytes, t.nbytes)

        class _CudaStub:
            device_type = "cuda"

        self.assertEqual(_detect_device_type([w, _CudaStub()]), "cuda")
        self.assertTrue(hasattr(LMCacheMPConnector, "_inject_dsv41_host_kv_caches"))

    def test_mxfp4_indexer_k_repack_128_1024(self):
        # 0013: MXFP4 Indexer K (68 B/slot) is page-split SoA ([bs, 64] payload
        # + [bs, 4] UE8M0 scales). Repacking between canonical 128-tok blocks
        # (2P/L2) and 1024-tok Host-KV-Offload blocks (4D) must be bit-exact
        # and invertible for both cr=2 (bs=512, nl=3) and cr=1 (bs=1024, nl=1).
        from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
            _repack_mxfp4_indexer_k,
        )

        for nl, bs_1024 in ((3, 512), (1, 1024)):
            sub_slots = bs_1024 // 8
            # Build canonical 128-tok sub-blocks [nl, 8, sub_slots*68]
            payloads = torch.arange(
                nl * 8 * sub_slots * 64, dtype=torch.int64
            ).remainder(251).to(torch.uint8).view(nl, 8, sub_slots * 64)
            scales = (
                torch.arange(nl * 8 * sub_slots * 4, dtype=torch.int64)
                .add(100)
                .remainder(251)
                .to(torch.uint8)
                .view(nl, 8, sub_slots * 4)
            )
            canon = torch.cat([payloads, scales], dim=-1).reshape(-1)
            expected_large = torch.cat(
                [payloads.reshape(nl, -1), scales.reshape(nl, -1)], dim=-1
            ).reshape(-1)

            kg_info = SimpleNamespace(
                shape_desc=SimpleNamespace(nl=nl, bs=bs_1024, hs=68),
                dtype=torch.uint8,
                tokens_per_block=1024,
            )
            large = _repack_mxfp4_indexer_k(
                canon, kg_info, 1024, to_large_block=True
            )
            self.assertIsNotNone(large)
            self.assertTrue(torch.equal(large, expected_large))

            back = _repack_mxfp4_indexer_k(
                large, kg_info, 1024, to_large_block=False
            )
            self.assertIsNotNone(back)
            self.assertTrue(torch.equal(back, canon))

            # No-op for canonical tpb=128 or non-Indexer-K (hs=288)
            kg_128 = SimpleNamespace(
                shape_desc=SimpleNamespace(nl=nl, bs=sub_slots, hs=68),
                dtype=torch.uint8,
                tokens_per_block=128,
            )
            self.assertIsNone(
                _repack_mxfp4_indexer_k(canon, kg_128, 1024, to_large_block=True)
            )
            kg_cmp = SimpleNamespace(
                shape_desc=SimpleNamespace(nl=nl, bs=bs_1024, hs=288),
                dtype=torch.uint8,
                tokens_per_block=1024,
            )
            self.assertIsNone(
                _repack_mxfp4_indexer_k(
                    torch.zeros(nl * bs_1024 * 288, dtype=torch.uint8),
                    kg_cmp,
                    1024,
                    to_large_block=True,
                )
            )

    def test_aborted_retrieve_does_not_report_finished_sending(self):
        # 0015: An aborted WAITING_FOR_REMOTE_KVS request must never be
        # reported in finished_sending while its retrieve is still in flight
        # (use-after-free) or in the same step as finished_recving (scheduler
        # AssertionError after finished_recving deletes the request).
        from lmcache.integration.vllm.vllm_multi_process_adapter import (
            LMCacheMPWorkerAdapter,
        )

        class FakeFuture:
            def __init__(self, ready=False, ok=True):
                self.ready = ready
                self.ok = ok

            def query(self):
                return self.ready

            def result(self, timeout=60):
                return self.ok

        class _HealthyAdapter(LMCacheMPWorkerAdapter):
            is_healthy = True
            model_name = "fixture"
            world_size = 1
            worker_id = 0

        adapter = object.__new__(_HealthyAdapter)
        adapter.dispatcher = None
        adapter.store_futures = {}
        adapter.store_events = {}
        adapter.retrieve_futures = {}
        adapter.retrieve_events = {}
        adapter.finished_stores = set()
        adapter.previously_finished = set()
        adapter._returned_finished = set()
        adapter._dropped_retrieves = set()
        adapter.error_block_ids = set()
        adapter.failed_retrieve_req_ids = set()
        adapter.request_telemetry = SimpleNamespace(
            on_request_store_finished=lambda **kwargs: None
        )

        # Case A: retrieve still in flight when engine reports request finished
        fut_a = FakeFuture(ready=False, ok=True)
        adapter.retrieve_futures["req-in-flight"] = (fut_a, [1, 2])
        stores, retrieves = adapter.get_finished({"req-in-flight", "req-normal"})
        self.assertEqual(stores, {"req-normal"})
        self.assertEqual(retrieves, set())

        # Next step: retrieve finishes (and async scheduling may resend finished_req_id)
        fut_a.ready = True
        stores, retrieves = adapter.get_finished({"req-in-flight"})
        self.assertEqual(stores, set())
        self.assertEqual(retrieves, {"req-in-flight"})

        # Case B: retrieve finishes in the exact same step engine reports finished
        fut_b = FakeFuture(ready=True, ok=True)
        adapter.retrieve_futures["req-same-step"] = (fut_b, [3, 4])
        stores, retrieves = adapter.get_finished({"req-same-step"})
        self.assertEqual(stores, set())
        self.assertEqual(retrieves, {"req-same-step"})


if __name__ == "__main__":
    unittest.main()
