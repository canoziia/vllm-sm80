"""CPU regression for the vLLM scheduler and the eager LMCache MP adapter.

Run inside the paired SM80 image: python3 -B test_kv_cancel.py -v
The --baseline option verifies both original assertion failures before patching.
No model, GPU, cache server, client payload or network is used.
"""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from lmcache.integration.vllm.lmcache_mp_connector import (
    LMCacheMPConnector, LMCacheMPRequestState,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import LMCacheMPWorkerAdapter
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.core.sched.scheduler import RequestStatus as Status, Scheduler
from vllm.v1.outputs import KVConnectorOutput


class Req:
    request_id = 'synthetic'
    status = Status.WAITING_FOR_REMOTE_KVS
    last_sched_seq = 0

    def is_finished(self):
        return Status.is_finished(self.status)


def fixture(lazy=False):
    req = Req()
    connector = object.__new__(LMCacheMPConnector)
    connector.lazy_offload = lazy
    connector.scheduler_adapter = Mock()
    connector.request_trackers = {req.request_id: NS(state=LMCacheMPRequestState.READY)}
    connector._pending_store = Mock()
    connector.update_connector_output = Mock()
    sched = object.__new__(Scheduler)
    sched.requests = {req.request_id: req}
    sched.connector = connector
    sched._connector_finished = lambda r: connector.request_finished_all_groups(r, ([],))
    sched.aux_output_connector = sched.ec_connector = sched.dsv41_history_policy = None
    sched.finished_req_ids_dict = None
    sched._kv_cancel_wait = {}
    sched._aborted_kv_loads = set()
    sched._inflight_prefills = set()
    sched.deferred_loads = {}
    sched.finished_recving_kv_req_ids = set()
    sched.failed_recving_kv_req_ids = set()
    sched.finished_req_ids = set()
    sched._pending_encoder_input_ids = {}
    sched._set_kv_fetch_stage = sched._unreserve_parked = Mock()
    sched.encoder_cache_manager = Mock()
    sched.kv_cache_manager = Mock()
    sched.defer_block_free = False
    sched.waiting = sched.kv_holding_waiting = sched.async_kv_waiting = Mock()
    sched.deferred_waiting = set()
    return sched, req


def abort(s):
    s.finish_requests('synthetic', Status.FINISHED_ABORTED)


def event(s, kinds):
    s._update_from_kv_xfer_finished(KVConnectorOutput(
        finished_sending={'synthetic'} if 'S' in kinds else None,
        finished_recving={'synthetic'} if 'R' in kinds else None,
    ))


def worker(healthy):
    w = NS(is_healthy=healthy, dispatcher=None, finished_stores=set(),
           previously_finished=set(), store_futures={}, store_events={},
           retrieve_futures={'synthetic': (Mock(), [1])}, retrieve_events={},
           error_block_ids=set(), failed_retrieve_req_ids=set(),
           _dropped_retrieves=set(), _returned_finished=set(),
           request_telemetry=Mock(), model_name='dummy', world_size=2, worker_id=0)
    for name in ('_process_finished_stores', '_update_and_get_finished_store'):
        setattr(w, name, getattr(LMCacheMPWorkerAdapter, name).__get__(w))
    return w


class CancelTests(unittest.TestCase):
    def drained(self, s, req):
        s.kv_cache_manager.free.assert_called_once_with(req)
        self.assertFalse(s._kv_cancel_wait or s._aborted_kv_loads or s.requests)
        self.assertFalse(s.connector.request_trackers)

    def test_both_orders_and_duplicates(self):
        for seq in ('RS', 'SR', 'RRS', 'SSR'):
            with self.subTest(seq=seq):
                s, req = fixture()
                abort(s)
                abort(s)
                for kind in seq:
                    s.kv_cache_manager.free.assert_not_called()
                    event(s, kind)
                self.drained(s, req)
                event(s, 'SR')  # late duplicate after reclamation
                self.drained(s, req)

    def test_both_in_one_worker_result(self):
        s, req = fixture()
        abort(s)
        event(s, 'SR')
        self.drained(s, req)

    def test_mixed_rank_health(self):
        s, req = fixture()
        abort(s)
        outs = []
        for healthy in (True, False):
            w = worker(healthy)
            send, recv = LMCacheMPWorkerAdapter.get_finished(w, {'synthetic'})
            self.assertEqual((send, recv), ({'synthetic'}, {'synthetic'}))
            self.assertEqual(LMCacheMPWorkerAdapter.get_finished(w, {'synthetic'}),
                             (set(), set()))
            outs.append(NS(kv_connector_output=KVConnectorOutput(
                finished_sending=send, finished_recving=recv)))
        agg = KVOutputAggregator(2)
        s._update_from_kv_xfer_finished(agg.aggregate(outs).kv_connector_output)
        self.assertFalse(agg._send_remaining_count or agg._recv_remaining_count)
        self.drained(s, req)

    def test_no_receive_expected(self):
        for case in ('queued', 'fenced', 'already_received', 'never_started'):
            with self.subTest(case=case):
                s, req = fixture()
                if case == 'queued':
                    s.connector.request_trackers[req.request_id].state = (
                        LMCacheMPRequestState.WAITING_FOR_LOAD)
                elif case == 'fenced':
                    s.deferred_loads[req.request_id] = (1, 1, 1, 1)
                elif case == 'already_received':
                    event(s, 'R')
                    self.assertIn(req.request_id, s.finished_recving_kv_req_ids)
                else:
                    req.status = Status.WAITING
                abort(s)
                s.kv_cache_manager.free.assert_not_called()
                event(s, 'S')
                self.drained(s, req)

    def test_successful_request(self):
        s, req = fixture()
        event(s, 'R')
        s.kv_cache_manager.free.assert_not_called()
        self.assertIn(req.request_id, s.finished_recving_kv_req_ids)
        s.finished_recving_kv_req_ids.clear()
        req.status = Status.FINISHED_STOPPED
        s._free_request(req)
        s.kv_cache_manager.free.assert_not_called()
        event(s, 'S')
        self.drained(s, req)

    def test_lazy_receive_only(self):
        s, req = fixture(lazy=True)
        abort(s)
        s.kv_cache_manager.free.assert_not_called()
        event(s, 'R')
        self.drained(s, req)

    def test_unexpected_event_preserves_live_request(self):
        s, req = fixture()
        req.status = Status.RUNNING
        event(s, 'SR')
        self.assertIs(s.requests[req.request_id], req)
        s.kv_cache_manager.free.assert_not_called()


if __name__ == '__main__':
    if '--baseline' in sys.argv:
        for seq in ('SR', 'RS'):
            s, req = fixture()
            abort(s)
            event(s, seq[0])
            s.kv_cache_manager.free.assert_called_once_with(req)
            try:
                event(s, seq[1])
            except AssertionError as exc:
                tb = exc.__traceback__
                while tb.tb_next:
                    tb = tb.tb_next
                print('baseline', seq, tb.tb_frame.f_code.co_name, tb.tb_lineno)
                assert tb.tb_frame.f_code.co_name == '_update_from_kv_xfer_finished'
            else:
                raise AssertionError('expected baseline assertion')
    else:
        unittest.main()
