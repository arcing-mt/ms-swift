# Copyright (c) ModelScope Contributors. All rights reserved.
import ctypes
import os
import torch
import torch.distributed as dist
from threading import Lock

from swift.utils import get_logger
from .base import TrainerCallback

logger = get_logger()


class _UniqueId(ctypes.Structure):
    _fields_ = [('internal', ctypes.c_char * 128)]  # mcclUniqueId in mccl.h


def _bind(library, name, *argtypes):
    fn = getattr(library, name)
    fn.argtypes = argtypes
    fn.restype = ctypes.c_int

    def check(result, func, args):
        if result:
            raise RuntimeError(f'{name} returned error {result} on rank {dist.get_rank()}')
        return result

    fn.errcheck = check
    return fn


class _GatherWork:

    def __init__(self, stream):
        self.event = stream.record_event()
        self.device = stream.device

    def wait(self):
        self.event.wait(torch.musa.current_stream(self.device))
        return True


class _McclAllGather:
    """Out-of-place MCCL 2.11 ACE AllGather with a reusable symmetric send window."""

    def __init__(self):
        from torch.distributed.distributed_c10d import _get_default_store

        ptr, integer, size = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
        lib = ctypes.CDLL('libmccl.so.2')
        runtime = ctypes.CDLL('libmusart.so')
        self.copy = _bind(runtime, 'musaMemcpyAsync', ptr, ptr, size, integer, ptr)
        self.gather = _bind(lib, 'mcclAllGather', ptr, ptr, size, integer, ptr, ptr)
        self.alloc = _bind(lib, 'mcclMemAlloc', ctypes.POINTER(ptr), size)
        self.free = _bind(lib, 'mcclMemFree', ptr)
        self.register = _bind(lib, 'mcclCommWindowRegister', ptr, ptr, size, ctypes.POINTER(ptr), integer)
        self.deregister = _bind(lib, 'mcclCommWindowDeregister', ptr, ptr)
        self.destroy = _bind(lib, 'mcclCommDestroy', ptr)
        get_id = _bind(lib, 'mcclGetUniqueId', ctypes.POINTER(_UniqueId))
        init = _bind(lib, 'mcclAceCommInitRank', ctypes.POINTER(ptr), integer, _UniqueId, integer)

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.device = torch.device('musa', torch.musa.current_device())
        self.stream = torch.musa.Stream(device=self.device)
        self.lock = Lock()
        self.comm, self.send, self.window = ptr(), ptr(), ptr()
        self.capacity = 0
        self._bf16_window = None
        store = _get_default_store()
        generation = store.add(f'swift-mccl-ce/generation/{self.rank}', 1)
        self.store = dist.PrefixStore(f'swift-mccl-ce/{generation}', store)
        self._sync_ranks('init')
        if self.rank == 0:
            uid = _UniqueId()
            get_id(ctypes.byref(uid))
            self.store.set('id', bytes(uid))
        uid = _UniqueId.from_buffer_copy(self.store.get('id'))
        init(ctypes.byref(self.comm), self.world_size, uid, self.rank)
        try:
            self._reserve(128 << 20)
            self._sync_ranks('ready')
        except Exception:
            self._release_window()
            self.destroy(self.comm)
            raise

    def _sync_ranks(self, phase):
        # Finish pending work on the ordinary communicator before collective ACE setup/teardown.
        torch.musa.synchronize(self.device)
        self.store.set(f'{phase}/{self.rank}', '1')
        self.store.wait([f'{phase}/{r}' for r in range(self.world_size)])

    def _release_window(self):
        self._bf16_window = None
        if self.window:
            self.deregister(self.comm, self.window)
            self.window = ctypes.c_void_p()
        if self.send:
            self.free(self.send)
            self.send = ctypes.c_void_p()
        self.capacity = 0

    def _reserve(self, nbytes):
        if self.capacity:
            self._sync_ranks(f'grow/{self.capacity}')
            self._release_window()
        self.alloc(ctypes.byref(self.send), nbytes)
        self.register(self.comm, self.send, nbytes, ctypes.byref(self.window), 1)  # MCCL_WIN_COLL_SYMMETRIC
        if not self.window:
            raise RuntimeError('MCCL did not register the symmetric AllGather send window.')
        self.capacity = nbytes

    def all_gather(self, output, shard, async_op):
        with self.lock:
            if shard.nbytes > self.capacity:
                self._reserve(shard.nbytes)
            current = torch.musa.current_stream(self.device)
            self.stream.wait_stream(current)
            self.copy(self.send, shard.data_ptr(), shard.nbytes, 3, self.stream)  # musaMemcpyDeviceToDevice
            # AllGather copies bytes. mcclUint8 works for every input dtype without conversion.
            self.gather(self.send, output.data_ptr(), shard.nbytes, 1, self.comm, self.stream)
            shard.record_stream(self.stream)
            output.record_stream(self.stream)
            work = _GatherWork(self.stream)
        if async_op:
            return work
        work.wait()

    def prepare_reduce_scatter(self, nbytes):
        if int(os.environ.get('MCCL_ACE_LARGE_SIZE_THRESHOLD', 1 << 30)) <= nbytes:
            raise ValueError('Early CE ReduceScatter requires the MCCL copy/atomic path')
        ptr, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        self.scatter = _bind(
            ctypes.CDLL('libmccl.so.2'), 'mcclReduceScatter', ptr, ptr, size, integer, integer, ptr, ptr)
        if nbytes > self.capacity:
            self._reserve(nbytes)
        self._sync_ranks('ce_down_setup')

    def reduce_scatter_avg(self, grad, output):
        # Both collectives use the same lock and stream, so the registered buffer is reused in submission order.
        with self.lock:
            if grad.nbytes > self.capacity or grad.dtype != torch.bfloat16 or grad.device != self.device:
                raise ValueError('Expected a BF16 down gradient fitting the registered CE window')
            if self._bf16_window is None:
                storage = torch._C._construct_storage_from_data_pointer(self.send.value, self.device, self.capacity)
                self._bf16_window = torch.empty(
                    0, device=self.device, dtype=torch.bfloat16).set_(storage, 0, (self.capacity // 2, ), (1, ))
                if self._bf16_window.data_ptr() != self.send.value:
                    raise RuntimeError('BF16 staging tensor does not alias the registered CE window')
            self.stream.wait_stream(torch.musa.current_stream(self.device))
            with torch.musa.stream(self.stream):
                # ACE supports SUM for BF16. Pre-divide exactly once while staging the full gradient.
                torch.div(grad, self.world_size, out=self._bf16_window[:grad.numel()])
                self.scatter(self.send, output.data_ptr(), output.numel(), 9, 0, self.comm, self.stream)
                return self.stream.record_event()

    def close(self):
        self._sync_ranks('close')
        self._release_window()
        self.destroy(self.comm)


class MusaCeAllGatherCallback(TrainerCallback):
    """Route single-node ZeRO-3 tensor AllGathers through the MCCL copy engine."""

    def on_train_begin(self, args, state, control, **kwargs):
        from deepspeed.comm import comm

        if not self.trainer.is_deepspeed_enabled or self.trainer.model_wrapped.zero_optimization_stage() != 3:
            raise ValueError('musa_ce_allgather requires DeepSpeed ZeRO-3.')
        if not dist.is_initialized() or int(os.environ['LOCAL_WORLD_SIZE']) != dist.get_world_size():
            raise ValueError('musa_ce_allgather requires a single-node torchrun process group.')
        self.backend = comm.cdb
        self.original = self.backend.all_gather_function
        self.ace = _McclAllGather()
        self.backend.all_gather_function = self._all_gather
        logger.info('Enabled MCCL copy-engine AllGather for single-node ZeRO-3.')

    def _all_gather(self, output_tensor, input_tensor, group=None, async_op=False):
        if ((group is not None and group is not dist.group.WORLD) or input_tensor.device != self.ace.device
                or output_tensor.device != input_tensor.device or output_tensor.dtype != input_tensor.dtype
                or not input_tensor.is_contiguous() or not output_tensor.is_contiguous() or input_tensor.numel() == 0
                or output_tensor.numel() != input_tensor.numel() * self.ace.world_size):
            return self.original(output_tensor, input_tensor, group=group, async_op=async_op)
        return self.ace.all_gather(output_tensor, input_tensor, async_op)

    def on_train_end(self, args, state, control, **kwargs):
        self.backend.all_gather_function = self.original
        self.ace.close()
