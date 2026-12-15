# Copyright (c) ModelScope Contributors. All rights reserved.
from .activation_cpu_offload import ActivationCpuOffloadCallBack
from .adalora import AdaloraCallback
from .deepspeed_elastic import DeepspeedElasticCallback, GracefulExitCallback
from .early_stop import EarlyStopCallback
from .lisa import LISACallback
from .musa_attn_offload import MusaAttnOffloadCallback
from .musa_ce_allgather import MusaCeAllGatherCallback
from .musa_moe_reduce import MusaMoEReduceCallback
from .musa_profiler import MusaProfilerCallback
from .perf_log import PerfMetricsLogCallback
from .temperature_calibration import TemperatureCalibrationCallback

callbacks_map = {
    'activation_cpu_offload': ActivationCpuOffloadCallBack,
    'adalora': AdaloraCallback,
    'deepspeed_elastic': DeepspeedElasticCallback,
    'early_stop': EarlyStopCallback,
    'graceful_exit': GracefulExitCallback,
    'lisa': LISACallback,
    'musa_attn_offload': MusaAttnOffloadCallback,
    'musa_ce_allgather': MusaCeAllGatherCallback,
    'musa_moe_reduce': MusaMoEReduceCallback,
    'musa_profiler': MusaProfilerCallback,
    'perf_log': PerfMetricsLogCallback,
    'temperature_calibration': TemperatureCalibrationCallback
}
