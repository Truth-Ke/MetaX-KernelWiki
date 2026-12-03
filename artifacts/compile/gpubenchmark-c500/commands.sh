# Commands executed 2026-11-30 on C500 (MACA_VISIBLE_DEVICES=2)
export PATH=/opt/maca/tools/cu-bridge/bin:$PATH
cd <gpuBenchmark>/benchmarks/Memory/d2d-memcpy && make CC=cucc && MACA_VISIBLE_DEVICES=2 ./d2d-memcpy
cd <gpuBenchmark>/benchmarks/Memory/global_load_full_block && make CC=cucc && MACA_VISIBLE_DEVICES=2 ./global_load_full_block
cd <gpuBenchmark>/benchmarks/Algorithm/thrust_reduce && make CC=cucc && MACA_VISIBLE_DEVICES=2 ./thrust_reduce 268435456 0
cd <gpuBenchmark>/benchmarks/Compute/matrixMulti-f32 && make CC=cucc && MACA_VISIBLE_DEVICES=2 ./matrixMulti
