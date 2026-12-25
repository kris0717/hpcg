# SpMV / CSR on a single CPU

[数据、图和实验笔记](https://github.com/kris0717/spmv-notes) · [上游参考版本](https://github.com/hpcg-benchmark/hpcg/tree/114602d458d1034faa52b71e4c15aba9b3a17698)

本目录是一个独立的双精度 SpMV 内核实验。直接链接上游未修改的 GenerateProblem_ref、SetupHalo_ref、ComputeSPMV_ref，整个实验禁用 MPI。这里没有运行完整的预条件共轭梯度迭代，结果不能作为 HPCG 官方成绩。

## 从干净的目录复现

需要支持 AVX2 和 FMA 的 x86-64 CPU、可用的 16 线程 OpenMP 运行时、GCC 的 C++17 编译器和 Python 3.9+。测试与汇总无需 pip 包。建议预留 2 GiB 以上可用内存。Windows 用带 OpenMP 的 MinGW-w64，把其 bin 加到当前窗口的 PATH。Linux 可用发行版的 g++。本次实测使用 [WinLibs GCC 16.2.0](https://github.com/brechtsanders/winlibs_mingw/releases/tag/16.2.0posix-23.1.3-14.0.0-ucrt-r3)，中文路径下若遇到链接器报错，可将工具链与仓库放入英文路径。

```sh
git clone https://github.com/kris0717/hpcg.git
cd hpcg
python spmv/run.py
python spmv/run.py --bench results-01
python spmv/analyze.py results-01
```

若系统使用 python3 命令，替换上面的 python 即可。第二条 Python 命令也会先跑测试。输出目录必须是新目录，避免覆盖原始记录。可通过 CXX 指定编译器，通过 SPMV_CXXFLAGS 追加链接参数，例如在 PowerShell 中使用 `$env:SPMV_CXXFLAGS='-static'`。运行脚本把实际参数写到 build.json。

只复核已公布的测量结果时，无需 C++ 编译器。以下命令从本仓库根目录运行。

```sh
git clone https://github.com/kris0717/spmv-notes.git ../spmv-notes
python spmv/analyze.py ../spmv-notes/data/main
python spmv/analyze.py ../spmv-notes/data/repeat
git -C ../spmv-notes diff --exit-code -- data
```

## 每个版本做了什么

| 名称 | 计算方式 | 准备阶段 |
|---|---|---|
| ref | 上游每行一个指针，使用连续分配选项，每行保留 27 个位置 | 无额外转换 |
| csr | 将有效项顺序压紧，行偏移标记每行的起止位置 | 构建 CSR |
| gather | 一条 AVX2 指令按同一行的 4 个列号取 x，最后水平求和 | 构建 CSR |
| rows | 相邻行的系数、列号平移量完全匹配时，一次算 4 或 16 行 | 构建 CSR 并扫描相邻行 |

例如第 i 行访问 x 的第 10、14、18 项，第 i+1 行访问 11、15、19，系数逐项相等。若连续 4 行都有这个关系，就能从第 10 项开始连续加载 4 个数，分别进入 4 个输出的累加器。RowPlan 仍然引用完整 CSR，只在执行阶段减少重复读取。矩阵更新后必须重建计划。尾行按原顺序点乘，完全无法复用时回到普通 CSR。所有版本都要求输入与输出不重叠。

## 输入与测量

- problem.hpp 在单进程生成 27 点网格。7 和 19 点变体按曼哈顿距离截取邻点，原对角元不变。varying 对照只改变对角值。输入 x[i] = sin(0.57i) + 0.25 cos(0.013i)，i 从 0 开始。
- test.cpp 通过组合计数核对边界非零元数，用全 1 输入核对解析行和，另用 108 组网格、系数和线程组合检查所有优化内核。每项容差为 1e−12 × (1 + |参考值|)。测试覆盖长度不足 4、尾部余数、连续多组向量和完全无法复用等情况。
- bench.cpp 对每个输入和线程数预热各版本 3 次，轮换起始版本后计时 11 轮。96³ 每轮每版本连续调用 3 次，32³ 为 20 次，按单次均摊。计时含 OpenMP 团队和同步开销。三角函数、生成、格式转换、逐元素验证和写盘均在计时外。相同矩阵每轮使用同一个 x。每一批计时后都核对结果。
- 校准用 3 个各有 2²³ 个 double 的数组执行 a=b+1.5c，按 24 B/项计。另测每线程 8 条独立的四路双精度 FMA 链，每条 2,000,000 次。在两项校准中也预热 3 次，测 11 轮。这是实测参照，受线程调度、缓存和写分配影响。
- analyze.py 检查试验组合、重复、缺失和非零元总数，再报告中位数及四分位数。更改试验矩阵、线程和次数时，需要同步调整其开头的常量。[字段与公式](https://github.com/kris0717/spmv-notes/blob/main/data/README.md) 说明了带宽口径和两个加速比的分母。

## 把转换时间算回去

在已生成的 96³、27 点矩阵上，单独运行 16 线程批量测试。每批重建一次 CSR 与区间，固定 x，连续计算 1、24 或 100 次后才停表，排除释放内存和正确性检查。每种长度先预热 1 批，再测 7 批，交替安排两种内核的先后次序。输出中的 rows_faster 是跨行版本快于同轮参考实现的次数。

```sh
python spmv/run.py --reuse spmv/build/reuse.csv
python spmv/batches.py spmv/build/reuse.csv
```

输出 CSV 使用新文件名。复核[已发布的批量记录](https://github.com/kris0717/spmv-notes/blob/main/data/reuse.csv)时，可以直接运行第二条命令并给出下载文件的路径。

## 带宽模型的单独核对

[PR #88](https://github.com/hpcg-benchmark/hpcg/pull/88) 只涉及多重网格写入量统计。report_fixture.cpp 使用固定时间，两层、一次后平滑时的写入量应为 4,704 B。它不会参与上述计时，下面的命令适用于安装了 g++ 的 Linux。

```sh
mkdir -p spmv/build
g++ -std=c++17 -O2 -DHPCG_NO_MPI -DHPCG_NO_OPENMP -Isrc -include ctime spmv/report_fixture.cpp src/ReportResults.cpp src/OutputFile.cpp src/OptimizeProblem.cpp -o spmv/build/check-model
(cd spmv/build && ./check-model 2 1 && grep 'Raw Write' HPCG-Benchmark_*.txt)
```

未修复的上游代码输出 1.968e−05 GB/s。把编译命令中的 src/ReportResults.cpp 换为修复分支相同文件即可验证 4.704e−06 GB/s。固定时间为 1 秒，仅用于核对字节数。
