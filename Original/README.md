# SISC 第 5 节与原始计算程序对照

核对对象为本地修订稿 SISC_new_temp.tex（SHA-256 前 12 位 50aea57e82cb）及 SISC_new_temp.pdf（d4372b886401）。仅核对所列计算设置和误差定义，未核对在线编辑稿或重新生成结果。

**结论**　所查例 1(a)、1(b)、2、3、4 的主要几何参数、物性、时间步、界面求积点数和误差口径与本地正文相符。例 3 有两套程序，核对时请按下表区分。包内沿用原服务器目录名，路径均相对于解压根目录。

| 正文 | 首先查看 | 正式计算设置 |
|---|---|---|
| 例 1(a) · Fig. 5.1 | ex1-three-p2-1214 下的 config.py、run.py、job.sh、pairs.py | 三种界面，μ=0.01，ω=π，T=1.25，空间四层，时间比较用 L2 |
| 例 1(b) · Fig. 5.2 | ellipsoid-global-p2-1211 下的 solve.py、build.py 和各层 launch.sh | 全耦合球面，μ=0.1，T=1/4，五层空间网格，时间比较用 L3 |
| 例 2 · Figs. 5.3–5.7 | fsi-cyl-be-1217/src 下的 config.py、model.py、solve.py | PAPER_CASE=2，μ=0.01，ρ_s=6200，t=2 释放，T=4 |
| 例 3 · Figs. 5.8–5.11 和 Fig. 5.12 左、中 | fsi-ex3-be-1217 下的 src/solve.py 和 free1/solve.py | EX3_CASE=S1 至 S4，μ=0.01，ρ_s=10000，τ=0.025，正文取至 T=20 |
| 例 3 · Fig. 5.12 右 | fsi3d-temporal-20261126/code/tools/run_paper_propeller.py，另见下文 0.025 入口 | 另一固定球面网格，μ=0.01，ρ_s=10000，τ=0.1/2^k，k=0…5，T=4 |
| 例 4 · Figs. 5.13–5.15 | fsi-cyl-be-1217/src 下的 config.py、model.py、solve.py | PAPER_CASE=4，μ=0.001，τ=0.025，400 步，T=10 |

## 桨叶几何输入

例 1 的几何由程序构造。例 2–4 附带三份原始 Gmsh 2.2 输入，按脚本读取位置存放。例 3 的不同入口使用同一份 RO2.msh，各副本内容完全相同。

| 算例 | 文件 | 包内目录 |
|---|---|---|
| 2 | RO1.msh | fsi-cyl-be-1217/src |
| 3 驱动与自由阶段 | RO2.msh | fsi-ex3-be-1217/src 和 fsi-ex3-be-1217/free1 |
| 3 时间自收敛 | RO2.msh | fsi3d-temporal-20261126/code/inputs/paper_ex2 和 FSI3D-paper-propeller-20261122/inputs/paper_ex2 |
| 4 | ship2.msh | fsi-cyl-be-1217/src |

## 公共设置

- 第 5 节采用时间一阶离散，速度和压力使用 P2–P1，界面跳量罚系数 α=0。例 1(a) 球面和例 3 的 S1–S4 每方向 7 点，其余球面及圆柱面每方向 6 点。对应各目录的 surface.py、例 1(b) 的 solve.py 中 SphereOverlay 以及例 3 时间试验的 EX2/PaperEX2*.py 中 interface_quadrature_order。
- 例 2、4 和例 3 的 S1–S4 通过 env.sh 复用 ex1-three-p2-1214/package。体积分见 volume_blocks.py，界面见 native/ 下的 overlay_kernel.cpp、interface_kernel.cpp、cylinder_side.cpp、cylinder_cap.cpp。两台主机上这六组作业的公共库均通过原 lib.sha256 校验。
- 本包保留原始 Python、C++、Shell 代码、参数及桨叶几何输入，不含场数据、生成的流体网格、检查点、日志、图片、编译产物和运行环境。RUNS.tsv 按算例汇总传入求解器的主要参数，未列出绑核等环境选项。脚本含原主机、目录、Git 版本、输入和重启状态检查。供审阅时直接阅读，不要在本机执行，部分后处理脚本会连接服务器或读取历史文件。

## 例 1(a) · 给定转动

run.py 中 exact_fields 给出制造解和体力。外圆柱半径 0.06、半高 0.04，椭球半轴 (0.01,0.03,0.01)。球半径 0.035，两种圆柱半径均为 0.037，半高分别为 0.04 和 0.025。mesh.py 在放大尺度上建网，再还原至物理尺度。make_mesh.sh 的参数依次为

    sphere   2.7 .65 4 .36 .65
    cylinder 2.7 .65 4 .36
    embedded 2.3 .8  4 .32

每种初始网格一致加密三次。job.sh 的 L:N 分别表示层号和总步数，τ=1.25/N。空间用 L1–L4、N=1000。时间用加密一次的 L2、N=125,250,500,1000,2000，相邻配对得到四点。公共的 L2、N=1000 只算一次。ws6 保存 L1、L2，ws7 保存 L3 和球面 L4，ws8 保存两种圆柱 L4。历史目录为 ~/ex1-three-p2-1214/<界面>/results/L<层>_N<步数>。

## 例 1(b) · 三轴椭球

solve.py 第 19–39 行和 exact() 对应 R=R₃(t)R₁(t)、ω=(cos t,sin t,1)、κ=225/3616、J=π diag(13,20,25)/160。启用正弦分支后，压力首项系数为 sin t−sin t cos t。球半径 1.5。正式入口的参数组合为

    solve.py L N --draft-affine --standard-p2 --sine-quarter

--draft-affine 控制边界插值和零加罚，--standard-p2 启用二次等参几何。这里 τ=1/N，实际步数为 N/4。空间用 N=16384，L1–L5 依次为 1261、3530、10088、28240、80704 个四面体。原始两组分别按 L1→L3→L5 和 L2→L4 加密。build.py 与 mothers.json 给出建网程序及选定参数。时间用 L3，N=1024,2048,4096,8192,16384。N=4096 和 8192 分别见 run_followup.sh 和 run_sine8192_S3.sh。其余见 results_standard_p2_sine 下各层的 launch.sh 及从提交记录提取的 submission_parameters.json。ws7 使用 ex1-cylinder-scale-20261201/code/package 补充依赖，ws6、ws8 使用 ex1-embedded-225-20261208/code/package，优先加载本例自身 package。

例 1 两组空间误差都在两个流体子域上积分，速度用分片 H¹ 范数，压力差只扣除一个全局均值。例 1(b) 见 solve.py 第 231–243 行。时间比较采用相邻步长终值差，be_time_four.py 将内域速度变换为 Rᵀu(RX)，角速度直接取欧氏差。

## 例 2 和例 4 · 贯通圆柱

原始运行入口为 run.sh 2 BE1（ws7）和 run.sh 4 BE1（ws8）。模型提交 fb8a9fc1fe1fd6c853d93bd93a080cc84a7246e7。make_mesh.py 仅从 PaperEX1.py 和 PaperEX3.py 提取建网部分，正文参数以 config.py 和 solve.py 为准。两例驱动角速度均为 π min(t,1)。

- 例 2 的滑移面半径 0.0474、半高 0.02，184730 个四面体。先做 80 步 τ=0.025，再做 100 步 τ=0.02。惯量为 6200 × 5.286793182707107e−10，刚体动能为 Iω²/2。
- 例 4 的滑移面半径 0.118、半高 0.16，188405 个四面体。solve.py 第 25–41 行给出入口正 z 向抛物线 0.4(1−(x²+y²)/0.14²) 和出口反对称化补项，出口自然边界下不固定压力均值。
- 作业目录为 ~/fsi-cyl-be-1217/runs/cylinder_be_1217/ex2-ws7/BE1 和 ex4-ws8/BE1。

## 例 3 · 两组对照

两组均从静止开始，驱动角速度为 π(min(2t,1),0,min(t,1))，t=2 释放。

**长时计算**　src 对应驱动阶段（1bf12f675b6824a941265dd63530641f96ff60c2），free1 对应从第 80 步后采用的自由阶段（56c18be4db2c0d86b9e1532a511339efaf0c47bf）。启动记录依次为 src/run.sh 的 new 160、free1/run.sh 的 release 160、resume 800、resume 1600。驱动阶段保留至第 80 步，正文用至第 800 步，包含 720 个自由步。最后一次续算目标 T=40，超出正文作图区间。free1/solve.py 用弱式残量 L.T@(b-action(K,sol)) 求力矩，并与刚体角动量平衡逐步对照。原目录为 ~/fsi-ex3-be-1217/runs/ex3_be_1217/<组>-<主机>/BE1。

| 组别 | 主机 | 球半径 | 建网 h | 流体四面体数 |
|---|---|---:|---:|---:|
| S1 | ws7 | 0.12 | 0.0090 | 113153 |
| S2 | ws8 | 0.13 | 0.0090 | 112902 |
| S3 | ws8 | 0.12 | 0.0100 | 97362 |
| S4 | ws7 | 0.12 | 0.0135 | 76610 |

config.py 中 target 为建网目标，mesh.py 写出的 tetrahedra=mesh.ne 才是正文数量。

**时间自收敛**　原算例文件沿用 EX2 旧名。请从 tools/run_paper_propeller.py 的 RunAST 读起。执行前会移除 PaperEX2_stage2.py 的 I_r=I_r/100，并把装配调用的 penalty 设为 0。原模板单独执行不能代表论文实验。固定网格的球半径为 0.12，使用早期直边网格，combined.vol 的 SHA-256 为 da0db4500dbe012e2afed09219147a9773532258d32fdd6501731aecc2315830。

- ws7 的 dt1、dt05、dt00625、dt003125 及 ws3 的 dt0125 均由带 --dt 参数的启动器生成，目录为 fsi3d-temporal-20261126。
- ws3 的 τ=0.025 沿用 FSI3D-paper-propeller-20261122/tools/run_paper_propeller.py，步长内置，参数摘录见同目录上一级的 submission_parameters.json。该启动器用当时的 temporal.patch 逆向还原，SHA-256 与运行记录一致。共用的 package、EX2 见 fsi3d-temporal-20261126/code。
- compare_time.py 在初始网格上比较，保留实验室坐标下的速度分量，速度和压力均用 L²，压力差扣一个全局均值。torque_1218/extract.py 从离散角动量平衡恢复力矩，compare.py 计算相邻步长差。右图取 T=4，左、中图取至 T=20。两个力矩后处理脚本沿用了当时由外层调用传入的 src 变量。

## 核验范围

SHA256SUMS 记录包内文件的摘要。SOURCES.tsv 区分服务器源码快照、运行脚本、提交参数摘录与本地辅助文件。哈希用于识别版本，不能代替数值复现。正文核对限于上列设置及计算口径，不包含对所有插图像素或每个离散矩阵条目的独立复核。

