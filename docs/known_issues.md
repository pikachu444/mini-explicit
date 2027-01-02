# Known Issues & Deferred Items

## M19 · 원본 입력과 셸 응답 BLOCK

[원본 조사](m19_inventory.md)의 명령으로 81개 Starter를 재현한다. 목표는 대표 부품과 조립체의 무수정 완주다. 검증된 모델은 0개다. 첫 오류 외에도 [LAW28](m19_part.md)은 제어 카드를 제외하면 전단계수 제한에 걸리며 이동벽도 미지원이다. [hexa8](m19_assembly.md)은 재료 추가 행 외에 Isolid=14와 TYPE25 옵션이 남는다. 출력만 보강한 네이티브 결과나 별도 합성 시험으로 이 제한을 해제하지 않는다. 해당 정식화·제어·출력을 지원한 후 원본을 다시 읽고 네 조합에서 종료와 물리를 검증한다.

셸 진단은 저장소 루트에서 아래 명령으로 예상 실패를 해제해 확인한다.

```powershell
.venv\Scripts\python.exe -m pytest -v -s tests/test_m19_shell.py tests/test_m19_connected.py --runxfail
```

- [CT3AV4](m19_shell.md)는 유효 Ish3n=1을 명시해 원본 네이티브 전역 이력을 재현했다. 지점 충격량을 전역 운동량 변화와 대조해도 CPU 반력 이력 오차 16.55%, L2 14.42%, 충격량 6.88%가 각각 5%를 넘었다. 내부에너지도 5.18%로 3%를 넘었다. 내각 비례와 균등 질량 배분에서 초기 운동 질량은 3.60326과 3.73672 kg이다. 질량 분배와 Iplas의 영향을 독립적으로 확인한 뒤 원래 조건으로 재검증한다.
- [CRA2V44](m19_connected.md)는 제어와 출력만 바꾸면 병진 링크에서 거부된다. 링크를 제거한 별도 진단에서도 CPU 반력 14.94%, L2 10.10%, 충격량 7.49%, 절점 17 변위 28.83%가 각각 5%를 넘었고 내부에너지 6.87%가 3%를 넘었다. 운동량과 소성 적분 옵션을 분리한 진단은 연결 문서에 기록한다. 링크와 셸 응답을 각각 검증한 후 원래 링크와 계수로 네 조합을 재시험한다. 후속 재시작은 미검증이다.

**Phase R1에서 CRA2V44 단정도 운동량 보존 BLOCK 해소.** 링크 제거 시험의 종료 시각 2.5에서 X 운동량 변화와 지점 충격량의 차이는 단정도 CPU와 CUDA에서 각각 −28.77461, −28.77468 N·s였다. 절점 병진 속도와 가속도를 항상 배정도로 저장한 뒤 2차 감사 후 재실행에서 각각 −4.395×10⁻⁵, +2.498×10⁻⁵ N·s로 줄었다. CUDA 측정값은 실행별로 달라진다. 위 시험은 셸 응답을 판정하기 전에 잔차의 절댓값이 지점 충격량 절댓값의 단정도 10⁻⁵, 배정도 10⁻¹⁰ 이내인지 확인한다. [네 조합](m19_connected.md) 모두 이 검사를 통과했다. 원본 입력과 셸 응답은 계속 **BLOCK**이다.

[M18 추가 계측](m19_assembly.md)에서 복원 접촉력 5.3063%, 조인트력 약 11.69%, 변위 10.817%, 내부에너지 약 11.92%의 이력 오차도 각각 5%, 5%, 5%, 3%를 초과했다. 기존 M18 충격량 문제와 함께 이월한다.

[M13.5 Radeon 재확인](m19_performance.md)에서도 실기를 찾지 못했다. 기존 보류를 유지한다.

## M18 · TYPE4와 TYPE25 조립체 충돌 중 조인트 충격량 BLOCK

`.venv\Scripts\python.exe -m pytest -v -s tests/test_m18_native_impact.py --runxfail`로 [동일 덱](m18.md)을 재현한다.
인장 파손 전 조인트 충격량의 허용차는 5%다. 반발과 접촉 충격량의 10% 기준은 독립적으로 유지한다.

1. 최종 반 단계 속도의 상부 운동량 변화에서 접촉 충격량을 빼면 CPU float64에서 1.584575 N·s다. 독립적으로 축력의 수직 성분을 적분한 1.583440 N·s와 가깝지만 네이티브 1.944408 N·s에 미달한다.
2. 두 해석의 좌표를 같은 애니메이션 시각에 맞춰 219.104 µs까지 적분해도 float32 1.598982, float64 1.598890 N·s로 약 17.77% 작다.
3. 질량중심 속도를 같은 이차 보간법으로 계산하고 구간별로 비교했다. 39.214 µs에서 네이티브와 float64 조인트 충격량은 0.285492와 0.283147 N·s, 99.060 µs에서 1.553586과 1.490887 N·s였다. 아워글라스 에너지는 각각 0.018816과 0.023706 J, 0.302565와 0.421243 J로 벌어지고 마지막에는 0.527951과 0.739841 J였다. 인과관계는 미확인이다.

이 조립체의 접촉 중 부품별 하중 분담은 미승인이다. HEX8 안정화와 TYPE25 접촉력 분배를 분리 검증한 후 원래 덱과 출력 시각, 네 가지 장치·정밀도 조합으로 재검증한다. 예상 실패는 17~18% 과소평가에만 적용한다.

## M17 · LAW28 강제 변위 반전의 전역 에너지 수지 BLOCK

[두 요소 압궤 시험](m17.md)의 응력·소산 면적과 내부 일 대조는 통과했지만,
강제 변위로 공급한 일과 운동·내부에너지 증가량의 합이 일치하지 않는다.
초기 에너지가 0이고 아워글라스 일이 무시할 만큼 작으므로 최종 잔차
`운동에너지 + 내부에너지 − 외부 일`이 0에 가까워야 한다.
재현 명령은 `.venv\Scripts\python.exe -m pytest tests/test_m17_honeycomb.py -k cpu -s -q`다.
[원래 시험](../tests/test_m17_honeycomb.py)의 `_cycle`에 CPU, float64,
시간 증분 1/512 s와 1/2048 s를 각각 적용한다. 160증분 동안 이동면의
변위를 0 → −31.25 → +31.25 → −31.25 mm로 지정하고 마지막 에너지 기록을 읽는다.
두 경우는 이동 속력이 다르므로 같은 하중의 시간 증분 수렴 시험에 해당하지 않는다.

| 속력 | 운동에너지 (J) | 내부에너지 (J) | 외부 일 (J) | 잔차 (J) |
|---|---|---|---|---|
| 0.5 m/s | 12.5 | 2,260.099083 | 2,360.401358 | −87.802275 |
| 2 m/s | 200 | 2,394.031909 | 4,740.010903 | −2,145.978994 |

독립적으로 구속 반력의 일을 관성과 나머지 성분으로 분리했다.
[강제 운동 계산](../miniexp/motion.py)은 반 단계 속도로 운동에너지를 구하고
반력에 전체 증분 변위를 곱해 일을 적산한다. 첫 가속은 반 증분이고
두 차례 속도 반전은 각각 한 증분이다. 이동 질량 100 kg에 대해 세 번의
속도 점프에서 관성 일은 총 `6mv²`, 최종 운동에너지는 `mv²/2`다.
그 차이는 각각 −137.5 J와 −2,200 J였다. 내부에너지에서 반력 일의
비관성 성분을 빼면 +49.697725 J와 +54.021006 J가 남는다.
반력은 이전 응력과 압력, 내부 일은 현재 체적과 중점 응력 및 현재 압력을 쓴다.
두 항의 합이 원래 잔차를 재현한다. 아래 M12a와 M15의 불연속 속도
문제와 마찬가지로 순간 반전의 관성 일 오차가 시간 증분에 비례해 줄어든다고
가정할 수 없다.

이력 전체에서 잔차 절댓값의 최댓값을 운동·내부에너지 합의 최댓값으로
나누면 원래 두 경우 각각 4.66476%, 83.43391%다. 별도 대조에서는 변위
극값과 소요 시간을 유지하고 각 구간의 속력을 0에서 선형으로 높였다가
0까지 낮췄다. 최대 속력 1 m/s와 4 m/s에서 각각 1.87003%, 5.52397%였다.
같은 연속 속도 이력으로 시간 증분만 ¼로 줄이면 0.46453%, 1.42743%였다.
빠른 연속 하중도 최초 증분에서는 대조 기준 2%를 초과한다.

이 시험들은 오차의 원인을 분리하고 시간 증분의 영향을 확인한 진단이다.
솔버는 수정하지 않았다. 시험 통과는 잔차 재현과 세분한 연속 속도 대조에
한정하며 원래 강제 변위 반전의 전역 수지는 **BLOCK**으로 이월한다.
초기 반 단계와 반전 시 구속 일의 적분 및 내력의 표본 시각을 검증한 뒤
원래 두 이력과 연속 속도 대조를 CPU·CUDA 양 정밀도에서 재실행하고
M12a 강제 운동과 M15 BT 초기 속도 점프 회귀를 함께 확인한다.

## M15 · BT 셸의 초기 속도 점프 에너지 수지 BLOCK

[선형 변위 재현 절차](m15_bt.md)대로 2×2 고정 두께 LAW34 패치를 1 ms 동안
5% 신장하면 CPU 양 정밀도에서 초기 속도 점프가 발생한다. 최대 에너지의 2% 이내여야
하지만 내부에너지 0.0393603 J와 운동에너지 0.046875 J에 대해 외부 일은 0.226835 J다.
첫 반 단계 가속과 전체 증분 일의 차이가 남는다. 기존 M12의 불연속 속도 한계가
이 덱에도 적용된다. 반코사인 부하와 시간 증분 반감은 별도 검증이다. 초기 운동량과
구속 일의 불연속 처리 검증 후 원래 선형 이력과 M12 회귀를 함께 재실행한다.

## M15 · LAW32·43 TYPE9 QEPH 비균일 변형 내부에너지 BLOCK

`.venv\Scripts\python.exe -m pytest -v tests/test_m15_hill.py -m native --runxfail`로
OpenCourant 20261011과 [두 패널 시험](m15_hill.md)을 비교한다. 시험에서만
미승인 단면을 활성화한다. 공개 입력에서는 두 법칙의 QEPH를 거부한다.

동일 시각의 내부에너지 허용차는 1%다. 3점 모서리 굽힘에서 LAW32는
+1.636%, LAW43은 +1.565%였다. 유효 막 감쇠 Dm=0.015를 반영하고,
막응력에 점성분을 포함해 전역 HG 대신 부품별 HE를 대조한 뒤에도 남았다.
굽힘을 제거한 1점 면내 모서리 하중에서도 LAW32는 9.515206 µs에
3.29523432 J(기준 3.246420 J), LAW43은 9.489518 µs에
3.25824848 J(기준 3.217975 J)였다. 방향별 균일 인장 통과만으로 승인하지 않는다.
비균일 모드별 일과 내부에너지 배분 차이를 규명한 후 동일 덱·기준과 양 장치·정밀도로
재검증한다. 기존 BT·삼각 셸의 지원 범위는 유지한다.

## M13.5 · Windows Radeon qualification deferred to M19

Run `Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion`,
`vulkaninfo --summary` and `.venv\Scripts\python.exe -c "import warp as wp; wp.init(); print(wp.get_devices())"`.
The Windows host had no Radeon device. The Warp compatibility check and
the reduced Vulkan probes on the RTX 3060 Laptop left Radeon accuracy,
dynamic contact and peak device memory unverified. Keep Warp CPU and NVIDIA
CUDA as the supported paths. On target hardware, follow the [M13.5 tests
and adoption criteria](m13_5.md) before claiming Radeon support.

## M12c · TYPE7 crossing and indentation (physical BLOCK, deferred)

Run `.venv\Scripts\python.exe -m pytest tests/test_m12c_flat.py -k "unequal and owner" -v -s`.
The test measures the observed work. With automatic stiffness on a 5+15 mm
flat split, the undamped closed path in [M12c](m12c.md) gains 3.813792 J
instead of zero. Reversing the traversal reverses the sign. Summing facets
gives twice the single-plane force at a shared edge and four times at a vertex.
This affects directed, frictionless TYPE7 with automatic stiffness. A path
crossing unequal coplanar facets can gain or lose energy. Net indentation
work and dissipation on the deformable slab remain unqualified.

Three investigations are complete. The user authorized carrying these
issues forward and proceeding to M13. Physical acceptance remains BLOCK.

1. Compare single ownership and summation on fixed patches and the original
   stroke. At CFL 0.05 summation changes net work by only +0.000084 J
   out of a 0.614182 J discrepancy.
2. Align impulse and velocity clocks and compare quad projections. The
   centered gap is 0.612675 J. An experimental triangle fan and corrected
   load distribution still leave 0.586453 J on the centered clock.
3. Replay identical slab loads and vary spacing, alignment and time step.
   The same-load gap is 0.428833 J. The remaining 0.183842 J lacks a causal
   explanation. At 5 ns the three meshes give 1.585982, 0.703441 and
   0.295845 J as automatic stiffness changes.

Run `.venv\Scripts\python.exe -m pytest -v -s tests/ -k m12c -m "not nightly"`
with OpenCourant available. The fan force variant was a separate diagnostic.
Reopen when the surface potential, load transfer or element stabilization
changes. Require conserved crossing work and single-plane force on both
devices and precisions, distinct real corners, demonstrated spatial and
temporal convergence, and unexplained work within 0.03 J without systematic
bias. Retain all [original gates and protected decks](m12c.md).

## M12b · TYPE7 shared edges and vertices

The [guided punch](m12b.md) supports one prescribed translation with
the other five axes fixed. On a flat fixed surface, OpenCourant counts
each incident segment at a shared projection. The directed TYPE7 kernel
keeps a single owner. To reproduce, fix nodes 85–192 on the M12b slab,
leave only node 3, 4 or 11 in group 5, and run each deck at CFL 0.1.
The native-to-mini peak force ratios are 1.00003, 2.00006 and 4.00005.
Local force equivalence on such boundaries remains unqualified.
The [original free impact](../examples/m12_reference/README.md) retains
its separate energy partition discrepancy.

## M12a · imposed translation and output clocks

The [tension decks](m12.md) start from rest with a prescribed speed of
0.05 m/s. The first kick lasts half a drift. For an initially stationary
mass m, the actuator work from this startup alone is 2mv² under the
force-times-drift convention. The kinetic energy change is mv²/2.
This finite difference persists under refinement of an instantaneous
velocity jump. Use a continuous ramp for a smooth work balance.
The same issue occurs at internal slope changes of a displacement
curve. Run `tests/test_m12_motion.py -k discontinuous_speed` for a
1 kg mass reversing from +1 to −1 m/s. Its kinetic energy is unchanged
and its impulse is −2 N·s. At a grid-aligned reversal the drift work is
2 J. Reversing at 0.4 s gives 1.04, 1.36 and 1.04 J for 16, 32 and 64
steps per second. The continuous-velocity refinement result does not
apply to impulsive starts or reversals.
The measured reaction is the force on the body at the last kick.
OpenCourant T01 REAC stores an impulse and can include the next kick.
Compare impulses at aligned times or take differences over matching
intervals before comparing mean forces.

In M12a only global translations are qualified. Motion and reaction requests
reject ties, rigid walls, contact and material failure. Time windows,
local frames, sensors, rotational motion and rigid tool motion remain
outside this scope.

The [deformable indentation reference](../examples/m12_reference/README.md)
reproduces the pre-M12 response, including a large difference in energy
partition from the native solver. It is a geometry reference only.

## M11 Stage C · TYPE2 Spotflag 25 operating limits

The [Stage C verification contract](m11.md#c단계-페널티-결합의-검증-계약)
covers initially coincident exterior hex8 faces. Both native pull decks
mapped all expected secondary nodes (4 and 9). The largest relative
response difference across CPU and CUDA in both precisions was 2.095%
for cumulative dissipation on the nine-tie deck (10% limit). Both the
correctness and design reviews ended after two rounds. The final review
decision was BLOCK. The subsequent corrections have regression evidence
and have received no further independent review.

### Collapsed reference edge in a tied hex8

The second review found that float64 solver construction accepted an
upper hex8 with distinct nodes 8 and 9 (zero-based) at the same original
position. A positive volume at the cell center can coexist with a
zero-length edge. This failure occurs before any float32 rounding.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_m11_penalty_mechanics.py::test_penalty_solver_reference_edge -v
.venv\Scripts\python.exe -m pytest tests/test_m11_penalty_mapping.py -k "reference_edge" -v
```

The shared model check in `miniexp/model/tied.py::_exterior` now tests
all 12 edges of each hex8 incident on either side of the tie before
precision conversion. Exact equality of the endpoints within one edge
is rejected. Separate cells can still have coincident interface nodes.
The reader preserves a width of 1.25×10⁻⁷. Separate CPU and CUDA runs in
both precisions rejected width zero and completed one step at width 2⁻²⁰.
The reported energy agreed across devices at each precision.
The latter is a representability check, with no claim of mesh quality.

### Unique main facet and stored coordinates

OpenCourant `b86362f3`, `starter/source/interfaces/inter3d1/i2trivox.F90`
lines 205–329 and `i2dst3.F` lines 218–232, retains the first candidate
when both distance and `max(|S|, |T|)` tie. On a shared edge or corner,
changing the input order changed the pre-fix penalty stiffness from
24.67 to 60.89 MN/m in the audit case. Zero-weight corners still affect
the mean stiffness, harmonic mass, damping and moment balance.

Spotflag 25 now rejects multiple eligible main facets in either order.
Spotflag 0 and 5 still accept equivalent nonzero weights on the same
global nodes. The float32 geometry check uses the independently stored
penalty coordinates when testing for collapsed or reversed cell edges.
The two regressions cover both facet orders and all three coordinate axes.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_m11_penalty_mapping.py -k "unique_facet or actual_packed_edge" -v
```

### Finite slip and rotation

OpenCourant `b86362f3`, `common_source/interf/i2pen_rot.F` lines 62–65
and 114–121, uses the initial `SKEW` for the relative velocity. With zero
initial offset this gives `Qᵀ(v_s − Σⱼ Hⱼ vⱼ)` even after slip.
`common_source/interf/i2loceq.F` lines 62–141 balances the forces about
the **current** separation. In mini-explicit the transpose of that
force distribution also determines the relative velocity. This keeps
nodal power equal to the negative local force–velocity product, including
zero power under instantaneous rigid spin after slip. The velocity
expressions agree at zero current separation. Check the effect of this
difference before interpreting results with finite slip and rotation.

<a id="M11-block"></a>
## M11 Stage B · correction history and operating limits

The first Stage B review blocked qualification on the original decks.
The commands below exercise the corresponding regressions in the current
tree. The initial limits still apply. Each result describes the stated
devices and cases only. See [the M11 verification report](m11.md) for
the deck, sampling clocks and mesh controls.

<a id="M11-hex8-bending"></a>
### Nonmatching hex8 cantilever

**Accepted limitation at M11 closure.** The user accepted the mesh sensitivity
of absolute bending stiffness in the two-layer hex8 model. The original
tie-transfer tolerances remain in force. The Stage C review decision and
post-review corrections are recorded separately above.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_m11_bending.py -k "hex8 or solid" -v -s
```

The original 10×(2→4)×2 bar failed against the continuous 10×4×2 bar.
The first and last counts are the axial and through-thickness divisions.
Relative errors for tip displacement, tip rotation and interface strain
energy were 9.439%, 8.044% and 13.439% in float64 and 9.440%, 8.026% and
13.440% in float32. Limits remain 3%, 3% and 5%. The matching seam
reproduced the continuous bar. The two monolithic widths showed different
hourglass stiffness, and the refined 20×(2→4)×4 case passed.

After the linear elastic hourglass stiffness and time-step corrections,
the same **two-layer** comparison gave errors below 0.004% on both
devices in both precisions. Each row uses the corresponding continuous mesh.

| Device and precision | Tip displacement | Tip rotation | Interface strain energy |
|---|---:|---:|---:|
| CPU float64 | 0.0016137% | 0.0014659% | 0.0025147% |
| CPU float32 | 0.0011635% | 0.0005871% | 0.0031053% |
| CUDA float64 | 0.0016137% | 0.0014659% | 0.0025147% |
| CUDA float32 | 0.0010018% | 0.0005266% | 0.0017368% |

Both bars share the axial and thickness discretization and hourglass
control. A common stiffness bias can leave a very small difference between
the tied and continuous responses. The original OpenCourant bending tests
in `tests/test_m11_bending_native.py` cover shell4 only.

The CPU float64 nonmatching bar gave the following results. The errors
are shortfalls in magnitude against Euler–Bernoulli beam theory.

| Axial × width × thickness divisions | Tip displacement error | Tip rotation error | Final global HG/IE |
|---|---:|---:|---:|
| 10×(2→4)×2 | 4.59% | 4.50% | 39.94% |
| 20×(2→4)×4 | 1.09% | 1.17% | 7.99% |

The refined case halved **both axial and through-thickness spacing**.
These two runs cannot isolate the effect of thickness or establish
convergence. Check refinement in both directions before relying on
absolute bending predictions.

[Abaqus continuum element guidance](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEGSARefMap/simagsa-c-ctmsummary.htm)
recommends at least four elements through the thickness for bending with
first-order reduced-integration elements. The [Ansys LS-DYNA hourglass
guidance](https://lsdyna.ansys.com/hourglass/) suggests keeping hourglass
energy below 10% of each part's peak internal energy as a rule of thumb.
Here `tests/m11_bending.py` divides the whole model's final hourglass
energy by its final internal energy. Neither table entry establishes
compliance or noncompliance with the part-level guideline.

In a [supplemental OpenCourant hex8 comparison](m11.md#추가-opencourant-hex8-굽힘-대조-record)
the mini-explicit tip displacement was 4.4040% lower at two layers and
1.1312% lower after joint axial and thickness refinement. Both comparisons
used the same time window as the corresponding Isolid 24 run. OpenCourant
includes HEPH stabilization work in internal energy and reported zero
separate hourglass energy. Mini-explicit tracks Flanagan–Belytschko work
separately. The ratios are formulation-specific. This supplemental check
did not change the original acceptance criteria.

### M10.5a folded strip · device divergence

```powershell
.venv\Scripts\python.exe -m pytest tests/test_m105a_impact.py::test_symmetric_impact -k "fold and self and direct" -v -s
```

Before the force reduction change, six cases passed and two CUDA
float32 cases failed on Windows with Warp 1.20.1 and an RTX 3060
Laptop GPU. The measured quantity is the
integrated z contact impulse on side 1 in N·s. The test compares each
CUDA value with the CPU result at the **same precision**.

| Interface | CPU float32 | CUDA float32 | Relative difference | Limit |
|---|---:|---:|---:|---:|
| TYPE24 | 0.01591706133962427 | 0.015977774903606287 | 0.3814% | 0.2% |
| TYPE25 | 0.01591706133962427 | 0.015977516515553472 | 0.3798% | 0.2% |

The separate CPU float32 versus CPU float64 comparison used
0.01588489829581292 N·s as its reference. The 0.2025% difference passed
the 1% cross-precision limit. The failing CUDA assertions preceded the
same-device cross-precision assertions in `test_symmetric_impact`.

The first nodal force difference occurred at cycle 1, before contact at
cycle 101. The float32 tet4 path now accumulates nodal contributions in
float64 and rounds once per node per block. All eight original cases
passed. At the printed precision both devices and both interfaces gave
0.015926505 N·s in float32 and 0.015884898 N·s in float64. Their
cross-precision difference was 0.2619%.

### Whole secondary shell reversal · independent orientation check

Use the zero-based secondary connectivity [4, 5, 6, 7] in
`tests/test_m11_shell_mapping.py::_patch(.125)`. Keep all rotations zero
and move both free vertices to x = 0.5. This PowerShell command evaluates
the geometry formula on the host without launching a solver.

```powershell
.venv\Scripts\python.exe -c "import sys, numpy as np; sys.path.insert(0, 'tests'); from test_m11_shell_mapping import _patch; x = _patch(.125).nodes.copy(); n = lambda: np.cross(x[6]-x[4], x[7]-x[5]); print(n()); x[[5,6],0] = .5; q = x[4:8]; print(n(), np.cross(np.roll(q,-1,axis=0)-q, np.roll(q,1,axis=0)-q) @ n())"
```

The diagonal cross product changes from (0, 0, 2) to (0, 0, −1).
Every corner cross product reverses with it. All four signed dot products
are +0.5. The original check using the current diagonals alone missed
the reversal. This construction prescribes a geometry change directly.

`miniexp/contact/_tied_rotation.py::check_corners` now also compares the
diagonal cross product to an independently transported director after
restoring all tied spins. A nonpositive dot product stops the solve.
The check assumes that the geometric normal and the transported director
remain less than 90° apart. In CPU and CUDA kernel regressions at gaps of 0
and 0.125 m, both precisions rejected the unrotated reversal and accepted
a true 180° rigid rotation.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_m11_rotational.py -k secondary -v
```

## M10.5b · TYPE11 operating limits

**Singular gap.** OpenCourant `b86362f3`,
`engine/source/interfaces/int11/i11for3.F:235–291`, removes a secondary
edge for a remaining-gap ratio `< PREC` and floors the force denominator
at `EM10`. Mini uses a compensated test of $10d\le(1+9\,\mathrm{thr})g$
with $\mathrm{thr}=5\times10^{-4}$ in float32 and $10^{-10}$ in
float64. Equality deactivates the edge. Mini uses no absolute length
floor. Expect differences at equality or at very small length scales.
`tests/test_m105b_cutoff.py` checks the represented values against exact
rational arithmetic. Changing units can still round the two input lengths
independently.

**Self-contact.** OpenCourant sets `IAUTO` for the same line or a blank
main line (`starter/source/interfaces/int11/hm_read_inter_type11.F:317–329`).
It orders these pairs by first-endpoint ID
(`engine/source/interfaces/intsort/i11trivox.F:556–597`) and marks only
the secondary stiffness for removal
(`int11/i11for3.F:237–257,306–349,1464–1476,1498–1523`).
Mini examines all candidates before assembly. When both edges are eligible
on both sides, including the overlap of two distinct lines, a cutoff removes
both edges. This makes removal independent of node numbering and can end
other interactions involving either edge. A directed pair loses only its
secondary edge. Reproduce with
`tests/test_m105b_deletion.py::test_self_cutoff_is_symmetric_under_node_permutation`.

**Topology and friction.** Mini selects each line's initial shell perimeter.
`Idel=2` removes an edge on the first parent failure, including a neighboring
element outside the selected set that shares the physical edge. A newly
exposed interior edge does not join the original line. Incremental friction
stores four partner IDs per secondary edge. A doubly eligible pair uses a
slot on each edge, with equal and opposite shear. A fifth partner stops
the run with status 5. A collapsed segment or an undefined contact normal,
including an exact crossing, stops it with status 11.

**Recorded Round 2 boundary items (`cae-engineering` v2 two-round closeout).**

- **Exact rational equality on the hyperbolic pole ($p/g = 0.9 - \mathrm{thr}$)**:
  The declared Tier 2 operating envelope is $p/g \le 0.30$. When non-terminating
  binary fractions (e.g., $z=(3,0,7)(N+9)q$, $g=74Nq$ or exact endpoint pairs
  with $d$ rounding up by $+102$ to $+205$ binary64 ULPs before the compensated
  comparison) sit *identically* on the $10Nd=(N+9)g$ pole, rounding to binary64
  can leave the pair active with extreme hyperbolic stiffness ($\mathrm{FAC}=10^{10}$).
- **Fatal error-code tiebreaks and AST static-helper edge cases**:
  Simultaneous TYPE11 overflow (`status=5`) plus retained free orphan (`status=6`)
  across mixed TYPE7/24/25 interfaces, or doubled-tangent overflow (`status=7` at
  $k=6\times 10^{306}$) on a saturated history row, always abort safely with a
  nonzero fatal status; only which fatal code wins depends on evaluation order.
  The static AST guardrail (`tests/test_phase_c_infra.py`) remains a bounded
  best-effort check for nested indexed writes (`loaders[0][0] = __import__`),
  aliased container indexing, two-field `.format`, and `dict.setdefault`.
  Galilean relative-velocity subtraction (`v_ref = v[ids[3]]`) fixes the
  in-envelope pure tangential sliding frame check at $p/g=0.25$.

## M10.5c · TYPE25 shell free boundaries

**RECORD · OpenCourant 20261011.** Run `tests/test_m105c_native.py` on
the identical guided, 1 mm thick crossed strips. Relative errors in onset,
separation and peak force are 83.279715%, 66.518104% and 16.999557%
(CPU double). The raw limits remain 5%, 5% and 15%. The native main lip
moves inward by 0.5 mm in `engine/source/interfaces/int25/i25cor3e.F:378–495`.
At 2 m/s closure that delays engagement by 250 µs. With `IBM>=0`,
`i25asse.F:378–413,451–491` adds both endpoint reactions twice.
The native maximum energy residual is 28.5865%. Counting reported interface
energy twice as a diagnostic gives 0.125625%. Mini uses the physical rim and
one reaction. The independent three-row axial calculation and unshifted
histories are in [verification](verification.md).

**Erosion.** In `tests/test_m105c_erosion.py`, the native free-edge sequence
is reconstructed from connectivity and VTK erosion flags. Internal LEDGE
entries are unavailable in these outputs. Native inset, initial overlap
subtraction and series stiffness give 0.03825505 J peak spring energy,
versus 0.416572191 J for mini's mode 0. Both solvers unload on rupture.
Both rupture brackets overlap. The maximum native timestep is 61.71 ns.
The second clock difference of 14.25 ns spans 2.195 local steps of 6.49 ns.
The native rupture row still contains elastic energy. On the next row it
falls to zero. The OpenCourant T-file counter `ECONTV` remains at 0.1116428 J.
For this frictionless deck, `engine/source/interfaces/int25/i25for3e.F:338–355,1664–1668`
accumulates the normal dashpot term once. `engine/source/output/th/hist2.F:315–318`
exports it as `FRICTIONAL CONTACT ENERGY`. Independently integrating the
assembled dashpot forces with midpoint velocities gives 0.207499085 J of
dissipated work. The counter alone cannot establish energy balance at rupture.

**RECORD · Coordinate resolution.** Run `test_coordinate_resolution_limit`
in `tests/test_m105c_partition.py`. Translate both crossed lips by 393216 m
along z. Their 0.09375 m separation remains representable in float32.
For tangential motion at 1 m/s over a 0.125 s horizon, half the clearance
no longer exceeds the absolute-coordinate error budget. The solver stops
with status 7. The centered case and both float64 cases pass. Shift the
origin or use double precision.

The pre-existing float32 contact geometry limit also applies to sub-ULP
gaps. Set `mid = 1 + 2**-24` and `h = 2**-36`. Store the two coordinates
`mid - h/2` and `mid + h/2` in float32 and subtract them. They straddle
a rounding midpoint, so the stored gap is one ULP (`2**-23`), 8192 times
the input gap. Translational velocity precision and compensated drift do
not recover that gap in contact paths that use packed coordinates.
Recenter before packing or use float64 and recheck the original clearance.

**RECORD · Viscous traction capacity.** `test_five_lip_cyclic_history`
and `test_history_overflow` exercise five simultaneous pairs on one edge.
The fifth entry is fatal (status 5), including at zero slip. The four
slots hold current viscous tractions, with no elastic shear carryover.
The local `edge_mask` splits each traction among all tied free-edge pairs.
Both ends count toward capacity even when only one row holds the traction.
The five-lip deck must fail for both `/NODE` orders `21,22,23,24` and
`21,24,23,22`, including cyclic connectivity and external renumbering.

**Scope.** The welded sheet labels and facet counts at `t=0` determine the
integration direction throughout the run. Each active integration facet
uses the largest spring energy among active facets of the opposing initial
sheet. Contacts on different surviving fragments of that sheet still
compete. Removing a remote unloaded bridge creates no recoverable contact
energy. Deleting a loaded facet or exposing a new free edge changes the
eligible contacts and requires a separate energy check.

At tied maxima with different gradients, the potential is continuous but
its derivative can be nonunique. Flat overlaps have no unique pressure
distribution. At a crease, the elastic force uses the mean of the complete
nodal gradients `w_i n` over the highest-ranked ties. Each node retains the
magnitude and direction of its own average. Normal damping uses the same
gradients dotted with nodal velocities. Only slip projection and separation
use the normalized resultant direction. Exact cancellation
leaves no force direction and stops contact with status 11. Welded facets
share the maximum of `sqrt(k) * p` within each facet's own scaled distance
tolerance. A closed ridge limits travel even while it
is ineligible for free-edge traction. In `test_warped_fan_cannot_tunnel`,
the incident energy exceeds the finite spring capacity and the solver
halts before crossing. TYPE25 tracks current viscous Coulomb traction without an elastic
stick spring. It does not reproduce the history-dependent stiffness blend
in `i25for3e.F:272–295` or the absolute determinant floor in
`i25dst3e.F:165–169`. Separate interfaces accumulate independently.
Do not place a standalone TYPE11 line on the same physical contact.

Starter `int25/hm_read_inter_type25.F:397–415,523–524` retains the edge flag
for a node group. That selection can still generate main-side self pairs.
Mini rejects this combination, nonmanifold seams, incomplete shell incidence,
mixed families within one skin, active TYPE24 edge flags and solid edge modes.
Separate solid and shell sides retain signed surface contact.

## M10.5a · TYPE25 boundary normals and stiffness history

Two aligned 100 mm steel cubes give a peak axial reaction of 285.43 kN in
mini CPU float64 for both formulations. OpenCourant 20261011 gives about
285.78 kN for TYPE24 and 223.96 kN for TYPE25. The TYPE25 error of 27.4%
exceeds the 10% peak limit. Its native elastic contact energy reaches
10.02472 J compared with 8 J of initial relative kinetic energy. These are
separate observations. The four interior-projection comparisons in
[verification](verification.md) cannot establish sharp-corner parity.

To reproduce, use the guided `two-block` geometry in
`tests/test_m9_native.py` through the guide card, with upper z coordinates
0.0001 and 0.1001 m. Select only the facing quads in node order (9,12,11,10)
and (5,6,7,8). Use the corresponding mode-0 cards from
`tests/test_m105a_native.py`, Stfac 0.1, VisS 0.05 and zero friction.
Give the upper block −2 m/s in z and leave the lower one at rest. Run
250 µs with /DT 0.025, /TFILE 0.2 µs and animations every 2 µs. Sum
upper-node normal forces in mini and recover the native force from the
axial change of block momentum.

**RECORD.** The TYPE25 boundary rule in
`engine/source/interfaces/int25/i25dst3_3.F:193–248` blends and limits
neighbor normals while retaining signed plane penetration. Mini uses the
closest local feature when a foot falls outside the face. It also uses
instantaneous stiffness without the previous penetration and stiffness
correction in `int24/i24for3.F:584–597` and `int25/i25for3.F:283–296`.

A finer output interval isolates the effect. Set /TFILE to 0.05 µs and
/ANIM/DT to 0.2 µs. Let d be the geometric overlap less its first positive
sample (0.609814 µm), where the reported elastic energy U is still zero.
The eight directed springs have nominal combined stiffness K = 7 GN/m.
Between 10% and 95% of peak overlap on loading, the slope of 2U/d versus d
divided by K is 0.707106776. At peak overlap, a fourth-degree fit to the
relative center-of-mass motion over ±5 µs gives 222.824 kN along z.
The ratio to 2U/d is 0.707326. The product gives an axial response
of 0.500155 Kd. Halving /DT reduces the offset to 0.213712 µm and gives
0.501142 Kd. Shifting the upper block by (20, 30) mm moves both remaining
projections inside facets, giving 1.001652 Kd with K = 1.75 GN/m.
The aligned TYPE24 control gives 1.000074 Kp without an offset.

Both measured factors agree with a 45° boundary correction, first in the
projected penetration increment used to update stiffness and then in the
axial projection of the force. Their product is consistent with
$\cos^2(45^\circ)=0.5$. This inference uses global responses.
Individual pair normals were unavailable. The case remains outside the
verified native envelope and fails the peak criterion. The two passes and
their shared stiffness factor are unchanged.

### M10.5a · Unilateral force, friction and free edges

Mini clips the normal resultant to $\max(0,kp-c_nv_n)$ **before** applying
the Coulomb limit. In `test_separating_dashpot_is_unilateral`, a penetration
of $2^{-14}$ m with 1 m/s separation and 1 m/s slip gives zero normal
and friction force. The previous signed dashpot produced −0.2821103 N
and −0.0705276 N per node. Native OpenCourant 20261011 adds damping
without that clip in its default `IVIS2=1` branch. See
`engine/source/interfaces/int24/i24for3.F:637–644,715–742,966–968,2021–2025`
and `int25/i25for3.F:335–344,410–433,717–719,1776–1781`.

The two Starter readers set `MODFR=2` and default `IFQ=10`
(`starter/source/interfaces/int24/hm_read_inter_type24.F:654–660`,
`int25/hm_read_inter_type25.F:703–709`). Native friction increments the
stored tangential force `SECND_FR` before projection and limiting
(`i24for3.F:1999–2034`, `i25for3.F:1755–1785`). Mini uses the current
sliding velocity. The shifted sliding test verifies dissipation at µ = 0.15.
Static friction, reversal, low-slip transitions and native timestep
equivalence remain unverified.

At a free shell edge mini uses a rounded gap measured to the physical
boundary. For the point in `test_free_shell_edge_is_radial_and_continuous`
the two displacements around 0.03125 m give positive outward forces and
zero frictionless net moment. This differs from native sharp-edge
clipping of a bare point outside the footprint. See `int24/i24dst3.F:2289–2304,4333–4356`
and `int25/i25dst3_3.F:377–414,700–794`. These M10.5a results use inactive edge flags. TYPE25 shell free boundaries are covered in M10.5c.

### M10.5a · Solid rims

TYPE24 and TYPE25 use the signed projection from `cad40e3`. A proposed
`_paired_rim()` cone was removed because opposing normals alone can load
disjoint solids and switch off a compressed spring. In the separated hex8
control in `tests/test_m105a_physics.py`, the x and y clearances are
1/128 m and 1/512 m. Force and potential must both remain zero. The
second control moves faces of slope ±1/32 around a frictionless closed
path at 128 N/m. The cone produced about +0.09384 J per loop. Restoring
the signed projection removes that contribution. This control does not
qualify arbitrary edge-to-edge impacts between solids.

### M10.5a · Shell reaction and deletion conventions

For TYPE24, mini measures penetration on the offset surface and intersects
the normal through the secondary node with the physical midsurface. The
intersection weights distribute the reaction and interpolate velocity
and mass. This keeps the frictionless pair moment zero using translational
work alone. If the normal misses the panel, mini retains the offset
penetration and directs the reaction through the nearest boundary of the
projected panel. Outside the shifted footprint it measures radial distance
to the corresponding physical feature. A degenerate force axis still
raises status 8. In `test_shell_offset_vs_interpolated_gap`,
the slope is 1/32 and the physical reaction point has x = z/32 at both
z = 1/32 and 95/1024 m. OpenCourant `engine/source/interfaces/int24/i24for3.F:3452–3466,4469–4490`
shows weighted translational forces. Native equivalence of the corrected
weights and work for moving unequal-thickness junctions remains unverified.

With `Idel=2`, mini recomputes secondary stiffness from surviving shells.
Deleting the thicker shell in the mixed triangle/quad test changes the
mean from 16 to 8 N/m. OpenCourant `engine/source/interfaces/interf/check_surface_state.F:172–195`
updates segment activity and `check_nodal_state.F:79–100` deactivates
disconnected nodes. These paths do not establish a surviving-node
`STFNS` refresh. Native deletion parity remains unverified. Mini rejects
deletion at a shell node also attached to a solid in every stiffness mode.

### M10.5a · P0-2 · Frictionless closed paths

**RECORD.** A normal penalty can do positive work over a closed path when
the gap, neighboring normals or stiffness change. In the Round 3 CPU replay,
a 0.05 × 0.05 m secondary shell, 0.001 m thick, moved against adjoining
0.125 and 0.250 m panels. With friction and damping off, integrate the
trapezoidal force times displacement at **all** participating nodes.
Both endpoints had zero contact potential and the net moment stayed below
2.2e−17 N·m. Refining each leg did not remove the work.

| Prescribed cycle | 128 intervals per leg | 512 intervals per leg |
|---|---:|---:|
| TYPE24, approach, flatten a 30° junction, withdraw, restore | +1.4665434e−4 J | +1.4665990e−4 J (≈ +1.4666e-4 J) |
| TYPE25, approach, slide over the thickness step, withdraw, return | +6.347852e−5 J | +6.347681e−5 J (≈ +6.3477e-5 J) |

At a TYPE25 stiffness boundary, moving 2e−8 m laterally with zero lateral
force changed the sum of $kp^2/2$ from 0.000366031203 to 0.000608031270 J.
The normal-only elastic force follows the convention in OpenCourant
`engine/source/interfaces/int24/i24for3.F:431–446,966–968,3452–3466` and
`int25/i25for3.F:333–343,717–719,3197–3211`. It omits the tangential
term $-kp\nabla_s g$ and the variation of neighboring offset normals.
These measurements are from mini. Native history corrections can differ,
and native work on these paths has not been measured.

`EnergyHistory` accounts for signed normal work $W_n=\sum F_n\cdot\Delta x$
using the mean velocity over each kick on both sides. Subtracting that
work in the discrete balance does not make the force conservative.
Use `test_uniform_frictionless_closed_path` as the flat, uniform-thickness,
constant-stiffness control (absolute net work ≤ 1e−12 J). Avoid interpreting
the instantaneous potential as recoverable energy across changing junctions.

### M10.5a · Input limits

The reader accepts modes 0–5 and `Irem_i2=0/1`. It rejects two native
spellings explicitly. `Istf=1000` maps to mode 0 in
`starter/source/interfaces/interf1/definter.F:233–237,266–270,331–338`.
`Irem_i2=3` requests no tied-pair removal. The native default is 1,
and the two readers encode 3 differently (`hm_read_inter_type24.F:306–320,451`,
`hm_read_inter_type25.F:334–335,382–385`). No supported deck contains
`/INTER/TYPE2`. Neither explicit spelling is silently reinterpreted.
The shipped `QA/INTERF/INT_25/hexa8` and `tetra4` decks require unsupported
Isolid=14 or Itetra4=3, /RBODY, /IMPDISP, Idel=1 and Inacti=5.

### M10.5a · P2-1 · Native energy channels and reconstructed reaction

**RECORD.** In the one-layer hex8 decks of `tests/test_m105a_native.py`,
peak absolute hourglass energy divided by peak internal energy was about
35% for both guided compression meshes and 63% for sliding in OpenCourant.
The corresponding mini float64 ratios were 25.7% (matching), 42.75%
(nonmatching) and 63.6% (sliding). These coarse decks qualify the reported
response comparisons only. The refined Tier 2 hourglass gate still applies.

For guided compression, the final sum of available native KE, IE, HG and
contact channels fell short of initial energy by 13–14% for TYPE24 and
less than 0.065% for TYPE25. OpenCourant 20261011 applies damping with
`ECONTDT` accumulation commented out in
`engine/source/interfaces/int24/i24for3.F:731–754`. The corresponding
`int25/i25for3.F:684–701` loop accumulates damping energy. This difference
limits energy comparisons. Its exact share of the shortfall is unverified.

The centered nine-frame quadratic fit in `collect_reference` leaves four
samples at **each** end of the animation clock at zero before interpolation.
These eight values are padding. They do not measure the endpoint force.

### M10.5a · Coarse impact meshes

The one-layer hex8 impact meshes exceed the 5% ratio of peak absolute
hourglass energy to peak internal energy. With the unilateral clamp, CPU
float64 gave 8.82% and 6.08% for guided matching and nonmatching impact,
and 48.02% and 21.32% for the corresponding sliding cases. Reproduce with
`examples.m105a_contact.two_blocks("hex8", coarse=True)`, toggling
`nonmatching` and `oblique`. The original `folded_strip(element="hex8")`
gave 52.29%. These discretizations fail the hourglass gate.

The verification meshes use three layers for hex8 impact. The folded
strip uses mirrored tet4 cells, which have no hourglass modes. The change
does not qualify the coarse hex8 fold. No material, penalty or hourglass
coefficient was changed. In a nonmatching run the coarse and fine bodies
can have different local displacements. The symmetry test reflects the
entire mesh and loading and compares displacement vectors at common
stations. The difference between the two bodies within one run is reported
separately and is not a mesh-convergence result.

> Tracked residual findings from M3 Independent Audit Round 6 (`gpt-6.3-astra xhigh`, thread `01a29e47-1dea-70a3-a030-13cc172eeee5`) and deferred architectural debt. Nothing here is silently waived: every reproducible failure mode is recorded verbatim with its root cause and planned resolution.

## M10 closed square tube · linear hardening remains BLOCK

The primary n=0.5 case meets the 15% full force–stroke L₂ limit in
CPU float64 at free steps (12.8955%), 80 ns (13.9014%) and 40 ns
(14.0941%). The separate n=1 control reaches **17.4947%** at 80 ns.
Its cumulative error first crosses 15% at 2.61 ms. A total of 86.11%
of the squared force error occurs after 50 mm. Peak error is 0.0056%
and the mean and EA errors are 1.8109%. This control remains open.

At n=0.5 the 80 ns ring height difference at 250 µs fell from
123.565 to 3.711 µm after correcting TYPE1 force and moment weights,
elastic transverse shear and the incoming LAW2 stabilization factors.
The maximum individual difference is still 628.71 µm at node 10.
Shell 1 moments and shear remain sensitive to the trajectory.
The largest identified sensitivity is the native dimensional spin
projection in `engine/source/elements/shell/coquez/czcorp5.F:217–251`.
Substituting it in an SI replay reduces n=1 L₂ to 3.2078%. Changing
only the work length from m to mm changes the n=1 OpenCourant curve
by 16.4798% and mini by 0.0000488%. The normalized production projection
preserves unit invariance. The first-yield difference persists in the
projection replay. A unique cause for every residual remains unproven.
Local field accuracy, mesh convergence, pure edge–edge crossings and
the final 62 ns of native free stepping remain unverified.

Run `.venv\Scripts\python.exe tests/m10_tube_trace.py scratch/control1 --exponent 1`
with the environment in [the tube report](m10_tube.md). The command
writes both histories and exits nonzero on the 15% check. The main
test suite independently enforces 15% on the primary free and matched
80 ns full strokes. The short n=1 regression covers only the first
250 µs. It requests the native stop at 250.12 µs so the 250.08 µs row
is available to center the final impulse. No acceptance threshold was relaxed.

## M10 curved-strip impact · RECORD

The original free recoil at 5 m/s per pin is sensitive to elastic wave
phase near the 0.600 mm gap. The 72-quad strip stays open during recoil,
while 88 and 104 quads close again. Their combined force errors against
104 quads were 38.815% and 18.191%. The dynamic force curve remains
unqualified. Independent projection and force reconstruction reproduced
the observed recoil forces within 2.62 × 10⁻¹³ N.

The §1.8.1 quasi-static test starts from rest and applies a smooth 12 N
cycle. Its CPU float64 combined errors are 4.857% and 2.199% on 20 and
24 quads against 28. See [the impact diagnosis and separate quasi-static
measurements](m10_strip.md) for the mesh and step studies, energy checks
and reproduction commands.

## M3 Verification Baseline

Before freezing M3, the full test suite and native cross-checks passed:

- **Pytest**: `436 passed in 143.63s` (`0` failures, `0` errors, `0` skips) across CPU, CUDA (`RTX 3060 Laptop`), `float32`, and `float64`.
- **Native OpenCourant cross-checks (6/6 within 2% tolerance)**:
  - `LAW36`: IE `0.010%` / mean nominal stress `0.158%`
  - `LAW36_softening`: IE `0.148%` / mean nominal stress `0.268%` (both eroded)
  - `LAW44`: IE `0.025%` / mean nominal stress `0.333%`
  - `PLAS_ZERIL (C4=0)`: IE `0.024%` / mean nominal stress `0.271%`
  - `LAW2 + JOHNSON`: IE `0.036%` / mean nominal stress `0.097%` / initiation `1.775%` (both eroded)
  - `LAW2_cap (ICC=1)`: IE `0.010%` / mean nominal stress `0.359%`
- **R6 Regression Sweeps**: `2,886/2,886` historical parser mutations (0 silent changes), `1,152/1,152` compiled constitutive sweeps (CPU+CUDA, fp32+fp64), `104/104` historical LAW36 hidden crossings (safe status 4), `404/404` coincident-knot probes (safe status 4), `20,000` scaled-product reconstructions exact (`R5-L01` fixed), `1,800/1,800` endpoint probes (`R4-M01` fixed).

The four items below (`R6-H01`, `R6-H02`, `R6-H03`, `R6-M01`) are synthetic adversarial variants outside standard decks and historical regressions. They are documented here instead of pursuing an open-ended single-exemption ratchet. `R2-L01` was resolved in Phase C (`7fcb27f`).

---

## R6-H01 — Positional `.rad` fields still bypass validation on ambiguous rows

- **Severity**: High (synthetic adversarial input)
- **Locations**: `miniexp/io/rad/cards.py:104-120,145-151`, `miniexp/io/rad/materials.py:100-109,181-195`
- **Root cause**: `_fixed_fields` auto-guesses between fixed-width positional parsing and whitespace free-format parsing when ambiguous boundary-crossing tokens appear.

### Variant A: Invalid `ICC` accepted through a later integer-to-float junction

Minimal LAW44 rate card (252/252 invalid ICC rows accepted in R6 sweep across LAW2 and LAW44, omitted first/second rate parameters, ICC 3–9, and nine zero-field widths):

```python
row = (
    f"{5000:20d}"
    + " " * 20
    + f"{3:10d}{0:10d}"
    + "0".ljust(20)
)
```

| Parameter | Positional | Imported |
|---|---:|---:|
| `C` | `5000` | `5000` |
| `P` | Blank | `3` |
| `ICC` | `3` (unsupported) | **`1` (accepted)** |

`LAW2` exhibits the same bypass, importing `eps0_dot=3` and `ICC=1`.

### Variant B: Lone scientific-token exemption (`left_sci`) absorbs a second field

Minimal reproduction (144/144 additional scientific mutations changed values):

```python
row = "5.000000000000000E+3" + "4".ljust(20)
```

Explicit positional parsing returns `[5000.0, 4.0]`; automatic LAW44 import produces `C=5e34, P=1`.

Other verified examples:

| Card | Intended fields | Imported fields |
|---|---|---|
| `LAW2` hardening | `2e8, 1` | `2e81, 0` |
| `PLAS_ZERIL` | `.004, 1` | `4e-31, 0` |
| `/DT` | `.8, 1` | `8e-11, 0` |

The `PLAS_ZERIL` case bypasses forced-filtering rejection; the `/DT` case silently discards unsupported nonzero `Tmin`.

### Planned resolution

Compare complete positional and whitespace interpretations whenever a numeric token crosses a valid field boundary (including partial `i+f` junctions), remove the unconditional `left_sci` exemption when conflicting positional interpretations exist, or require explicit fixed-width vs free-format selection for genuinely ambiguous inputs.

---

## R6-H02 — `LAW36` jumps past verified first crossings on 2-ULP strain intervals

- **Severity**: High (synthetic adversarial multi-rate curve)
- **Locations**: `miniexp/materials/law36_bracket.py:170-192,288-302,317-325`
- **Root cause**: The `near_knots` heuristic restricts exact rate-knot displacement corrections using a `16.0 * (|tail0| + |tail1|)` cutoff, which misses crossings when a strain interval spans only a few float64 ULPs.

### Minimal reproduction

```python
r0 = 980.0
r1 = r0 + 4 * np.spacing(r0)
dt = 1e-6
a, b = r0 * dt, r1 * dt
x = [0.0, a, b, 0.004]

curves = [
    (r0, x, [540e6, 540e6, 940e6, 940e6]),
    (r1, x, [140e6, 140e6, 540e6, 540e6]),
    (1100.0, [0.0, 0.004], [1e8, 1e8]),
    (3000.0, [0.0, 0.004], [1e8, 1e8]),
]
```

Loading: `E=2e11`, `nu=0.3`, `rho=7800`, `Dzz=5000/s`, `rate_mode="plastic"`, `eps_max=0.002`, `float64`.

Independent 75-digit arithmetic gives:
- Left strain knot: `+14.252794 MPa`
- Representable midpoint: `+4.987657 MPa`
- Right strain knot: `-4.277479 MPa`
- Exact second rate knot: `+3.076923 MPa`
- First root: `u ≈ 0.769162636503` (none of the 3 representable coordinates meets tolerance; safe outcome is status `4` preserving the element).

Observed on both CPU and CUDA, linear and logarithmic rate interpolation: **status `0`, `Δep=0.0029`, `active=0`** (incorrect deletion).

A second variant at `r0=981.0`, separation `32` rate ULPs, and parallel ramps `539→939 MPa` and `139→539 MPa` shows the same failure on all 4 runs. Broader R6 sweep: `156` safe status `4`, `364` incorrect status-`0` deletions out of `520` mathematically verified early crossings.

### Planned resolution

Preserve exact rate-product displacements throughout interval merging and endpoint evaluation, remove the `16 * (|tail0| + |tail1|)` cutoff, and evaluate both strain and rate endpoints in exact mathematical order (including rate knots lying just outside a rounded strain interval).

---

## R6-H03 — Rounded `LAW36` interpolation creates false tangencies

- **Severity**: High (synthetic adversarial near-zero residual)
- **Locations**: `miniexp/materials/law36_plas_tab.py:103-109,148-158`, `miniexp/materials/law36_bracket.py:317-325`
- **Root cause**: Rounding in non-dyadic rate-weight division or strain interpolation can flip a tiny positive residual negative before `residual_64`, accepting a false tangency at `Δep = 2**-10`.

Loading for both variants: `E=2**38`, `nu=0`, `Dzz=-3072/s`, `dt=2**-20`, `rate_mode="total"`, `eps_max=0.0015`.

### Variant A: Rate-weight rounding (`4/5`)

```python
x = [0.0, 2**-10, 0.0011, 0.004]
y0 = 99999999.99999994
y1 = 478316480.0

curves = [
    (1024.0, x, [y0, y0, 1e8, 1e8]),
    (3584.0, x, [y1, y1, 1e8, 1e8]),
]
```

- Exact minimum: `+1/83886080 Pa`
- Minimum with rounded weight: `-4.87970e-9 Pa`
- Observed (CPU & CUDA): **status `0`, `Δep=0.0009765625`, `active=1`** (true later root `≈ 0.00171059308`).
- The equality check at `law36_plas_tab.py:151` cannot prove exact division because a rounded quotient multiplied by its denominator can round back to the numerator.

### Variant B: Strain interpolation rounding

```python
v = 116527958.90909089
curves = [
    (2048.0, [0.0, 0.0011, 0.0012, 0.004], [6e8, 7e8, 1e8, 1e8]),
    (4096.0, [0.0, 2**-10, 0.00099, 0.0011, 0.004], [v, v, 1e6, 1e6, 1e6]),
]
```

- Exact minimum: `+1.14793356e-8 Pa`
- Rounded residual: `-7.45058060e-9 Pa`
- Observed (CPU & CUDA): **status `0`, `Δep=2**-10`, `active=1`** (true first root `≈ 0.00183064638`).

### Planned resolution

Propagate interpolation uncertainty bounds through both strain evaluation and rate-weight division, and gate both signs of near-zero residuals (returning status `4` whenever the sign cannot be established reliably).

---

## R6-M01 — Exact logarithmic tangency unnecessarily rejected in `LAW36`

- **Severity**: Medium (conservative false rejection, safe status `4`)
- **Locations**: `miniexp/materials/law36_plas_tab.py:142-146`, `miniexp/materials/law36_bracket.py:325,354-357`
- **Root cause**: `inexact` does not exempt identical curve ordinates (`y1 == y0`), where the logarithmic interpolation weight contributes zero uncertainty.

### Minimal reproduction

Using the same loading as `R6-H03`:

```python
x = [0.0, 2**-10, 0.0011, 0.004]
y = [402653184.0, 402653184.0, 1e8, 1e8]
curves = [(2048.0, x, y), (4096.0, x, y)]
```

- Linear rate interpolation (CPU & CUDA): **status `0`**
- Logarithmic rate interpolation (CPU & CUDA): **status `4`** (unnecessary rejection)

### Planned resolution

Recognize exact equal-ordinate interpolation (`y1 == y0`) and preserve its proven exactness while keeping conservative rejection for genuinely uncertain tangencies.

---

## R2-L01 — Upward `solver.py -> io.vtk` import and `model.py` file size (Resolved in Phase C `7fcb27f`)

- **Status**: Resolved in Phase C (`7fcb27f`)
- **Severity**: Low (architecture & maintainability debt)
- **Original locations**: `miniexp/solver.py:56`, `miniexp/model.py` (`877` lines vs `<= 800`-line target)
- **Resolution**: Split `miniexp/model.py` into the Warp-free `miniexp/model/` package (`core.py`, `entities.py`, `materials.py`, `history.py`), replaced direct `io.vtk` imports in `solver.py` with the injected `OutputSink` protocol, and enforced one-way layering via AST tests in `tests/test_phase_c_infra.py`.

---

## M4-B01 — `float32` transcendental (`pow`/`log`) 1-ULP CPU/CUDA difference near failure threshold

- **Severity**: High (irreversible boundary sensitivity in `float32` only; user-selected precision trade-off)
- **Locations**: `miniexp/materials/law02_johnson_cook.py:90-98`, `miniexp/materials/failure.py:103-108`
- **Root cause**: `wp.set_module_options({"fuse_fp": False})` eliminates FMA contraction differences (0/180,000 disagreements on fixed-exponent cases and 0/60,000 on `H01` orientations). However, IEEE-754 does not require bit-identical `pow`/`log` between CPU `libm` and CUDA `libdevice`, so a 1-ULP difference in `float32` can flip `eps_p >= eps_max` for elements sitting directly on the deletion boundary.
- **Minimal reproduction** (M4 Round 2 Audit `scratch/audit_m4_r2.md`):

```python
mat = JohnsonCookMaterial(1, "steel", 7800., E=2e11, A=2e8, B=1e9, n=.318, eps_max=.003)
m = _solid(mat=mat)
m.add_inivel([3], vz=6848.166015625)
m.output = OutputRequest(t_end=1e-6, dt_max=1e-6)
```

  In `float32`: CPU gives `ep=0.002999999793` (`active=1`, `mass=1300 kg`), CUDA gives `ep=0.003000000026` (`active=0`, `mass=0 kg`). Same class affects `hex8` (357/150,000 randomized boundary cases) and `tet4` (369/150,000).
- **M10 update**: The values above describe the M4 implementation. Johnson–Cook and Zerilli–Armstrong now evaluate the hardening powers for yield and tangent in `float64` before rounding to working precision. Other transcendental operations can still differ near a failure threshold. Use the default `float64` mode when maximum numerical precision is required.

---

## M6-N01 — Shell `Iplas=1` iterative plane stress, `Iplas=0` warning, and remaining unsupported options

- **Severity**: Note (intentional formulation choice & explicit fail-fast boundaries)
- **Locations**: `miniexp/elements/_shell_common.py`, `miniexp/elements/_shell_section.py`, `miniexp/io/rad/properties.py`
- **Description**: `shell4` (`Ishell=1` BT and `Ishell=24` QEPH) and `tri3` (`/SH3N`, `Ish3n=1/2`) enforce $\sigma_{zz} = 0$ via precision-aware, scale-invariant secant iterations reusing the 3D `MaterialLawSpec` kernels, corresponding to Radioss `Iplas=1` (iterative plane stress). The stopping and hardening updates differ from the native LAW2 path, as the M10 tube demonstrates.
  - In `.rad` import, `Iplas=1` is accepted silently, `Iplas=0` emits a `UserWarning` and runs `Iplas=1` (OpenCourant defaults `Iplas=0` to non-iterative radial return `Iplas=2`), and `Iplas=2` raises `ValueError`.
  - **Implemented (M6 + M6.5)**: `Ishell=1` (`0->1`), `Ishell=24` (QEPH, default `Dn=0.015` and effective TYPE1 group `Dm=0.015`), `Ish3n=1/2` (`0->2`), `Ismstr=0/2`, `N=1..9` (`0->5`, with `N=1` membrane-only), and `/FAIL/JOHNSON` `FAILIP=0` (all-IP deletion with per-IP zero-stress latching).
  - **Explicitly rejected (`ValueError`)**: `Iplas=2`, `Ishell=12` (QBAT), `Ish3n=30/31`, `Idrill`, `Ipinch`, `Ithick`, `Ipos`, `Istrain`, `P_Thick_Fail`, `Dm != 0`, `Dn < 0`, `Dn != 0` on non-QEPH shells, degenerate 3-node `/SHELL` (`n3 == n4`), and `FAILIP=1` on multi-IP shells.

---

## M6.5-N01 — QEPH mixed-fiber `fac_m` weighting (Gauss vs OpenCourant arithmetic mean)

- **Severity**: Low / Note (Round 2 Audit P2, intentional weighting choice)
- **Location**: `miniexp/elements/_shell_section.py`
- The direct Python Gauss default weights live fibers by their surviving integration weights. A three-point section with yielding faces and an elastic center has `fac_m = 4/9`. Homogeneous TYPE1 LAW2 uses the arithmetic mean in `engine/source/materials/mat_share/mulawc.F90:2836–2845` and gives `1/3`. The reader selects TYPE1 automatically, and Python callers can specify `type1_integration=True`.
