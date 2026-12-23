# `mini-explicit` 이론 매뉴얼 (Theory Manual)

> 본 문서는 **OpenCourant / OpenRadioss** 기반의 경량 범용 명시적 유한요소 솔버 **`mini-explicit`**의 지배방정식, 수치 정식화, 부호 규약, 가정·한계 및 검증 기준을 상용 CAE 레퍼런스 수준으로 정리한 이론서입니다.

## 규약 및 단위계

- **내부 부호 규약**:
  - 코시 응력(Cauchy stress) $\sigma$는 **인장 양(+) / 압축 음(−)** 입니다.
  - 정수압(hydrostatic pressure)은 $p = -\frac{1}{3}\mathrm{tr}(\sigma)$로 **압축 양(+)** 입니다.
  - **OpenCourant 예외 명시**: `/FAIL/JOHNSON` 손상 모델은 OpenCourant 원문 규약(`fail_johnson.F`)에 따라 $p_{\text{mean}} = +\frac{1}{3}\mathrm{tr}(\sigma)$ (**인장 양(+)**)을 사용합니다. 따라서 표준 연성 금속에서는 $D_3 \le 0$을 사용합니다.
- **단위계 (상용 OpenRadioss / LS-DYNA 방식)**:
  - 일관된 $(M, L, T)$ 단위계(`kg-m-s`, `Mg-mm-s`, `t-mm-s`, `g-mm-ms`, `kg-mm-ms` 등)에서 `in_units == work_units`이면 변환 없이 그대로 계산합니다(부동소수점 환산 오차 0).
  - `in_units != work_units`이면 파싱 단계(`miniexp/io/units.py`)에서 Starter 카드를 $f_M = M_{\text{in}}/M_{\text{work}}$, $f_L = L_{\text{in}}/L_{\text{work}}$, $f_T = T_{\text{in}}/T_{\text{work}}$ 비율로 자동 환산하며, Engine 카드(`/RUN`, `/ANIM/DT`, `/TFILE`, `/DT`)는 OpenRadioss 표준대로 `work_units` 기준으로 유지합니다.
- **정밀도 정책**:
  - `float64`(기본) 및 `float32` 이중 정밀도를 지원하며, **전역 누적기**(`energy_buf`, `ke_buf`, `mom_buf`, 강체벽 반력 충격량)와 **절점 질량**(`mass`, `base_point_mass`)은 `float32` 실행에서도 항상 `float64`를 사용합니다.

---

## 1. 명시적 시간적분 — 중앙차분법 (Central Difference Method)

`mini-explicit`는 상용 명시적 동해석 솔버의 표준인 **중앙차분법(Central Difference Method, staggered half-step)**을 사용합니다. 이는 OpenCourant `engine/source/engine/resol.F`의 **leapfrog 정식화와 수학적으로 완전히 동치**입니다.

### 1.1 반이산 운동방정식과 집중 질량

$$
\mathbf{M}\ddot{\mathbf{u}} = \mathbf{F}_{\text{ext}} - \mathbf{F}_{\text{int}}
$$

집중 질량 행렬 $\mathbf{M}$은 대각 행렬이므로 연립방정식 풀이 없이 절점별 나눗셈으로 가속도를 계산합니다. 요소 삭제 시 부동소수점 차감 소거 오차(무거운 요소 삭제 후 인접 가벼운 요소 질량이 0에 가까워지는 현상)를 원천 차단하기 위해, `status_buf[2] != 0`이 감지되면 `base_point_mass`에서 활성 요소 질량 전체를 재조립(`reassemble_active_mass`)한 뒤 고립 절점(`node_elem_count <= 0`)을 `base_point_mass`로 복원합니다(`clamp_orphaned_mass`).

### 1.2 RESOL 사이클 및 동기 출력 시점

![중앙차분법 RESOL 사이클](figures/time_loop.svg)

| 단계 | 연산 내용 | 디바이스 / 호스트 전송 |
|---|---|---|
| 1 | 절점 힘 $\mathbf{f} \leftarrow \mathbf{0}$, `dt_min_buf` 초기화 | Device 전용 |
| 2 | 집중 외력(및 M9+ 접촉력) 조립 | Device 전용 |
| 3 | 요소 블록별 내력, HG, 체적점성, 안정 $\Delta t$, IE/HG 누적 | Device 전용 |
| 4 | 스칼라 `dt_min_buf[0]` 및 4슬롯 `status_buf` 판독 | **Scalar readback만 수행** |
| 4b | 시각 $t$에서의 에너지 이력·VTK 스냅샷 출력 | 출력 트리거 시만 |
| 5 | $\mathbf{a} = \mathbf{f} / m$ (`float64` 나눗셈) 및 고정 자유도 BC 투영 | Device 전용 |
| 6 | 평면 강체벽(`/RWALL/PLANE`) 자유 부분공간 운동학적 투영 | Device 전용 |
| 7 | 반스텝 적분 및 외력 일($W_{\text{ext}}$) 누적 | Device 전용 |

가변 시간 간격 $\Delta t_{\text{old}} = t^n - t^{n-1}$, $\Delta t = t^{n+1} - t^n$에 대한 갱신식은 다음과 같습니다.

$$
\mathbf{v}^{n+1/2} = \mathbf{v}^{n-1/2} + \frac{\Delta t_{\text{old}} + \Delta t}{2}\,\mathbf{a}^n, \qquad
\mathbf{x}^{n+1} = \mathbf{x}^n + \Delta t\,\mathbf{v}^{n+1/2}
$$

루프가 $t_{\text{end}}$에 도달(또는 `max_cycles` 종료)하면 좌표·속도를 다시 전진시키지 않은 채 최종 내력 동기화 패스를 1회 수행해 응력·소성변형률·IE/HG가 정확히 `final_time`과 일치하도록 보장합니다.

> **에너지 비율 해석 주의 ($O(\Delta t)$ 시점 차이)**: Step 4b 및 최종 동기화 시점에 저장된 속도는 스태거드 반스텝 시각 $t - \Delta t_{\text{old}}/2$에 위치하며, 외력 일은 $\Delta W_{\text{ext}} = \mathbf{f}_{\text{ext}} \cdot (\Delta t\,\mathbf{v}^{n+1/2})$로 적분됩니다. 따라서 지속 외력이 작용하는 단일 스텝 에너지 비율에는 $O(\Delta t)$ 수준의 정상적인 시점 차이가 나타날 수 있습니다.

### 1.3 에너지 보존 지표 및 종료 상태 코드

- **순수 역학적 에너지 보존비**: `energy_ratio = (KE + IE + HG - W_ext) / E_0`
- **강체벽 일 반영 균형비**: `energy_balance_ratio = (KE + IE + HG - W_ext - W_rwall_n - W_rwall_f) / E_0`
- **종료 상태 코드 (`status_buf[0]`)**: `0` 정상 완료, `1` 요소 반전/파손, `2` 시간 간격 붕괴(`dt <= 0` 또는 `dt_min_abort` 미만), `3` `max_cycles` 도달, `4` 구성방정식 비수렴(`STATUS_MATERIAL_NONCONVERGENCE`).

---

## 2. 8절점 육면체 요소 (`hex8`) 정식화

참조: OpenCourant `basis8.F`, `sforc3.F`, `sderi3.F`, `sdefo3.F`, `srota3.F`, `shvis3.F`, `s_hg5.F`, `sdlen3.F`, `schkjab3.F`.

![hex8 절점 번호](figures/hex8_numbering.svg)

### 2.1 요소 중심 상대좌표와 평균 변형률 구배 $B_a$

`float32`에서 원점으로부터 멀리 떨어진 모델의 자릿수 소실을 막기 위해 요소 중심 $\bar{\mathbf{x}} = \frac{1}{8}\sum_{a=0}^7 \mathbf{x}_a$을 뺀 상대좌표 $\mathbf{y}_a = \mathbf{x}_a - \bar{\mathbf{x}}$를 사용합니다.

체적 평균 변형률 구배는 $2\times 2\times 2$ Gauss 적분점에서 야코비안 열벡터 외적으로 구한 여인수 행렬 $\mathrm{cof}(\mathbf{J}) = [\mathbf{c}_1\times\mathbf{c}_2,\;\mathbf{c}_2\times\mathbf{c}_0,\;\mathbf{c}_0\times\mathbf{c}_1]$을 통해 역행렬 계산 없이 정확하게 계산합니다.

$$
\mathbf{B}_a = \frac{1}{V}\int_{\Omega_e} \nabla N_a\, dV, \qquad V = \sum_{g=1}^{8} \det(\mathbf{J}_g)
$$

이 방식은 임의의 왜곡된 육면체 요소에서도 상수 변형률 패치 테스트(Patch Test)를 기계 정밀도 수준으로 만족시키며, 동시에 8개 모든 Gauss점에서 $\det(\mathbf{J}_g) > 0$ 유한성 검사를 수행해 국부 반전을 포착합니다.

### 2.2 변형률 속도 및 Hughes-Winget Jaumann 객관적 회전

속도 구배 텐서 $\mathbf{L} = \sum_a \mathbf{v}_a \otimes \mathbf{B}_a$를 대칭 변형률 속도 $\mathbf{D} = \frac{1}{2}(\mathbf{L} + \mathbf{L}^T)$와 스핀 텐서 $\mathbf{W} = \frac{1}{2}(\mathbf{L} - \mathbf{L}^T)$로 분해합니다.

강체 회전 객관성(objectivity)을 보장하기 위해 중간 형상 $\mathbf{x}_{\text{mid}} = \mathbf{x} - \frac{1}{2}\Delta t_{\text{old}}\mathbf{v}$에서 스핀을 계산하고, **Hughes-Winget 증분 회전 행렬**을 적용합니다.

$$
\mathbf{Q} = \left(\mathbf{I} - \frac{\Delta t_{\text{old}}}{2}\mathbf{W}\right)^{-1}\left(\mathbf{I} + \frac{\Delta t_{\text{old}}}{2}\mathbf{W}\right), \qquad
\boldsymbol{\sigma}^{\text{rot}} = \mathbf{Q}\boldsymbol{\sigma}\mathbf{Q}^T
$$

### 2.3 체적점성(Bulk Viscosity) 및 Flanagan-Belytschko Hourglass

충격파 진동 억제를 위한 선형+이차 체적점성은 압축 구간($\mathrm{tr}(\mathbf{D}) < 0$)에서만 활성화됩니다.

$$
q = \rho\,h_{\text{bv}}\left(q_2\,c_{\text{dil}}\,|\mathrm{tr}(\mathbf{D})| + q_1\,h_{\text{bv}}\,(\mathrm{tr}(\mathbf{D}))^2\right), \qquad
h_{\text{bv}} = \frac{1}{\sqrt{2\sum_{a=0}^{7} \|\mathbf{B}_a\|^2}}
$$

1점 감차적분 고유의 무에너지 변형 모드는 **Flanagan-Belytschko 결합(점성 + 공회전 강성) hourglass 제어**로 억제합니다.
- Radioss `Isolid=1` → 점성형 FB hourglass (`hg_stiff = 0`)
- Radioss `Isolid=24` → **결합 FB 점성+강성 근사** (`hg_stiff = 0.15`, 진성 Radioss HEPH 정식화가 아님을 명시)
- `Isolid=14`(HA8 8점 완전적분)는 현재 미지원이며 리더에서 `ValueError`로 명시 거부합니다.

---

## 3. 안정 시간 증분 (Courant Stability Condition)

### 3.1 팽창 음속 기반 Courant 한계

$$
c_{\text{dil}} = \sqrt{\frac{K + \frac{4}{3}G}{\rho}}, \qquad
\Delta t_c = \mathrm{CFL} \cdot \frac{L_c}{c_{\text{dil}}}
$$

### 3.2 감쇠 Hourglass 결합 안정 한계

점성 감쇠와 강성이 결합된 중앙차분법 안정 조건을 반영해 요소별 최종 안정 시간 간격은 $\Delta t_e = \min(\Delta t_c, \Delta t_{\text{hg}})$로 결정합니다.

$$
\Delta t_{\text{hg}} = \mathrm{CFL} \cdot \frac{2}{\sqrt{\omega_{\text{hg}}^2 + \left(\frac{c_{\text{hg}}}{2m}\right)^2} + \frac{c_{\text{hg}}}{2m}}
$$

- 현재 질량 스케일링(`/DT`의 `Tmin != 0`)은 범위 밖으로 명시 거부합니다.

---

## 4. 구성 방정식 및 안전 유계 J2 반경 복귀 사상

![J2 반경 복귀 사상](figures/return_mapping.svg)

공유 반경 복귀 엔진(`miniexp/materials/return_mapping.py`)은 탄성 시험 응력 $\boldsymbol{\sigma}^{\text{tr}} = \boldsymbol{\sigma}^{\text{rot}} + \lambda\,\mathrm{tr}(\mathbf{D})\Delta t\,\mathbf{I} + 2G\,\mathbf{D}\Delta t$로부터 등가 응력 $\sigma_{\text{eq}} = \sqrt{\frac{3}{2}\mathbf{s}^{\text{tr}}:\mathbf{s}^{\text{tr}}}$를 구한 뒤 다음 스칼라 방정식을 풀이합니다.

$$
f(\Delta\varepsilon_p) = \sigma_{\text{eq}} - 3G\,\Delta\varepsilon_p - \sigma_y(\varepsilon_p + \Delta\varepsilon_p,\,\dot{\varepsilon}) = 0
$$

연화(softening)·포화·비단조 테이블에서도 근이 브래킷 밖으로 벗어나지 않도록 **무조건 상한** $\Delta\varepsilon_{p,\text{hi}} = \frac{\sigma_{\text{eq}}}{3G}$를 사용하는 **안전 유계 Newton-Raphson + 이분법**을 적용합니다.

| 모델 | Radioss 키워드 | 항복 응력 $\sigma_y(\varepsilon_p, \dot{\varepsilon})$ | OpenCourant 참조 |
|---|---|---|---|
| **LAW1** | `/MAT/LAW1` | 등방성 선형 탄성 ($K, G$) | `mat001/m1law.F` |
| **LAW2** | `/MAT/LAW2`, `PLAS_JOHNS` | $(A + B\varepsilon_p^n)\bigl(1 + C\ln\max(1, \dot{\varepsilon}/\dot{\varepsilon}_0)\bigr)$, `ICC=1/2` 상한 | `mat002/m2law.F` |
| **PLAS_ZERIL** | `/MAT/PLAS_ZERIL` | $C_0 + C_1\exp\bigl[(-C_3 + C_4\ln\frac{\max(\dot{\varepsilon},10^{-15})}{\dot{\varepsilon}_0})T_r\bigr] + C_5\varepsilon_p^n$ | `mat002/m2law.F` |
| **LAW36** | `/MAT/LAW36`, `PLAS_TAB` | 변형률-속도 테이블 구간선형 보간 (`.rad` 단일 커브, API 다중 커브 선형/로그 보간) | `mat036/sigeps36.F` |
| **LAW44** | `/MAT/LAW44`, `COWPER` | $(A + B\varepsilon_p^n)\bigl(1 + (\dot{\varepsilon}/C)^{1/P}\bigr)$, `ICC=1/2` 상한 | `mat044/sigeps44.F` |

> **상태 변수(`n_state = 3`)**: `state[:, 0] = eps_p`, `state[:, 1] = eps_p_dot`, `state[:, 2] = mat_rate` (`total`, `plastic`, `deviatoric`).

---

## 5. 조합 가능 파손 기준 및 요소 삭제 (`failure.py`)

파손 기준은 구성 방정식과 분리된 `FailureLawSpec`으로 조합되며, 커널 컴파일 시 클로저로 특화됩니다.

- **`PlasticStrainFailure`**: $\varepsilon_p \ge \varepsilon_{p,\max}$ (및 `LAW36` 정적 커브 영점 교차 자동 유도).
- **`/FAIL/JOHNSON` (`D1..D4`, 등온 `D5=0`)**:

$$
\varepsilon_f = \max\!\left(\varepsilon_{f,\min},\;\Bigl[D_1 + D_2\exp\!\Bigl(D_3\frac{p_{\text{mean}}}{\sigma_{\text{vm}}}\Bigr)\Bigr]\Bigl[1 + D_4\ln\max\!\Bigl(1, \frac{\dot{\varepsilon}}{\dot{\varepsilon}_0}\Bigr)\Bigr]\right), \qquad D \leftarrow D + \frac{\Delta\varepsilon_p}{\varepsilon_f}
$$

  여기서 $p_{\text{mean}} = +\frac{1}{3}\mathrm{tr}(\sigma)$(**인장 양(+)**, OpenCourant `fail_johnson.F` 규약)입니다.

- **삭제 안전성**: $\Delta t_{\text{old}} > 0$에서 파손 조건이 충족되면 `active[e] = 0`, `stress[e] = 0`, `hg_state[e, :] = 0`, `status_buf[2] = 1`을 설정하고 반전/내력/dt 갱신 전에 반환합니다. 호스트 검사 시 `reassemble_active_mass` + `clamp_orphaned_mass`로 정확한 `float64` 활성 절점 질량을 복원합니다.

---

## 6. 평면 강체벽 (`/RWALL/PLANE`)

참조: OpenCourant `rgwall.F`, `rgwalc.F`. 가능 영역 $(\mathbf{x}_{\text{new}} - \mathbf{p}_0)\cdot\mathbf{n} \ge 0$을 자유 자유도 부분공간($\mathbf{n}_{\text{free}}$) 위로 투영하여 고정 BC와 충돌하지 않도록 처리합니다.

- 법선 속도 보정량: $\Delta\mathbf{v}_n = \alpha\,\mathbf{n}_{\text{free}}$, $\alpha = \frac{-d}{\Delta t\,\|\mathbf{n}_{\text{free}}\|^2}$
- 쿨롱 마찰(stick-slip): $\|\Delta\mathbf{v}_t\| \le \mu\,\alpha$
- 일·충격량 분리(`float64`): 중간 속도 $\mathbf{v}_{\text{mid}} = \frac{1}{2}(\mathbf{v}_{\text{start}} + \mathbf{v}_{\text{new}})$를 이용해 `energy_buf[3]`(수직 일), `energy_buf[4]`(마찰 소산) 및 물리 반력 충격량 $\mathbf{J}_n = \sum m\alpha\mathbf{n}$, $\mathbf{J}_t = \sum m\Delta\mathbf{v}_t$를 각각 기록합니다.
- **알려진 한계**: 비직교 다중 강체벽이 동일 슬레이브 절점을 공유하면 순차 Gauss-Seidel 투영 순서에 의존하며, `Solver.__init__`에서 `UserWarning`을 발생시킵니다.

---

## 7. 기준 검증 요약 (M0–M3, `float64`)

| 검증 케이스 | 비교 기준 | 결과 |
|---|---|---|
| Taylor bar (1,296 O-grid, `.rad` 무수정) | 네이티브 OpenCourant `Isolid=24` | `dL 0.99%`, `dR 0.60%`, `bal_ratio=1.00009` |
| `LAW36` / `LAW36_softening` | 네이티브 OpenCourant | IE `0.010%` / `0.148%`, 응력 `0.158%` / `0.268%` (양쪽 삭제 일치) |
| `LAW44` / `PLAS_ZERIL (C4=0)` | 네이티브 OpenCourant | IE `0.025%` / `0.024%`, 응력 `0.333%` / `0.271%` |
| `LAW2 + JOHNSON` / `LAW2_cap` | 네이티브 OpenCourant | IE `0.036%` / `0.010%`, 응력 `0.097%` / `0.359%` (파손 개시 `1.775%`) |
| 상용 단위계 물리 불변성 (5조합) | `kg-m-s` / `Mg-mm-s` / `g-mm-ms` / 교차 환산 | 변위·응력·손상·에너지 상대오차 `< 1e-11` |
