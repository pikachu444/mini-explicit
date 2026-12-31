# `mini-explicit` 이론 매뉴얼 (Theory Manual)

> 본 문서는 **OpenCourant / OpenRadioss** (AGPL-3.0)의 명시적 유한요소 알고리즘을 재작성한 경량 범용 솔버 **`mini-explicit`**의 지배방정식, 수치 유도, 안정성 증명, 부호 규약, 가정·한계 및 검증 기준을 정리한 기술 이론서입니다.

## 부호 규약 및 기호 요약

- **코시 응력(Cauchy stress) $\boldsymbol{\sigma}$**: **인장 양(+) / 압축 음(−)**.
- **정수압(hydrostatic pressure)**: $p = -\frac{1}{3}\mathrm{tr}(\boldsymbol{\sigma})$ (**압축 양(+)**).
- **OpenCourant 예외 규약**: `/FAIL/JOHNSON` 손상 모델(`fail_johnson.F`)은 $p_{\text{mean}} = +\frac{1}{3}\mathrm{tr}(\boldsymbol{\sigma})$ (**인장 양(+)**)을 사용하므로, 일반 연성 금속에서는 $D_3 \le 0$을 입력합니다.
- **텐서 표기**: $\mathbf{A} : \mathbf{B} = \sum_{i,j} A_{ij} B_{ij}$, $\mathrm{dev}(\mathbf{A}) = \mathbf{A} - \frac{1}{3}\mathrm{tr}(\mathbf{A})\mathbf{I}$, $\|\mathbf{v}\| = \sqrt{\mathbf{v}\cdot\mathbf{v}}$.

| 기호 | 물리량 | 차원 |
|---|---|---|
| $\rho$ | 질량 밀도 (`float64` 기준 질량 조립) | $M L^{-3}$ |
| $E, \nu, K, G, \lambda$ | 영률, 포아송비, 체적탄성률, 전단탄성률, Lamé 제1상수 | $M L^{-1} T^{-2}$ (단, $\nu$ 무차원) |
| $c_{\text{dil}}$ | 팽창 파속 $\sqrt{(K + 4G/3)/\rho}$ | $L T^{-1}$ |
| $\mathbf{L}, \mathbf{D}, \mathbf{W}$ | 속도 구배, 대칭 변형률 속도, 스핀 텐서 | $T^{-1}$ |
| $\varepsilon_p, \Delta\varepsilon_p, \dot{\varepsilon}_p$ | 누적 등가 소성변형률, 증분, 속도 | $-, -, T^{-1}$ |
| $q_{\text{bv}}, q_1, q_2$ | 체적점성 응력, 이차(`qa`), 선형(`qb`) 계수 | $M L^{-1} T^{-2}, -, -$ |

---

## 1. 연속체 역학 지배방정식과 공간 이산화

### 1.1 강형식(Strong Form) 및 가상일 원리(Weak Form)

현재 형상 $\Omega \subset \mathbb{R}^3$에서 선운동량 보존식은 다음과 같습니다(체적력 $\mathbf{b}$, 경계 표면력 $\bar{\mathbf{t}}$ on $\Gamma_t$, 변위 경계 $\mathbf{u} = \bar{\mathbf{u}}$ on $\Gamma_u$).

$$
\nabla \cdot \boldsymbol{\sigma} + \rho \mathbf{b} = \rho \ddot{\mathbf{u}} \quad \text{in } \Omega, \qquad
\boldsymbol{\sigma}\mathbf{n} = \bar{\mathbf{t}} \quad \text{on } \Gamma_t
$$

허용 가상변위 $\delta\mathbf{u}$ ($\delta\mathbf{u} = \mathbf{0}$ on $\Gamma_u$)를 곱하고 부분적분을 적용하면 가상일 원리를 얻습니다.

$$
\int_{\Omega} \rho\,\delta\mathbf{u}\cdot\ddot{\mathbf{u}}\,dV
+ \int_{\Omega} \delta\mathbf{D} : \boldsymbol{\sigma}\,dV
= \int_{\Omega} \delta\mathbf{u}\cdot\rho\mathbf{b}\,dV
+ \int_{\Gamma_t} \delta\mathbf{u}\cdot\bar{\mathbf{t}}\,dS
$$

### 1.2 반이산 운동방정식과 집중 질량(Lumped Mass)

유한요소 형상함수 $\mathbf{u}^h(\mathbf{x}, t) = \sum_a N_a(\mathbf{x})\mathbf{u}_a(t)$를 대입하면 반이산 운동방정식을 얻습니다.

$$
\mathbf{M}\ddot{\mathbf{u}} = \mathbf{F}_{\text{ext}} - \mathbf{F}_{\text{int}}, \qquad
\mathbf{F}_{\text{int}, a} = \int_{\Omega_e} \boldsymbol{\sigma}\,\nabla N_a\,dV
$$

명시적 해법의 효율을 위해 `mini-explicit`는 대각 **집중 질량 행렬(row-sum lumped mass)**을 사용합니다. `hex8` 요소의 각 절점 질량 기여는 다음과 같습니다.

$$
m_{e, a} = \frac{1}{8}\,\rho\,V_0
$$

- **정밀도 불변식**: `mass`와 `base_point_mass`는 `float32` 해석 중에도 **항상 `float64`**로 유지합니다.
- **요소 삭제 시 질량 보존**: 무거운 요소가 삭제될 때 부동소수점 뺄셈 소거 오차로 인접한 가벼운 요소의 절점 질량이 훼손되지 않도록, `status_buf[2] != 0`이 감지되면 `base_point_mass`에서 모든 활성 요소(`active[e] == 1`)의 질량을 다시 더합니다(`reassemble_active_mass`). 활성 요소가 0개인 고립 절점(`node_elem_count <= 0`)은 `base_point_mass`로 복원합니다(`clamp_orphaned_mass`).

---

## 2. 명시적 시간적분 — 중앙차분법 (Central Difference Method)

`mini-explicit`는 상용 명시적 동해석 솔버의 표준인 **중앙차분법(Central Difference Method, staggered half-step)**을 사용합니다. 이는 OpenCourant `engine/source/engine/resol.F`의 **leapfrog 정식화와 수학적으로 동치**입니다.

### 2.1 가변 $\Delta t$ 스태거드 정식화와 정확도

시간 구간 $\Delta t_{\text{old}} = t^n - t^{n-1}$, $\Delta t = t^{n+1} - t^n$에 대해 속도를 반스텝 $t^{n-1/2} = t^n - \Delta t_{\text{old}}/2$, $t^{n+1/2} = t^n + \Delta t/2$에 배치하면 다음 2차 정확도($O(\Delta t^2)$) 갱신식을 얻습니다.

$$
\mathbf{a}^n = \mathbf{M}^{-1}\bigl(\mathbf{F}_{\text{ext}}^n - \mathbf{F}_{\text{int}}^n\bigr), \qquad
\mathbf{v}^{n+1/2} = \mathbf{v}^{n-1/2} + \frac{\Delta t_{\text{old}} + \Delta t}{2}\,\mathbf{a}^n, \qquad
\mathbf{x}^{n+1} = \mathbf{x}^n + \Delta t\,\mathbf{v}^{n+1/2}
$$

- **첫 스텝($n=0$)**: $\Delta t_{\text{old}} = 0$이므로 $\mathbf{v}^{1/2} = \mathbf{v}^0 + \frac{1}{2}\Delta t\,\mathbf{a}^0$로 자연스럽게 시동됩니다.
- **일정 $\Delta t$ 대수적 동치성**: 속도 항을 소거하면 표준 중앙차분 공식 $\frac{\mathbf{u}^{n+1} - 2\mathbf{u}^n + \mathbf{u}^{n-1}}{\Delta t^2} = \mathbf{a}^n$과 완전히 일치합니다.

### 2.2 조건부 안정성 (비감쇠 · 감쇠)

단자유도 시험방정식 $\ddot{u} + 2\zeta\omega\dot{u} + \omega^2 u = 0$ ($\omega = \sqrt{k/m}$, $2\zeta\omega = c/m$)에 중앙차분법을 대입하면 특성방정식의 근 $|\lambda| \le 1$ 조건에서 **비감쇠 안정 한계**와 **감쇠 안정 한계**가 유도됩니다.

- **비감쇠($\zeta = 0$)**: $\Delta t \le \frac{2}{\omega_{\max}}$
- **감쇠($\zeta > 0$)**:

$$
\Delta t \le \frac{2}{\omega}\bigl(\sqrt{1 + \zeta^2} - \zeta\bigr)
= \frac{2}{\sqrt{\omega^2 + \left(\frac{c}{2m}\right)^2} + \frac{c}{2m}}
$$

우변의 유리화 형태는 $\zeta \to 0$ 및 $\zeta \gg 1$ 양쪽 극한에서 수치적 소거 오차 없이 안정적으로 계산되며, `miniexp/elements/hex8.py`의 hourglass 안정 시간 간격 계산에 그대로 사용됩니다.

### 2.3 RESOL 사이클 및 동기 출력 시점

![중앙차분법 RESOL 사이클](figures/time_loop.svg)

| 단계 | 연산 내용 | 디바이스 / 호스트 전송 |
|---|---|---|
| 1 | 절점 힘 $\mathbf{f} \leftarrow \mathbf{0}$, `dt_min_buf` 초기화 | Device 전용 |
| 2 | 집중 외력 조립 | Device 전용 |
| 3 | 요소 블록별 내력, 체적점성, HG, 안정 $\Delta t$, IE/HG 누적 | Device 전용 |
| 3a/b | 접촉면 활성 상태와 BVH 갱신, 접촉력·절점 강성 조립, 안정 시간 증분 제한 | Device 전용 |
| 4 | 4슬롯 `status_buf` 확인, 삭제 시 질량과 접촉 재계산 후 `dt_min_buf[0]` 판독 | **Scalar readback만 수행** |
| 4b | 시각 $t$에서의 에너지 이력·VTK 스냅샷 출력 | 출력 트리거 시만 |
| 5 | $\mathbf{a} = \mathbf{f}/m$ (`float64` 나눗셈) 및 고정 자유도 BC 투영 | Device 전용 |
| 6 | 평면 강체벽(`/RWALL/PLANE`) 자유 부분공간 운동학적 투영 | Device 전용 |
| 7 | 반스텝 적분 및 외력 일과 접촉 일 누적 | Device 전용 |

> **에너지 비율 해석 주의 ($O(\Delta t)$ 시점 차이)**: Step 4b 및 최종 동기화 패스 시점에 저장된 속도 $\mathbf{v}$는 스태거드 반스텝 시각 $t - \Delta t_{\text{old}}/2$에 위치하는 반면, 외력 일은 $\Delta W_{\text{ext}} = \mathbf{f}_{\text{ext}} \cdot (\Delta t\,\mathbf{v}^{n+1/2})$로 적분됩니다. 따라서 지속 외력이 작용하는 단일 스텝의 에너지 비율에는 정상적인 $O(\Delta t)$ 시점 차이가 존재합니다.

- **순수 역학적 에너지 보존비**: `energy_ratio = (KE + IE + HG - W_ext) / E_0`
- **강체벽과 접촉 일을 반영한 균형비** — `energy_balance_ratio = (KE + IE + HG - W_ext - W_rwall_n - W_rwall_f - W_contact_n - W_contact_f) / E_0`
- **상태 코드 (`status_buf[4]`)**: `[status_code, min_inverted_eid, deleted_flag, min_nonconverged_eid]`
  - `0` (`STATUS_OK`): 정상 완료
  - `1` (`STATUS_INVERSION`): 요소 반전/파손
  - `2` (`STATUS_DT_COLLAPSE`): $\Delta t \le 0$ 또는 `dt_min_abort` 미만 붕괴
  - `3` (`STATUS_MAX_CYCLES`): `max_cycles` 조기 종료
  - `4` (`STATUS_MATERIAL_NONCONVERGENCE`): 구성방정식 반경 복귀 비수렴
  - `5` (`STATUS_CONTACT_OVERFLOW`) — 증분 마찰 이력 4개 초과
  - `6` (`STATUS_ORPHAN_CONTACT`) — 유지한 접촉면의 자유 절점이 질량을 잃어 반력을 전달할 수 없음

---

## 3. 8절점 육면체 요소 (`hex8`) 정식화

참조: OpenCourant `basis8.F`, `smass3b.F`, `sforc3.F`, `sderi3.F`, `sdefo3.F`, `srota3.F`, `shvis3.F`, `s_hg5.F`, `sdlen3.F`, `schkjab3.F`.

![hex8 절점 번호](figures/hex8_numbering.svg)

### 3.1 삼선형 형상함수와 요소 중심 상대좌표

자연좌표 $(\xi, \eta, \zeta) \in [-1, 1]^3$에서 절점 부호 $(\xi_a, \eta_a, \zeta_a) \in \{\pm 1\}^3$에 대해:

$$
N_a(\xi, \eta, \zeta) = \frac{1}{8}(1 + \xi_a \xi)(1 + \eta_a \eta)(1 + \zeta_a \zeta)
$$

원점으로부터 멀리 떨어진 격자에서 `float32` 자릿수 소실을 방지하기 위해 요소 중심 $\bar{\mathbf{x}} = \frac{1}{8}\sum_{a=0}^{7} \mathbf{x}_a$을 뺀 상대좌표 $\mathbf{y}_a = \mathbf{x}_a - \bar{\mathbf{x}}$로 모든 야코비안을 계산합니다. 초기 기준 체적 $V_0$는 정밀도 손실 방지를 위해 **항상 `float64`**로 삼선형 적분의 정확해(`hex8.py:245-252`)를 구합니다.

### 3.2 $2\times 2\times 2$ Gauss 평균 변형률 구배 $\mathbf{B}_a$ 및 패치 테스트

각 Gauss점($\xi,\eta,\zeta = \pm 1/\sqrt{3}$)에서 야코비안 $\mathbf{J} = [\mathbf{c}_0, \mathbf{c}_1, \mathbf{c}_2] = \sum_a \mathbf{y}_a \otimes \nabla_{\boldsymbol{\xi}} N_a$의 여인수 행렬을 열벡터 외적으로 구합니다(역행렬 연산 제거).

$$
\mathrm{cof}(\mathbf{J}) = [\mathbf{c}_1 \times \mathbf{c}_2,\; \mathbf{c}_2 \times \mathbf{c}_0,\; \mathbf{c}_0 \times \mathbf{c}_1], \qquad
\det(\mathbf{J}) = \mathbf{c}_0 \cdot (\mathbf{c}_1 \times \mathbf{c}_2)
$$

체적 평균 변형률 구배는 다음과 같습니다.

$$
V = \sum_{g=1}^{8} \det(\mathbf{J}_g), \qquad
\mathbf{B}_a = \frac{1}{V} \sum_{g=1}^{8} \mathrm{cof}(\mathbf{J}_g)\,\nabla_{\boldsymbol{\xi}} N_a(\boldsymbol{\xi}_g)
$$

- **강체 및 상수 변형률 패치 테스트 항등식**: $\sum_a \mathbf{B}_a = \mathbf{0}$, $\sum_a \mathbf{x}_a \otimes \mathbf{B}_a = \mathbf{I}$가 임의의 왜곡된 육면체에서도 성립합니다.
- **국부 반전 검사**: 8개 모든 Gauss점에서 $\det(\mathbf{J}_g) > 0$ 및 유한성을 검사해 오목/모서리 반전 요소를 즉시 차단합니다.

### 3.3 중간 형상 Hughes-Winget Jaumann 객관적 회전

속도 구배 $\mathbf{L} = \sum_a \mathbf{v}_a \otimes \mathbf{B}_a$는 중간 형상 $\mathbf{x}_{\text{mid}} = \mathbf{x} - \frac{1}{2}\Delta t_{\text{old}}\mathbf{v}$에서 평가합니다. 대칭부 $\mathbf{D} = \frac{1}{2}(\mathbf{L}+\mathbf{L}^T)$와 반대칭 스핀 $\mathbf{W} = \frac{1}{2}(\mathbf{L}-\mathbf{L}^T)$를 분리한 뒤 Cayley 변환을 적용합니다.

$$
\mathbf{Q} = \left(\mathbf{I} - \frac{\Delta t_{\text{old}}}{2}\mathbf{W}\right)^{-1}\left(\mathbf{I} + \frac{\Delta t_{\text{old}}}{2}\mathbf{W}\right), \qquad
\boldsymbol{\sigma}^{\text{rot}} = \mathbf{Q}\boldsymbol{\sigma}\mathbf{Q}^T
$$

- **직교성 증명**: $\mathbf{W}^T = -\mathbf{W}$이므로 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$, $\det(\mathbf{Q}) = +1$이 모든 유한 각속도에서 정확히 성립합니다. 응력을 먼저 회전시킨 뒤 구성방정식의 응력 증분을 더하고 대칭화합니다.

### 3.4 체적점성 (Bulk Viscosity)

충격파 전면의 비물리적 진동을 억제하기 위해 압축 구간($\mathrm{tr}(\mathbf{D}) < 0$)에서만 활성화됩니다.

$$
q_{\text{bv}} = \rho_{\text{cur}}\,h_{\text{bv}}\Bigl(q_1\,h_{\text{bv}}\,(\mathrm{tr}\mathbf{D})^2 - q_2\,c_{\text{dil}}\,\mathrm{tr}\mathbf{D}\Bigr), \qquad
h_{\text{bv}} = \frac{1}{\sqrt{2\sum_{a=0}^{7}\|\mathbf{B}_a\|^2}}, \qquad
\boldsymbol{\sigma}_{\text{eff}} = \boldsymbol{\sigma} - q_{\text{bv}}\mathbf{I}
$$

> **계수 명명 주의**: Radioss 카드의 `qa`가 **이차 계수 `q1_quad`** (기본 `1.5`), `qb`가 **선형 계수 `q2_lin`** (기본 `0.06`)에 매핑됩니다. (LS-DYNA의 `Q1`/`Q2` 순서와 반대이므로 주의)

내부 절점력 및 내부에너지 증분:

$$
\mathbf{f}_a = -V\,\boldsymbol{\sigma}_{\text{eff}}\mathbf{B}_a, \qquad
\Delta E_{\text{int}} = V\,\Delta w_{\text{mat}} - V\,q_{\text{bv}}\,\mathrm{tr}(\mathbf{D})\,\Delta t_{\text{old}}
$$

### 3.5 Flanagan-Belytschko 결합 Hourglass 제어

![hex8 Hourglass 모드 및 직교화](figures/hourglass_modes.svg)

1점 감차적분에서는 4개의 무에너지(hourglass) 모드가 존재합니다. 선형 변형장에 반응하지 않도록 직교화된 hourglass 형상 벡터 $\gamma_{\alpha a}$를 매 스텝 계산합니다.

$$
\gamma_{\alpha a} = h_{\alpha a} - \Bigl(\sum_{b=0}^{7} h_{\alpha b}\,\mathbf{x}_b\Bigr)\cdot\mathbf{B}_a, \qquad
\dot{\mathbf{q}}_\alpha = \sum_{a=0}^{7} \gamma_{\alpha a}\,\mathbf{v}_a
$$

현재 형상 특성 길이 $h_{\text{char}} = V^{1/3}$에 대해 점성 계수와 강성률은 다음과 같습니다(`hex8.py:454-518`).

$$
c_{\text{visc}} = \frac{1}{4}\,h_{\text{visc}}\,\rho_{\text{cur}}\,c_{\text{dil}}\,h_{\text{char}}^2, \qquad
k_{\text{hg}} = \frac{1}{12}\,h_{\text{stiff}}\,G\,h_{\text{char}}
$$

저장된 강성 모달 힘 $\mathbf{q}_{s,\alpha}$는 강체 회전 공변성을 유지하기 위해 $\mathbf{Q}$로 공회전(corotate)한 뒤 갱신합니다.

$$
\mathbf{q}_{s,\alpha}^{\text{rot}} = \mathbf{Q}\mathbf{q}_{s,\alpha}^{\text{old}}, \qquad
\mathbf{q}_{s,\alpha}^{\text{new}} = \mathbf{q}_{s,\alpha}^{\text{rot}} + k_{\text{hg}}\,\Delta t_{\text{old}}\,\dot{\mathbf{q}}_\alpha, \qquad
\mathbf{q}_{v,\alpha} = c_{\text{visc}}\,\dot{\mathbf{q}}_\alpha
$$

$$
\mathbf{f}_a \leftarrow \mathbf{f}_a - \sum_{\alpha=0}^{3} \gamma_{\alpha a}(\mathbf{q}_{s,\alpha}^{\text{new}} + \mathbf{q}_{v,\alpha}), \qquad
\Delta E_{\text{hg}} = \sum_{\alpha=0}^{3} \left(\frac{\mathbf{q}_{s,\alpha}^{\text{rot}} + \mathbf{q}_{s,\alpha}^{\text{new}}}{2} + \mathbf{q}_{v,\alpha}\right)\cdot\dot{\mathbf{q}}_\alpha\,\Delta t_{\text{old}}
$$

- Radioss 매핑: `Isolid=1` → 점성형(`hg_stiff=0`), `Isolid=24` → **결합 FB 점성+강성 근사**(`hg_stiff=0.15`; 진성 Radioss HEPH 정식화가 아님을 명시). `Isolid=14`(HA8 완전적분)는 현재 미지원입니다.

### 3.6 4절점 선형 사면체 (`tet4`, `/TETRA4`, `Itetra4=0/1000`)

참조: OpenCourant `starter/source/elements/solid/solide4/s4deri3.F`, `s4mass3.F`, `starter/source/elements/reader/hm_read_solid.F`, `engine/source/elements/solid/solide4/s4forc3.F`, `s4deri3.F`, `s4defo3.F`, `s4fint3.F`.

- **절점 순서 및 와인딩 규약**: 내부 IR(`miniexp/elements/tet4.py`)은 표준 **오른손 `VTK_TETRA` (`cell_type=10`)**를 사용합니다. Radioss/HyperCrash `/TETRA4`는 왼손 방향일 수 있으므로 `.rad` 리더(`starter.py`)가 $\det([\mathbf{x}_1-\mathbf{x}_0,\;\mathbf{x}_2-\mathbf{x}_0,\;\mathbf{x}_3-\mathbf{x}_0]) < 0$일 때 $(n_1, n_2)$를 교환해 정규화하며(`hm_read_solid.F:273-292`), 영부피 퇴화 요소는 fail-fast로 거부합니다.
- **상수 형상함수 구배 및 무-Hourglass 특성**: 상대 모서리 벡터 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}_0$ ($k=1,2,3$)와 여인수 $\mathbf{c}_1 = \mathbf{e}_2 \times \mathbf{e}_3$, $\mathbf{c}_2 = \mathbf{e}_3 \times \mathbf{e}_1$, $\mathbf{c}_3 = \mathbf{e}_1 \times \mathbf{e}_2$로부터:

$$
6V = \mathbf{e}_1 \cdot \mathbf{c}_1, \qquad
\mathbf{B}_k = \frac{\mathbf{c}_k}{6V}\;(k=1,2,3), \qquad
\mathbf{B}_0 = -(\mathbf{B}_1 + \mathbf{B}_2 + \mathbf{B}_3)
$$

  12개 자유도가 6개 강체 모드와 6개 상수 변형률 모드로 정확히 대응되므로 **hourglass 모드가 0개**입니다(`hg_state` 및 `energy_buf[1]` 없음). 집중 질량은 $m_n = \frac{1}{4}\rho V_0$이며, 강체 평행이동 시 `float32` 소거 오차를 막기 위해 상대속도 구배 $\mathbf{L} = \sum_{k=1}^3 (\mathbf{v}_k - \mathbf{v}_0) \otimes \mathbf{B}_k$를 사용합니다.
- **정밀도 결정성 (`fuse_fp: False`) 및 안전 가드**: CPU(LLVM)와 CUDA(NVRTC) 간 FMA 수축 차이로 인한 임계 삭제·행렬식 불일치를 제거하기 위해 모든 Warp 모듈에서 `fuse_fp: False`를 사용합니다. Shewchuk(1997) 1차 부호 필터(`4*eps = 8u`)와 전 성분 유한성 검사, 스케일드 노름 `inv_l` 계산을 통해 오버플로/`NaN` 유출을 차단합니다.
- **현재 밀도 및 기하 강성 기반 Courant 한계와 체적 잠김**:

$$
c_{\text{base}} = \max\!\left(c_{\text{dil}},\;\sqrt{\frac{2G}{\rho_0}}\right), \qquad
c_{\text{cur}} = \sqrt{c_{\text{base}}^2 + \frac{\|\boldsymbol{\sigma}\|_F}{\rho_0}}\sqrt{\frac{V}{V_0}}, \qquad
L_c = h_{\text{bv}} = \frac{1}{\sqrt{\sum_{a=0}^{3}\|\mathbf{B}_a\|^2}}, \qquad
\Delta t_c = \frac{\mathrm{CFL}}{c_{\text{eff}} / L_c}
$$

  `hex8`의 $\sqrt{2\sum\|\mathbf{B}_a\|^2}$와 달리 4절점 집중 질량 Rayleigh 상한($\omega_{\max}^2 \le 4c^2\sum\|\mathbf{B}_a\|^2$)에 따라 루트 내 인수 `2`가 없습니다. OpenCourant `s4deri3.F:248-255`의 `IFORMDT=0` 분기에 대응하며(네이티브 기본값 `IDT1SOL=0`은 $1/\max\|\mathbf{B}_a\|$, 체적점성 `mqviscb.F`는 $V^{1/3}$ 및 $q_a^2$ 사용), 비압축성 $J_2$ 소성 대변형에서는 **체적 잠김(volumetric locking)**으로 `hex8`보다 반경 팽창이 억제됩니다.

---

## 4. 안정 시간 증분 (Courant & Hourglass Stability)

요소별 최종 안정 시간 증분은 음향파(체적점성 보정) 한계와 감쇠 hourglass 한계의 최솟값 $\Delta t_e = \min(\Delta t_c, \Delta t_{\text{hg}})$로 결정됩니다(`hex8.py:536-556`).

### 4.1 체적점성 반영 Courant 한계

$$
b_{\text{eff}} = q_2 + \begin{cases} 2 q_1 h_{\text{bv}}(-\mathrm{tr}\mathbf{D}) / c_{\text{dil}} & (\mathrm{tr}\mathbf{D} < 0) \\ 0 & (\mathrm{tr}\mathbf{D} \ge 0) \end{cases}, \qquad
c_{\text{eff}} = c_{\text{dil}}\Bigl(\sqrt{1 + b_{\text{eff}}^2} + b_{\text{eff}}\Bigr), \qquad
\Delta t_c = \frac{\mathrm{CFL}}{c_{\text{eff}}\sqrt{2\sum_{a=0}^{7}\|\mathbf{B}_a\|^2}}
$$

### 4.2 Gram-Trace 기반 결합 감쇠 Hourglass 한계

비직교 변형 요소에서도 안전한 상계로 $\Gamma_{\Sigma} = \sum_{\alpha=0}^{3}\sum_{a=0}^{7}\gamma_{\alpha a}^2$, $m_n = \frac{1}{8}\rho V_0$를 사용하여 다음을 계산합니다.

$$
\omega_{\text{hg}}^2 = \frac{k_{\text{hg}}\,\Gamma_{\Sigma}}{m_n}, \qquad
\eta_{\text{hg}} = \frac{c_{\text{visc}}\,\Gamma_{\Sigma}}{2 m_n}, \qquad
\Delta t_{\text{hg}} = \mathrm{CFL}\cdot\frac{2}{\sqrt{\omega_{\text{hg}}^2 + \eta_{\text{hg}}^2} + \eta_{\text{hg}}}
$$

- 현재 `/DT`의 최소 시간 간격/질량 스케일링(`Tmin != 0`)은 범위 밖으로 명시 거부합니다.

---

## 5. 구성 방정식 및 안전 유계 J2 반경 복귀 사상

![J2 반경 복귀 사상](figures/return_mapping.svg)

공유 반경 복귀 커널(`miniexp/materials/return_mapping.py`)은 회전된 응력으로부터 탄성 시험 응력 $\boldsymbol{\sigma}^{\text{tr}} = \boldsymbol{\sigma}^{\text{rot}} + \lambda\,\mathrm{tr}(\mathbf{D})\Delta t\,\mathbf{I} + 2G\,\mathbf{D}\Delta t$ 및 등가응력 $\sigma_{\text{eq}} = \sqrt{\frac{3}{2}\mathbf{s}^{\text{tr}}:\mathbf{s}^{\text{tr}}}$를 구한 뒤, $\sigma_{\text{eq}} > \sigma_y(\varepsilon_p, \dot{\varepsilon})$일 때 다음 1차원 잔차 방정식의 첫 번째 근을 풉니다.

$$
f(\Delta\varepsilon_p) = \sigma_{\text{eq}} - 3G\,\Delta\varepsilon_p - \sigma_y(\varepsilon_p + \Delta\varepsilon_p,\,\dot{\varepsilon}) = 0
$$

- **무조건 상한 브래킷 보장**: $\Delta\varepsilon_{p,\text{hi}} = \frac{\sigma_{\text{eq}}}{3G}$에서 $\sigma_y \ge 0$이면 항상 $f(\Delta\varepsilon_{p,\text{hi}}) \le 0$이므로, 연화·포화·비단조 테이블에서도 근이 브래킷 $[0, \sigma_{\text{eq}}/(3G)]$ 밖으로 벗어나지 않습니다. 수렴 실패 시 `STATUS_MATERIAL_NONCONVERGENCE = 4`를 반환합니다.
- **변형률 속도 정의 (`n_state = 3`)**: `state[:, 0] = eps_p`, `state[:, 1] = eps_p_dot`, `state[:, 2] = mat_rate` (`rate_mode`: `total`, `plastic`, `deviatoric`).

| 물성 모델 | 키워드 | 항복 응력 $\sigma_y(\varepsilon_p, \dot{\varepsilon})$ 및 특징 | OpenCourant 참조 |
|---|---|---|---|
| **LAW1** | `/MAT/LAW1`, `ELAST` | 선형 탄성: $K = \frac{E}{3(1-2\nu)}$, $G = \frac{E}{2(1+\nu)}$ | `mat001/m1law.F` |
| **LAW2** | `/MAT/LAW2`, `PLAS_JOHNS` | $(A + B\varepsilon_p^n)\bigl(1 + C\ln\max(1, \dot{\varepsilon}/\dot{\varepsilon}_0)\bigr)$; `sigma_max` (`ICC=1` 속도 곱, `ICC=2` 고정 상한) | `mat002/m2law.F` |
| **PLAS_ZERIL** | `/MAT/PLAS_ZERIL` | 등온 BCC: $C_0 + C_1\exp\!\bigl[(-C_3 + C_4\ln\frac{\max(\dot{\varepsilon},10^{-15})}{\dot{\varepsilon}_0})T_r\bigr] + C_5\varepsilon_p^n$ (`.rad`에서는 필터링 제약상 $C_1 C_4 = 0$만 허용) | `mat002/m2law.F` |
| **LAW36** | `/MAT/LAW36`, `PLAS_TAB` | 구간 선형 테이블 보간 (`.rad` 단일 커브, Python API 다중 속도 선형/로그 보간; 정적 영점 교차 자동 삭제) | `mat036/sigeps36.F` |
| **LAW44** | `/MAT/LAW44`, `COWPER` | $(A + B\varepsilon_p^n)\bigl(1 + (\dot{\varepsilon}/C)^{1/P}\bigr)$; `C`는 $[T^{-1}]$ 차원, `C=0`일 때 속도 효과 없음 | `mat044/sigeps44.F` |

> **참고 (`PLAS_ZERIL` 하한)**: 속도 하한 `1e-15`는 작업 단위계(`work_units`)의 $[T^{-1}]$ 기준으로 적용됩니다.

---

## 6. 조합 가능 파손 기준 및 요소 삭제

파손 모델(`miniexp/materials/failure.py`)은 `FailureLawSpec` 프로토콜로 구성 방정식과 완전히 분리되어 있으며, 커널 컴파일 시 `(elem_type, law_type, failure_type, precision)` 단위로 인라인 특화됩니다.

- **`PlasticStrainFailure`**: $\varepsilon_p \ge \varepsilon_{p,\max}$ (및 `LAW36` 정적 커브 끝점 0 / 하강 외삽 영점 교차).
- **`/FAIL/JOHNSON` (`D1..D4`, 등온 `D5=0`)**:

$$
\varepsilon_f = \max\!\left(\varepsilon_{f,\min},\;\Bigl[D_1 + D_2\exp\!\Bigl(D_3\frac{p_{\text{mean}}}{\sigma_{\text{vm}}}\Bigr)\Bigr]\Bigl[1 + D_4\ln\max\!\Bigl(1, \frac{\dot{\varepsilon}}{\dot{\varepsilon}_0}\Bigr)\Bigr]\right), \qquad
D \leftarrow D + \frac{\Delta\varepsilon_p}{\varepsilon_f}
$$

  여기서 $p_{\text{mean}} = +\frac{1}{3}\mathrm{tr}(\boldsymbol{\sigma})$(**인장 양(+)**, OpenCourant `fail_johnson.F` 규약)이며 $D \ge 1$에서 요소를 삭제합니다.
- **요소 삭제 절차**: $\Delta t_{\text{old}} > 0$에서 삭제 조건 충족 시 `active[e] = 0`, `stress[e] = 0`, `hg_state[e, :] = 0`, `status_buf[2] = 1` 설정 후 즉시 반환합니다. 호스트 검사 시 `reassemble_active_mass` 및 `clamp_orphaned_mass`로 정확한 `float64` 질량을 복원합니다.

---

## 7. 평면 강체벽 (`/RWALL/PLANE`)

참조: OpenCourant `rgwall.F`, `rgwalc.F`.

![평면 강체벽 자유 부분공간 투영](figures/rwall_projection.svg)

가능 영역 $(\mathbf{x}_{\text{tr}} - \mathbf{p}_0)\cdot\mathbf{n} \ge 0$을 위배($d < 0$)하면 고정 자유도 마스크(`bc_mask`)가 제거된 **자유 부분공간 법선** $\mathbf{n}_{\text{free}}$ 위로 투영해 고정 경계조건과 충돌하지 않게 합니다.

$$
\alpha = \frac{-d}{\Delta t\,\|\mathbf{n}_{\text{free}}\|^2}, \qquad
\Delta\mathbf{v}_n = \alpha\,\mathbf{n}_{\text{free}}, \qquad
\Delta\mathbf{v}_t = -\min\!\left(1, \frac{\mu\,\alpha}{\|\mathbf{v}_t\|}\right)\mathbf{v}_t
$$

- **일과 충격량 분리 (`float64`)**: 중간 속도 $\mathbf{v}_{\text{mid}} = \frac{1}{2}(\mathbf{v}_{\text{start}} + \mathbf{v}_{\text{new}})$를 사용하여 수직 일 `energy_buf[3]`, 마찰 소산 `energy_buf[4]`, 물리 반력 충격량 $\mathbf{J}_n = \sum m\alpha\mathbf{n}$, $\mathbf{J}_t = \sum m\Delta\mathbf{v}_t$를 각각 누적합니다.
- **한계**: 동일 슬레이브 절점을 공유하는 비직교 다중 강체벽은 순차 Gauss-Seidel 투영 순서에 의존하며 초기화 시 `UserWarning`을 발생시킵니다.

---

## 8. 상용 단위계, 정밀도 정책 및 기준 검증

### 8.1 OpenRadioss / LS-DYNA 단위 환산표 (`miniexp/io/units.py`)

`in_units == work_units`이면 항등 스케일(환산 오차 0)로 동작하며, 서로 다를 때는 Starter 카드만 $f_M = M_{\text{in}}/M_{\text{work}}$, $f_L = L_{\text{in}}/L_{\text{work}}$, $f_T = T_{\text{in}}/T_{\text{work}}$로 자동 환산합니다(기본값은 환산 전 입력 단위 기준 적용, Engine 카드는 `work_units` 기준).

| 물리량 | 환산 계수 | 적용 대상 (Starter) |
|---|---|---|
| 길이 | $f_L$ | `/NODE`, `/RWALL/PLANE` 원점 |
| 속도 | $f_L / f_T$ | `/INIVEL/TRA` |
| 밀도 | $f_M / f_L^3$ | 모든 `/MAT/*` `rho` |
| 힘 | $f_M f_L / f_T^2$ | 향후 `/CLOAD` |
| 응력 / 탄성률 | $f_M / (f_L f_T^2)$ | `E, A, B, C0, C1, C5, sigma_max`, `LAW36` `curve.y` |
| 에너지 | $f_M f_L^2 / f_T^2$ | 출력 에너지 단위 |
| 변형률 속도 | $1 / f_T$ | `eps0_dot`, `LAW44` `C`, `LAW36` `curve.rate` |

모호한 토큰(`ton`), 오대소문자(`KG`), 비양수 배율, 미지원 단위 토큰은 모두 `ValueError`로 명시 거부합니다.

### 8.2 검증 요약 (`float64`, `549` tests 통과)

| 검증 트랙 | 비교 기준 | 결과 |
|---|---|---|
| **Taylor bar (1,296 O-grid, `.rad` 무수정)** | 네이티브 OpenCourant `Isolid=24` | `dL 0.99%`, `dR 0.60%`, `bal_ratio=1.00009` |
| **`LAW36` / `LAW36_softening`** | 네이티브 OpenCourant | IE `0.010%` / `0.148%`, 응력 `0.158%` / `0.268%` (삭제 일치) |
| **`LAW44` / `PLAS_ZERIL (C4=0)`** | 네이티브 OpenCourant | IE `0.025%` / `0.024%`, 응력 `0.333%` / `0.271%` |
| **`LAW2 + JOHNSON` / `LAW2_cap`** | 네이티브 OpenCourant | IE `0.036%` / `0.010%`, 응력 `0.097%` / `0.359%` (파손 개시 `1.775%`) |
| **단위계 물리 불변성 (5조합)** | `kg-m-s`, `Mg-mm-s`, `g-mm-ms`, 교차 환산 2종 | 변위·응력·손상·에너지 오차 `< 1e-11` |
| **왜곡 패치 / 10° 강체 회전** | 해석해 | `f_interior_rel ≈ 1.8e-16`, `max|σ| = 3.53e-6 Pa` |

### 8.3 RTX 3060 Laptop 스케일링 실측 (`examples/bench_scaling.py`, `cycles=40`)

| `N_elem` | `N_nodes` | Device | Precision | Est. MiB | Elapsed (s) | cycles/s | M elem-cyc/s | Speedup vs CPU |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 216 | 343 | `cpu` | `float32` | 0.07 | 0.013 | 3179.0 | 0.687 | — |
| 216 | 343 | `cpu` | `float64` | 0.11 | 0.012 | 3229.6 | 0.698 | — |
| 216 | 343 | `cuda:0` | `float32` | 0.07 | 0.016 | 2473.2 | 0.534 | 0.78x |
| 216 | 343 | `cuda:0` | `float64` | 0.11 | 0.034 | 1168.1 | 0.252 | 0.36x |
| 1000 | 1331 | `cpu` | `float32` | 0.29 | 0.044 | 916.5 | 0.917 | — |
| 1000 | 1331 | `cpu` | `float64` | 0.46 | 0.047 | 854.1 | 0.854 | — |
| 1000 | 1331 | `cuda:0` | `float32` | 0.29 | 0.018 | 2189.3 | 2.189 | **2.39x** |
| 1000 | 1331 | `cuda:0` | `float64` | 0.46 | 0.033 | 1220.4 | 1.220 | **1.43x** |

---

## 10. M5 비선형 구성 방정식 (점탄성 · 폼 · 초탄성)

### 10.1 점탄성: `LAW34` (Boltzmann) 및 `/VISC/PRONY`

**대응 원본**: `engine/source/materials/mat/mat034/sigeps34.F`, `engine/source/materials/visc/visc_prony.F`.

장기(평형) 탄성 응답과 최대 $M = 6$개 Maxwell 점성 가지의 편차·체적 과응력($\mathbf{h}_k$, $q_k$)을 분리해 적분합니다.

$$\boldsymbol{\sigma}(t) = K_\infty\,\mathrm{tr}(\boldsymbol{\varepsilon})\,\mathbf{I} + 2 G_\infty\,\mathrm{dev}(\boldsymbol{\varepsilon}) + \sum_{k=1}^{M}\left(\mathbf{h}_k + q_k\,\mathbf{I}\right)$$

중간시점 변형률 속도 $\mathbf{D}$가 일정하다고 가정한 **정확 지수 적분기(exact exponential integrator)** 로 매 스텝 갱신하며, 객관성 유지를 위해 Hughes-Winget 회전 행렬 $\mathbf{Q}$로 $\mathbf{h}_k^{\mathrm{rot}} = \mathbf{Q}\mathbf{h}_k^n\mathbf{Q}^T$를 적용합니다.

$$\mathbf{h}_k^{n+1} = e^{-\beta_k\Delta t}\mathbf{h}_k^{\mathrm{rot}} + 2 G_k \Delta t\,\phi_1(\beta_k\Delta t)\,\mathrm{dev}(\mathbf{D}), \qquad q_k^{n+1} = e^{-\beta_{kk}\Delta t}q_k^n + K_k \Delta t\,\phi_1(\beta_{kk}\Delta t)\,\mathrm{tr}(\mathbf{D})$$

여기서 $\phi_1(x) = (1 - e^{-x})/x$는 정밀도별 임계값(`float64`: $10^{-3}$, `float32`: $0.1$) 미만에서 **4차 Taylor 전개**로 치환해 소거 오차를 방지합니다.

> **OpenCourant 차이점**: OpenCourant는 `/VISC/PRONY`의 점성 응력(`SV1..SV6`) 일을 `INTERNAL ENERGY` 합계에서 제외하지만, `miniexp`는 `midpoint_work`로 전체 Cauchy 응력 일을 적분해 `KE + IE` 에너지 보존을 유지합니다.

### 10.2 테이블형 압축성 폼: `LAW70` (`/MAT/FOAM_TAB`)

**대응 원본**: `engine/source/materials/mat/mat070/sigeps70.F`, `starter/source/materials/mat/mat070/hm_read_mat70.F`.

객관 회전된 전체 변형률 텐서 $\boldsymbol{\varepsilon}^{n+1} = \mathbf{Q}\boldsymbol{\varepsilon}^n\mathbf{Q}^T + \mathbf{D}\Delta t$의 Frobenius 노름 $\varepsilon_t = \|\boldsymbol{\varepsilon}^{n+1}\|_F$로 하중/제하 곡선을 조회합니다.

- **유효 탄성계수 $E$ 진화**: $E \in [E_0, E_{\max}]$, $\varepsilon_s^{\mathrm{new}} = \max(0, \varepsilon_t - \sigma_y / E)$, $AA = (E_{\max} - E_0) / \varepsilon_{\max}$.
- **구면 투영**: $\boldsymbol{\sigma}_{\mathrm{el}} = \lambda(E,\nu)\,\mathrm{tr}(\boldsymbol{\varepsilon}^{n+1})\mathbf{I} + 2G(E,\nu)\boldsymbol{\varepsilon}^{n+1}$, $\boldsymbol{\sigma} = (\sigma_y / \|\boldsymbol{\sigma}_{\mathrm{el}}\|_F)\boldsymbol{\sigma}_{\mathrm{el}}$.
- **Lock-up**: $\varepsilon_t \ge \varepsilon_{\max}$ 이후 기울기 $E_{\max}$로 선형 경화.
- **제하 정식화 (`iflag = 0..4`)**:
  - `0`: 명시적 제하 곡선 + 탄성 전환(`IE_CST`)
  - `1/2`: 제하/하중 응력비를 편차부(`1`) 또는 전체 텐서(`2`)에 적용
  - `3/4`: 에너지 비율 기반 이력 감쇠 $r_u = 1 - (1 - \mathrm{hys})\bigl(1 - (w/w_{\max})^{\mathrm{shape}}\bigr)$를 편차부(`3`) 또는 전체(`4`)에 적용
- **Courant 음속**: 보수적 상한 $c_{\mathrm{dil}} = \sqrt{E_{\max}(1-\nu)/((1+\nu)(1-2\nu)\rho)}$.

> **OpenCourant 차이점**: `hm_read_mat70.F:379`는 `LAW70`에 `SMALL_STRAIN` 플래그를 강제합니다. `miniexp`는 로그 변형률 증분 $\mathbf{D}\Delta t$와 현재 체적 $V$를 사용하므로 대변형($>10\%$)에서 1–2% 차이가 발생할 수 있습니다.

### 10.3 초탄성 고무: `LAW42` (`/MAT/OGDEN`, Mooney-Rivlin, Neo-Hookean)

**대응 원본**: `engine/source/materials/mat/mat042/sigeps42.F`, `starter/source/materials/mat/mat042/hm_read_mat42.F`.

변형 구배 $\mathbf{F}$는 중간시점 Cayley 사다리꼴 갱신으로 진화시켜 순수 강체 회전에 대해 직교성을 유지합니다.

$$\mathbf{F}_{n+1} = \left(\mathbf{I} - \tfrac{1}{2}\Delta t\,\mathbf{L}\right)^{-1}\left(\mathbf{I} + \tfrac{1}{2}\Delta t\,\mathbf{L}\right)\mathbf{F}_n, \qquad \mathbf{B} = \mathbf{F}_{n+1}\mathbf{F}_{n+1}^T$$

상태 배열에는 $\mathbf{H} = \mathbf{F} - \mathbf{I}$(9열)을 저장해 영초기화 상태가 곧 항등행렬 $\mathbf{F}=\mathbf{I}$가 되도록 합니다. $\mathbf{B} = \mathbf{V}\,\mathrm{diag}(\lambda_j^2)\,\mathbf{V}^T$는 3×3 대칭 Jacobi 고유분해(정밀도별 허용오차 `f64: 1e-14`, `f32: 1e-6`)로 구하며, 편차 주신장 $\bar{\lambda}_j = J^{-1/3}\lambda_j$ ($J=\det\mathbf{F}$)로부터 주 Cauchy 응력을 계산합니다.

$$d_j = \sum_{i=1}^{N}\mu_i \bar{\lambda}_j^{\alpha_i}, \qquad \sigma_j = \frac{d_j - \frac{1}{3}\sum_k d_k}{J} + \frac{\partial \Psi_{\mathrm{vol}}}{\partial J}$$

- `iform == 1` (표준): $\partial\Psi_{\mathrm{vol}}/\partial J = P(J - 1)$
- `iform == 2` (수정): $\partial\Psi_{\mathrm{vol}}/\partial J = P(1 - 1/J)$
- **극한 압축 체적 강화 (`P_FAC`)**: $K > 24 G_{\max}$이고 $\min\lambda_j < 0.2$일 때 $P = P_{\mathrm{fac}} K$ (`sigeps42.F:209-215`).
- **동적 음속 (`GTMAX`)**: $c_{\mathrm{dil}} = \sqrt{(\frac{2}{3}G_{\mathrm{tmax}} + P)/\rho}$ (`sigeps42.F:242-255, 349`).
- **인장 컷오프 (`sigma_cut > 0`)**: Biot 주응력 $T_j = J\sigma_j/\lambda_j > \sigma_{\mathrm{cut}}$이면 응력을 0으로 고정(래치)합니다(요소 삭제 자체는 조합 가능 `FailureLawSpec`이 전담).

---

## 11. M6 4절점 쉘 (`shell4`, Belytschko-Tsay / Mindlin-Reissner) 및 6-DOF 솔버

**대응 원본**:
- `engine/source/elements/shell/coque/shell_geometry_kernel.cu` (`CNVEC3`, `CDERI3`, `CDLEN3`)
- `engine/source/elements/shell/coque/shell_strain_material_kernel.cu` (`CDEFO3`, `CCURV3`, `CSTRA3`)
- `engine/source/elements/shell/coque/shell_force_assembly_kernel.cu` (`CHVIS3`, `CFINT3`)
- `engine/source/elements/shell/coque/cdt3.F`, `starter/source/elements/shell/coque/cinmas.F`
- `hm_cfg_files/config/CFG/radioss2025/PROP/prop_p1_shell.cfg`, `radioss2025/LOADS/inivel.cfg`

### 11.1 공변 직교 좌표계 및 중간시점 변형률 속도 (`CNVEC3`, `CDERI3`, `CDEFO3`, `CCURV3`)

절점 좌표로부터 대각선 기반 대칭 이등분 직교 삼조 $(\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3)$를 매 스텝 구성하여 강체 운동 객관성을 보장합니다. 스태거드 중앙차분에서 속도 $(\mathbf{v}, \boldsymbol{\omega})$는 중간시점 $t - \Delta t_{\mathrm{old}}/2$에 정의되므로, 변형률·곡률·전단 속도는 중간시점 형상 $\mathbf{x}_m = \mathbf{x} - \tfrac{1}{2}\Delta t_{\mathrm{old}}\mathbf{v}$의 프레임 $(\mathbf{e}_1^m, \mathbf{e}_2^m, \mathbf{e}_3^m)$과 1점 형상 미분 $b_{Ix}^m, b_{Iy}^m$에서 계산합니다.

$$\dot{\varepsilon}_{xx} = \sum_I b_{Ix}^m v_{Ix}^m, \quad \dot{\kappa}_{xx} = \sum_I b_{Ix}^m \omega_{Iy}^m, \quad \dot{\kappa}_{yy} = -\sum_I b_{Iy}^m \omega_{Ix}^m, \quad \dot{\kappa}_{xy} = \sum_I (b_{Iy}^m \omega_{Iy}^m - b_{Ix}^m \omega_{Ix}^m)$$

$$\dot{\gamma}_{xz} = \sum_I b_{Ix}^m v_{Iz}^m + \bar{\omega}_y^m, \qquad \dot{\gamma}_{yz} = \sum_I b_{Iy}^m v_{Iz}^m - \bar{\omega}_x^m$$

횡전단 보정 계수 $k_s$ (`ashear`, 기본 $5/6$)는 변형률과 합력에 각각 대칭 $\sqrt{k_s}$로 적용하여 유효 강성 $k_s G$와 정확한 가상일률 쌍대성을 동시에 만족시킵니다.

### 11.2 두께 방향 적분 및 단위 불변 평면응력 secant

두께 방향 $N \in [1, 9]$ (`n_ipts`, `.rad`에서 `0 -> 5`) 적분점을 평탄 레이아웃 `ip = e * max_ipts + k`로 저장해 기존 3D `MaterialLawSpec`(`needs_kinematics=False`) 커널을 그대로 재사용합니다. 각 적분점에서 $\sigma_{zz} = 0$ 조건을 secant 반복으로 풉니다(응력 기준 `stress_floor = 1e-6 * max(G, 1e-30)`, 변형률 속도 섭동 `d_norm` 기반 상대 척도로 `kg-mm-ms` GPa 등 모든 단위계에서 불변).

Python 기본값은 Gauss–Legendre 적분입니다. `/PROP/TYPE1`과 `/PROP/SHELL`에서는 `engine/source/elements/shell/coqini.F`와 `engine/source/elements/shell/coque/layini.F`를 따라 표면까지 등간격으로 응력을 선형 보간합니다. $N>1$이면 $h=1/(N-1)$, $\xi_k=-1/2+kh$, $z_k=t\xi_k$입니다. 내부점의 힘·모멘트 가중치는 각각 $th$와 $t^2h\xi_k$이고 양 끝에서는 $th/2$와 $\pm t^2h(1/4-h/6)$입니다. 곡률에 대한 일에도 같은 모멘트 가중치를 씁니다. 한 점이면 중앙의 막 응답만 남습니다.

TYPE1의 LAW2·36·44는 면내 응력으로 소성 복귀를 계산합니다. 횡전단 응력은 탄성으로 갱신하고 변형률과 합력에 각각 $\sqrt{a_{shear}}$를 곱합니다. 전단 일에는 전후 응력의 평균을 씁니다. 쉘의 Johnson–Cook 파손에서 평균 응력은 $(\sigma_x+\sigma_y)/3$, 등가 응력은 $\sqrt{\sigma_x^2-\sigma_x\sigma_y+\sigma_y^2+3\tau_{xy}^2}$입니다.

등방성 쉘의 파손 적분점(`fail_state[ip, 0] >= 1.0`)은 응력을 0으로 고정해 이후 스텝의 합력·모멘트·내부에너지에 기여하지 않습니다. 모든 적분점이 파손되면 마지막 증분의 구성 일을 보존하고 요소 전체를 삭제합니다(`active[e] = 0`). LAW25의 점진적 파단은 §12.2를 참조하세요.

평면응력의 상대 잔차 한계는 배정도 $10^{-11}$, 단정도 $10^{-5}$입니다. 내부 소성 복귀의 반복 횟수가 바뀌면 외부 할선법이 여덟 번 안에 수렴하지 않을 수 있습니다. 두께 변형률 속도가 갱신되는 동안 유효 숫자 비트 수인 53회 또는 24회까지 반복합니다. 수렴하지 않으면 단면 전체를 원복합니다. 이전 80 ns 튜브의 531번 요소에서 여덟 번째 잔차는 0.003432 Pa로 한계 0.002479 Pa보다 컸고, 아홉 번째에 0.000000156 Pa가 됐습니다. OpenCourant LAW2의 고정 반복과 횡전단 갱신 방식는 [튜브 비교](m10_tube.md)에 정리했습니다.

### 11.3 직교 hourglass 제어, 회전 관성, 6-DOF 시간적분

- **Hourglass 제어 (`hm`, `hf`, `hr`, 기본 `0.01`)**: 막($q_{xm}, q_{ym}$), 면외 굽힘($q_{zb}$), 회전($q_{xr}, q_{yr}$) 5개 모드에 점성 + 공변 강성 항을 적용합니다. 회전 점성 계수는 `CHVIS3`의 $t^2 A$ 스케일과 일치시켜 `[M L^2 / T]` 차원 정합을 유지합니다.
- **집중 회전 관성 (`cinmas.F:925, 1380`)**: $I_{\mathrm{node}} = m_{\mathrm{node}}(t^2/12 + A_0/9)$ (BT), $I_{\mathrm{node}} = m_{\mathrm{node}}(t^2+A_0)/12$ (QEPH), $m_{\mathrm{node}} = \tfrac{1}{4}\rho A_0 t$.
- **6-DOF 지연 할당** — `Solver`는 `shell4`, `tri3`, `beam`, TYPE13 `spring` 중 하나라도 있을 때 `omega`, `alpha`, `moment`, `rot_mass`를 할당합니다. 이 요소들과 연결되지 않은 절점에서는 회전 구속과 0이 아닌 초기 각속도를 거부합니다.
- **비파괴 초기속도 합성**: `InitialVelocity`의 `set_trans`/`set_rot` 플래그로 `/INIVEL/TRA`와 `/INIVEL/ROT`가 동일 절점 그룹을 공유해도 서로를 덮어쓰지 않습니다.

### 11.4 M6 `shell4` 검증 요약 (`tests/test_m6_shell4.py`, `18/18` PASS)

| 검증 항목 | 결과 | 비고 |
|---|---|---|
| 외팔보 동적 처짐 & 1차 고유진동수 (`cpu`/`cuda:0`, `f64`/`f32`) | `w_mean 4.12%`, `w_peak/2 2.26%`, `f1 4.84%` | 4개 조합 모두 5% 이내 일치 |
| 왜곡 4요소 막 패치 테스트 (`uniaxial`/`shear`, `cpu`/`cuda:0`) | 불변량·$\sigma_{zz}$ `< 1e-11` | `e_mid -> e_cur` 잔류력 `< 1e-6` |
| `LAW2` 탄소성 굽힘 (`n_ipts=5`) & 부분 IP 파손 래치 | 외곽 파손 IP 응력 `0.0`, 중앙면 유지 | `cpu`/`cuda:0` PASS |
| 자유비행 회전 에너지 보존 & 1스텝 객관성 | `|dKE|/KE0 < 1e-3`, `|sig| < 1e-4` | 평면/경사 회전 모두 PASS |
| `.rad` 단위 불변성 (5조합, `kg-mm-ms` GPa 포함) | `< 1e-11` | `/INIVEL/TRA`+`ROT` 동시 보존 확인 |
| 네이티브 OpenCourant `/SHELL` (`Ishell=1`, `N=5`) | `IE 3.6221%`, `KE/E0 2.4944%`, `tip_z 0.4682%` | 허용치 5% 이내 PASS |

### 11.5 M6.5 3절점 C0 삼각형 쉘 (`tri3`, `/SH3N`, `Ish3n=1/2`)

**대응 원본**:
- `engine/source/elements/sh3n/coque3n/c3deri3.F`, `c3defo3.F`, `c3evec3.F` (`C3EVEC3`, `C3SROTO3`), `c3curv3.F`, `c3fint3.F`
- `engine/source/elements/sh3n/coque3n/c3coef3.F`, `starter/source/elements/sh3n/coque3n/c3inmas.F`

3절점 C0 삼각형 쉘은 hourglass 모드가 없는 완전 적분형(막·굽힘·투영 횡전단) 요소로, `hg_cols = 0`을 사용합니다.

- **투영 횡전단 (`c3curv3.F`, `c3fint3.F`)**: 면적 가중 미분계수 `px, py`와 회전 가중치 `sx, sy, tx, ty`를 공유해 전단 변형률 속도와 절점 모멘트 반력이 정확한 음의 전치(가상일률 쌍대성)를 이룹니다.
- **중간시점 극회전(polar) 응력 이송 (`C3EVEC3`, `C3SROTO3`)**: 첫 변(`0→1`) 기준 국부 좌표계가 변형 중 회전하므로, 저장 응력을 `old_to_mid`로 중간시점에 이송해 적분한 뒤 `mid_to_cur`로 현재 프레임에 이송합니다. `Ish3n=1`은 두 반스텝 극회전을 합성하고, `Ish3n=2`는 전체 스텝 극회전(`polar(ox, oy, px, py)`)과의 각도 편차를 대칭 분할해 비공축 변형에서도 순환 노드 번호(`[0,1,2]`/`[1,2,0]`/`[2,0,1]`)에 무관한 응력을 유지합니다.
- **연성 안정시간 한계 (`stability_limit`)**: 집중 회전 관성 $I_{\mathrm{node}} = m_{\mathrm{node}}(t^2/12 + 2A_0/9)$ (`c3inmas.F:1113`)을 갖는 C0 삼각형은 단순 `2A / max_edge` Courant 길이만으로는 전단–회전 연성 고유치를 초과할 수 있습니다. `miniexp`는 막 모드와 2×2 횡전단 Gram + 굽힘 Weyl 상한을 함께 평가해 얇은 쉘의 $O(L/c)$ 시간간격을 보존하면서도 `cfl=0.9` 안정성을 보장합니다(자유 정삼각형 `dt_crit=13.9986 µs`, 기본 `cfl=0.9`에서 `12.5634 µs`).
- **`N=1` 막 전용 동작 (`c3coef3.F:132-145`)**: 두께 방향 적분점이 `1`이면 횡전단 보정계수와 안정시간의 전단 항을 `0`으로 꺼서 순수 막요소로 동작합니다.

### 11.6 M6.5 4절점 QEPH 쉘 (`shell4`, `Ishell=24`)

**대응 원본**:
- `engine/source/elements/shell/coquez/czcoork3.F`, `czcorc.F`, `czdef.F`, `czfintce.F`, `czfintn.F`, `czproj.F`
- `engine/source/elements/sh3n/coquedk/cncoef3.F`, `starter/source/properties/shell/hm_read_prop01.F`
- `engine/source/materials/mat/mat002/m2cplr.F`, `engine/source/materials/mat_share/mulawc.F90`

QEPH는 12열 이력(`hg_state`)을 가지는 물리적 hourglass 안정화 쉘로, **물리적 안정화 일은 내부에너지(`IE`)에, 점성 안정화 일만 `HG` 에너지에 기록**합니다.

- **무차원 스핀 투영 (`CZCORC`, `CZPROJ`)**: 사각형 중심 좌표를 $s = \sqrt{A}$로 정규화한 $\hat{\mathbf{p}} = \mathbf{r}/s$로 무차원 행렬 $\hat{\mathbf{D}}$($\det\hat{\mathbf{D}} = 50$ for square, 단위·스케일 불변)를 역전해 `float32` 극소 요소($L = 10^{-7}\text{ m}$, $10^{-11}\text{ m}$)에서도 오버플로를 방지합니다. 속도 투영(가중치 $s$)과 힘 투영(가중치 $1/s$)은 정확한 전치 관계입니다.
  - 거의 강체로 움직이는 요소에서 병진 속도와 강체 회전 성분의 차이는 작습니다. 단정도 실행에서도 스핀의 정규방정식과 강체 성분 제거를 배정도로 계산하고 투영 결과를 단정도로 저장합니다. LAW2의 경화 거듭제곱과 도함수도 배정도로 계산한 뒤 지정 정밀도로 변환합니다. 절점 힘과 모멘트는 요소 순서로 배정도에서 합산합니다.
  - 뒤틀린 요소에서 $C=\sum_i[(r_i\cdot r_i)I-r_i r_i^T]$, $P=\sum_i(I-n_i n_i^T)$라 두면 `czcorp5.F:217–251`의 행렬은 $C+P$, mini의 행렬은 $C/A+P$입니다. 길이 단위를 바꾸면 $C$와 $A$는 같은 비율로 변하지만 $P$는 그대로입니다. [작업 단위 변경 시험](verification.md)에서 이 차이가 후반 접힘에 미치는 영향을 확인했습니다.
- **소성 안정화 및 전역 항복 판정 (`czfintn.F`, `m2cplr.F:274-280`, `mulawc.F90`)**:
  - 각 라이브 적분점에서 **고정 현재 변형률 속도**의 등방 경화 접선계수 $H = \partial\sigma_y/\partial\varepsilon_p$(`MaterialLawSpec.hardening_modulus`)를 사용해 `etse = H / (H + E)`를 계산합니다. 따라서 속도 의존 완전소성(`B=0, C>0`)에서도 속도 경화가 hourglass 강성으로 혼입되지 않습니다(`etse = 0`).
  - 전역 항복 판정은 `sigy_eff`로 정규화된 무차원 응력비로 평가하여 오버플로를 피하고, 탄성 제하(`ESX < 0` 또는 `EMX < 0`) 시에는 탄성 강성을 유지합니다.
  - 균질 TYPE1 LAW2는 활성 적분점의 `fac_m`과 `sigy_eff`를 산술 평균합니다(`mulawc.F90:2836–2845`). 항복 응력과 포화 여부는 증분 시작 시점의 소성 변형률로 판정합니다. 경화계수의 거듭제곱을 미분할 때만 $\varepsilon_p+10^{-7}$을 씁니다. 직접 생성한 Gauss 단면에는 가중 평균을 적용합니다.
- **부호 보존 물리 강성 및 점성 감쇠**: 포아송비 $\nu$는 `[-0.999, 0.499]` 범위로 제한해 음의 포아송비(auxetic)에서도 부호 있는 물리 강성 `A11, A12`를 보존하고, 점성 제곱근 내부만 독립적으로 `max(..., 0)` 처리합니다(`hm_read_mat01.F`).
- **원자적 단면 적분 및 `.rad` `Dn`/`Iplas` 정책**:
  - `_shell_section.py`는 최대 9개 적분점의 `stress`/`state`/`fail_state` 스냅샷(`History`)을 보관해 중간 적분점 실패(`ok_ip == 0`) 시 전체 단면을 원복합니다.
  - `.rad` `/PROP/SHELL` `Ishell=24`는 `hm_read_prop01.F`/`cncoef3.F`에 따라 수치 점성 계수를 `Dn`(기본 `0.015`)에서 해석하며, `Hm/Hf/Hr`가 `0.0`·`0.01` 이외 값이면 경고를 냅니다(`Dm != 0`, `Dn < 0`, 비-QEPH `Dn != 0`은 거부).
  - TYPE1의 Ishell=24에서 입력 Dm이 0이면 그룹 초기화 시 별도의 막 점성 $D_m=0.015$가 생깁니다. 막 변형률 속도가 $(a,b,c)=(\dot\epsilon_x,\dot\epsilon_y,\dot\gamma_{xy})$이면 점성 응력은 $1.414 D_m \rho c_m\sqrt A(a+b/2,b+a/2,c/3)$입니다. LAW1·2는 $c_m=\sqrt{E/\rho}$, LAW36·44는 $c_m=\sqrt{E/((1-\nu^2)\rho)}$를 사용합니다. `sigeps36c.F`와 `sigeps44c.F`가 `mulawc.F90` 호출 전에 SSP를 갱신합니다. 두께를 곱해 막 합력에 더하고, 전후 점성 응력의 평균과 변형률 증분의 내적에 현재 면적과 초기 두께를 곱해 IE에 더합니다. 재료 응력과 소성 상태는 보존합니다. 막 점성 이력이 없어도 QEPH 임계 증분에는 $d=\max(D_m,D_n)$으로 $1/(\sqrt{1+d^2}+d)$를 한 번 곱합니다.
  - LAW1·2의 초기 전파 속도는 starter/source/materials/mat/ 아래 mat001/hm_read_mat01.F:120,131, mat002/hm_read_mat02_jc.F90:237,244와 hm_read_mat02_zerilli.F90:200,207에서 정합니다. LAW36·44의 갱신은 engine/source/materials/mat/ 아래 mat036/sigeps36c.F:187,207과 mat044/sigeps44c.F:150,192를 따릅니다. LAW25는 starter/source/materials/mat/mat025/read_mat25_tsaiwu.F90:287,399의 직교이방성 속도를 사용하며 TYPE11의 두께 평균은 starter/source/materials/globmat.F:137–138,223–224를 따릅니다. LAW32·43의 막 점성은 지원하지 않습니다.
  - `Iplas=0`은 `UserWarning`과 함께 반복 평면응력(`Iplas=1`)으로 실행하고, `Iplas=2`(비반복 radial return)는 `ValueError`로 명시 거부합니다.
- **M6.5 검증 요약 (`tests/test_m65_*.py`, CPU + CUDA, `f64`/`f32`)**:

| 검증 항목 | 결과 | 비고 |
|---|---|---|
| 외팔보 (`tri3` / `qeph`, `f64`) | `tri3`: `w 3.035%`, `f1 3.652%`, `HG/IE=0` / `qeph`: `w 3.075%`, `f1 3.669%`, `HG/IE=3.4e-29` | CPU·CUDA 일치 |
| 네이티브 OpenCourant `/SH3N` (`Ish3n=2`, `nu=0.3`) | `IE 0.9296%`, `KE/E0 0.6822%`, `tip_z 0.0600%` | 허용치 5% 이내 PASS |
| 네이티브 OpenCourant `/SHELL` QEPH (`Ishell=24`, `nu=0.0`) | `IE 0.4577%`, `KE/E0 0.2507%`, `tip_z 0.0241%` | 허용치 5% 이내 PASS |
| 네이티브 OpenCourant `/SHELL` QEPH (`Ishell=24`, `nu=0.3`) | `IE 0.2667%`, `KE/E0 0.1206%`, `tip_z 0.0032%` | `Dn=0.015` 반영 |
| `tri3` 자유 정삼각형 기본 `cfl=0.9` 안정성 | `dt=12.5634 µs`, `E_final/E0=1.0075` | 60개 무작위 고유치 검증 |
| `tri3` 순환 노드 번호 불변성 & QEPH 단위 불변성 (`f64`) | `σxy=-1.91e-7 Pa`, `tri3 4.57e-13`, `qeph 1.89e-13` | `ZA` 4단위계 `0.00247005633 J` 동일 |
| QEPH 완전소성 전역 항복 (`B=0`, `±0.3 mm`) | `0.04615385 J` (`f64`) | 해석해 `czfintn.F` 일치 |

## 12. M7 이방성 금속과 적층 복합재 쉘

### 12.1 Hill 1948 평면응력 항복면 (LAW32 · LAW43)

재료축 응력 $\mathbf s=(\sigma_{11},\sigma_{22},\tau_{12})^T$에 대응하는 변형률 벡터의 세 번째 성분은 공학전단변형률 $\gamma_{12}$입니다. 인장 시 폭과 두께의 소성변형률 비 $r_0,r_{45},r_{90}$로부터 다음 계수를 얻습니다.

$$
\bar r=\frac{r_0+2r_{45}+r_{90}}4,\quad h=\frac{\bar r}{1+\bar r},\quad
a=h(1+1/r_0),\quad b=h(1+1/r_{90}),\quad c=h(2r_{45}+1)(1/r_0+1/r_{90}).
$$

$$
q^2=\mathbf s^T M\mathbf s=a\sigma_{11}^2+b\sigma_{22}^2-2h\sigma_{11}\sigma_{22}+c\tau_{12}^2.
$$

위 식은 `Iyield=0`의 평균 정규화입니다. `Iyield=1`은 $M$ 전체를 $a$로 나누어 압연 방향 인장 항복응력을 기준으로 삼습니다. 세 $r$이 모두 1이면 평면응력 von Mises 식이 됩니다. $\sigma_{33}=0$이며 두 횡전단 성분은 탄성으로 갱신합니다.

- **LAW32**는 누적 등가소성변형률 $p$에 대해 $Y=A(\varepsilon_0+p)^n$을 사용합니다. 양의 `sigma_max`를 주면 그 값으로 제한합니다.
- **LAW43**은 각 표에서 $p$에 대해 구간 선형 보간하고, 면내 주변형률 속도의 절댓값 중 큰 값으로 속도 곡선 사이를 선형 보간합니다. 첫 속도 아래에서는 첫 곡선을 사용하고 마지막 속도 또는 변형률을 넘으면 마지막 구간을 연장합니다. 복귀 시 항복응력의 하한은 0입니다.

**연관 유동과 상한.** 평면응력 탄성행렬을 $C$, 전단계수를 $G$라 하면 $\Delta\boldsymbol\varepsilon^p=\Delta p\,M\mathbf s/q$이고 $\mathbf s=\mathbf s^{tr}-C\Delta\boldsymbol\varepsilon^p$입니다. 호스트에서 $T^TT=M$, $TCT^T=3G\,\mathrm{diag}(w_i)$가 되도록 분해합니다. $\mathbf z=T\mathbf s^{tr}$, $0\le t\le1$일 때 복귀식을 다음과 같이 쓸 수 있습니다.

$$
v_i(t)=\frac{z_i}{1-t+t w_i},\quad T\mathbf s=(1-t)\mathbf v,\quad
q=(1-t)\|\mathbf v\|,\quad \Delta p=\frac{t\|\mathbf v\|}{3G}.
$$

$t=1$에서 $q=0$이므로 $\Delta p_{\rm hi}=\|(z_i/w_i)_i\|/(3G)$는 연화에도 유효합니다. $w_i<1$인 모드에서는 등방성 상한 $\|\mathbf z\|/(3G)$가 부족할 수 있습니다. LAW43은 $q-Y(p+\Delta p)$의 첫 근을 찾기 위해 변형률 구간을 순서대로 조사하고 연화 구간 안의 잔차 최솟값도 확인합니다. 경계에서는 표의 절점 응력을 직접 사용합니다. 잔차가 양수로 남으면 다음 구간을 조사합니다. 잔차의 부호가 바뀌거나 정확히 0이 되는 것을 확인한 뒤에만 반복 계산의 수렴 허용오차를 적용합니다. `float32`는 저장할 변형률과 속도로 잔차를 다시 확인합니다. 첫 근을 구분하거나 저장할 수 없으면 단면을 원복하고 상태 코드 4로 종료합니다. 장치 정밀도에서 서로 겹치는 표의 절점은 패킹 시 거부합니다.

**LAW43 파손 한계.** `EPSP_max`(`HillTabMaterial.eps_max`)가 0이고 첫 곡선의 **마지막 응력**이 0일 때만 그 점의 변형률을 한계로 사용합니다. 중간 영점이나 외삽 영점은 대상에서 제외합니다(`engine/source/materials/mat/mat043/sigeps43c.F:119–126`).

OpenCourant는 **적분점 하나라도** $p>p_{\max}$가 되면 활성 요소 전체의 `OFF`를 1에서 0.8로 바꿔 삭제 절차를 시작합니다. `engine/source/materials/mat_share/mulawc.F90:1304–1316`은 적분점별 `lbuf%pla`와 요소 공통 `off`를 전달하고, `engine/source/materials/mat/mat043/sigeps43c.F:385`에서 `PLA(I)>EPSMAX`를 판정합니다.

`miniexp`의 `PlasticStrainFailure`는 $p\ge p_{\max}$에 도달한 적분점의 응력만 0으로 고정하고 **모든 적분점이 파손되면** 요소를 삭제합니다. 따라서 굽힘으로 표면 쪽 적분점이 먼저 한계를 넘으면 OpenCourant는 요소 전체의 삭제 절차를 시작하지만, `miniexp`에서는 중립면 부근의 미파손 적분점이 계속 하중을 지지할 수 있습니다. 두 해석의 잔류 굽힘 모멘트와 요소 삭제 시점이 달라질 수 있습니다.

### 12.2 LAW25 직교이방성 Tsai–Wu 소성과 파손

비손상 층의 $\nu_{21}=\nu_{12}E_{22}/E_{11}$, $Q_{ii}=E_{ii}/(1-\nu_{12}\nu_{21})$, $Q_{12}=\nu_{12}Q_{22}$이며 $\tau_{ij}=G_{ij}\gamma_{ij}$입니다. 양의 인장·압축 강도 $T_i,C_i$에 대해 $x_i=\sigma_{ii}/\sqrt{T_i C_i}$, $z=\tau_{12}/\sqrt{T_{12}C_{12}}$로 놓습니다.

$$
F=\sum_{i=1}^{2}\left[(1/T_i-1/C_i)\sigma_{ii}+x_i^2\right]-\alpha x_1x_2+z^2,\qquad
L=\min\left(f_{\max},1+b(W_p/W_{\rm ref})^n\right).
$$

시험응력에서 $F>L$이면 이전 응력에서 구한 유동 방향으로 한 번 명시적 접선 보정을 합니다. 큰 증분에서는 항복면을 넘어설 수 있습니다. 소성일 밀도 $W_p$에는 중점 응력으로 계산한 양의 소성일만 누적합니다.

**경화 접선의 단위.** OpenCourant `engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90:539–543`은 `WPLA`에 $W_p/W_{\rm ref}$를 저장하며, 같은 파일 493–494행과 522–523행의 접선 항은 $nb\,\mathrm{WPLA}^{n-1}$입니다. 여기서는 $W_p$를 압력 단위로 저장하므로 활성 경화 구간의 미분에 다음과 같이 연쇄법칙을 적용합니다.

$$
\frac{\partial L}{\partial W_p}=\frac{nb}{W_{\rm ref}}(W_p/W_{\rm ref})^{n-1}
$$

$G_{12}=5$ GPa, $T_{12}=C_{12}=100$ MPa, 각 축의 인장·압축 강도가 같은 경우를 살펴봅니다. $b=2$, $n=1$, $f_{\max}=4$, $W_{\rm ref}=2$ MPa에서 $\Delta\gamma_{12}=(0.0198,0.0004,0.004)$를 순차 적용하면 Pa·MPa·GPa 단위계 모두 $\tau_{12}=109$ MPa, $W_p=0.2476$ MPa를 얻습니다(`tests/test_m7_composite.py`).

**방향 손상과 파단.** 인장 변형률이 $\varepsilon_t$를 넘으면 $d=\max(d_{\rm old},\min(d_{\max},\varepsilon_m(\varepsilon-\varepsilon_t)/[\varepsilon(\varepsilon_m-\varepsilon_t)]))$로 손상을 누적합니다. 첫 손상은 응력 계산 뒤에 초기화하고 이후에는 균열 개구를 추적합니다. 제하해도 손상은 줄지 않으며 균열이 닫히면 압축 강성을 회복합니다.

- `Ioff=6`에서 한 방향이라도 유효 손상이 `dmax`에 도달하면 해당 적분점을 파손 수에 포함합니다(`mat25_tsaiwu_c.F90:557–559`). 방향 연화가 활성화되면 별도 파단 변형률이나 소성일 한계 없이도 이 조건을 쓸 수 있습니다.
- 양의 `eps_f1`, `eps_f2` 또는 `wp_max` 한계에 도달하면 파단 상태를 고정합니다. 파단 순간에는 응력을 유지하고, 단면이 활성 상태인 동안 다음 사이클부터 매번 0.8배로 줄입니다. 방향 손상 상한만으로는 이 감쇠를 시작하지 않습니다. 같은 물리 시간에도 파단 후 사이클 수에 따라 잔류응력이 달라집니다.
- 전 적분점이 파손되면 즉시 요소를 삭제합니다. 마지막으로 수락한 구성 일 $\Delta E_{\rm int}=A\sum_k w_k\,\boldsymbol\sigma_{k,\rm mid}:\Delta\boldsymbol\varepsilon_k$는 보존합니다. 이때 새 점성 일이나 hourglass 일은 더하지 않습니다. 비수렴으로 단면을 원복한 경우에는 해당 증분의 일도 버립니다.

### 12.3 재료축과 적층판 두께 적분

초기 기준 벡터를 쉘 면에 투영하고 양의 법선 주위로 기준각과 층 각도의 합만큼 회전합니다. BT는 요소와 함께 회전하는 좌표계를 쓰고 C0 삼각형은 응력과 같은 증분 극회전으로 축을 이송합니다. 요소축에서 재료축으로 가는 행렬 $R$을 사용해 $D'=RDR^T$, $\sigma'=R\sigma R^T$로 변환하고 $\Delta\sigma=R^T\Delta\sigma' R$로 복귀합니다. 횡전단 쌍도 함께 회전시킵니다.

`TYPE9`는 균질 단면에 Gauss–Legendre 적분을 사용합니다. `TYPE10`은 등두께 층, `TYPE11`은 층별 두께와 선택적 중심 좌표를 받습니다. 아래에서 위로 빈틈없이 쌓고 총 두께의 중심을 $z=0$에 둡니다. 네이티브 적층 카드에서는 층당 중점 1개를 사용합니다. 총 적분점이 1개면 막 응답만 계산합니다.

고전 적층판 이론(CLT)에서 층별 변환 강성 $\bar Q$가 일정하면 $(A,B,D)=\int(1,z,z^2)\bar Q\,dz$입니다. 층 두께 $h_k$, 중심 $z_k$에 대해 중점법은 굽힘 강성에서 $\bar Q_k h_k^3/12$를 누락합니다. Python API에서 `n_ipts=2*len(plies)`를 지정하면 $z_k\pm h_k/(2\sqrt3)$에 가중치 $h_k/2$를 두어 세 탄성 강성을 정확히 적분합니다. 최대 9층, 18점이며 비선형 응답은 적분점 수에 따라 달라질 수 있습니다.

---

## 13. M8 2절점 구조 요소

국소 x축은 1번 절점에서 2번 절점으로 향합니다. 초기 길이를 $L_0$, 현재 길이를 $L$, 상대속도를 $\Delta\mathbf v=\mathbf v_2-\mathbf v_1$, 양 끝의 평균 각속도를 $\bar{\boldsymbol\omega}$로 씁니다. 인장 축력은 양수입니다. 아래의 $\Delta t$는 방금 진행한 증분입니다. 다음 증분을 정할 때 파동 속도와 고유진동수에서 구한 안정 한계에 `cfl`을 곱합니다.

초기 길이는 양수이고 해석 정밀도에서 길이와 역수가 유한해야 합니다. 두 절점이 같은 좌표로 반올림되면 초기화에 실패합니다. 스프링의 질량과 길이 정규화에는 배정밀도 입력 길이를 씁니다. 신장량은 해석 정밀도로 표현한 절점 좌표에서 초기 길이와 현재 길이를 배정밀도로 계산한 뒤 빼서 구합니다. 따라서 원점에서 먼 부재의 초기 하중 오차를 막고 작은 횡변위에서 생기는 길이 변화도 보존합니다.

### 13.1 단축 응력 트러스 (TYPE2)

`/TRUSS`에 `/PROP/TYPE2`를 연결하고 초기 단면적 $A_0$와 선택적 초기 간극 $g$를 입력합니다. 양 끝의 집중 질량은 각각 $\rho A_0 L_0/2$입니다. 탄성·소성 재료는 입력 영률 $E$를 직접 사용합니다. 포아송비가 $-1$에 가까우면 팽창파 속도와 전단계수에서 영률을 역산할 때 유효 숫자를 잃기 때문입니다. 점탄성 재료는 순간 체적계수와 전단계수로 $E=9K_0G_0/(3K_0+G_0)$를 구합니다. 자유 측면을 가진 가는 봉의 탄성파 속도는 $c_b=\sqrt{E/\rho}$이므로 시간 증분 한계는 $L/c_b$입니다.

`engine/source/elements/truss/tdefo3.F`의 회전 보정을 적용한 축변형률 속도는 다음과 같습니다.

$$
r=\mathbf e_x\cdot\Delta\mathbf v/L,\qquad
\dot\varepsilon=r+\tfrac12\Delta t\left(r^2-\|\Delta\mathbf v\|^2/L^2\right).
$$

자유 측면의 조건은 $\sigma_{yy}=\sigma_{zz}=0$입니다. 탄성·J2 재료에서는 축방향 시험응력 $\sigma_*=\sigma_{xx,n}+E\dot\varepsilon\Delta t$를 사용합니다. 소성 증분은 $|\sigma_*|-E\Delta p=\sigma_y$를 풀어 구하며, 횡방향 변형률 속도는 $d=-\nu\dot\varepsilon+(\nu-1/2)\operatorname{sign}(\sigma_*)\Delta p/\Delta t$입니다. 항복응력이 전체 또는 편차 변형률 속도에 의존하면 $d$와 재료 속도가 일치할 때까지 반복합니다. 수렴하지 않으면 상태 코드 4로 중단합니다.

LAW34와 `/VISC/PRONY`에서는 §10.1의 지수 적분식에 자유 측면 조건을 대입합니다. 체적 변형률 속도 $T=\dot\varepsilon+2d$와 축·횡 변형률 속도 차 $U=\dot\varepsilon-d$를 미지수로 두고 다음 연립방정식을 직접 풉니다.

$$
\begin{aligned}
T+2U&=3\dot\varepsilon,\qquad BT+v=\tfrac23 SU+h/2,\\
B&=\Delta t\left(K_\infty+\sum_k K_k\phi_1(\beta_{kk}\Delta t)\right),\\
S&=\Delta t\left(G_\infty+\sum_k G_k\phi_1(\beta_k\Delta t)\right).
\end{aligned}
$$

$v$와 $h$는 이전 체적 과응력 $q_k$와 축방향 편차 과응력 $h_{k,xx}$에 각각 해당 감쇠 인자 $e^{-\beta\Delta t}-1$을 곱한 합입니다. 작은 $x=\beta\Delta t$에서 소거 오차를 줄이기 위해 $e^{-x}-1=-x\phi_1(x)$를 사용합니다. 체적계수와 전단계수의 크기가 크게 다를 때도 작은 성분을 보존하도록 두 해를 각각 `float64`로 계산합니다. `float32` 해석에서도 이 국소 계산은 배정밀도로 수행하고 결과를 해석 정밀도로 저장합니다. $d=(T-U)/3$, $\Delta\sigma_{xx}=3(BT+v)$를 사용하고 각 가지의 이력은 한 번씩 갱신합니다.

모든 트러스의 단면적, 축력, 내부에너지는 다음과 같이 갱신합니다.

$$
A_{n+1}=A_n(1+2d\Delta t),\qquad N_{n+1}=A_{n+1}\sigma_{xx,n+1},\qquad
\Delta U=\tfrac12(N_n+N_{n+1})L\dot\varepsilon\Delta t.
$$

$g>0$이면 $L\le L_0-g$일 때만 하중을 전달합니다. 닫히는 증분 전체에 재료식을 적용하며, 다시 열리면 축응력을 0으로 되돌리고 단면적과 질량을 유지합니다. 이는 영구 파단과 구분됩니다. OpenCourant의 `engine/source/elements/truss/tforc3.F`와 `engine/source/materials/mat/mat001/m1lawt.F`에서 접촉 조건을 따왔습니다. `miniexp`는 현재 단면적에 축응력을 곱해 축력을 계산하며, 열려 있는 동안에도 간극이 닫히는 시점을 포착할 수 있도록 시간 증분 한계를 유지합니다.

### 13.2 보와 6자유도 스프링의 좌표계와 평형

보의 명시적 방향 $(V_x,V_y,V_z)$ 또는 방향 절점 벡터 $\mathbf x_3-\mathbf x_1$을 부재축에 수직인 평면에 투영하여 국소 y축을 정합니다. Python에서는 요소별 `orientations`가 단면의 `reference`보다 우선합니다. 투영 길이가 원래 길이의 $10^{-3}$ 미만이면 명시한 방향을 거부합니다. 방향을 생략하면 전역 Y축부터 시도하고 거의 평행하면 보에서는 전역 Z축(`starter/source/elements/beam/peveci.F`), TYPE13에서는 전역 X축(`starter/source/elements/spring/r4buf3.F`)을 사용합니다. 보에서는 이전 y축을 새 단면에 투영하고 $\bar{\boldsymbol\omega}\cdot\mathbf e_x\,\Delta t$만큼 돌린 뒤 $\mathbf e_z=\mathbf e_x\times\mathbf e_y$로 직교계를 완성합니다.

감쇠를 포함한 합력 $\mathbf F=(N,V_y,V_z)$와 모멘트 $\mathbf M=(T,M_y,M_z)$를 전역 좌표로 변환하여 양 끝에 조립합니다. `miniexp`는 보와 TYPE13 모두 현재 길이의 절반을 전단력의 지레팔로 씁니다.

$$
\mathbf f_1=\mathbf F,\quad \mathbf f_2=-\mathbf F,\qquad
\mathbf m_1=\mathbf M+\tfrac L2\mathbf e_x\times\mathbf F,\quad
\mathbf m_2=-\mathbf M+\tfrac L2\mathbf e_x\times\mathbf F.
$$

두 절점 모멘트의 합이 양 끝의 힘이 만드는 우력을 상쇄합니다. 예를 들어 $V_y$는 양쪽 z축 모멘트에 모두 $LV_y/2$를 더합니다.

OpenCourant의 `engine/source/elements/spring/r4cum3.F`와 `engine/source/elements/beam/pfint3.F`는 전달받은 길이 `AL`의 절반을 씁니다. 소변형 보에서는 `engine/source/elements/beam/pforc3.F`가 `ppxpy3.F`를 호출해 `AL`을 초기 길이로 바꾼 뒤 `PFINT3`에 넘깁니다. 따라서 소변형 보의 길이가 달라지면 OpenCourant의 지레팔은 $L_0/2$이고 `miniexp`의 지레팔은 $L/2$입니다.

### 13.3 전단 변형과 단면 소성을 고려한 보 (TYPE3)

`/BEAM`의 `Ismstr=1,3`은 계산 길이 $L_w=L_0$를, `0,2,4`는 $L_w=L$을 사용합니다. 국소 상대속도 구배를 $\mathbf u=\Delta\mathbf v/L_w$로 둡니다. 모든 명시적 해석에서 계산 길이 선택과 관계없이 `engine/source/elements/beam/pcurv3.F`에 따라 절반 증분 $h=\Delta t/2$로 부재 회전을 보정합니다. 예를 들어 $u_x$에서 $h(u_y^2+u_z^2)$를 뺍니다. 아래 식에 보정된 구배와 각속도를 사용합니다.

$$
\dot{\boldsymbol\varepsilon}=(u_x,\ u_y-\bar\omega_z,\ u_z+\bar\omega_y),\qquad
\dot{\boldsymbol\kappa}=(\boldsymbol\omega_2-\boldsymbol\omega_1)/L_w.
$$

탄성 시험 합력과 모멘트는 각 증분에 $(EA,K_y,K_z)$와 $(GI_{xx},EI_{yy},EI_{zz})$를 성분별로 곱해 이전 값에 더합니다. $S=5GA/6$, $B_i=12EI_{ii}/L_w^2$일 때 `Ishear=0`에서는 $K_y=SB_z/(S+B_z)$, $K_z=SB_y/(S+B_y)$입니다. `Ishear=1`에서는 $K_y=B_z$, $K_z=B_y$입니다. 전단변형률은 무차원이므로 $K_y,K_z$의 차원은 힘입니다.

**단면 항복과 파손.** LAW2와 LAW44는 각각 `engine/source/materials/mat/mat002/m2lawp.F`와 `engine/source/materials/mat/mat044/sigeps44p.F`의 합력 기반 등가응력을 사용합니다.

$$
\sigma_{\mathrm{eq}}=\frac{1}{A}\sqrt{N^2+3A\left(\frac{T^2}{I_{xx}}+\frac{M_y^2}{I_{yy}}+\frac{M_z^2}{I_{zz}}\right)}.
$$

축력과 세 모멘트를 $\mathbf R=(N,T,M_y,M_z)$로 묶고 강성 행렬을 $\mathbf K=\operatorname{diag}(EA,GI_{xx},EI_{yy},EI_{zz})$로 둡니다. 시험 합력 $\mathbf R_*$의 등가응력 $\sigma_*$가 항복응력 $Y$를 넘으면 네 성분을 같은 비율로 줄입니다. 두 전단력은 탄성으로 유지합니다. 단위 길이당 소성 일 $\Delta w_p$는 이전 합력과 반환 합력의 평균이 한 일에서 탄성에너지 변화를 뺀 값입니다.

$$
\mathbf R_{n+1}=\frac{Y}{\sigma_*}\mathbf R_*,\qquad
\Delta w_p=\tfrac12(\mathbf R_n+\mathbf R_{n+1})^\mathsf{T}
\mathbf K^{-1}(\mathbf R_*-\mathbf R_{n+1}),\qquad
\Delta p=\max\left(0,\frac{\chi\,\Delta w_p}{A Y}\right).
$$

LAW2에서 $\chi$는 `m2lawp.F`의 `EPSP`로, 속도 효과를 켜면 $1+C\ln\max(1,\dot\varepsilon_{\rm mat}/\dot\varepsilon_0)$입니다. 속도 효과가 없는 LAW2와 모든 LAW44에서는 $\chi=1$입니다. 예를 들어 무응력 상태에서 $E=1000$, $A=3$, $I_{yy}=1$, $Y=10$, $\chi=1$인 완전소성 보에 $\Delta\kappa_y=0.02$를 한 번에 가하면 시험 모멘트는 20, 반환 모멘트는 10입니다. 중점 모멘트가 5이므로 $\Delta w_p=5(20-10)/1000=0.05$이고 첫 항복 증분의 $\Delta p=0.05/(3\times10)\approx0.00166667$입니다.

OpenCourant는 증분 시작 시점의 누적 소성변형률로 경화를 계산합니다. `miniexp`는 증분 끝의 $Y=\sigma_y(p_n+\Delta p,\dot\varepsilon_{\rm mat})$와 $\Delta p$를 함께 풉니다. 소성률 모드에서는 $\dot\varepsilon_{\rm mat}=\Delta p/\Delta t$를 사용합니다. 전체 변형률 속도 모드는 탄성 합력 증분에 같은 등가응력 식을 적용해 $E\Delta t$로 나눕니다. 편차 모드는 이때 축력과 굽힘 증분에 $2/3$를 곱합니다. 파손 기준에는 평균응력 $N/(3A)$와 단면 등가응력을 보존하는 응력 텐서를 전달합니다. 출력 `von_mises`는 이 단면 등가응력입니다. 섬유별 항복이나 외곽 섬유의 최대 응력은 계산하지 않습니다.

**감쇠와 일.** `engine/source/elements/beam/pdamp3.F`를 따라 $Z_E=\sqrt{2E\rho}$, $Z_G=\sqrt{2G\rho}$로 둡니다. 축 감쇠력은 $D_m A L_w Z_E\dot\varepsilon_x$, 전단 감쇠력은 $D_f A L_w Z_E\dot\gamma_{y,z}$입니다. 감쇠 모멘트에는 $D_f L_w$와 각 방향의 단면 2차 모멘트, 곡률 속도, 비틀림의 $Z_G$ 또는 굽힘의 $Z_E$를 곱합니다. 감쇠력과 감쇠 모멘트는 절점 조립과 내부 일에만 더합니다. 따라서 저장된 단면력은 감쇠를 제외하며 내부에너지에는 감쇠 일이 들어갑니다. 중점 합력과 모멘트를 $\mathbf F_m,\mathbf M_m$, 감쇠 성분을 $\mathbf F_d,\mathbf M_d$로 쓰면 다음과 같습니다.

$$
\Delta U=L\left[(\mathbf F_m+\mathbf F_d)\cdot\Delta\boldsymbol\varepsilon+
(\mathbf M_m+\mathbf M_d)\cdot\Delta\boldsymbol\kappa\right].
$$

소변형 옵션에서는 변형률과 곡률의 분모에 초기 길이를 쓰므로 위 식의 $L$도 $L_0$으로 바꿉니다. `miniexp`는 현재 길이에 작용하는 전단 모멘트를 반영하기 위해 $-(L-L_0)(\mathbf e_x\times(\mathbf F_m+\mathbf F_d))\cdot\bar{\boldsymbol\omega}\Delta t$를 더합니다. 이 보정에는 양 끝의 실제 평균 각속도를 씁니다. `pcurv3.F`의 회전 보정항이 0일 때 내부 일은 중점 단면력과 현재 감쇠력으로 계산한 절점 일과 크기가 같고 부호가 반대입니다. 회전 보정항이 있는 일반 운동에서는 두 값이 다를 수 있습니다.

**여섯 모드의 안정 한계.** 각 끝의 질량 $m=\rho A L_0/2$와 구형 집중 관성 $J$는 초기 형상에서 계산합니다(`starter/source/elements/beam/pmass.F`). $I_b=\max(I_{yy},I_{zz})$, $I_s=\min(I_{yy},I_{zz})$, $s=AL_0^2/(12I_b)$, $\phi=1.2EI_s/(GsI_b)$로 두면

$$
B=1.2m(1.2L_0)^2/12+\rho L_0 I_b/2,\quad
J=\max\left(\rho L_0 I_{xx}/2,\ B\eta\right),\quad
\eta=\begin{cases}\max(1,(4+\phi)/((1+\phi)(1+s)))&s<1,\\1&s\ge1.\end{cases}
$$

두 끝의 상대 운동에서 $\Delta t_{\rm crit}=2/\omega$를 적용합니다. 아래 식의 $i=y,z$이며 마지막 두 식은 각각 두 모드를 나타냅니다.

$$
t_x=\sqrt{\frac{2mL_w}{EA}},\quad
t_T=\sqrt{\frac{2JL_w}{GI_{xx}}},\quad
t_{b,i}=\sqrt{\frac{2JL_w}{EI_{ii}}},\quad
t_{s,i}=\frac{2}{\sqrt{K_i[2/(mL_w)+L_w/(2J)]}}.
$$

$L_w=L_0$이면 $t_x=L_0/c_b$입니다. 여섯 값의 최솟값에 감쇠 계수 $\sqrt{1+d^2}-d$를 곱합니다. 여기서 $d=\sqrt{2}\max(D_m,D_f)$입니다. 각 모드의 점성 안정 한계 $4/(\sqrt{b_i^2+4\omega_i^2}+b_i)$도 함께 적용합니다. 일반화 강성과 감쇠를 $K_i,C_i$라 하면 $\omega_i^2=K_i r_i$, $b_i=C_i r_i$입니다. $r_i$는 축방향에서 $2/(mL_w)$, 비틀림·굽힘에서 $2/(JL_w)$, 전단과 평균 회전의 연성 모드에서 $2/(mL_w)+L_w/(2J)$입니다.

소변형 보가 늘어나면 모멘트 팔도 길어집니다. 이 경우 전단 모드의 $L_w/(2J)$ 대신 더 큰 $L/(2J)$를 사용합니다.

### 13.4 축방향 스프링과 6자유도 스프링 (TYPE4 · TYPE13)

`/SPRING`의 `Ileng=0`이면 $\lambda=1$, `Ileng=1`이면 $\lambda=L_0$입니다. 총질량은 $m_t=\lambda\,\mathrm{Mass}$이고 TYPE13의 총관성은 $j_t=\lambda\,\mathrm{Inertia}$입니다. 두 끝에 각각 절반씩 배분합니다(`starter/source/elements/spring/rinit3.F`, `starter/source/elements/spring/rmass.F`).

| 입력량 | `Ileng=0`, SI | `Ileng=1`, SI |
|---|---|---|
| 질량, 회전 관성 | kg, kg·m² | kg/m, kg·m |
| 병진 강성, 감쇠 | N/m, N·s/m | N, N·s |
| 회전 강성, 감쇠 | N·m, N·m·s | N·m², N·m²·s |
| TYPE4 곡선의 가로축, 세로축 | m, N | 무차원, N |
| TYPE4 파단 한계 | m | m |

**TYPE4.** $q=(L-L_0)/\lambda$이고 $\dot q$는 이전 값과의 차분입니다. 선형 응답은 $R=Kq+C\dot q$입니다. `fct_ID11`을 쓰면 탄성항을 `H1=0` 곡선 $f(q/\mathrm{AScale1})$로 대체하며 양 끝 구간의 기울기로 선형 외삽합니다. `AScale1`의 기본값은 1입니다. `Ileng=0`의 단위 변환에서는 곡선 가로축과 `AScale1`을 모두 길이 배율로 환산하고, 장치에 표를 넣을 때 가로축에서 이 배율을 한 번 제거합니다. 예를 들어 1 mm의 표 지점은 `AScale1=2`일 때 2 mm 신장에서 평가됩니다.

파단 판정에는 실제 신장 $L-L_0$을 씁니다. `starter/source/properties/spring/hm_read_prop04.F`에 따라 덱을 읽을 때 `DeltaMin`, `DeltaMax`에 입력 `AScale1`을 한 번 곱한 뒤 길이 단위만 변환합니다. 0과 공란은 각각 기본 한계 $-10^{30}$, $10^{30}$을 적용한 뒤 배율을 곱합니다. `Ileng=1`에서도 $L_0$을 추가로 곱하지 않습니다. `starter/source/elements/spring/rinit3.F`의 길이 정규화와 별개로 `engine/source/elements/spring/redef3.F90`에서 실제 신장을 복원한 뒤 `r1def3.F`에서 한계를 벗어났는지 검사하기 때문입니다. 한계와 같은 값에서는 유지합니다. Python API에는 두 한계를 작업 단위의 실제 신장으로 직접 지정합니다.

**TYPE13.** 중간시점의 부재 벡터 $\mathbf x_2-\mathbf x_1-\Delta t\,\Delta\mathbf v/2$에서 길이 $L_m$과 국소 좌표계를 구합니다. 평균 각속도를 중간시점의 부재축에 투영한 값으로 중간 좌표계는 절반 증분, 현재 좌표계는 전체 증분만큼 회전시킵니다. 축 변위는 $q_x=L-L_0$입니다. `engine/source/elements/spring/r4def3.F`를 따라 나머지 성분은 중간시점 좌표계에서 누적합니다.

$$
\Delta q_y=L_m[2\arctan(\Delta v_y\Delta t/(2L_m))-\bar\omega_z\Delta t],\qquad
\Delta q_z=L_m[2\arctan(\Delta v_z\Delta t/(2L_m))+\bar\omega_y\Delta t],\qquad
\Delta\boldsymbol\theta=(\boldsymbol\omega_2-\boldsymbol\omega_1)\Delta t.
$$

병진과 회전을 순서대로 모은 여섯 성분 $Q=(\mathbf q,\boldsymbol\theta)$에 대해 $R_i=(K_i Q_i+C_i\dot Q_i)/\lambda$입니다. 개별 성분의 곡선·경화·파단과 별도 스큐 좌표계는 지원하지 않습니다.

**초기 하중과 출력.** `Solver.run()`은 첫 내력 계산 전에 $t=0$의 에너지 이력과 초기 VTK 프레임을 기록합니다. TYPE4 곡선의 $f(0)$이 0이 아니어도 이 프레임의 `axial_force`와 초기 내부에너지는 0입니다. 첫 내력 계산에서는 `dt_old=0`이므로 점성력과 증분 일은 0이고 $f(0)$은 첫 가속도에 반영됩니다. 이후 출력은 각 출력 시각의 내력 계산을 마친 상태입니다.

**스프링의 내부 일.** TYPE4의 실제 신장 $Q=L-L_0$에 대해 곡선의 탄성 일과 점성 소산을 따로 계산합니다. $\Delta t>0$일 때 두 항의 합이 내부에너지 증분입니다.

$$
\Delta U=\lambda\int_{q_n}^{q_{n+1}} f(q/\mathrm{AScale1})\,dq
+\frac{C}{\lambda}\frac{(\Delta Q)^2}{\Delta t}.
$$

한 증분에 여러 꺾임점을 지나면 각 점에서 구간을 나누고 구간마다 사다리꼴의 부호 있는 면적을 더합니다. 양 끝의 선형 외삽 구간과 역방향 이동에도 같은 적분이 적용됩니다. 선형 TYPE4와 TYPE13의 각 성분은 탄성 일 $\tfrac12(R_{\mathrm{el},n}+R_{\mathrm{el},n+1})\Delta Q$를 사용합니다. TYPE13에서 $Q$는 해당 변위 또는 회전입니다.

`engine/source/elements/spring/redef3.F90:1142`에서는 총합력을 평균합니다. `miniexp`는 현재 증분의 속도로 점성 일을 계산하므로 속도가 반전되거나 시간 간격이 달라져도 수동 감쇠기의 소산량은 음수가 되지 않습니다.

**스프링의 안정 한계.** 강성이나 감쇠가 양수인 모드에 다음 식을 적용합니다.

$$
D(m,k,c)=\frac{m}{\sqrt{c^2+mk}+c}.
$$

TYPE4에서는 선형 강성과 가로축 배율을 반영한 곡선 기울기의 최대 절댓값 중 큰 값을 $\lambda$로 나눠 축강성 상한 $k_a$를 구합니다. $D(m_t,k,c)$에는 $k=\max(k_a,R_{\mathrm{el}}/L)$과 $c=C/\lambda$를 씁니다. 따라서 인장력이 작용하면 곡선이 평평해도 횡방향 기하 강성이 시간 증분을 제한합니다. 순수 점성 모드에서는 $D=m_t/(2c)$입니다.

TYPE4에서는 인장과 압축 모두 다음 증분 $h$ 동안의 상대 이동량도 제한합니다. $m_i$는 각 절점에 조립한 질량, $P_i$는 구속된 병진 성분을 0으로 만드는 투영 행렬입니다. 현재 스프링의 점성력을 포함한 축력 $R$과 직전 반스텝의 상대속도로 다음 조건을 적용합니다.

$$
a=|R|\left\|\left(\frac{P_1}{m_1}+\frac{P_2}{m_2}\right)\mathbf e_x\right\|,\qquad
\|\Delta\mathbf v\|h+\tfrac12 a(\Delta t+h)h\le\tfrac12\min(\mathrm{cfl},1)L.
$$

이 상한에는 이미 `cfl`이 들어 있습니다. 현재 스프링만 고려한 예측이므로 다른 요소나 외력이 작용하면 실제 이동량이 더 클 수 있습니다. 파단 한계를 먼저 확인한 뒤, 남은 요소의 길이가 $10^{-12}L_0$ 이하이거나 이전과 현재 부재 벡터의 내적이 0 이하이면 `STATUS_INVERSION`으로 중단합니다.

두 절점이 서로 가까워질 때는 좌표의 반올림 때문에 계산이 멈출 수도 있습니다. 예를 들어 `float32`에서 양 끝이 $x=0.5$ 근처로 모이면 이동량이 좌표 간격보다 작아질 수 있습니다. 이때 각 축에서 두 절점의 공통 병진 속도를 빼고 상대 운동만으로 현재 좌표의 해상도를 검사합니다. 허용한 상대 이동량을 모두 써도 두 절점의 좌표가 모두 그대로이면 `STATUS_INVERSION`으로 중단합니다.

TYPE13은 병진 $D(m_t,k_t,c_t)$와 회전 $D(j_t,k_r,c_r)$ 중 작은 값을 사용합니다. `engine/source/elements/spring/r2len3.F`의 전단력과 회전의 연성을 반영합니다.

$$
k_t=\max(K_1,K_2,K_3)/\lambda,\qquad
k_r=[\max(K_4,K_5,K_6)+L^2\max(K_2,K_3)]/\lambda.
$$

$c_t,c_r$도 $K_i$ 대신 $C_i$로 같은 식을 사용합니다. 따라서 횡방향 스프링이 있으면 회전 강성을 모두 0으로 주어도 회전 관성이 시간 증분을 제한할 수 있습니다. 분모를 계산할 때 $c$와 $\sqrt{m}\sqrt{k}$를 두 값의 최댓값으로 정규화합니다. 두 값이 모두 0인 모드는 시간 증분을 제한하지 않습니다.

전단 모드에서는 양 끝의 상대 병진과 평균 회전이 함께 작용합니다. 두 한계가 비슷할 때도 안정성을 확보하기 위해 $i=2,3$에 대해 $D(4/(4/m_t+L^2/j_t), K_i/\lambda, C_i/\lambda)$를 추가 상한으로 적용합니다. 예를 들어 $L=m_t=j_t=K_2=1$이고 나머지 계수가 모두 0이면 전단 모드의 고유각진동수는 $\sqrt{5}$이고 CFL 계수를 적용하기 전의 한계는 $2/\sqrt{5}$입니다.

### 13.5 해석해와 네이티브 해석의 비교 범위

`tests/test_m8_bar1d.py`는 절점 변위와 요소 응력에서 응답을 측정합니다.

- **한쪽을 고정한 TYPE4** — 자유단 질량 $m_e$에는 별도 점 질량과 스프링 질량의 절반이 포함됩니다. $\omega_0=\sqrt{K/m_e}$, 감쇠비 $\zeta=C/(2m_e\omega_0)$일 때 주기 $2\pi/(\omega_0\sqrt{1-\zeta^2})$를 같은 방향으로 변위가 0을 지나는 시점에서 구합니다. 비감쇠 에너지 수지는 반스텝 운동에너지와 그 양쪽의 내부에너지 평균으로 평가합니다.
- **탄성 트러스의 충격파** — 반사파가 도달하기 전에 압축응력이 이론 점프의 절반이 되는 위치를 보간하고 경과 시간으로 나눠 $c_b$와 비교합니다.
- **20요소 외팔보** — 비감쇠 1차 모드에 맞는 초기 속도와 각속도를 주고 자유단의 첫 반주기를 측정합니다. 전체 길이 $\ell$인 가는 보의 Euler–Bernoulli 해는 $f_1=1.875104^2\sqrt{EI/(\rho A)}/(2\pi\ell^2)$입니다.

`tests/test_m8_native.py`에서는 네 종류의 Starter·Engine 덱마다 OpenCourant 기준 해석을 한 번 실행합니다. 자유단 변위는 같은 프레임 시각에서, 운동에너지는 `miniexp`의 속도 시각 $t-\Delta t/2$를 고려하여 비교합니다. OpenCourant의 `engine/source/elements/beam/pforc3.F`는 재료의 내부 일을 계산한 뒤 감쇠를 적용합니다. `miniexp`의 보 내부에너지에는 감쇠 일도 들어가므로 보의 네이티브 대조에서는 운동에너지와 변위를 사용합니다. 이 대조만으로 소성·파단이나 모든 비선형 곡선의 호환성이 검증되지는 않습니다.

## 14. M9 절점-면 페널티 접촉

### 14.1 간격과 수직력

종속 절점 $x_s$에서 삼각형 또는 쌍선형 사각형의 최근접점 $q=\sum_a N_a x_a$를 찾습니다. 면의 한 꼭짓점을 원점으로 옮기고 면 크기 $L$로 좌표를 정규화한 뒤 배정도로 투영합니다. 삼각형과 평행사변형은 내부 해를 직접 구합니다. 일반 사각형은 중심에서 감쇠 뉴턴법을 시작합니다. 네 꼭짓점이 한 평면에 없고 $\|A-B+C-D\|>10^{-12}L$이면 거리 제곱의 헤시안을 검사합니다. 역삼각 부등식으로 두 접선 길이의 하한을 구하고 쌍선형 혼합항의 절댓값은 네 모서리점의 최댓값으로 제한합니다. 전 영역에서 양의 정부호가 보장되면 중심에서 한 번 시작합니다. 보장할 수 없을 때는 매개변수 영역의 $5\times5$ 격자점에서 각각 시작합니다. 각 해와 네 변의 최근접점을 비교해 거리가 가장 짧은 후보를 택하고 정지 조건을 확인합니다. 다중 시작은 모든 형태의 면에서 전역 최솟값을 보증하지는 않습니다.

$d=\|x_s-q\|$, $n=(x_s-q)/d$이며 간격 $g$ 안에서 $p=g-d$만큼 겹칩니다. 명시적으로 지정한 공유 면은 모든 부모 요소에서 종속 절점과 겹치는지 확인합니다. 겹치는 집합은 §15의 쉘 자기 접촉 조건을 충족해야 합니다.

`Igap=0`의 양수 `Gapmin`에는 두께가 이미 반영되어 있습니다. 자동 간격은 쉘이 있으면 평균 전체 두께와 최소 변 길이 절반 중 작은 값이고 솔리드만 있으면 최소 변 길이의 10%입니다. 자동 강성은 솔리드에서 $k_0=\mathrm{Stfac}\,B A^2/(2V)$, 쉘에서 $k_0=\mathrm{Stfac}\,E h/2$입니다. $B$는 체적탄성률, $A,V,h$는 초기 면적, 체적, 두께입니다. `Istf=1`이면 $k_0=\mathrm{Stfac}$이고 차원은 $M/T^2$입니다. 초기 겹침은 `Inacti=0/1000` 모두 유지합니다.

선형 법칙은 $r=1$, TYPE7은 $r=g/d$입니다. 탄성 수직력은 $k_0rp$, 접선 강성은 $k_0r^2$입니다. TYPE7에서는 $d/g$가 단정도 $5\times10^{-4}$, 배정도 $10^{-10}$보다 작으면 특이한 쌍을 제외하고 해당 절점을 이후 탐색에서 비활성화합니다. 해석 종료 시 경고와 함께 `RunResult.contact_deactivations`에 인터페이스 번호, 비활성 절점 수와 대표 절점의 원래 번호를 기록합니다. 단정도 변환 전후에 초기 접촉 여부, 일치 여부 또는 특이점 판정이 바뀌면 해석 전에 오류를 냅니다. 변환 오차만큼 탐색 범위를 넓혀 간격 밖으로 밀려난 쌍도 검사합니다.

### 14.2 감쇠와 쿨롱 마찰

상대속도 $v=v_s-\sum_a N_a v_a$를 $v_n=n\cdot v$와 $v_t=v-v_n n$으로 나눕니다. 종속 질량 $m_s$에 대해 접근할 때 $D=\sqrt{2m_s k_0r^2}$, 그 외에는 $D=\sqrt{2m_s k_0r}$입니다. TYPE7 감쇠를 쓰면 $c_n=\mathrm{VisS}\,D+0.32m_s\max(0,-v_n)/d$입니다. 선형 법칙에서는 첫 항만 씁니다. 종속 절점의 수직력은 $F_n=k_0rp-c_nv_n$이고 `VisS`의 기본값은 0.05입니다. 점성 마찰에서 `VisF`의 기본값은 마찰계수가 양수일 때 1, 그 외에는 0입니다. `Fric=0`이면 명시한 `VisF`는 안정 시간 증분에 반영되지만 접선력은 0입니다. 증분 마찰에서는 `VisF`를 사용하지 않습니다.

- `Iform=0/1`은 $-c_t v_t$를 사용합니다. 마찰이 있을 때 $c_t=\mathrm{VisF}\,D$이고 정지 한계 아래에서도 유한한 미끄럼 속도가 생깁니다.
- `Iform=2`는 이전 접선력에서 $k_s v\,\mathrm{DT12}$를 빼고 현재 접평면으로 투영합니다. `engine/source/engine/resol.F`와 `engine/source/interfaces/int07/i7for3.F`의 `DT12`는 직전 속도 갱신 구간으로, 직전 두 시간 증분의 합을 2로 나눈 값입니다. 활성화 순간에는 0이고 그 다음에는 첫 활성 증분의 절반입니다. $k_s$는 자동 강성에서 $2k_0$, 절대 강성에서 $k_0$입니다. 면 번호와 접촉 방향이 같은 이력만 이어받습니다. 분리하면 이력을 지우고 동시 접촉이 4개를 넘으면 오류로 중단합니다.

두 방식 모두 접선력 크기를 $\mu|F_n|$로 제한합니다. $f=F_n n+f_t$에 대해 면 절점의 반력은 $-N_a f$입니다. 합력은 0이고 수직력의 합모멘트도 0입니다. 유한한 거리에서 마찰에 의한 모멘트 $(x_s-q)\times f_t$는 남습니다.

### 14.3 시간 증분과 검증 범위

절점 강성은 종속 측에 $K=\max(k_0r^2+c_n/\Delta t_{old},c_t/\Delta t_{old})$, 면의 각 절점에 $|N_a|K$를 더합니다. 첫 주기에는 역시간 항을 0으로 둡니다. 증분 마찰의 $c_t$는 0입니다. 절점 상한 $\mathrm{CFL}\sqrt{2m_i/K_i}$와 접근 상한 $d/(-2v_n)$을 요소 상한과 함께 적용합니다.

두 물체가 모두 움직일 때 명시적 감쇠가 에너지를 주입하지 않도록 $k\Delta t^2+2c\Delta t=2m_i$의 양의 근에도 CFL 계수를 적용합니다. 여기서 $k,c$는 각 쌍에서 더 큰 방향별 강성과 감쇠를 같은 가중치로 합산한 값입니다. 수직 상대 운동의 각진동수는 $\omega_t=\sqrt{k_0 r^2/m_{eff}}$입니다. $1/m_{eff}$는 자유 병진 방향에 투영한 종속 절점의 역질량과 각 면 절점의 역질량에 $N_a^2$을 곱한 값의 합입니다. 선형 접촉은 $\omega_t\Delta t\le 1$로 제한합니다. TYPE7은 압축·반발 중 강성이 바뀌므로 한 주기를 약 63개 이상의 증분으로 분해하도록 $\omega_t\Delta t\le 0.1$을 적용합니다. 이는 안정 한계 안에서도 발생하는 적분 오차를 줄이기 위한 정확도 조건입니다.

감쇠 안정 한계는 $\sqrt{m_i}/\sqrt{k}$와 $c/\sqrt{m_i}$를 이용해 계산합니다. $c/\sqrt{m_i}$와 $\sqrt{2k}$ 중 큰 값으로 식을 나누면 제곱할 비가 1 이하가 되어 $c^2$나 $2m_i k$를 직접 계산할 때의 범위 오류를 피할 수 있습니다.

먼저 현재 위치에서 모든 접촉력과 강성을 조립합니다. 요소와 접촉의 시간 상한 $H$를 구한 뒤, 합력으로 양쪽 절점의 이동을 예측하고 새로 접근하는 면을 다시 탐색합니다. 두 번째 탐색에서는 시간 증분만 제한하며 힘이나 마찰 이력을 중복 갱신하지 않습니다.

회전하거나 변형되는 면에서는 최근접점이 바뀔 수 있습니다. 형상 함수가 음이 아니고 합이 1이므로 모든 꼭짓점에 대해 구한 $b=\min_a n\cdot(x_s-x_a)$가 양수이면 면 전체의 이격 거리 하한입니다. $b\ge d/2$이면 이 방향의 접근 속도와 속도 증가량의 최댓값을 각각 $S,G$로 둡니다. 그 외에는 $b=d$로 놓고 꼭짓점별 상대속도와 그 변화량의 크기로 한계를 구합니다. 강체벽이 위치를 보정할 수 있는 범위 $P+hV$까지 포함하여 $0<h\le H$에서 $P+h(S+V)+h^2G/H\le b/2$가 되도록 제한합니다. 정지 평면에 평행하게 미끄러지면 수직 접근 속도는 0입니다.

강체벽 보정량은 자유 방향으로 투영한 법선의 길이 제곱 $q$와 마찰계수 $\mu$를 사용해 예상 관통량의 $\sqrt{q+\mu^2}/q$배 이내로 잡습니다. 여러 벽은 앞선 벽의 보정 범위를 포함해 순서대로 계산합니다. 초기 관통만으로도 허용 범위를 소진하면 안전한 증분을 정할 수 없어 중단합니다. 실제 반력과 일은 증분을 확정한 후 한 번만 더합니다.

시간은 보상 합산으로 누적합니다. 안정 조건이 증분을 줄이지 않았고 다음 경계까지 배정도 한 칸만 남으면 저장한 경계 시각을 사용합니다. 서로 다른 경계는 각각 처리하며 활성 반스텝의 충격량만 반영합니다. 마지막 동기화에서 처음 활성화한 마찰의 경과 시간은 0입니다. 종료 시에는 직전 반스텝에 필요한 힘을 조립한 뒤 마찰 이력을 지웁니다.

`energy_balance_ratio`가 1이면 계산한 충격량의 일과 운동에너지 변화가 일치합니다. 이때도 시간 이산화 때문에 실제 역학적 에너지가 달라질 수 있습니다. 비감쇠 TYPE7의 탄성 위치에너지는 $0<d<g$에서 $U(d)=k_0g^2[d/g-1-\ln(d/g)]$이고 $d\ge g$에서 0입니다. 최대 압축 시의 $U$와 반발 후 자유 비행 운동에너지를 각각 초기 운동에너지와 비교합니다. 위치 시각 $t$와 저장 속도 시각 $t-\Delta t_{old}/2$가 달라 압축 중 두 에너지를 그대로 더하면 $O(\Delta t)$ 오차가 생깁니다.

`energy_buf[5:7]`은 수직·마찰 충격량과 반스텝 전후 평균 속도의 내적을 양쪽 절점에서 배정도로 누적합니다. 압축 중 음의 수직 일은 반발할 때 회복될 수 있습니다. 에너지 수지와 별도로 운동량과 최소 간격을 확인해야 합니다.

OpenCourant 근거는 `starter/source/interfaces/inter3d1/i7sti3.F`, `starter/source/interfaces/interf1/definter.F`, `engine/source/interfaces/int07/i7for3.F`와 `i7ass3.F`, `engine/source/time_step/dtnoda.F`입니다. `tests/test_m9_native.py`는 같은 덱의 운동에너지 이력과 반발 후 질량중심을 비교합니다. FRICT41 축소 덱은 지원하지 않는 `/CLOAD` 대신 비스듬한 초기 속도를 주고 고정판을 면내에서 옮겨 네이티브 삼각 분할의 경계를 피합니다. BOULE1V4에는 미지원 `/IMPVEL`과 중첩 절점 그룹이 있습니다.

### 14.4 다요소 접촉 벤치마크

`examples/m9_contact.py`의 세 모델은 kg·m·s 단위를 씁니다. `tests/test_m9_benchmarks.py`에서 CPU와 CUDA의 배정도 위치, 속도, 접촉력, 요소 활성 상태와 에너지 수지를 매 증분 비교했습니다. 아래 값은 이 격자에서 관측한 동적 응답입니다.

| 사례 | 관측 결과 |
|---|---|
| 18개 육면체 블록과 32개 고정 쉘, 마찰계수 0.25 | 점성·증분 마찰 모두 하중이 걸린 채 경계를 36회 통과했습니다. 순서대로 최소 이동량은 25.289·25.291 mm, 마찰 일은 −11.3150·−11.3095 J입니다. 최소 이격 거리는 0.9868 mm 이상이며 에너지 수지 비의 최대 편차는 0.0013% 미만입니다. |
| 원통형 압입자 36개 요소와 자유 평판 48개 요소 | 선형·쌍곡선 법칙에서 중앙은 각각 2.900·2.883 µs, 최외곽은 12.500·12.554 µs에 처음 접촉했습니다. 21개 절점 모두 접촉했고 이격 거리 하한은 0.7966 mm 이상입니다. 최대 선운동량 변화는 5.33×10⁻¹⁵ kg·m/s, 최종 에너지 수지 비는 0.999406·1.000117입니다. |
| 12개 육면체 충격체와 가장자리를 고정한 Johnson–Cook 쉘 36개, `Idel=2` | 중앙 4개가 31.86–33.26 µs에 세 차례에 걸쳐 파괴됐습니다. 총 6개가 삭제됐고 첫 삭제 이후 접촉력은 0입니다. 200 µs에 충격체 후단은 남은 판 아래로 3.631 mm 벗어났습니다. 삭제된 질량의 운동에너지는 수지에서 빠집니다. |
| OpenCourant 사선 충돌, 육면체 18개와 고정 쉘 24개 | `/INTER/TYPE7` 자동 간격·강성과 마찰계수 0.2를 썼습니다. 초기 운동에너지 기준 최대 운동·내부에너지 이력 오차는 각각 0.321%와 0.264%입니다. 마찰 소산은 OpenCourant 4.02131 J, mini-explicit 4.01882 J입니다. |

압입 시험은 접촉 영역이 넓어지는 순서를 검증합니다. 이 격자에서는 35 µs에 아워글라스 에너지가 초기 운동에너지의 약 21%이므로 헤르츠 접촉압의 정량 검증에는 쓰지 않습니다. 사선 충돌은 네이티브 삼각 분할 경계를 피하도록 블록을 X 방향으로 2 mm 옮겼습니다. `tests/test_m9_native.py`는 덱마다 OpenCourant를 한 번 실행하고 CPU·CUDA의 단정도·배정도 결과를 비교합니다. 고정판의 운동량이 0이므로 전체 운동량을 적분해 충격체 질량중심 궤적을 구하고 마지막 애니메이션 좌표로도 확인합니다. 자유 이동 거리 기준 최대 X·Z 오차는 각각 0.0156%와 0.1260%입니다.

## 15. M10 얇은 쉘의 자기 접촉

### 15.1 직접 연결과 양면 접촉

`/INTER/TYPE7`의 종속 절점과 주면 꼭짓점이 겹치면 자기 접촉을 선택합니다. Python에서는 `PenaltyContact(..., self_contact=True)`로 지정합니다. 주면은 각각 유일한 `tri3` 또는 `shell4` 부모의 둘레를 따라야 합니다. 중복 면·꼭짓점과 뒤틀린 연결 순서는 거부합니다. `Igap`, `Idel`, `Inacti`의 명시적 기본값 1000과 `Irem_i2=3`은 입력 기본값 0으로 정규화합니다. `Irem_gap=0,1`에 같은 직접 연결 규칙을 씁니다.

조밀 절점 $i$의 제외 집합은 $E_i=\{s\mid i\in\mathrm{conn}(s)\}$입니다. 삼각형의 빈 네 번째 칸은 세지 않습니다. 한 변 너머의 면은 접히면서 실제로 닿을 수 있으므로 이 집합을 이웃으로 확장하지 않습니다. 초기 단정도 좌표 검사, 후보 탐색, 공유 경계 중복 제거, 이동 중 시간 증분 제한, 힘·마찰 계산에 같은 규칙을 적용합니다. 따라서 자체 꼭짓점의 거리 0이 특이점으로 오인되지 않습니다. 연결되지 않은 면과의 거리가 실제로 0이면 해당 종속 절점을 비활성화하고 경고와 건수를 보고합니다.

양면 접촉에서 면 법선의 부호는 투영점에서 종속 절점으로 향하도록 정합니다. 가장 큰 가중치의 꼭짓점 $b$를 기준으로 $v_{rel}=(v_s-v_b)-\sum_{a\ne b} N_a(v_a-v_b)$를 배정도로 계산합니다. 보간 전 각 항을 법선에 성분별로 곱해 절댓값을 합한 양을 $M$이라 둡니다. 정규화한 두 국소 접선의 외적 크기를 $A_*$라 하면 법선 구성의 반올림 오차 척도는 $\eta=32\epsilon_{64}/A_*$입니다. 형상함수의 절대 오차 상한을 $\delta w$라 하면 $|v_n|\le\eta M+\eta_n\|v_{rel}-v_n n\|+\delta w\sum_{a\ne b}|(v_a-v_b)\cdot n|$이면 접근 속도를 0으로 처리합니다. 마지막 항은 가중치가 정확히 0인 경계에서도 필요합니다. 투영 영역 밖에 있음이 확실한 꼭짓점은 제외합니다. 내부 투영은 $\eta_n=\eta$이고 변이나 꼭짓점에서 잔차를 정규화하면 거리 오차를 거리로 나눈 값을 씁니다. 실제 접근 속도 $-1.317089\times10^{-9}$ m/s는 접근 분기를 유지합니다.

공유 경계에서는 국소 접선의 역기저로 좌표 반올림이 투영점과 법선에 미치는 영향을 계산합니다. 단정도 좌표마다 인접 표현값까지 거리의 절반을 사용해 두 법선이 가까워질 수 있는 범위를 구합니다. 공유 꼭짓점의 변위는 두 면에 동시에 적용됩니다. 이 범위를 넘어선 꺾임에는 두 반력을 유지합니다. 같은 평면에서 거리 차이가 오차 상한의 합을 넘으면 가까운 면이 담당합니다. 거리가 구분되지 않으면 내부 투영을 우선하고, 동률이면 공유하지 않는 절점의 최소 번호로 정합니다.

후보 면 꼭짓점의 경계 상자까지 거리를 $D$, 예측 구간 동안 벽 보정을 포함한 최대 상대 이동량을 $T$라 둡니다. $D>\max(g+T,2T)$가 반올림 여유를 두고 성립하면 간극 진입이 불가능하고 이격 거리의 절반 이상이 남습니다. 이때만 자기 접촉의 정밀 투영을 생략합니다. 나머지 후보는 §14의 투영과 시간 증분 제한을 거칩니다.

### 15.2 삭제와 저장량

`Idel=2`에서 삭제 신호가 있으면 첫 접촉 평가는 힘과 이력을 갱신하지 않습니다. 모든 블록에서 기저 질점과 활성 요소의 질량·회전 관성을 다시 조립하고 고립 절점을 정리합니다. 부모 활성 상태를 면에 반영한 뒤 최초 연결 수가 양수이고 현재 연결 수가 0인 종속 절점을 제외합니다. 비활성 면을 가리키는 증분 마찰 슬롯을 비우고 BVH를 재구축합니다. 갱신된 질량으로 한 번만 힘·감쇠·강성과 접촉 일을 반영합니다. `Idel=0`은 접촉 정의를 유지합니다.

절점 $N$개, 유효 꼭짓점 출현 횟수 $K$인 인터페이스마다 `excluded_csr_indptr`와 `excluded_csr_indices`가 각각 $8(N+1)$, $4K$ 바이트를 차지합니다. 두 배열은 초기화 시 한 번 전송합니다. 삭제 후에는 `seg_active`를 조회하므로 CSR 행을 다시 만들지 않습니다. 법선력과 마찰력은 배정도로 절점에 조립해 각각 $24N$바이트를 사용합니다. 시간 경계의 직전 힘에도 같은 크기가 필요합니다. 운동 방정식에는 두 힘의 합을 한 번만 해석 정밀도로 변환해 더합니다. 충격량의 일은 반스텝 전후의 실제 저장 속도와 배정도 힘으로 계산합니다. 순차 생성되는 BVH의 임시 공간은 최댓값만 필요합니다.

삭제 시 마지막으로 승인된 재료 일과 그 전까지의 아워글라스 일은 누적 이력에 남습니다. 삭제 순간 응력과 아워글라스 상태가 초기화됩니다. 생존 요소만 집계한 수지에서는 제거된 운동에너지와 누적 내부 일·아워글라스 일을 복원합니다. 전역 이력에는 제거된 운동에너지만 더합니다. 탄성 제하 에너지와 아워글라스 스프링 에너지는 각각 누적 일의 일부이므로 따로 더하면 중복됩니다.

### 15.3 집중하중과 일

한 절점에서 곡선이 겹치면 $F_i=\mathrm{round}_{\rm work}(\sum_c s_c(t) f_{ic})$로 둡니다. 합은 배정도로 계산하고 적분과 외부 일 $\Delta W_{ext}=\sum_i F_i\cdot(\Delta t\,v_i^{new})$에 같은 외력을 씁니다. 초기 속도 1 m/s, 질량 1 kg, 첫 증분 1 s에서 $2^{20}+1/32-2^{20}$ N의 합은 0.03125 N입니다. 첫 가속도 갱신은 반 증분이므로 속도는 1.015625 m/s이고 외부 일은 0.03173828125 J입니다. 반스텝 운동에너지와 전 증분 일에는 $O(\Delta t)$의 시각 차이가 있습니다.

운동에너지는 $u=\sqrt m\,v$에 대해 $(u/2)\cdot u$로 계산합니다. $m=2^{-500}$, $F=2^{32}$, $\Delta t=1$인 첫 반스텝에서 $v=2^{531}$이며 운동에너지는 $2^{561}$입니다.

### 15.4 충격량의 시각과 적용 범위

벽 충격량 $J_i$의 저장 시각은 $t_i-\Delta t_{old}/2$입니다. OpenCourant의 출력 운동량과 맞추기 위해 내부 시각에서는 $J(t_i)=J_i+(J_{i+1}-J_i)\Delta t_{old}/(\Delta t_{old}+\Delta t_{next})$를 씁니다. 첫 구간은 충돌 전 0에서 시작하고 마지막은 실제 측정값을 유지합니다.

[사각 튜브 비교](m10_tube.md)에서 CPU 배정도의 자유 증분 최대 반력 오차는 12.8730%, 전체 곡선 L₂는 12.8955%입니다. 두 솔버를 80 ns로 맞추면 각각 0.0427%, 13.9014%입니다. 별도 선형 경화 조건은 17.4947%로 판정 한계 15%를 넘습니다. 절점 속도는 벽 구속 직후의 값이 섞이지 않도록 두 솔버에서 같은 구간의 변위 차로 구했습니다.

이 절의 TYPE7 자기 접촉은 일정 간격의 단방향 절점–쉘 접촉입니다. 거리 기반 제외, 가변 간격 및 유한 질량 이동벽은 지원하지 않습니다.

대조한 OpenCourant 경로는 `starter/source/interfaces/interf1/definter.F`, `engine/source/interfaces/intsort/inter7_candidate_pairs.F90` 227–247, 309–334행, `engine/source/interfaces/int07/i7cor3.F`, `engine/source/interfaces/int07/i7dst3.F`, `engine/source/interfaces/int07/i7for3.F`, `engine/source/interfaces/interf/check_surface_state.F` 166–204행 및 `engine/source/interfaces/interf/check_nodal_state.F`입니다. OpenCourant의 삼각 분할 가중치와 여기서 쓰는 쌍선형 사각형 투영은 굽은 면에서 달라질 수 있습니다.

## 16. M10.5a 대칭 선형 면 접촉

### 16.1 탐색 방향과 부호

두 면이 서로소이면 A의 절점을 B의 면에, B의 절점을 A의 면에 투영합니다. 단일 면이나 절점 그룹과 주면을 지정한 경우에는 한 번만 탐색합니다. 같은 면 번호를 두 번 쓰면 경고 후 단일 면으로 처리합니다. TYPE24는 같은 집합에 동시에 속한 절점과 면을 제거하고, TYPE25는 반대 집합에 속한 쌍을 남깁니다. 두 판정은 일부만 겹치는 집합에서 달라지므로 이런 입력을 거부합니다.

외피를 자동 추출할 때는 선택한 요소 사이의 내부 면을 지웁니다. 명시한 면은 입력 순서를 따릅니다. 꼭짓점과 같은 부모 솔리드의 모든 절점은 그 면의 후보에서 빠집니다. 쉘은 중립면 기준으로 한쪽만 고릅니다. 같은 물리 면을 뒤집어 다시 조립하지 않습니다.

사각형은 중심과 각 변이 만드는 네 삼각형에서 최근접점을 구합니다. 선택한 삼각형의 무게중심 좌표를 $(L_A,L_B,L_C)$라 하면 각 꼭짓점에 $L_A/4$를 배분하고 선택한 변의 양 끝에 각각 $L_B,L_C$를 더합니다. 삼각형은 세 절점의 무게중심 좌표를 그대로 씁니다. 굽은 사각형에서는 중심과 꼭짓점을 잇는 내부 선분도 검사합니다. 인접 면이 같은 점을 소유하려 할 때는 거리와 연결 순서로 하나를 고릅니다.

솔리드 면 뒤에서 법선의 발이 경계를 벗어나면 평면을 연장해 하중을 주지 않습니다. 양쪽이 같은 방향으로 구속된 경우에는 공통 자유도에 투영한 법선을 따라 그은 직선이 변형된 면 안에서 만나는지 확인합니다. 교점이 있으면 그 점으로 반력을 전달합니다.

두 솔리드의 법선이 서로 마주 본다는 사실만으로는 가장자리의 관입을 판정할 수 없습니다. 두 투영이 모두 유효한 면을 벗어나면 그 모서리 사이에 별도 스프링을 만들지 않습니다. OpenCourant는 `engine/source/interfaces/int24/i24dst3.F:1177–1300`에서 삼각형 경계 구역을 따로 처리합니다.

쉘 자유단에서는 중립면과 같은 높이에서도 가장자리의 최근접점에서 종속 절점으로 향하는 방향을 쓰고, 간격에서 두 점의 거리를 뺍니다. 이 둥근 경계에서는 반력의 작용선이 두 점을 지나므로 마찰이 없을 때 모멘트가 남지 않습니다. 이는 OpenCourant의 날카로운 경계와 다른 선택입니다. `engine/source/interfaces/int25/i25dst3_3.F:193–248`의 45° 제한은 이웃 법선 보간에 적용됩니다. 이 각도로 접촉을 끊지 않습니다.

솔리드 주면은 변을 공유하는 면들을 하나의 외피로 묶습니다. 후보까지의 거리 안에서 BVH로 같은 외피를 다시 탐색하므로 여러 층 떨어져 꼭짓점을 공유하지 않는 면도 검사합니다. 종속 절점이 더 가까운 면의 바깥에 있으면 그 면이 하중을 받지 않아도 뒤쪽 벽의 관입을 배제합니다. 이때 쉘 두께를 빼기 전의 부호 있는 거리를 씁니다. 서로 분리된 외피는 각각 힘을 전달합니다. 쉘 주면은 접혀서 서로 닿을 수 있으므로 꼭짓점을 공유하는 면만 소유권을 비교합니다.

솔리드 종속 절점은 살아 있는 외피의 방향으로 마주 보는 쌍을 고릅니다. 양면 쉘과 독립 질점에는 이 방향 제한이 없습니다. 정렬된 블록의 옆면이 정확히 일치하면 그 자체로 외부에 있다는 증거가 되지 않습니다. 단정도 변환으로 활성 쌍이 달라지면 초기 검사에서 상태 8로 거부합니다. 같은 쌍이 활성일 때도 단위 법선 차이의 크기나 원래 관입량에 대한 상대 오차가 $10^{-4}$를 넘으면 거부합니다. 강성이 일정하면 관입량의 상대 오차가 곧 탄성력 크기의 상대 오차입니다.

- TYPE24는 각 쉘 꼭짓점을 $x'_j=x_j+(g_s+g_{m,j})\hat n_j$로 옮깁니다. $\hat n_j$는 살아 있는 인접 면 법선의 면적 가중 평균입니다. 이동한 면에서 $BBB=(x_s-x_A)\cdot\hat n$이고 $p=\max(0,-BBB)$입니다.
- TYPE25는 $g=g_s+\sum H_jg_{m,j}$로 보간합니다. $BB=(x_5-x_s)\cdot n$이 양수이면 $p=\max(0,g+BB)$이고, 그 외에는 $p=\max(0,g-\|x_s-x_p\|)$입니다.

굽은 사각형의 최근접점이 내부 선분에 놓이면 그 점과 종속 절점을 잇는 직선에 맞춰 법선을 정하고 거리에는 면의 방향에 따른 부호를 붙입니다. 거리가 같은 삼각형이 여럿이면 유효한 내부 투영을 우선합니다. 그래도 같으면 각 변의 두 전역 절점 번호를 작은 순으로 정렬한 뒤 사전순으로 가장 앞선 쌍을 고릅니다. 따라서 연결 순서를 순환시켜도 같은 변을 선택합니다.

TYPE24 쉘에서는 먼저 이동한 면에 투영합니다. 투영점이 안쪽이면 이동한 면에서 구한 관입량을 유지하고 종속 절점을 지나는 법선과 실제 중립면의 교점에서 반력 가중치 $H_j$를 구합니다. 법선이 패널을 벗어나면 법선에 수직인 평면으로 투영한 패널 경계에서 가장 가까운 점을 찾아 그에 대응하는 중립면 점으로 힘의 작용선을 맞춥니다. 이동한 면 바깥에서는 경계의 가중치로 구한 중립면 점까지의 거리와 보간한 간격으로 관입량을 계산합니다. 이 규칙은 자유단과 굽은 접합부에 모두 적용합니다.

두 경우 모두 $(x_s-\sum_j H_j x_j)\times F_n n=0$입니다. 같은 가중치로 속도와 질량을 보간하고 병진력의 일을 계산합니다. 별도 회전 모멘트는 가하지 않습니다. 유효한 힘 방향을 정할 수 없으면 상태 8로 중단합니다.

쉘 반간격은 연결된 반두께의 최댓값에 배율과 상한을 적용한 값입니다. 탐색을 뒤집어도 `Gap_max_s`는 종속 절점에, `Gap_max_m`은 주면에 적용합니다. 솔리드 자체의 반간격은 0입니다. 쉘 종속 절점이 양의 간격을 갖더라도 솔리드 주면의 바깥 법선과 뒷면 탐색 한계 $0.45V/A$는 그대로입니다. 이 값은 서로 마주 보는 평행 외피의 중간면에 이르기 전에 탐색을 끝내는 구현상의 한계입니다. 활성 쌍이 남은 깊이를 한 증분에 건너뛰지 않도록 이동량을 제한합니다. 더 이상 유효한 증분을 표현할 수 없으면 상태 7로 중단합니다.

### 16.2 강성과 감쇠

주면 강성은 솔리드에서 $a=S_{\rm fac}K_{\rm bulk}A^2/V_{\rm int}$, 쉘에서 $a=S_{\rm fac}tE$입니다. 육면체는 중앙 야코비안 체적을 씁니다. 사면체의 절점을 $(a,a,b,b,d,c,c,d)$로 늘려 같은 식에 넣으면 체적의 크기가 실제 체적의 1.5배입니다. 접촉 강성에만 이 값을 쓰며 질량·방향 검사·탐색 깊이에는 실제 체적을 씁니다.

| 강성 모드 | 자동 쌍 강성 |
|---|---|
| 0, 1 | $a$ · 활성 종속 절점의 계수는 무차원 1 |
| 2 | $(a+b)/2$ |
| 3, 4 | 각각 $\max(a,b)$, $\min(a,b)$ |
| 5 | $ab/(a+b)$ |

모드 2–5의 $b$는 종속 절점에 연결된 요소로 계산합니다. 솔리드 요소 $e$의 실제 체적을 절점 수로 나눈 값을 $v_e$, 그 합을 $V_n$이라 두면

$$
b=S_{\rm fac}\left[\frac{\sum_e K_e v_e}{\max(10^{-30},V_n)}(2V_n)^{1/3}
+\frac{\sum_i E_i t_i}{\max(1,N_{\rm shell})}\right].
$$

두 번째 항은 연결된 쉘의 $Et$ 산술평균입니다. 초기 강성의 근거는 OpenCourant `starter/source/elements/solid/solide/sbulk3.F:90–101,126–145`, `elements/initia/spmd_msin.F:237–244,434–442`, `interfaces/inter3d1/asstifi.F:46–50`입니다. 자동 강성은 쌍별 상·하한을 적용한 뒤 한 번만 절반으로 줄입니다. TYPE24 모드 0·1에서 0이 아닌 상·하한은 입력 오류입니다. Python에서 절대 강성을 지정하면 그 값이 곧 $k$입니다. 쌍별 탄성에너지는 $kp^2/2$이며 접촉 일과 별도로 보관합니다.

`Idel=2`에서 살아 있는 쉘만 세어 평균 강성과 간격을 다시 구하는 것은 mini-explicit의 규칙입니다. OpenCourant `engine/source/interfaces/interf/check_surface_state.F:172–195`에서 면의 비활성화는 확인했지만, 남은 절점의 `STFNS` 재계산 여부는 확인하지 못했습니다. 삭제할 쉘의 절점이 솔리드에도 연결되어 있으면 모든 강성 모드에서 입력을 거부합니다.

$$
m_m=\sum_j H_jm_j,\quad m_r=\frac{m_sm_m}{m_s+m_m},\quad
c_n={\rm VisS}\sqrt{2km_r},\quad F_n=\max(0,kp-c_nv_n),\quad F_s=F_n n+F_t .
$$

두 질량 중 하나가 0이면 환산 질량도 0으로 둡니다. 상대속도는 $v_s-\sum_j H_jv_j$입니다. 관입한 동안에만 감쇠가 작용합니다. 주면 절점의 반력은 $-H_jF_s$이고 $\sum H_j=1$입니다. 마찰은 미끄럼 반대 방향으로 $\min(\sqrt{2km_r}\|v_t\|,\mu F_n)$만큼 작용합니다. 정지 시에는 0입니다. 두께가 있는 면의 접선력은 두 작용점의 차이에 따른 모멘트를 남길 수 있습니다.

mini는 비접착 접촉을 가정합니다. 반발 중 감쇠력이 탄성력을 넘으면 법선력과 마찰력을 모두 0으로 제한합니다. OpenCourant의 기본 `IVIS2=1` 분기는 이 인장 제한 없이 감쇠를 더합니다. `engine/source/interfaces/int24/i24for3.F:637–644,715–742,966–968`과 `int25/i25for3.F:335–344,410–433,717–719`에서 확인할 수 있습니다. 기본 마찰도 `MODFR=2`, `IFQ=10`으로 이전 접선력에 증분을 더합니다. mini는 현재 속도만 사용합니다.

안정 시간 증분에는 양쪽 절점에 합산한 강성·감쇠로 $k\Delta t^2+2c\Delta t=2m$의 양의 근을 적용합니다. 힘과 일의 저장 시각은 §14와 같습니다. OpenCourant의 초기 미소 관입 보정, 이웃 법선 보간 및 이전 강성·관입 이력을 이용한 불연속 완화는 재현하지 않습니다. 지속적으로 미끄러지는 시험에서 마찰 소산량을 비교했습니다. 정지와 미끄럼 사이의 전환 및 네이티브 접선력 이력과의 동등성은 확인하지 못했습니다.

### 16.3 마찰이 없는 닫힌 경로의 일

**P0-2 · RECORD** · 두께와 강성이 일정한 평판에서는 접근, 미끄럼, 분리, 복귀를 거친 순일이 0입니다. 접합부에서는 간격이나 면의 방향이 바뀌므로 같은 결과를 보장할 수 없습니다. OpenCourant의 선형 접촉 분기(`engine/source/interfaces/int24/i24for3.F:431–446,966–968,3452–3466`, `int25/i25for3.F:333–343,717–719,3197–3211`)처럼 mini는 탄성력을 법선 방향으로만 가합니다. $kp^2/2$를 미분할 때 생기는 간격 변화에 따른 접선력 $-kp\nabla_s g$와 이웃 면의 법선 변화에 따른 힘은 포함하지 않습니다.

감쇠와 마찰을 끄고 각 구간을 512등분해 모든 절점의 일을 사다리꼴 공식으로 적분했습니다. mini에서 TYPE24의 30° 접합부에 접근해 펴고 분리한 뒤 원상 복귀했을 때 순일은 +1.4666e-4 J였습니다. TYPE25에서 두께가 0.125 m에서 0.250 m로 바뀌는 경계를 따라 미끄러진 뒤 분리해 복귀했을 때는 +6.3477e-5 J였습니다. 두 경로 모두 시작과 끝의 접촉 위치에너지는 0입니다. TYPE25에서 담당 면의 강성이 달라지는 경계를 가로질러 2e−8 m 이동하면 횡력이 0이어도 $kp^2/2$의 합이 0.000366031203 J에서 0.000608031270 J로 뜁니다. 같은 경로의 네이티브 순일은 확인하지 못했습니다.

`EnergyHistory`는 속도를 갱신할 때 양쪽 절점에서 $W_{\rm contact,n}=\sum F_n\cdot\Delta x$를 누적하고 에너지 수지에서 뺍니다. 여기서 $\Delta x$는 갱신 전후 평균 속도에 해당 속도 증분의 시간 간격을 곱한 값입니다. 이산 에너지 수지에 접촉 일이 반영되어도 접합부에서 발생한 양의 순일은 남습니다.

## 17. M10.5b TYPE11 쉘 모서리 접촉

`/INTER/TYPE11`은 `/LINE/EDGE`로 지정한 두 선에서 공통 절점이 없는 모서리 쌍마다 독립적인 페널티 스프링을 둡니다. 서로 다른 쌍의 최근접점이 같은 꼭짓점에 모여도 각 쌍의 강성과 마찰 이력을 유지합니다. OpenCourant는 주선 번호를 생략하거나 같은 선을 지정한 자기 접촉에서 한 쌍을 한 번만 계산합니다. mini는 두 선이 일부 겹칠 때도 양방향으로 찾을 수 있는 쌍을 한 번만 조립합니다. 근거는 `starter/source/interfaces/int11/hm_read_inter_type11.F:317–329`와 `engine/source/interfaces/intsort/i11trivox.F:556–597`입니다.

`Idel=2`이면 접촉 모서리를 공유하는 부모 요소가 하나라도 삭제될 때 해당 모서리의 모든 접촉을 끝냅니다. 선택에 포함되지 않은 이웃 요소도 실제 모서리를 공유하면 부모입니다. 삭제로 드러난 내부 모서리는 처음 정한 선에 추가하지 않습니다. 근거는 `engine/source/interfaces/interf/find_edge_inter.F:315–325,375–428,453–488`과 `check_edge_state.F:129–146,200–221`입니다.

### 17.1 두 선분의 최근접점

종속 모서리의 끝점을 $S_1,S_2$, 주 모서리의 끝점을 $M_1,M_2$라 둡니다. 각 쪽 **첫 절점**의 가중치가 $a,b$입니다. 양쪽 모두 같은 보간식으로 위치와 속도를 구합니다.

$$
x_s=aS_1+(1-a)S_2,\qquad x_m=bM_1+(1-b)M_2,\qquad
\min_{0\le a,b\le1}\|x_s-x_m\|^2.
$$

$u=S_1-S_2$, $v=M_1-M_2$, $r=S_2-M_2$, $q=u\times v$로 놓으면 내부해는 다음과 같습니다.

$$
b=\frac{(u\times r)\cdot q}{q\cdot q},\qquad
a=-\frac{u\cdot(r-bv)}{u\cdot u}.
$$

두 가중치가 모두 열린 구간 $(0,1)$에 있으면 잔차 $\delta=r+au-bv$는 두 모서리에 수직입니다. 경계에서는 고정된 끝점에서 상대 선분에 내린 수선의 발을 선분 안으로 제한합니다. 예를 들어 $a=0$이면 $b=\operatorname{clip}_{[0,1]}(r\cdot v/(v\cdot v))$입니다. 거의 평행할 때는 외적과 내적의 반올림 오차를 보상해 가중치를 구합니다. 평행한 두 선분의 최솟값이 여러 곳에서 같으면 끝점 좌표로 순서를 정해 절점 번호를 바꾸거나 양쪽을 맞바꾸어도 같은 위치를 선택합니다.

가중치와 법선의 부호는 OpenCourant `engine/source/interfaces/int11/i11dst3.F:126–175`를 따릅니다. 거리 $d=\|\delta\|$와 법선 $n=\delta/d$에는 구한 최근접점을 그대로 사용합니다. 초기 길이가 0인 모서리는 입력 단계에서 거부합니다. 실행 중 모서리가 붕괴하거나 두 선분이 정확히 교차하는 등 거리가 너무 작아 법선을 정할 수 없으면 상태 11로 중단합니다.

단정도 해석을 시작할 때는 변환한 좌표와 원래 배정도 좌표로 최근접점을 각각 구합니다. 반올림으로 접촉 여부나 특이점 제거 판정이 바뀌거나, 접촉 중인 쌍의 거리·압축량·법선·가중치 오차가 허용 범위를 넘으면 입력을 거부합니다.

### 17.2 TYPE11의 일정 간격과 쌍곡선력

모서리의 두 끝점을 모두 포함하는 쉘 중 삼각형이 있으면 삼각형을 우선합니다. 같은 종류 중에서는 가장 두꺼운 쉘을, 두께가 같으면 자동 강성이 가장 큰 쉘을 선택합니다. 이 물성 선택에는 사각형의 대각선도 포함됩니다. 근거는 `starter/source/interfaces/inter3d1/i11coq.F:68–153`과 `i11sti3.F:199–231,266–293`입니다.

`GAPmin`이 양수이면 그 값을 간격 $g$로 씁니다. 0이면 각 선에서 모서리마다 선택한 쉘의 두께를 한 번씩 세어 평균 $\bar t$를 구합니다. 양쪽의 $\min(\bar t,\ell_{\min}/2)$를 평균한 값이 $g$입니다. $\ell_{\min}$은 각 선의 가장 짧은 초기 모서리 길이입니다. 자동 강성은 각 쪽의 두께 $t$와 영률 $E$로 $K_e=S_{\rm fac}tE$를 계산한 뒤 두 강성을 직렬로 합칩니다.

$$
K=\operatorname{clip}_{[K_{\min},K_{\max}]}
\left(\frac{K_s K_m}{K_s+K_m}\right).
$$

`Istf=0`은 5로 해석합니다. `Istf=1`에서는 양쪽에 각각 `Stfac`를 강성으로 배정하고 상·하한을 해제합니다. 쌍 강성은 `Stfac`의 절반입니다. 예를 들어 모서리당 400 N/m를 입력하면 $K=200$ N/m이고 접촉 직후 탄성력의 기울기는 100 N/m입니다. 근거는 `starter/source/interfaces/int11/hm_read_inter_type11.F:355–388`, `inter3d1/i11sti3.F:219–231,281–293,578–647`과 `engine/source/interfaces/int11/i11cor3.F:116–138`입니다. mini는 두 양의 강성 중 작은 값을 큰 값으로 나눈 비를 사용해 곱셈의 오버플로를 피하고 강성 분모에 절대 하한을 두지 않습니다.

Starter와 작업 단위가 다르면 `GAPmin`은 길이, `dtmin`·`Tstart`·`Tstop`은 시간, `Stmin`·`Stmax`는 힘/길이로 환산합니다. `Stfac`는 `Istf=1`일 때만 힘/길이로 환산합니다. `hm_cfg_files/config/CFG/radioss2024/INTER/inter_type11.cfg:204–227,396–413`에 차원과 카드 순서가 정의되어 있습니다.

먼저 전체 간격으로 $p=\max(0,g-d)$를 구합니다. 이어서 힘, 시간 증분과 특이점 판정에 $g'=0.9g$를 사용합니다. $p>0$이고 제거 조건에 이르기 전의 비율 $R$, 탄성력의 크기, 접선 강성과 탄성 위치에너지는 다음과 같습니다.

$$
R=\frac{g'}{g'-p},\qquad
F_{\rm el}=\frac{K}{2}Rp,\qquad k_t=\frac{K}{2}R^2,\qquad
U=\frac{K}{2}g'^2\left(R^{-1}-1-\ln R^{-1}\right).
$$

활성 구간 전체에서 $dU/dp=F_{\rm el}$이고 $dF_{\rm el}/dp=k_t$입니다. 예를 들어 $d=0.95g$에서도 압축량은 $0.05g$입니다. `Inacti=0/1000`에서는 초기 겹침도 그대로 하중을 만듭니다. 상대속도의 법선 성분 $v_n=n\cdot(v_s-v_m)$가 음수일 때만 다음 거리 기준을 적용합니다.

$$
\Delta t_{\rm dist}=\frac{g'-p}{-2v_n}.
$$

특이점까지 남은 간격의 비를 $\eta=(g'-p)/g'=(10d-g)/(9g)$라 둡니다. $\eta\le\mathrm{thr}$이면 모서리를 제거합니다. $\mathrm{thr}=1/N$이고 단정도에서는 $N=2000$, 배정도에서는 $N=10^{10}$입니다. 따라서 다음 부등식이 성립할 때만 힘을 계산합니다.

$$
10d>(1+9\,\mathrm{thr})g \quad\Longleftrightarrow\quad B=10Nd-(N+9)g>0.
$$

길이 차를 연달아 빼면 경계에서 유효 숫자를 잃을 수 있습니다. 두 곱을 Dekker 분할로 계산하고 상위 값이 같으면 하위 값까지 비교합니다. 남은 간격도 같은 잔차에서 TwoSum으로 $g'-p=(B+9g)/(10N)$을 구합니다. `dtmin`이 양수이면 거리 또는 강성 기준 증분이 그 값 이하일 때도 제거합니다.

OpenCourant `b86362f3`의 `engine/source/interfaces/int11/i11for3.F:235–291`은 비율이 `< PREC`일 때 제거하고 힘의 분모에 절대 하한 `EM10`을 적용합니다. mini-explicit은 길이 단위에 독립적인 보상 비교를 사용하며 경계의 등호도 제거에 포함합니다. 경계값과 미소 간격에서는 이 차이에 유의해야 합니다.

모든 후보에 대한 제거 판정을 마친 뒤 살아남은 쌍의 힘을 조립합니다. 한 방향으로만 가능한 쌍은 종속 모서리만 제거합니다. 양방향 모두 가능한 쌍은 두 모서리를 함께 제거해 절점 번호에 따라 다른 접촉의 생존 여부가 바뀌지 않도록 합니다. OpenCourant는 `engine/source/interfaces/intsort/i11trivox.F:495–498,558–577,602–604`에서 `IAUTO=1`이면 첫 끝점의 ID로 방향을 정하고, `int11/i11for3.F:237–257,306–349,1464–1476,1498–1523`에서 종속측만 표시합니다.

### 17.3 감쇠, 마찰과 절점별 분배

양쪽 질량은 $m_s=am_{S_1}+(1-a)m_{S_2}$, $m_m=bm_{M_1}+(1-b)m_{M_2}$로 보간하고 $m_*=\min(m_s,m_m)$를 사용합니다. `VIS_S`가 0인 Radioss 입력은 0.05로 정규화합니다. 접근 시 $D=R\sqrt{Km_*}$, 그 외에는 $D=\sqrt{KRm_*}$입니다. Python에서 `vis_n=0`을 직접 지정하면 아래 식의 두 항을 모두 끄고 $D=\sqrt{KRm_*}$를 씁니다.

$$
c_n={\rm VisS}\,D+\frac{0.32m_*\max(0,-v_n)}{g'-p}.
$$

관입 중에만 $F_n=\max(0,F_{\rm el}-c_nv_n)$을 적용합니다. OpenCourant의 기본 감쇠 분기도 `engine/source/interfaces/int11/i11for3.F:367–436`에서 인장력을 제한합니다.

- `Iform=1`은 접선 상대속도 $v_t$에 반대 방향으로 $\min({\rm VisF}\,D\|v_t\|,\mu F_n)$의 힘을 가합니다.
- `Iform=2`는 이전 종속측 접선력에서 $k_{\rm stab}(v_s-v_m)\mathrm{DT12}$를 뺀 뒤 현재 접평면으로 투영하고 크기를 $\mu F_n$으로 제한합니다. `DT12`의 시각은 §14.2와 같습니다. `int11/i11for3.F:897–984`에서 네이티브는 주측 부호로 후보별 접선력을 저장합니다.

증분 마찰 이력은 상대 모서리 번호로 구분합니다. 자기 접촉처럼 두 방향이 모두 가능하면 양쪽 행에 크기가 같고 부호가 반대인 접선력을 저장합니다. 각 행은 동시에 네 쌍까지 저장합니다. 분리되거나 삭제된 쌍의 이력은 양쪽에서 지우며 나머지 쌍의 이력은 유지합니다.

주 모서리에 작용하는 힘을 $F$라 두면 끝점에 분배하는 힘은 다음과 같습니다.

$$
F_{S_1}=-aF,\quad F_{S_2}=-(1-a)F,\quad
F_{M_1}=bF,\quad F_{M_2}=(1-b)F .
$$

네 힘의 합은 0입니다. 마찰이 없으면 두 작용점을 잇는 직선 위에 힘이 놓이므로 합모멘트도 0입니다. 유한 간격에서 마찰력이 작용하면 두 작용점의 차이에 따른 모멘트가 남습니다.

직전 시간 증분이 양수이면 $k_{\rm stab}=\max(k_t+c_n/\Delta t_{\rm old},c_t/\Delta t_{\rm old})$이고 처음에는 $k_t$를 사용합니다. 접선 점성 계수는 $c_t=\mathrm{VisF}\,D$입니다. 가중치가 $h$인 끝점의 안정성 계산에는 $2|h|k_{\rm stab}$을 더합니다. 두 배 계수는 안정성 계산에만 적용합니다. `int11/i11for3.F:1334–1348,1367,1451–1460`과 `int11/i11ass3.F:320–326,419–425`에 분배식이 있습니다.

이동 예측 단계에서는 양쪽 끝점의 네 조합에 대해 상대 이동량의 상한을 구합니다. 간격 안에 들어올 수 있는 쌍은 한 증분 동안의 상대 이동을 현재 거리의 절반 이내로 제한합니다. 이 단계에서는 접촉력과 마찰 이력을 다시 더하지 않습니다. 접촉 일은 §16.3과 같은 시각에 누적합니다. 위 식의 위치에너지를 에너지 수지에 다시 더하면 같은 접촉 효과를 두 번 셉니다.

### 17.4 모서리 전환과 에너지

TYPE11에서는 쌍마다 간격과 강성이 일정합니다. 접촉이 시작되는 $p=0$에서 탄성 위치에너지와 그 일차 미분이 모두 0이므로 비접촉 구간과 매끄럽게 이어집니다. 최근접점이 유일하고 법선을 정할 수 있는 구간에서, 내부해가 끝점에 도달해도 같은 쌍의 위치에너지로 힘을 구합니다.

면 접촉과 모서리 접촉을 함께 계산할 때는 같은 하중을 두 번 더할 위험이 있습니다. 세 건의 독립 검토에서 다음 두 가지 문제가 확인됐습니다. 가중치가 정확히 0 또는 1이 되는 순간 한쪽 스프링을 끄면 아직 남아 있던 탄성에너지가 불연속으로 바뀔 수 있습니다. 거리와 간격의 비 $d/g$만으로 두 힘을 혼합해도 두 작용점이 같은지 판단할 수 없습니다. 예를 들어 $U=(1-w)U_s+wU_e$를 미분하면 힘의 가중평균 외에도 $-(U_e-U_s)\nabla w$가 필요합니다. 이 항을 생략한 혼합식으로는 닫힌 경로의 일이 0임을 보장할 수 없습니다.

## 18. M10.5c TYPE25 쉘 자유 경계

### 18.1 국소 거리와 반력

`Iedge=1`은 사각형을 네 꼭짓점의 평균과 각 변을 잇는 삼각형 네 개로 나타냅니다. 양쪽 꼭짓점과 사각형 중심을 상대 면에 투영하고, 자유 모서리와 각 면의 중심에서 꼭짓점으로 이어지는 선분 사이의 모든 조합을 검사합니다. 중심의 보간 가중치는 각 절점에 1/4씩 돌아갑니다. 두 부모가 남아 있는 공유 변은 자유 모서리 쌍의 힘을 전달하지 않습니다. 자기 접촉에서는 공통 절점이 있는 면 쌍을 제외합니다.

$$
d_c=\min_{f\in\mathcal F_c}d_f,\quad p_c=[g_c-d_c]_+,\quad
U_c=\tfrac12 k_c p_c^2,\quad
\mathbf F_c=-\nabla U_c .
$$

한 면 쌍 안에서는 어떤 후보가 선택되어도 같은 간격과 강성을 씁니다. 양쪽 부모의 반두께에 `gap_scale`을 곱하고 각 상한을 적용해 더합니다. 자기 접촉에서는 상한의 역할을 뒤바꾼 두 값의 평균을 씁니다. 자동 강성은 §16의 조합식에 부모의 원강성을 넣으며 모드 0·1에서는 주면의 값을 사용합니다. 자기 접촉의 모드 0·1에서는 두 원강성을 평균합니다. Python에서 절대 강성 $K$를 지정하면 모든 후보에 $k_c=K$를 적용합니다.

해석 시작 시점 $t=0$에 절점으로 연결된 두 쉘 영역을 $A,B$라 하고 초기 면 수를 $n_A,n_B$라 둡니다. 이 값으로 적분 방향을 한 번 정합니다. 면 수가 적은 쪽의 활성 면마다 스프링 하나를 배정하고, 상대 영역의 접촉 가능한 활성 면과 비교합니다. 아래 합과 최댓값에서 $A_t,B_t$는 각 초기 영역에 남아 있는 활성 면의 집합입니다. $U_{ij}$는 위의 면 쌍 에너지이며 후보가 없을 때 최댓값은 0입니다.

$$
Q(A,B)=\sum_{i\in A_t}\max_{j\in B_t} U_{ij},\qquad
U(A,B)=\begin{cases}
Q(A,B)&n_A<n_B\\
Q(B,A)&n_B<n_A\\
\tfrac12[Q(A,B)+Q(B,A)]&n_A=n_B .
\end{cases}
$$

각 영역 쌍의 에너지를 한 번씩 합합니다. 같은 영역 안의 자기 접촉은 양쪽 끝에서 본 기여를 절반씩 더합니다. 이 적분 방식에서는 면 하나가 상대 영역의 이음부를 넘어도 스프링 수가 늘지 않습니다. 같은 크기의 8면 패치 두 장이 고르게 눌리면 스프링 8개가 작용합니다. 얇은 이웃 면이 더 가까워도 그 면의 관입이 0이면 하중을 받는 면을 밀어낼 수 없습니다.

연결과 재료가 고정된 동안 유한 개의 연속인 위치에너지의 최댓값도 연속입니다. 유일한 최소점에서 법선은 두 점의 차를 거리로 나눈 벡터입니다. 최댓값을 주는 항을 미분하면 그 법선과 양쪽 형상함수에 따른 반력을 얻습니다. 자유 모서리의 내부해가 끝점에 도달해도 같은 스프링의 간격과 강성을 유지합니다. 여러 면이 같은 최댓값을 가지면 각 기울기에 같은 가중치를 줍니다. 평행한 모서리가 겹치면 겹친 구간의 중점을 씁니다.

회전하면 수학적으로 같은 거리도 마지막 자리에서 달라질 수 있습니다. 각 삼각형을 따로 검사해 최단 거리 $d_c$를 구하고, 두 면의 지름 $L_i,L_j$와 배정도 기계 엡실론으로 허용오차 $\tau_c=64\epsilon_{64}\max(d_c,L_i,L_j)$를 정합니다. 이 범위에 드는 자유 모서리 쌍마다 양쪽 면 안쪽으로 이동할 때 거리가 줄어드는지 검사합니다. 끝점에서는 그 점에 연결된 다른 모서리 방향도 검사합니다. 어느 방향으로든 거리가 줄어들면 우선순위를 가장 낮게 두고 마찰 이력에서 제외합니다. 나머지 자유 모서리 쌍은 법선 방향과 무관하게 모두 기록합니다.

두 면에 공통인 국소 좌표계에서 양쪽 중심과 선분을 계산합니다. 상대 면의 변이나 꼭짓점에 투영된 원래 꼭짓점에서 양쪽 모서리 중 하나를 따라 이동하면 거리가 줄어드는 경우 그 투영의 우선순위를 낮춥니다. 중심과 꼭짓점을 잇는 선분 위의 투영점에서 인접한 두 삼각형 중 어느 한쪽으로라도 이동해 거리를 줄일 수 있으면 그 투영을 제외합니다. 선분 내부에서는 선분에 수직인 방향으로 검사합니다.

볼록한 평면 사각형에 대한 한 점의 최단 투영점은 하나입니다. 두 대각선의 외적으로 단위 법선 $\mathbf n$을 구한 뒤 모든 변의 법선 성분이 해당 면의 지름 $L$에 대해 $64\epsilon_{64}L$ 이내이고 각 꼭짓점에서 변이 같은 방향으로 꺾이는지 확인합니다. 원래 꼭짓점 또는 중심에서 각 삼각형의 투영점으로 향하는 벡터를 $\mathbf q$라 하면 $\|\mathbf q\times\mathbf n\|^2$이 가장 작은 후보를 고릅니다. 공통인 법선 거리의 제곱을 더할 때 작은 면내 거리 차이가 반올림으로 사라지는 문제를 피할 수 있습니다. 뒤틀리거나 오목한 사각형에서는 같은 점에서 얻은 투영점 사이의 실제 거리가 $\tau_c$ 이내이면 한 번만 세고, 서로 떨어진 투영점은 각각 보존합니다.

허용오차 안에서 우선순위가 가장 높은 후보가 $m$개이면 각 후보의 단위 분리 벡터 $\mathbf n_r$에 해당 절점의 보간 가중치 $w_{ir}$를 곱한 뒤 평균합니다. 이렇게 구한 클라크(Clarke) 일반화 기울기는 양쪽 면에 반대 부호로 적용합니다.

$$
\mathbf g_i=\frac1m\sum_{r=1}^m w_{ir}\mathbf n_r,\qquad
\bar{\mathbf n}=\frac1m\sum_{r=1}^m\mathbf n_r,\qquad
\mathbf F_{i,\mathrm{el}}=\pm k_c p_c\,\mathbf g_i .
$$

각 면에서 $\sum_i\mathbf g_i=\bar{\mathbf n}$입니다. 후보마다 두 작용점을 잇는 방향으로 힘이 작용하므로 합력과 모멘트가 균형을 이룹니다. 탄성력 계산에서 평균 벡터를 정규화하면 꺾인 면을 따라 움직일 때 반력이 과대평가됩니다. 양의 거리에서 방향이 상쇄되면 상태 11로 중단합니다.

상대 영역에서 관입이 양수인 면마다 $s_c=\sqrt{k_c}\,p_c$를 구합니다. 전체 최댓값에 대해 $\max s-s_c\le\sqrt{k_c}\,\tau_c$인 면들이 같은 몫을 받으므로 탐색 순서가 달라져도 결과가 같습니다.

최대 에너지가 같아도 법선이나 작용점이 다르면 고전적인 기울기가 유일하지 않을 수 있습니다. 이때 선택한 반력이 모든 절점에서 연속이라는 보장은 없습니다. 하나의 적분 면이 같은 상대 영역의 멀리 떨어진 두 곳에 동시에 닿으면 가장 큰 에너지에 해당하는 접촉만 반영합니다. 파손으로 영역이 갈라져도 초기 영역과 면 수를 유지하므로 무하중 연결부의 삭제만으로 기존 접촉에 에너지가 생기지 않습니다. 하중을 받던 면이 사라지거나 새 자유 모서리가 드러나면 접촉 후보는 바뀔 수 있습니다.

### 18.2 감쇠, 마찰과 이동 한계

법선 감쇠에 쓰는 거리 변화율 $v_n$은 법선력을 조립할 때와 같은 절점별 기울기로 구합니다. 공통 기준 속도 $\mathbf v_0$를 뺀 속도를 $\mathbf u_i=\mathbf v_i-\mathbf v_0$라 두면 다음과 같습니다.

$$
v_n=\sum_{i\in A}\mathbf g_i\cdot\mathbf u_i-
    \sum_{j\in B}\mathbf g_j\cdot\mathbf u_j .
$$

양쪽 기울기의 합이 같으므로 기준 속도는 결과에 영향을 주지 않습니다. 각 면의 질량과 마찰 계산에 쓰는 상대속도 $\mathbf v$는 후보들의 평균 보간 가중치로 구합니다. 단위축 $\hat{\mathbf n}=\bar{\mathbf n}/\|\bar{\mathbf n}\|$은 분리 검사와 미끄럼 속도 $\mathbf v_t=\mathbf v-(\mathbf v\cdot\hat{\mathbf n})\hat{\mathbf n}$에만 사용합니다. 환산 질량을 $m_r$라 하면 접촉 중 다음 식을 씁니다.

$$
D=\sqrt{2 k_c m_r},\quad f=\max(0,k_c p_c-\mathrm{VisS}\,D v_n),\quad
\mathbf F_{i,n}=\pm f\,\mathbf g_i,\qquad
\mathbf F_t=-\min(D,\mu f\|\bar{\mathbf n}\|/\|\mathbf v_t\|)\mathbf v_t .
$$

감쇠로 인한 추가 일률은 $(f-k_c p_c)v_n$입니다. 압축력이 유지되면 $-\mathrm{VisS}\,D v_n^2$이고, 제하 중 압축력이 0으로 제한되면 $-k_c p_c v_n$이므로 두 경우 모두 양수가 될 수 없습니다. 접선 속도가 0이면 접선력은 0입니다. 접촉점이 면에서 모서리로 이동해도 동일한 점성 법칙을 적용합니다. 강체 회전 중 유한한 간격을 두고 작용하는 마찰력은 모멘트를 남길 수 있습니다.

절점에 힘을 한 번 조립하고, 마찰 이력에는 최단 거리를 이루는 모든 자유 모서리 쌍을 기록합니다. 해당 쌍이 $m$개이면 각 쌍의 몫은 $\mathbf F_t/m$입니다. `edge_mask`의 각 비트는 한 면의 국소 모서리 $i$와 상대 면의 국소 모서리 $j$에 대응합니다. 이 방식은 절점의 저장 순서와 무관하며 이전 증분의 탄성 전단력을 이월하지 않습니다. 마찰을 켜면 각 모서리는 최대 네 쌍까지 허용합니다.

이동 예측에서는 양쪽 면의 모든 꼭짓점 조합으로 상대 이동의 상한을 구하고 강체벽의 보정량을 포함합니다. 별도로 두 면을 단위축에 투영해 구간 사이의 빈 길이를 구합니다. 투영 거리는 실제 거리보다 클 수 없습니다. 전체 꼭짓점 집합으로 충분한 하한을 얻지 못하면 삼각형 쌍마다 면 법선, 변의 외적과 면내 축을 검사합니다. 각 쌍에서 얻은 최대 하한 중 가장 작은 값이 전체 표면의 거리 하한입니다. 이 검사에는 자유 모서리가 아닌 꺾인 공유 변도 포함합니다.

접촉 간격에 들어올 수 있으면 한 증분의 상대 이동을 이 하한의 절반으로 제한합니다. 진입 후보는 안정성 계산에도 포함합니다. 삼각형 내부가 이미 교차하거나 법선을 결정할 수 없으면 상태 11로 중단합니다. 좌표 정밀도에 비해 이동 여유가 부족하면 상태 7로 중단합니다. 선형 스프링의 최대 저장 에너지 $kg^2/2$보다 입사 에너지가 큰 경우에는 반발하기 전에 이 한계에 도달할 수 있습니다.
