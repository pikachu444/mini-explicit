# mini-explicit (`miniexp`)

Python + NVIDIA Warp 기반의 경량 범용 explicit FEM 솔버입니다.  
입력 파일(`.rad`, [제한된 LS-DYNA `.k`](docs/m20.md))이나 범용 `Model` API로 격자·물성·요소·접촉을 바꿔 실행할 수 있습니다.

[전체 로드맵 상태표](docs/roadmap_status.md) · [단계별 검증 결과](docs/project_status.md) · [미해결 문제와 재현 방법](docs/known_issues.md) · [설계 결정](docs/decisions.md)

## 라이선스 및 출처 (AGPL v3)

이 프로젝트는 **OpenCourant** ([OpenCourant/OpenCourant](https://github.com/OpenCourant/OpenCourant), OpenRadioss 커뮤니티 포크, 참조 리비전 `b86362f3e70a24fd6bc0d7b0cfdfaf8dd810d592`)의 명시적 유한요소 알고리즘과 정식화를 참조·재작성한 **GNU AGPL v3 파생 저작물**입니다.

- 전체 라이선스: [LICENSE](LICENSE)
- 원 저작권: Altair Engineering Inc. / Siemens (2026) / OpenCourant contributors
- OpenCourant 루틴을 참조한 각 소스 파일 헤더에 참조 경로와 원 저작권 고지를 남깁니다.

## 요구 환경 및 설치

- Python 3.11+ (권장: 3.12)
- NVIDIA Warp (`warp-lang`):
  - CUDA 12.x 드라이버 환경(예: RTX 3060 / CUDA 12.9)에서는 PyPI 기본 CUDA 13 휠 대신 GitHub Release의 `+cu12` 휠을 설치합니다.
  - GPU가 없으면 `cpu` 백엔드로 자동 동작합니다.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe "https://github.com/NVIDIA/warp/releases/download/v1.20.1/warp_lang-1.20.1+cu12-py3-none-win_amd64.whl" numpy scipy pytest
uv pip install --python .venv\Scripts\python.exe -e . --no-deps
```

## 정밀도 전환

환경 변수 `MINIEXP_PRECISION`으로 기본 정밀도를 전환합니다 (`float64` 기본, 또는 `float32`).

```powershell
$env:MINIEXP_PRECISION="float32"
```

## 빠른 실행

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe examples\run_solver.py examples\taylor_bar\taylor_bar_0000.rad examples\taylor_bar\taylor_bar_0001.rad --device auto --out examples\taylor_bar\output
```

## 지원 범위 및 한계

- [엔지니어링 헌장](AGENTS.md) · [알려진 문제](docs/known_issues.md) · [이론 매뉴얼](docs/theory.md) · [아키텍처 가이드](docs/architecture.md) · [검증 매뉴얼](docs/verification.md) · [통합 HTML 매뉴얼](docs/manual.html)
- **단위계 (`/BEGIN`, 상용 OpenRadioss/LS-DYNA 방식)**: 일관된 `(질량, 길이, 시간)` 단위계(`kg-m-s`, `Mg-mm-s`, `t-mm-s`, `g-mm-ms`, `kg-mm-ms` 등)를 변환 오차 없이 그대로 지원하며, `in_units != work_units`일 때 Starter 카드를 `miniexp/io/units.py`로 자동 환산합니다(Engine 카드는 `work_units` 기준). 모호하거나 미지원인 단위 토큰(`ton`, `KG` 등)은 `ValueError`로 명시 거부합니다.
- **실행 전 자원 점검 (`miniexp/resources.py`)**: GPU 여유 VRAM 및 OS 가용 RAM을 버퍼(`memory_buffer_frac=0.15`)와 함께 사전 확인합니다. 정밀도는 절대 임의로 낮추지 않으며, `device="auto"`에서 VRAM이 부족하면 동일 정밀도로 CPU RAM에 폴백하고 명시적 `device="cuda:0"` 지정 시에는 `MemoryError`로 즉시 중단합니다. 스케일링 벤치마크: `examples/bench_scaling.py`.
- **구성 방정식 (Materials)**:
  - `LAW1` (`/MAT/LAW1`, `/MAT/ELAST`): 등방성 선형 탄성
  - `LAW2` (`/MAT/LAW2`, `/MAT/PLAS_JOHNS`): Johnson-Cook 탄소성 (`ICC=1/2`, `sigma_max`, `rate_mode`)
  - `PLAS_ZERIL` (`/MAT/PLAS_ZERIL`): 등온 BCC Zerilli-Armstrong (`.rad`에서는 필터링 제약으로 `C1*C4=0`만 허용, Python API에서 비필터 다중 조합 가능)
  - [허니컴 코어 `/MAT/LAW28`](docs/m17.md)은 초기 모서리가 전역 축과 나란한 직육면체 HEX8과 `/PROP/TYPE6`(`Isolid=1`, `Ismstr=2`, `Ip=1`, `phi=0`)에 한정합니다. 세 방향의 `E`가 같고 `G=E/2`여야 합니다. `Iflag1=Iflag2=1`로 지정하고 여섯 응력 성분에 공통 상수 `/FUNCT`를 사용합니다.
  - `LAW36` (`/MAT/LAW36`, `/MAT/PLAS_TAB`)은 구간 선형 테이블 탄소성을 지원합니다. HEX8·TET4의 `.rad` 입력은 단일 곡선 또는 [속도별 2–100개 곡선](docs/m15_law36.md)을 받습니다. 다중 곡선은 선형 속도 보간과 편차 변형률 속도 필터(기본 10 kHz)를 사용합니다. Python API는 기본적으로 필터 없이 선형·로그 보간을 지원합니다. 극단적인 입력에서는 `float64`에서도 [R6-H02·H03·M01](docs/known_issues.md)이 재현될 수 있습니다.
  - `LAW44` (`/MAT/LAW44`, `/MAT/COWPER`): Cowper-Symonds 속도 의존 탄소성
  - [BT 셸의 점탄성·고무](docs/m15_bt.md)는 TYPE1, Ishell=1, Ismstr=2, 명시 Iplas=1에서 지원합니다. 변동 두께 막(Ithick=1, N=1)은 LAW34 단일 전단 이완항 또는 LAW42 단일 Neo-Hookean 항(α=2, Iform=1)을 사용합니다. 고정 두께(Ithick=0, N=3)는 LAW34만 지원합니다. 변동 두께와 접촉·타이·강체를 함께 사용할 수 없습니다.
  - `LAW34` / `/VISC/PRONY` (`/MAT/LAW34`, `/MAT/BOLTZMAN`, `/VISC/PRONY`): Boltzmann 및 최대 6항 전단+체적 Prony 점탄성 (정확 지수 적분기 + 정밀도별 `phi1` Taylor 가드)
  - `LAW70` (`/MAT/LAW70`, `/MAT/FOAM_TAB`): 테이블형 압축성 폼 (`iflag=0..4` 제하·이력, lock-up, `E` 진화)
  - `LAW42` (`/MAT/LAW42`, `/MAT/OGDEN`): Ogden / Mooney-Rivlin / Neo-Hookean 초탄성 고무 (중간시점 Cayley $\mathbf{F}$, 3×3 대칭 Jacobi 고유분해, `P_FAC`, 동적 `GTMAX` 음속)
  - `LAW32` (`/MAT/HILL`) · `LAW43` (`/MAT/HILL_TAB`) — Hill 1948 평면응력 연관 유동. LAW32는 속도 비의존 멱경화와 응력 상한, LAW43은 속도별 1–10개 항복 곡선과 연화를 지원합니다. LAW32 덱에는 `Ithick=2`, `Iplas=1`을 명시합니다. LAW43의 이동경화와 속도 필터는 지원하지 않습니다.
  - `LAW25` (`/MAT/COMPSH`) — 직교이방성 Tsai–Wu 소성, 소성일 경화, 비가역 인장 연화 및 `Ioff=6` 파손을 지원합니다. 속도 의존성, 층간 박리, 층별 서로 다른 재료 ID는 지원하지 않습니다.
- **조합 가능 파손 및 요소 삭제 (Composable Failure)**:
  - `PlasticStrainFailure` (`eps_max` 및 `LAW36` 정적 커브 영점 교차 자동 유도)
  - `LAW43`은 `EPSP_max=0`이고 첫 곡선의 마지막 응력이 0이면 해당 변형률을 파손 한계로 사용합니다. `miniexp`는 모든 적분점이 파손되면 요소를 삭제합니다. OpenCourant는 한 점만 한계를 넘어도 요소 전체의 삭제 절차를 시작하므로 굽힘 응답이 달라질 수 있습니다([이론 매뉴얼 §12.1](docs/theory.md)).
  - `LAW28`의 `HoneycombFailure`는 재료축별 인장 변형률 또는 공학 전단 변형률 절댓값의 절반이 해당 한계를 넘으면 요소를 즉시 삭제합니다. 한계가 0인 성분은 검사하지 않습니다. 점진적 손상과 파괴에너지 입력은 지원하지 않습니다.
  - `LAW25`의 `CompositeFailure`는 변형률·소성일 한계 또는 방향 연화에 따른 `dmax` 도달을 판정합니다.
  - `/FAIL/JOHNSON` (`D1..D4`, 누적 손상 기반 삭제; `D5=0` 등온 전용)
  - 삭제 시 `float64` 기준 활성 요소 질량 재조립(`reassemble_active_mass`) 및 고립 절점 질량 클램프(`clamp_orphaned_mass`)로 소거 오차 방지
- **요소 정식화 (`miniexp/elements/`)**:
  - `hex8` (`/BRICK`)은 요소당 한 점에 재료 상태를 저장하고 Hughes-Winget 응력 회전을 사용합니다. 재료와 속성에 따라 FB 아워글라스 제어 또는 [M16 HEPH 물리 안정화](docs/m16.md)를 적용합니다. HEPH의 변형률 속도와 응력 내력에는 체적 평균 기울기를 사용합니다.
  - `tet4` (`/TETRA4`): 1점 상수 변형률 선형 사면체, 무-hourglass (`Itetra4=0, 1000`; Radioss 왼손 와인딩을 오른손 `VTK_TETRA`로 자동 정규화)
  - [`tet10` (`/TETRA10`)](docs/m16_tet10.md)은 초기 직선 모서리의 중점에 절점을 둔 4점 적분 사면체입니다. `Isolid=1`, `Ismstr=2`, `Itetra10=1000`을 지정합니다. 반전 검사가 보수적이어서 유효한 변형 형상도 거부할 수 있습니다.
  - [`penta6` (`/PENTA6`)](docs/m16_penta6.md)은 6절점 삼각기둥입니다. `Isolid=24`, `Ismstr=2`를 지정하며 물리 안정화 일은 내부에너지에 포함합니다.
  - 두 새 요소는 파손 모델이 없는 `/MAT/LAW1`에 한정합니다. 하나라도 포함한 모델에서는 다른 파트에만 적용하더라도 접촉, `/INTER/TYPE2` 결합, 강체, 강체벽, 면압을 거부합니다. [M16 접합 시험](docs/m16.md)은 두 새 요소에서 공유 절점을 사용합니다.
  - `shell4` (`/SHELL`, `/PROP/SHELL`, `/PROP/TYPE1`): 4절점 Belytschko-Tsay (`Ishell=1`, `0->1`) 및 QEPH 물리 안정화 쉘(`Ishell=24`, 무차원 스핀 투영, 12열 물리 `IE` vs 점성 `HG`, `Dn=0.015` 기본 점성, 고정 속도 `H/(H+E)` 소성 안정화, 전역 항복 판정, 음의 포아송비 부호 보존), 6-DOF 지연 할당 회전 적분(`cinmas.F`, BT $I = m(t^2/12 + A/9)$, QEPH $I=m(t^2+A)/12$), 두께 방향 TYPE1 등간격 적분과 Python 기본 Gauss–Legendre 적분 $N=1..9$ (`0->5`, `N=1` 막 전용) 원자적 단면 적분 및 정밀도별 평면응력 secant, 파손 IP 응력 `0` 래치 및 전 IP 파손 삭제, `Iplas=0` 경고(`->1`) 및 `Iplas=2`/`Ishell=12`/축퇴 `/SHELL`/`FAILIP=1` 명시 거부
  - `tri3` (`/SH3N`, `Ish3n=1/2`, `0->2`): 3절점 C0 삼각형 쉘(무-hourglass `hg_cols=0`, 투영 횡전단 가상일률 쌍대, 중간시점 극회전 응력 이송으로 순환 노드 번호 불변, 전단–회전 연성 안정시간 상한, `N=1` 막 전용)
  - **방향성 쉘** — M7 세 법칙은 BT `shell4`와 C0 `tri3` 전용입니다. 솔리드와 QEPH는 거부합니다. Hill은 `/PROP/TYPE9`(`SH_ORTH`) 또는 등두께 `TYPE10`(`SH_COMP`), LAW25는 `TYPE10` 또는 층별 두께를 받는 `TYPE11`(`SH_SANDW`)을 사용합니다. 덱은 층당 중점 1개, Python API는 층당 Gauss 2점도 지원합니다(최대 9층). 전체 1점은 막 전용입니다.
  - **2절점 구조 요소** — `/TRUSS`는 축력, `/BEAM`은 축력·전단력·비틀림·굽힘을 전달합니다. `/SPRING`은 단면 카드로 축방향 `TYPE4`와 6자유도 `TYPE13`을 선택합니다. 아래 표에서 재료와 단면의 조합을 확인하세요.
- **결정적 부동소수점 (`fuse_fp: False`)**: 모든 Warp 커널/함수 모듈에서 FMA 수축을 비활성화해 CPU/CUDA 간 FMA 차이를 제거했습니다(`float32`에서 `pow`/`log`의 IEEE-754 1-ULP 라이브러리 차이는 [docs/known_issues.md](docs/known_issues.md) 참조; 높은 정밀도가 필요하면 기본 `float64` 사용).
- **`/PROP/SOLID` 요소 옵션**:
  - `/BRICK`의 `Isolid=1`은 1점 감차적분과 점성형 FB 아워글라스 제어를 사용합니다.
  - `Isolid=24`와 `/MAT/LAW1`을 함께 지정한 `/BRICK`에는 HEPH를 적용합니다. 네 모드의 결합과 감쇠에 따른 일을 내부에너지에 한 번만 합산합니다. 파손 모델과 사용자 지정 아워글라스 계수는 지원하지 않습니다.
  - 그 밖의 기존 지원 재료에서 `/BRICK`의 `Isolid=24`는 점성과 강성을 결합한 FB 근사를 유지합니다. Python에서 벽돌 요소의 `SolidProperty(1)` 기본값은 FB이며, 탄성 벽돌 요소에서 HEPH를 사용하려면 `SolidProperty(1, heph=True)`로 지정합니다.
  - `Isolid=0`은 순수 `/TETRA4` 파트에서만 허용(`/BRICK` 파트는 `Isolid=1, 24` 필수)하며 `Itetra4`는 `0`/`1000`만 허용합니다.
  - `Isolid=14` (HA8 8점 완전적분)는 **지원하지 않으며** 리더에서 명시적으로 거부합니다. 아래 비교표의 `Isolid=14` 수치는 외부 네이티브 OpenCourant 참고 관측치입니다.
  - `Ismstr`은 `0`과 `2`만 허용하며 `/TETRA10`과 `/PENTA6`에는 `2`를 명시합니다. `Itetra10`은 기본값 0 또는 위 사면체 조합의 1000을 받습니다. `Iale`, `Icpre`, `Inpts`, `Iframe`, `Dn`의 0 이외 값과 추가 카드(4번째 이상)는 거부합니다.
- **모듈형 `.rad` 리더 (`miniexp/io/rad/`)** — `cards.py`, `starter.py`, `properties.py`(솔리드·쉘·적층), `properties_1d.py`(트러스·보·스프링), `resolve.py`(전역 참조 해결), `unit_scale.py`(단위 환산), `materials.py`(탄성·금속 소성), `materials_nonlinear.py`(점탄성·폼·초탄성·파손), `materials_shell.py`(Hill·복합재), `engine.py`로 분리했습니다. 엔진은 `/RUN`, `/ANIM/DT`, `/TFILE`, `/DT`(`Tmin=0`), `/PRINT`, `/END`만 허용하며 미지원 키워드는 `ValueError`로 거부합니다.
- **커널/호스트 분리 (PTX 캐시 보호)** — `elements/`의 각 요소 핸들러와 `solver.py`는 호스트에서만 실행됩니다. Warp 함수와 커널은 `_bar1d_common.py` 등 공통 모듈과 `_*_kernels.py`에 두고, AST 테스트로 분리를 확인합니다.
- **[중력과 압력](docs/m14.md)** — `/GRAV`는 전역축이나 `/SKEW/FIX`의 고정축을 따라 절점군에 가속도를 줍니다. `/PLOAD`는 `/SURF/SEG`에 지정한 삼각형·사각형의 현재 면적과 법선을 따릅니다. 절점 순서를 뒤집으면 압력의 방향도 바뀝니다. 두 하중 모두 강체벽과 함께 쓸 수 있으며 강체 `/RBODY`, 결합 구속, 요소 삭제와의 조합은 거부합니다.
- **강체벽 (`/RWALL/PLANE`)**: 수직 충격 소산(`rwall_normal_work`), 마찰 소산(`rwall_friction_work`), 벽별 반력 충격량(`rwall_impulses`)을 `float64` `energy_buf`에 별도 기록합니다. 다중 비직교 강체벽이 동일 슬레이브 절점을 공유할 경우 순차 Gauss-Seidel 투영으로 순서 의존성이 있습니다.
- **종료 상태 및 CLI**: `status_code`로 정상 완료(`0`), 반전/파손(`1`), `dt` 붕괴(`2`), `max_cycles` 조기 종료(`3`), 재료 비수렴(`4`, `STATUS_MATERIAL_NONCONVERGENCE`)을 구분하며 `examples/run_solver.py`는 미완료·실패 시 비영 종료코드를 반환합니다.

## 마일스톤 현황

[전체 시험과 판정 기준](docs/verification.md)은 CPU·CUDA, 두 정밀도와 OpenCourant 동일 입력 비교를 포함합니다.

상세 개발 명세는 [PLAN.md](PLAN.md) (GitHub Issue #1)에 있습니다. [검증 매뉴얼](docs/verification.md)에서 단위 시험, 다요소 벤치마크와 네이티브 OpenCourant 대조 결과 및 그림 재현 방법을 확인할 수 있습니다.

- [x] Phase 0: 환경 구축, OpenCourant 참조 클론, Warp 1.20.1+cu12 API 검증
- [x] **M0**: 코어 뼈대 (`Model`, 중앙차분/스태거드 반스텝 루프, 집중 질량, VTK/에너지 이력, 정밀도 전환)
- [x] **M1**: `hex8` (uniform-strain 1점 적분 + Hughes-Winget Jaumann + combined FB hourglass), `LAW1`, `LAW2`, 강체벽, Taylor bar 검증 (OpenCourant 동일 덱 회귀 + Abaqus 1.3.10 2,700요소 대조)
- [x] **M2**: 엄격한 Radioss `.rad` 리더 최소판 (`Isolid=1, 24` 지원, SI 전용) 및 네이티브 OpenCourant 무수정 동일 덱 교차검증 (외부 참고: OpenCourant `Isolid=14`)
- [x] **M3**: `LAW36`/`LAW44`/`PLAS_ZERIL`, 조합 가능 파손(`/FAIL/JOHNSON`, `eps_max`), 활성 질량 재조립 삭제, 모듈형 `miniexp/io/rad/` 패키지 (`436/436` pytest 통과, 6개 OpenCourant 교차검증; 합성 변종 잔여 항목은 [docs/known_issues.md](docs/known_issues.md)에 기록)
- [x] **M4**: `tet4` (`/TETRA4`, `Itetra4=0/1000`, 오른손 `VTK_TETRA` 정규화, 무-hourglass, `fuse_fp: False` CPU/CUDA 결정성), 정합 Taylor bar `tet4` vs `hex8` 잠김 비교, 네이티브 OpenCourant `/TETRA4` 인장(`IE 0.009% / KE 0.183%`)·압축(`IE 0.009% / KE 0.212%`) 대조 (`513 + 36 = 549` pytest 통과)
- [x] **M5**: `LAW34`/`/VISC/PRONY` 점탄성(`4c01b07`), `LAW70` 테이블형 폼(`98681bf`), `LAW42` Ogden/Mooney-Rivlin 초탄성(`629c28c`) + 네이티브 OpenCourant 교차검증(`< 1%`) + Pre-M6 커널/호스트 분리 및 단일 추정기 집정리(`5e149f3`, `418/418` CPU/인프라 회귀 + CUDA 스모크 PASS)
- [x] **M6**: `shell4` (`/SHELL`, `/PROP/SHELL`, `/PROP/TYPE1`, `Ishell=1`) Belytschko-Tsay / Mindlin-Reissner 쉘 + 6-DOF 지연 할당 회전 적분 + `/BCS` 회전 자유도·`/INIVEL/ROT` 비파괴 합성(`495ff5e`, `18/18` M6 tests + `393/393` M3 + `11/11` Phase C infra + `7/7` M2 PASS; 네이티브 OpenCourant `IE 3.6221% / KE_E0 2.4944% / tip_z 0.4682%`)
- [x] **M6.5**: `tri3` (`/SH3N`, `Ish3n=1/2`) + `shell4` QEPH (`Ishell=24`, 물리 안정화 `IE`/점성 `HG` 분리, `Dn=0.015`, `Iplas=0` 경고 / `Iplas=2` 거부, `N=1` 막 전용) (`c0e337f`; 독립 2차 감사 지적 P0 7+2건·P1 2건 전량 해소, `567/567` 검증 통과; 네이티브 OpenCourant `/SH3N` `IE 0.9296% / tip_z 0.0600%`, QEPH `ν=0.3` `IE 0.2667% / tip_z 0.0032%`)
- [x] **M7**: Hill 이방성 소성(`LAW32`/`LAW43`), 직교이방성 복합재(`LAW25`), 쉘 재료축과 적층 단면(`TYPE9/10/11`), 네이티브 OpenCourant 9건 교차검증
- [x] **M8** — 트러스, 보, 축방향·6자유도 스프링, `.rad` 단면 입력 및 VTK 선 요소 출력
- [x] **M9** — 단방향 절점-면 페널티 접촉과 쿨롱 마찰, `/INTER/TYPE7`
- [ ] **M10** — 쉘 자기 접촉, 곡선 스트립 준정적 좌굴·제하, 사각 튜브 축압괴. 기준 튜브는 전체 반력 곡선 15% 이내이며 별도 선형 경화 조건은 검증 보류입니다.
- **M10.5a** — TYPE24·25 선형 면 접촉과 솔리드 외피·부모 제외. [검증 범위와 한계](docs/verification.md)를 확인하세요.
- **M10.5b** — `/LINE/EDGE`와 `/INTER/TYPE11`을 이용한 쉘 모서리 접촉 및 `Idel=2` 삭제
- **M10.5c** — TYPE25 쉘 면과 자유 모서리의 접촉, 파손 후 새로 노출되는 경계
- [x] **M11** — [결합 구속](docs/m11.md). 솔리드 병진 구속, 셸 회전·오프셋, `/INTER/TYPE2`의 `Spotflag=25` 페널티 결합을 구현하고 [2층 hex8 굽힘의 알려진 한계](docs/known_issues.md#M11-hex8-bending)를 수용해 종료했습니다. 2차 독립 감사의 **BLOCK** 판정 뒤 지적 사항을 수정하고 회귀 시험을 통과했습니다. 수정본에 대한 독립 재승인은 받지 않았습니다.

- **M12 준비·M12a** — [입력 진단과 강제운동 검증](docs/m12.md), [10만 요소 측정](docs/m12_performance.md). 전역 병진 `/IMPVEL`·`/IMPDISP` 및 `/TH/NODE`의 변위·속도·반력 성분을 지원합니다. 강제운동과 접촉·벽·결합·파손의 조합은 거부합니다.

인장 예제에서 `impvel`을 `impdisp`로 바꾸면 같은 운동을 변위로 지정합니다.
결과 폴더의 `node_history.csv`에 절점별 반력·누적 충격량·일이 기록됩니다.

```powershell
.venv\Scripts\python.exe -m examples.run_solver examples/m12_tension/impvel/xpull_0000.rad --out output/xpull
```

### [M20까지의 개발 현황](docs/roadmap_status.md)

[계획](PLAN.md#roadmap)에 따른 M20까지의 작업을 마쳤습니다. 릴리스 검증은 남아 있습니다.
[M19 원본 입력 조사](docs/m19_inventory.md)에서 검사한 Starter 81개는 모두 모델 생성 전에 거부됐습니다.
[M20](docs/m20.md)은 지원하는 쉼표 형식의 `.k`와 대응 `.rad`의 결과를 같은 솔버에서 비교했습니다.
상용 LS-DYNA 솔버와의 수치 대조는 수행하지 않았습니다.

### LS-DYNA 입력 예시

질량·길이·시간의 단위를 순서대로 명시합니다. [인장 예제](examples/m12_tension/impvel/xpull.k)는 kg, m, s를 사용합니다.

```python
from miniexp.io.dyna import load_k

model = load_k("examples/m12_tension/impvel/xpull.k", in_units=("kg", "m", "s"))
```

출력 카드는 mini-explicit의 출력 시점과 대상을 지정합니다. LS-DYNA 바이너리 출력과 상용 솔버의 수치 동등성은 검증 범위 밖입니다.

### M9 절점-면 접촉

Python에서는 0부터 시작하는 절점 인덱스와 파트 ID를 구분합니다. 아래 예는 파트 2의 외피에 절점 8–11을 접촉시키며 간격과 강성을 초기 형상과 물성에서 계산합니다.

```python
from miniexp import ContactSurfaceSpec, PenaltyContact

model.add_contact(PenaltyContact(
    surface=ContactSurfaceSpec(part_ids=[2]), slave_nodes=[8, 9, 10, 11],
    friction_coeff=0.2, friction_form="incremental", delete_segments_on_fail=True,
))
```

- `/INTER/TYPE7`은 `/GRNOD/NODE`, `/GRNOD/PART`, `/GRNOD/SURF`와 `/SURF/PART`, `/SURF/PART/EXT`, `/SURF/PART/ALL`, `/SURF/SEG`, `/SURF/GRSHEL`을 연결합니다. 솔리드의 외피는 네이티브 호환을 위해 `/EXT`로 지정하세요. 여기서는 일반 `/SURF/PART`도 외피를 추출합니다. `/ALL`은 나열한 파트의 내부 면도 포함합니다.
- `Istf=0`의 `Stfac`는 무차원 배율이고 `Istf=1`에서는 절대 강성입니다. `Igap=0/1000`, `Ifric=Ifiltr=0`, `Idel=0/2/1000`, `Inacti=0/1000`, `Iform=0/1/2`를 지원합니다. 두 초기 관통 옵션은 모두 초기 겹침을 그대로 둡니다. `Tstart`와 `Tstop` 양 끝에서도 접촉을 계산합니다.
- 기본 법칙은 `hyperbolic_gap`입니다. Python에서 `penalty_law="linear"`도 쓸 수 있습니다. 점성 마찰은 작은 하중에서도 서서히 미끄러질 수 있습니다. 증분 마찰은 절점당 한 인터페이스에서 동시 접촉 4개까지 이력을 유지하고 초과 시 상태 5로 중단합니다.
- CSV의 `contact_normal_work`와 `contact_friction_work`는 양쪽 물체에 한 일을 부호와 함께 기록합니다. [이론 매뉴얼 §14](docs/theory.md)에서 접촉력과 시간 증분을 설명합니다.

### M10 쉘 자기 접촉

한 파트의 `tri3`·`shell4`가 접혀 양면에서 접촉할 수 있습니다. 예를 들어 1번 파트만 있는 쉘 모델은 다음과 같이 설정합니다.

```python
model.add_contact(PenaltyContact(
    ContactSurfaceSpec(part_ids=[1]), range(model.num_nodes),
    self_contact=True, delete_segments_on_fail=True,
))
```

Radioss에서는 종속 절점과 주면 꼭짓점이 겹치면 자동으로 자기 접촉을 선택합니다. `Irem_gap=0/1`은 각 절점이 직접 속한 면만 제외합니다. `Irem_i2=0/3`은 기본값입니다. `Idel=2`에서는 삭제된 면과 연결을 잃은 종속 절점의 이력을 지운 뒤 접촉을 다시 계산합니다. 인터페이스마다 CSR에 `8(N+1)+4K`바이트를 씁니다. N은 전체 절점 수, K는 삼각형 수의 3배와 사각형 수의 4배를 더한 값입니다.

법선력과 마찰력은 모든 인터페이스가 공유하는 배정도 배열 두 개에 누적합니다. 두 배열은 총 48N바이트이며 활성 시각에 따라 구간을 분리하면 48N바이트를 더 씁니다. 단정도 모델은 배열 쌍마다 24N바이트가 늘고 배정도 모델의 사용량은 같습니다.

[폐단면 사각 튜브 시험](docs/m10_tube.md)은 1,200개 QEPH 쉘과 후단 질량 16 kg으로 2.75 ms까지 압괴합니다. TYPE1의 두께 적분, 횡전단 갱신과 소성 안정화 계수를 수정했습니다. CPU 배정도에서 최대 반력은 170.331 kN, OpenCourant는 195.497 kN입니다. 평균 반력과 압괴 적분의 상대오차는 2.607%입니다.

단정도 QEPH는 요소의 힘과 모멘트를 절점마다 입력 순서로 배정도에서 합산합니다. 자유 증분의 CPU·CUDA 반력 곡선 L₂는 단정도 3.96 × 10⁻¹³%, 배정도 0.00000358%이며 교차 정밀도는 4.694602%입니다. 튜브와 스트립 시험은 매 증분의 관측값을 장치에 최대 128개씩 모아 전송합니다. 모든 증분에서 관통과 에너지 수지를 검사합니다.

**전체 반력 곡선 L₂는 자유 증분 12.8955%, 80 ns 13.9014%, 40 ns 14.0941%**로 기준 15% 이내입니다. 자기 접촉 전 250 µs에서 충돌단 평균 높이 차이는 123.565 µm에서 3.711 µm로 줄었습니다. 10번 절점의 국소 오차는 여전히 큽니다. 별도 선형 경화 조건(n=1)은 17.4947%로 15%를 넘었습니다. 이 조건에서 작업 길이 단위만 m에서 mm로 바꾸면 OpenCourant의 반력 곡선은 16.4798%, mini는 0.0000488% 달라졌습니다. [회전 투영과 단위 비교](docs/m10_tube.md)에 측정값과 재현 방법이 있습니다.

[곡선 스트립 시험](docs/m10_strip.md)에서 20·24·28개 쉘에 3 ms 동안 최대 12 N의 하중을 가했습니다. CPU 배정도 기준 가압·제하 전체 오차는 가장 세밀한 격자 대비 4.857%와 2.199%입니다. 초기 5 m/s 충돌에서는 탄성 반발 중 재접촉이 격자에 따라 달라져 제하 곡선이 수렴하지 않았습니다.

Python 모델에서 `model.add_curve(1, times, factors)`로 시간별 배율을 정의하고 `model.add_load(nodes, fz=-6., curve_id=1)`로 각 절점에 적용할 수 있습니다. 배율은 표 안에서 선형 보간하며 양 끝을 벗어나면 해당 끝값을 유지합니다. 매 증분 시작 시점의 배율로 절점 외력을 배정도에서 합산한 뒤 적분과 외부 일에 같은 값을 씁니다. 하중이 있으면 장치 합산 배열과 호스트 초기화 배열에 각각 24N바이트가 필요합니다. CPU 실행과 자동 CPU 전환은 사용한 곡선별로 표본당 16바이트도 포함합니다. 비유한 합력이나 일은 상태 코드 10으로 중단합니다. 하중 변화가 빠르면 `dt_max`를 충분히 작게 지정하세요.

TYPE7에서는 거리 기반 이웃 배제, 가변 간격, 솔리드 자기 접촉을 지원하지 않습니다. 이동벽과 `Slide=1`을 쓰는 원본 TRITUBV4도 거부합니다.

### M10.5a 대칭 면 접촉

두 파트가 서로 다른 절점을 사용하면 다음과 같이 양방향 접촉을 지정합니다. `formulation="type24"`는 쉘 꼭짓점을 두께만큼 옮겨 투영하고, `"type25"`는 투영점에서 간격을 보간합니다. 솔리드의 물리 간격은 0입니다.

```python
from miniexp import ContactSurfaceSpec, PenaltyContact

model.add_contact(PenaltyContact(
    surface=ContactSurfaceSpec(part_ids=[2]),
    secondary_surface=ContactSurfaceSpec(part_ids=[1]),
    symmetric=True, formulation="type25", penalty_law="linear",
    friction_coeff=0.15,
))
```

- 단일 면의 자기 접촉은 `secondary_surface`를 빼고 `self_contact=True`로 지정합니다. 절점 그룹을 한 방향으로만 접촉시키려면 `secondary_surface` 대신 `slave_nodes`를 줍니다.
- `/INTER/TYPE24`와 `/INTER/TYPE25`에서 `/SURF/PART/EXT`는 선택한 솔리드의 외피를 추출합니다. `/SURF/SEG`는 입력한 둘레 순서를 유지하므로 솔리드 면의 법선이 바깥쪽을 향해야 합니다. 쉘은 양면 중 한쪽만 사용합니다.
- `Istf=0,2,3,4,5`의 자동 배율은 양수입니다. 대칭 접촉의 `Istf=1`은 음수 `Stfac`의 크기를 배율로 씁니다. 양수 또는 생략한 배율은 거부합니다. TYPE7의 절대 강성 입력과 구별하세요.
- 솔리드 주면과 쉘 종속 절점을 함께 쓸 수 있습니다. 한 표면 안에서 솔리드와 쉘을 섞거나, 서로 일부만 겹치는 두 표면을 지정할 수 없습니다. 접촉 절점에 연결된 1차원 요소나 선택에서 빠진 쉘이 있으면 입력을 거부합니다. 솔리드 내부 면 노출은 지원하지 않습니다. `Idel=2`는 부모가 하나인 쉘 면에만 적용합니다.
- [솔리드의 운동학적 결합](docs/m11.md)을 함께 쓰면 `Irem_i2=0`과 `1` 모두 연결된 절점–면 쌍을 양방향에서 제외합니다. 남은 쌍이 종속 절점에 페널티를 줄 수 있으면 입력을 거부합니다. 회전 결합이나 `Spotflag=25` 결합은 일반 접촉과 함께 쓸 수 없습니다.

[충돌과 접힘 예제](examples/m105a_contact.py) · [등분포 압축](examples/m105a_patch.py) · [Hertz 선접촉](examples/m105a_hertz.py) · [측정값과 네이티브 비교](docs/verification.md)

### M10.5b 쉘 모서리 접촉

두 플랜지의 끝단이 서로 교차하면 끝점이 상대 면에 닿기 전에 두 모서리의 중간이 먼저 만날 수 있습니다. 이때 모서리끼리만 접촉시키려면 `/INTER/TYPE11`을 사용합니다. 다음 예는 작업 단위가 kg·m·s인 모델에서 두 쉘 파트 사이의 접촉 간격을 1 mm로 지정합니다.

```python
from miniexp import ContactSurfaceSpec, EdgeContact

model.add_contact(EdgeContact(
    surface=ContactSurfaceSpec(part_ids=[2]),
    secondary_surface=ContactSurfaceSpec(part_ids=[1]),
    gap_min=0.001, friction_coeff=0.2, friction_form="incremental",
    delete_segments_on_fail=True,
))
```

- Radioss에서는 `/LINE/EDGE`의 제목 다음에 쉘 표면 번호를 나열하고 `/INTER/TYPE11`에 종속선과 주선 번호를 순서대로 지정합니다. 한 선에는 쉘 파트(`/SURF/PART`, `/SURF/PART/EXT`), 쉘 그룹(`/SURF/GRSHEL`), 명시적 면(`/SURF/SEG`) 중 한 방식만 사용합니다. 명시적 면은 부모 쉘이 하나여야 하고 그 둘레를 따라야 합니다. 선택한 표면을 합친 뒤 자유 경계만 추출합니다.
- 종속선 번호는 필수입니다. 주선 번호가 0이거나 종속선과 같으면 자기 접촉입니다. Python에서는 `secondary_surface`를 생략하고 `self_contact=True`를 지정합니다.
- TYPE11은 일정 간격(`Igap=0/1000`)을 사용합니다. `GAPmin=0`이면 양쪽 쉘의 두께와 최소 모서리 길이로 간격을 구합니다. `Istf=0/5`의 `Stfac`는 무차원 배율이고 `Istf=1`에서는 모서리 하나의 강성입니다. `Iform=0/1`은 점성 마찰, `Iform=2`는 증분 마찰입니다. `Irem_gap=0/1`에서는 끝점을 공유하는 쌍을 제외하고, `Inacti=0/1000`에서는 초기 겹침을 유지합니다.
- 끝점을 공유하지 않는 모서리 쌍마다 독립적으로 힘을 계산합니다. 자기 접촉에서도 같은 쌍의 힘은 한 번만 더합니다. 증분 마찰 이력은 종속 모서리당 네 쌍까지 저장합니다.
- `Idel=2`이면 모서리를 공유하는 부모 요소가 하나라도 삭제된 모서리와 그 모서리를 가리키는 마찰 이력을 제거합니다. 처음에 선에 속하지 않았던 내부 모서리는 새로 추가하지 않습니다.
- 특이점 또는 `dtmin` 조건에 걸리면 종속 모서리를 영구 제거합니다. 두 모서리가 모두 종속측이 될 수 있으면 절점 번호에 따라 결과가 달라지지 않도록 둘 다 제거합니다. 실행 중 모서리가 붕괴하거나 접촉 법선을 정할 수 없으면 해석을 중단합니다.
- TYPE19와 솔리드 모서리 선택은 지원하지 않습니다. 한 선에 선택한 쉘 세 개 이상이 같은 모서리를 공유해도 입력을 거부합니다.

[교차 충돌·플랜지·마찰 예제](examples/m105b_edge_contact.py) · [이론 매뉴얼 §17](docs/theory.md) · [시험 결과와 적용 범위](docs/verification.md)

### M10.5c TYPE25 쉘 자유 경계

`/INTER/TYPE25` 첫 카드의 `Iedge=1`은 쉘 면과 자유 모서리의 접촉을 함께 계산합니다. 단일 표면의 자기 접촉이나 서로소인 두 표면을 지정합니다. `Idel=2`이면 두 쉘 중 하나가 삭제될 때 공유 모서리가 자유 경계로 바뀝니다. 마지막 쉘이 삭제되면 해당 모서리의 힘과 마찰 이력이 사라집니다.

```python
from miniexp import ContactSurfaceSpec, PenaltyContact

model.add_contact(PenaltyContact(
    surface=ContactSurfaceSpec(part_ids=[2]),
    secondary_surface=ContactSurfaceSpec(part_ids=[1]),
    symmetric=True, formulation="interpolated_gap_linear", penalty_law="linear",
    edge_mode=1, friction_coeff=0.2, delete_segments_on_fail=True,
))
```

TYPE24·25에서 `Iedge=0/1000`은 기존 면 접촉을 유지합니다. TYPE24의 활성 모서리, TYPE25의 `Iedge=11/13/22`, `Iedge=1`과 절점 그룹의 조합, 기본값 이외의 모서리 각도, `PenaltyContact(edge_contact=True)`는 거부합니다. 솔리드에서는 쉘 모서리가 생기지 않습니다.

두 쉘이 접촉하면 해석 시작 시 연결된 영역과 면 수로 적분 방향을 정합니다. 면 수가 적은 쪽의 각 면에서 상대 영역의 활성 면 중 최대 탄성에너지를 구합니다. 면 수가 같으면 두 방향의 에너지를 평균합니다. 멀리 떨어진 면이 삭제돼도 기존 접촉의 적분 방향과 가중치는 그대로입니다.

평행한 면에서는 회전으로 생기는 거리의 반올림 오차를 감안해 같은 법선을 갖는 최근접점들의 하중을 균등하게 나눕니다. 자유 모서리 쌍이 여럿이면 최단 거리에서 만나는 모든 쌍에 점성 마찰력을 나누어 기록합니다. 절점 입력 순서와 관계없이 한 모서리에 다섯 번째 쌍이 생기면 상태 5로 중단합니다.

휜 사각형은 중심을 잇는 삼각형 네 개로 계산합니다. 공유 변을 포함한 전체 표면의 이동 한계를 별도로 검사하며, 관통을 피할 수 있는 시간 증분을 표현할 수 없으면 중단합니다. 쉘과 솔리드 사이에는 기존 부호 있는 면 투영을 사용합니다. [이론 매뉴얼 §18](docs/theory.md)에서 적분 방식과 적용 한계를 설명합니다.

[교차 충돌·플랜지·재접촉 예제](examples/m105c_type25_edge.py) · [네이티브와 다른 접촉 시각 및 최대력](docs/known_issues.md) · [검증 결과](docs/verification.md)

### M8 트러스·보·스프링 입력

| 요소 카드 | 단면 카드와 별칭 | Python 단면 | 허용 재료 |
|---|---|---|---|
| `/TRUSS` | `/PROP/TYPE2`, `TYPE02`, `TRUS`, `TRUSS` | `TrussProperty` | LAW1, LAW2, PLAS_ZERIL, LAW34/PRONY, LAW36, LAW44 |
| `/BEAM` | `/PROP/TYPE3`, `TYPE03`, `BEAM` | `BeamProperty` | LAW1, LAW2, LAW44 |
| `/SPRING` | `/PROP/TYPE4`, `TYPE04`, `SPRING` | `SpringProperty` | `/PART` 재료 ID 0 |
| `/SPRING` | `/PROP/TYPE13`, `SPR_BEAM` | `SpringBeamProperty` | `/PART` 재료 ID 0 |

- 보는 양의 단면적과 단면 2차 모멘트 `Iyy`, `Izz`, 비틀림 상수 `Ixx`가 필요합니다. `Ishear=0`은 전단 유연성을 포함하며 `Ishear=1`은 이를 생략합니다. 덱에서 `Df`를 비우거나 0으로 쓰면 0.01이 적용됩니다. 양 끝의 회전 자유도를 해제하는 `Wdof`는 0만 허용합니다.
- 보와 TYPE13의 국소 y축은 방향 절점 `N3`로 지정할 수 있습니다. 보에 `(Vx,Vy,Vz)`를 함께 입력하면 이 벡터가 우선합니다. Python에서는 요소별 `orientations`가 단면의 `reference`보다 우선합니다. 방향을 생략하면 전역 Y축을 먼저 사용합니다. 부재축이 전역 Y축과 거의 평행하면 보는 전역 Z축, TYPE13은 전역 X축을 사용합니다. 명시한 방향이 부재축과 거의 평행하거나 두 끝점이 겹치면 오류가 발생합니다.
- TYPE4는 선형 강성·점성 감쇠, 선택적 `H1=0` 힘 곡선과 신장 한계 파단을 지원합니다. TYPE4에는 방향 절점을 지정할 수 없습니다. TYPE13은 국소 x·y·z 병진과 x·y·z 회전에 각각 선형 강성과 감쇠를 지정합니다. 비선형 곡선과 파단 옵션은 TYPE13에서 지원하지 않습니다.

아래 예에서는 질량 2 kg을 두 끝점에 절반씩 배분합니다. 왼쪽 끝을 고정하면 자유단 질량은 1 kg이고, 강성이 100 N/m일 때 고유주기는 약 0.628 s입니다.

```python
from miniexp import Model, OutputRequest, Part, Solver, SpringProperty

model = Model()
left, right = model.add_nodes([[0, 0, 0], [1, 0, 0]])
model.add_property(SpringProperty(prop_id=1, mass=2.0, k=100.0))
model.add_part(Part(part_id=1, name="oscillator", material_id=None, property_id=1))
model.add_elements("spring", 1, [[left, right]])
model.add_bc([left], fix_x=True, fix_y=True, fix_z=True)
model.add_inivel([right], vx=0.1)
model.output = OutputRequest(t_end=1.0, dt_max=0.001)
result = Solver(model).run()
print(result.cell_fields["elongation"], result.cell_fields["axial_force"])
```

네 단면 모두 VTK의 `VTK_LINE`(3)으로 저장합니다. 초기 프레임(`t=0`)은 첫 내력 계산 전에 기록하므로 TYPE4의 힘 곡선에 초기 하중이 있어도 `axial_force`는 0입니다. 첫 가속도 계산에는 초기 하중이 반영됩니다.

[이론 매뉴얼 §13](docs/theory.md)에서 `Ileng`별 입력 단위와 안정 시간 증분을 설명합니다. [해석해 비교](tests/test_m8_bar1d.py)는 스프링 주기에는 0.5%, 트러스 탄성파 속도와 외팔보 1차 고유진동수에는 2% 오차 기준을 적용합니다. [네이티브 대조](tests/test_m8_native.py)는 두 솔버에 같은 덱을 사용합니다.

### M7 검증 및 네이티브 OpenCourant 대조

CPU와 CUDA에서 `float64`와 `float32`로 방향별 항복과 Lankford 비, 재료축 회전, 적층판 강성, 단위 환산 및 파손을 검증했습니다. M7 회귀시험 두 묶음에서 **585건 통과, 실패 0건**을 확인했습니다.

| pytest 범위 | 통과 | 소요 시간 | 경고 |
|---|---:|---:|---|
| `test_m7_*.py` (네이티브 9건 포함) | 299 | 391.70 s | 0 |
| `test_m6_shell4.py`, `test_m65_*.py`, `test_phase_c_infra.py` | 286 | 102.68 s | `Iplas=0` 기본값 안내 33건 |

- LAW43 급연화 시험에서 `float64`는 첫 근 Δp ≈ 0.002999133183, 등가응력 ≈ 199.971106095 MPa를 재현했습니다. 장치 정밀도에서 절점이 겹치는 표는 패킹 시 거부합니다. 첫 근을 구별할 수 없거나 저장할 이력과 응력이 일치하지 않으면 상태 코드 4로 단면을 원복합니다.
- LAW25 활성 경화 시험은 Pa·MPa·GPa에서 전단응력 109 MPa, 소성일 밀도 0.2476 MPa를 재현했습니다. 전 단면 삭제 시험에서 마지막 구성 일은 비삭제 대조군과 일치했습니다(BT 316.8 J, 절반 면적의 `tri3` 158.4 J).

[`test_m7_native.py`](tests/test_m7_native.py)의 단일 BT 쉘은 왼쪽 변을 고정하고 오른쪽 변에 x방향 초기속도 50 m/s를 줍니다. 두 솔버가 동일한 Starter·Engine 덱을 읽습니다. 표는 마지막 표본에서 OpenCourant 대비 `miniexp`(CPU, `float64`)의 부호 있는 상대 차이(%)입니다. 사이클 수는 OpenCourant / `miniexp` 순서이며, σxx는 Hill의 막 응력 또는 LAW25의 첫 층 응력입니다.

| 법칙 · 방향/적층 | 사이클 | IE (%) | KE (%) | ux (%) | σxx (%) |
|---|---:|---:|---:|---:|---:|
| LAW32 0° | 21 / 34 | +0.0093 | +1.1354 | −0.0126 | +0.0193 |
| LAW32 45° | 21 / 34 | +0.0019 | +1.1759 | −0.0127 | +0.0056 |
| LAW32 90° | 21 / 34 | +0.0391 | +1.0683 | −0.0157 | +0.0178 |
| LAW43 0° | 22 / 34 | +0.0285 | +1.1961 | −0.0130 | +0.0195 |
| LAW43 45° | 22 / 34 | +0.0232 | +1.2370 | −0.0126 | +0.0078 |
| LAW43 90° | 22 / 34 | +0.0135 | +1.1581 | −0.0108 | +0.0217 |
| LAW25 단층 0° | 22 / 30 | +0.0594 | +1.6323 | −0.0539 | −0.0436 |
| LAW25 [0/90/90/0] | 22 / 30 | +0.1326 | +0.9429 | −0.0518 | −0.0408 |
| LAW25 [0/90/90/0] 파단 | 22 / 30 | −3.8165 | +1.4456 | +0.1814 | −75.3041 |

비파단 8건은 IE·변위·응력을 각각 1% 이내로 확인합니다. KE는 스태거드 반스텝 속도 때문에 $O(\Delta t)$ 차이가 있어 참고값으로 제시합니다. 파단 사례는 바깥 두 층의 파단과 잔류응력 감소를 확인하며, 안쪽 층 응력과 변위에만 1% 기준을 적용합니다.

**LAW25 파단 시간 증분 연구** — 동일한 `failure` 덱에서 종료 시간 9.742236 µs를 유지하고 `/DT` 계수를 0.025 → 0.0125 → 0.00625 → 0.003125로 줄였습니다. IE 차이는 −3.8165% → −1.2359% → −0.2607% → −0.2704%였습니다. 파단 후 매 사이클 응력에 0.8을 곱하므로 사이클 수가 다른 두 해석의 잔류응력은 직접 일치하지 않습니다. 마지막 두 단계에서 IE 차이도 단조 감소하지 않았습니다. [이론 매뉴얼 §12](docs/theory.md)에서 적분법과 파손 규약을 설명합니다.

### M6 / M6.5 쉘 검증 요약 (`float64` / `float32`, CPU + CUDA)

| 검증 항목 | 결과 | 비고 |
|---|---|---|
| BT `shell4` 외팔보 동적 처짐 & 1차 고유진동수 | `w_mean 4.12%`, `w_peak/2 2.26%`, `f1 4.84%` | `cpu`/`cuda:0`, `f64`/`f32` 모두 5% 이내 |
| `tri3` / QEPH 외팔보 (`f64`, `cpu`/`cuda:0`) | `tri3`: `w 3.035%`, `f1 3.652%`, `HG/IE=0` / `qeph`: `w 3.075%`, `f1 3.669%`, `HG/IE=3.4e-29` | 5% 이내 일치 |
| 왜곡 4요소 막 패치 테스트 (`uniaxial`/`shear`) | 불변량·$\sigma_{zz}$ `< 1e-11` | `e_mid -> e_cur` 잔류력 `< 1e-6` |
| `tri3` 자유 정삼각형 안정성 (`cfl=0.9`) & 순환 번호 불변 | `dt=12.5634 µs`, `E_final/E0=1.0075`, `σxy=-1.91e-7 Pa` | 60개 무작위 고유치 검증 |
| QEPH 완전소성 전역 항복 / 속도 의존 `B=0` / ZA 단위 불변 | `0.04615385 J`, `HG=0`, `0.00247005633 J` (4단위계 동일) | `cpu`/`cuda:0`, `f64`/`f32` PASS |
| `LAW2` 탄소성 굽힘 & 부분 IP 파손 래치 / 원자적 원복 | 파손 외곽 IP 응력 `0.0`, 실패 시 `0/9`행 변경 | `n_ipts=5..9`, `cpu`/`cuda:0` PASS |
| `.rad` 단위 불변성 (`tri3`/`qeph`, `f64`) | `tri3 4.57e-13`, `qeph 1.89e-13` | `/INIVEL/TRA`+`ROT` 동시 보존 확인 |
| 네이티브 OpenCourant `/SHELL` BT (`Ishell=1`, `N=5`) | `IE 3.6221%`, `KE/E0 2.4944%`, `tip_z 0.4682%` | 허용치 5% 이내 PASS |
| 네이티브 OpenCourant `/SH3N` (`Ish3n=2`, `N=5`, `ν=0.3`) | `IE 0.9296%`, `KE/E0 0.6822%`, `tip_z 0.0600%` | 허용치 5% 이내 PASS |
| 네이티브 OpenCourant `/SHELL` QEPH (`Ishell=24`, `ν=0.0` / `0.3`) | `ν=0`: `IE 0.4577% / tip_z 0.0241%` / `ν=0.3`: `IE 0.2667% / tip_z 0.0032%` | `Dn=0.015` 반영, PASS |

### M5 비선형 물성 네이티브 OpenCourant 교차검증 요약 (`float64` / `float32`, CPU + CUDA)

| 물성 | 자동 테스트 | 네이티브 OpenCourant 대조 | 비고 |
|---|---|---|---|
| `LAW34` (Boltzmann) | `27/27` (`f32` `phi1` 가드 포함) | `IE 0.3557% / KE 0.1631%` | 허용치 1% 이내 PASS |
| `/MAT/LAW1 + /VISC/PRONY` | 다항 전단·체적 이완 | `KE 0.2668%` | OC는 `SV1..SV6` 점성일을 IE에서 제외 |
| `LAW70` (`iflag=0`) | `23/23` (`iflag=0..4`) | `IE 0.6070% / KE 0.3515%` | `0–10%` 비선형 구간 (OC `SMALL_STRAIN`) |
| `LAW70` (`iflag=4`) | 이력 제하 (`Hys=0.3, Shape=2.0`) | `IE 0.4450% / KE 0.2644%` | `0–10%` 비선형 구간 |
| `LAW42` (Ogden / Mooney-Rivlin) | `16/16` (`λ=3.0` 단축/이축 `< 1%`) | `IE 0.1984% / KE 0.6024%` | 90° 회전 `cpu`/`cuda:0` 16자리 동일 |

### M4 `tet4` 검증 요약 (`float64` / `float32`, CPU + CUDA, `549` tests)

| 검증 항목 | 결과 | 비고 |
|---|---|---|
| 왜곡 48-tet 패치 테스트 | `max_err=7.25e-6`, `spread=6.66e-16` (`f64` CPU) / `1.22e-15` (CUDA) | 내부 절점 잔류력 `~1.6e-16`, `HG=0` |
| 강체 평행이동 / 회전 객관성 | 평행이동 응력 `0.0` (`f32`), 회전 오차 `2.13e-16` (CPU) / `2.47e-14` (CUDA) | 상대속도 구배 `v_a - v0` 적용 |
| 1D 탄성파 속도 | `5016.62 m/s` vs 이론 `5063.70 m/s` (`0.93%`) | CPU·CUDA 일치 (기준 ±2%) |
| 정합 Taylor bar `1/1/12` (216 tet4) | `tet4`: `dL=13.703 mm`, `dR=2.177 mm` vs `hex8`: `dL=14.497 mm`, `dR=2.271 mm` | 비정합면 `0`, `HG=0.0 J` |
| 정합 Taylor bar `3/3/48` (7,776 tet4) | `tet4`: `dL=13.560 mm`, `dR=4.681 mm` vs `hex8`: `dL=13.272 mm`, `dR=5.516 mm` | 반경 팽창 `-15.1%` 억제 (축방향 순서는 격자 의존) |
| 네이티브 OpenCourant `/TETRA4` (`Itetra4=1000`) | 인장 `IE 0.009% / KE 0.183%` (`192` 사이클) / 압축 `IE 0.009% / KE 0.212%` (`181` 사이클) | 초기 `KE` 대비, 허용치 1% 이내 PASS |
| CPU/CUDA 삭제 임계값 스윕 (`7,161`건 `f32`, 고정 지수) | 불일치 **`0`건** | 비선형 `pow`/`log` `f32` 1-ULP 차이는 [known_issues.md](docs/known_issues.md) 참조 |

### M3 OpenCourant 교차검증 요약 (6개 케이스, `float64`, `436/436` pytest 통과)

| 케이스 | 내부에너지(IE) 차이 | 평균 공칭응력 차이 | 비고 |
|---|---:|---:|---|
| `LAW36` | `0.010%` | `0.158%` | 허용치 2% 이내 PASS |
| `LAW36_softening` | `0.148%` | `0.268%` | 양쪽 요소 삭제(eroded) 일치 |
| `LAW44` | `0.025%` | `0.333%` | 허용치 2% 이내 PASS |
| `PLAS_ZERIL (C4=0)` | `0.024%` | `0.271%` | 허용치 2% 이내 PASS |
| `LAW2 + JOHNSON` | `0.036%` | `0.097%` | 파손 개시 차이 `1.775%`, 양쪽 삭제 일치 |
| `LAW2_cap (ICC=1)` | `0.010%` | `0.359%` | 허용치 2% 이내 PASS |

### Taylor bar 이중 검증 요약 (`float64`)

| 검증 트랙 | 모델 / 조건 | `dL` (mm) | `dR` (mm) | 에너지 비 / 수지 | HG 비율 | 판정 |
|---|---|---:|---:|---:|---:|---|
| **OpenCourant 동일 덱 회귀** | 1,296 O-grid, `/RWALL/PLANE`, 무수정 `.rad` (`miniexp` `Isolid=24` FB 근사) | `13.272` | `5.516` (`max`) | `E_ratio=0.98838` / `bal_ratio=1.00009` (`W_rwall_n=-0.6970 J`) | `4.776%` | OpenCourant 대비 `dL 0.99%`, `dR 0.60%` (±2% PASS) |
| **OpenCourant 기준 (네이티브)** | 동일 1,296 O-grid, `Isolid=24` (HEPH) | `13.405` | `5.483` (`max`) | `E_ratio≈1.002` | `0.0%` | 회귀 기준 (`NORMAL TERMINATION`, `t_anim=8.000e-5 s`) |
| **OpenCourant 참고 (외부 전용)** | 동일 1,296 O-grid, `Isolid=14` (HA8 8점 완전적분, **`miniexp` 미지원**) | `13.498` | `5.470` (`max`) | `E_ratio≈1.002` | `0.0%` | 참고 관측치 |
| **Abaqus 1.3.10 동일 조건 대조** | 2,700 원형 O-grid, `z=0` 축방향 고정 + `z>0` 초기속도 | `13.180008` (`center`) | `4.867012` (`node91`) / `5.270155` (`max`) | `E_ratio=0.999757` | `4.931%` | 원안 대비 `dL +0.000008 mm`(미세 초과), `dR -11.83%`(미충족; hourglass 정식화 차이 가능성, 튜닝 없이 투명 보고) |
| **프로젝트 원안 (Issue #1 §6.1)** | 2,700요소, `z=0` 축방향 고정, node-91 `y`변위 | `13.10–13.18` | `5.52–6.06` | `0.95–1.02` | — | 프로젝트 초기 목표 범위 |
| **[Abaqus 2026 표 2](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-rodimpact.htm)** | C3D8R 6개 조건, 질량 스케일링 포함 | `13.08–13.19` | `5.665–5.741` | — | — | 공개 결과의 범위 (단축량은 절댓값) |
