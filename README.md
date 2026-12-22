# mini-explicit (`miniexp`)

Python + NVIDIA Warp 기반의 경량 범용 explicit FEM 솔버입니다.  
예제 특화 코드가 아니라, 입력 파일(`.rad` / 추후 `.k`)이나 범용 `Model` API로 격자·물성·요소·접촉을 바꿔 실행할 수 있는 읽기 쉬운 구조를 목표로 합니다.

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

## 지원 범위 및 한계 (Phase 1 / M0–M2)

- **단위계 (`/BEGIN`)**: SI `(kg, m, s)`만 지원하며 입력 단위와 작업 단위가 일치해야 합니다(비-SI 단위 자동 환산은 향후 요구사항으로 분리, 현재는 `ValueError`로 명시 거부).
- **`/PROP/SOLID` 요소 옵션**:
  - `Isolid=1` (1점 감차적분 + 점성형 FB hourglass)
  - `Isolid=24` (`miniexp`의 1점 적분 + **combined FB 점성/강성 hourglass 근사**로 매핑 — 진성 Radioss HEPH 정식화가 아니며, 진성 HEPH는 Phase 5 이후 선택 과제로 분리)
  - `Isolid=14` (HA8 8점 완전적분)는 **지원하지 않으며** 리더에서 명시적으로 거부합니다. 아래 비교표의 `Isolid=14` 수치는 외부 네이티브 OpenCourant 참고 관측치입니다.
  - `Ismstr`은 `0`/`2`(대변형)만 허용하며 `Iale`, `Icpre`, `Itetra10`, `Inpts`, `Itetra4`, `Iframe`, `Dn`, 추가 카드(4번째 이상)는 거부합니다.
- **엔진 키워드 (엄격 허용 목록)**: `/RUN`, `/ANIM/DT`, `/TFILE`, `/DT`(`Tmin=0`만 허용, `/DT/*` 서브타입 거부), `/PRINT`(콘솔 출력 빈도 전용), `/END`. 미지원 키워드는 `ValueError`로 거부합니다.
- **강체벽 (`/RWALL/PLANE`)**: 수직 충격 소산(`rwall_normal_work`), 마찰 소산(`rwall_friction_work`), 벽별 반력 충격량(`rwall_impulses`)을 `float64` `energy_buf`에 별도 기록합니다. 다중 비직교 강체벽이 동일 슬레이브 절점을 공유할 경우 순차 Gauss-Seidel 투영으로 순서 의존성이 있습니다.
- **종료 상태 및 CLI**: `status_code`로 정상 완료(`0`), 반전/파손(`1`), `dt` 붕괴(`2`), `max_cycles` 조기 종료(`3`)를 구분하며 `examples/run_solver.py`는 미완료·실패 시 비영 종료코드를 반환합니다.

## 마일스톤 현황

상세 개발 명세는 [PLAN.md](PLAN.md) (GitHub Issue #1)를 참조하세요.

- [x] Phase 0: 환경 구축, OpenCourant 참조 클론, Warp 1.20.1+cu12 API 검증
- [x] **M0**: 코어 뼈대 (`Model`, leapfrog 루프, 집중 질량, VTK/에너지 이력, 정밀도 전환)
- [x] **M1**: `hex8` (uniform-strain 1점 적분 + Hughes-Winget Jaumann + combined FB hourglass), `LAW1`, `LAW2`, 강체벽, Taylor bar 검증 (OpenCourant 동일 덱 회귀 + Abaqus 1.3.10 2,700요소 대조)
- [x] **M2**: 엄격한 Radioss `.rad` 리더 최소판 (`Isolid=1, 24` 지원, SI 전용) 및 네이티브 OpenCourant 무수정 동일 덱 교차검증 (외부 참고: OpenCourant `Isolid=14`)
- [ ] **M3–M13**: Phase 2~5 순차 진행

### Taylor bar 이중 검증 요약 (`float64`)

| 검증 트랙 | 모델 / 조건 | `dL` (mm) | `dR` (mm) | 에너지 비 / 수지 | HG 비율 | 판정 |
|---|---|---:|---:|---:|---:|---|
| **OpenCourant 동일 덱 회귀** | 1,296 O-grid, `/RWALL/PLANE`, 무수정 `.rad` (`miniexp` `Isolid=24` FB 근사) | `13.272` | `5.516` (`max`) | `E_ratio=0.98838` / `bal_ratio=1.00009` (`W_rwall_n=-0.6970 J`) | `4.776%` | OpenCourant 대비 `dL 0.99%`, `dR 0.60%` (±2% PASS) |
| **OpenCourant 기준 (네이티브)** | 동일 1,296 O-grid, `Isolid=24` (HEPH) | `13.405` | `5.483` (`max`) | `E_ratio≈1.002` | `0.0%` | 회귀 기준 (`NORMAL TERMINATION`, `t_anim=8.000e-5 s`) |
| **OpenCourant 참고 (외부 전용)** | 동일 1,296 O-grid, `Isolid=14` (HA8 8점 완전적분, **`miniexp` 미지원**) | `13.498` | `5.470` (`max`) | `E_ratio≈1.002` | `0.0%` | 참고 관측치 |
| **Abaqus 1.3.10 동일 조건 대조** | 2,700 원형 O-grid, `z=0` 축방향 고정 + `z>0` 초기속도 | `13.180008` (`center`) | `4.867012` (`node91`) / `5.270155` (`max`) | `E_ratio=0.999757` | `4.931%` | 원안 대비 `dL +0.000008 mm`(미세 초과), `dR -11.83%`(미충족; hourglass 정식화 차이 가능성, 튜닝 없이 투명 보고) |
| **Issue #1 §6.1 / Abaqus 원안** | 2,700 C3D8R, `z=0` 고정, node-91 `y`변위 | `13.10–13.18` | `5.52–6.06` | `0.95–1.02` | — | 원안 기준 범위 |
