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

## 마일스톤 현황

상세 개발 명세는 [PLAN.md](PLAN.md) (GitHub Issue #1)를 참조하세요.

- [x] Phase 0: 환경 구축, OpenCourant 참조 클론, Warp 1.20.1+cu12 API 검증
- [x] **M0**: 코어 뼈대 (`Model`, leapfrog 루프, 집중 질량, VTK/에너지 이력, 정밀도 전환)
- [x] **M1**: `hex8` (uniform-strain 1점 적분 + Hughes-Winget Jaumann + FB hourglass), `LAW1`, `LAW2`, 강체벽, Taylor bar 검증
- [x] **M2**: Radioss `.rad` 리더 최소판 및 OpenCourant 네이티브 실행 비교 (`Isolid=24`/`Isolid=14`)
- [ ] **M3–M13**: Phase 2~5 순차 진행
