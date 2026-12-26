# `mini-explicit` 아키텍처 가이드 (Architecture Manual)

> 본 문서는 새로운 구성 방정식·파손 기준·요소 정식화·입력 키워드를 안전하게 확장하려는 개발자 및 LLM 기여자를 위한 설계 지침입니다. 규범적 계약의 원본은 저장소 루트의 [AGENTS.md](../AGENTS.md)입니다.

## 1. 단방향 계층 구조와 두 가지 성능 불변식

![단방향 계층 아키텍처](figures/architecture_layers.svg)

`miniexp/`는 아래 의존 방향을 **AST 테스트(`tests/test_phase_c_infra.py`)로 강제**합니다.

```text
precision.py
  -> model/              (순수 Python + NumPy IR & EnergyHistory; Warp 임포트 금지)
    -> materials/        (구성 방정식 & 조합 가능 파손 스펙)
      -> elements/       (요소 정식화 & 무상태 블록 핸들러)
        -> contact/      (강체벽, 향후 penalty/self/tied 접촉)
          -> resources.py (Warp-free 바이트 추정 + 실시간 VRAM/RAM 실행 계획)
            -> solver.py (RESOL 시간적분 & OutputSink 프로토콜; io 임포트 0건)
              -> io/     (VtkWriter, units.py, Radioss/LS-DYNA 리더)
```

### 반드시 유지해야 하는 성능 불변식
1. **디바이스 상주 핫 루프**: 매 사이클 Host↔Device 전송은 스칼라 `dt_min_buf[0]` 및 `status_buf[4]`로 제한합니다.
2. **요소 커널 내 무분기 실행**: `(elem_type, law_type, failure_type, precision)` 단위로 `ElementBlock`을 묶고, Warp 클로저 캡처 + `functools.lru_cache`로 특화합니다.
3. **Warp 모듈 제약**: `@wp.kernel`, `@wp.func`, `@wp.struct`가 있는 파일에는 절대 `from __future__ import annotations`를 쓰지 않습니다.

---

## 2. 모듈 맵 및 메모리 설계

- **`miniexp/model/`**: `core.py`(`Model`), `materials.py`(재료·커브·파손 IR + **단일 진실 공급원** `resolve_state_cols()`·`estimate_material_table_bytes()`), `entities.py`(`Property`/`SolidProperty`/`ShellProperty`, `ROTATIONAL_ELEM_TYPES={"shell4","tri3"}`, `shell_hourglass_columns`, `ElementBlock(formulation=...)`, `max_shell_ipts`, BC/하중/강체벽, 비파괴 `InitialVelocity.set_trans`/`set_rot`), `history.py`(`EnergyRecord`/`EnergyHistory`). Warp 없이 임포트 가능.
- **`miniexp/materials/`**: `base.py`(`MaterialLawSpec` + 선택적 `@wp.func` `yield_stress`/`hardening_modulus`, `make_j2_yield_stress`/`make_j2_hardening`), `return_mapping.py`(단위 불변 J2 허용오차 `tol = nr_tol * s_eq`), 구성 방정식(`law01`, `law02_jc`, `law02_za`, `law34`, `law36`, `law42`, `law44`, `law70`), `failure.py`.
- **`miniexp/_solver_kernels.py` / `miniexp/solver.py`**: 순수 Warp 절점 커널(`@wp.kernel`, 병진 + M6 6-DOF 회전 6개 커널)과 호스트 `RESOL` 루프 오케스트레이션을 물리 분리했습니다. `solver.py`는 `@wp.*` 데코레이터 0개를 유지하며 `has_rotational_dofs`일 때만 `omega`/`alpha`/`moment`/`rot_mass`를 지연 할당하고, `OutputSink` 프로토콜(`write_frame`, `finalize`)로 `solver -> io` 역방향 의존을 완전히 제거했습니다.
- **`miniexp/elements/` (커널/호스트 분리)**:
  - 호스트 전용(`@wp.*` 0개): `__init__.py`(`ElementHandler` 프로토콜 — 6-DOF 선택 인자), `_common.py`(공통 패킹·추정·`init_geom` 런처·응력 추출, `searchsorted` fail-fast), `hex8.py`, `tet4.py`, `shell4.py`(공통 `_ShellHandler` 기반 BT `Ishell=1` / QEPH `Ishell=24` 디스패치), `tri3.py`(`Tri3Handler`, `Ish3n=1/2`).
  - 순수 Warp 커널 전용(`fuse_fp: False`): `_kernel_common.py`(`make_material_dispatch`), `_hex8_kernels.py`, `_tet4_kernels.py`, `_shell_common.py`(Gauss-Legendre `1..9`, `Shell4PropParams`, 정밀도별 평면응력 secant), `_shell_section.py`(원자적 `History` 스냅샷/원복, `N=1` 막 전용 처리, `H/(H+E)` 접선계수·라이브 파이버 집계), `_shell4_kernels.py`(BT 4절점 쉘), `_shell4_qeph_kernels.py`(QEPH `Ishell=24` 무차원 스핀 투영 + 12열 물리적/점성 안정화), `_tri3_kernels.py`(C0 `/SH3N`, 극회전 응력 이송, 연성 안정시간 상한).
  - 호스트 코드 수정 시 CUDA PTX 캐시가 무효화되지 않습니다(AST 테스트로 강제).
- **`miniexp/resources.py`**: 모델 바이트 추정(`estimate_model_memory`)과 OS 가용 RAM 조회(`query_host_memory`)는 Warp 없이 동작합니다. `_default_block_bytes`와 요소 핸들러는 `model.materials.estimate_material_table_bytes()`를 공유합니다.
  - **정밀도 비타협 원칙**: `device="auto"`에서 VRAM이 부족하면 `float64`를 유지한 채 CPU RAM으로 폴백하며(`ResourceWarning`), 명시적 `device="cuda:0"` 지정 시에는 즉시 `MemoryError`를 발생시킵니다.
- **`miniexp/io/rad/`**: `cards.py`, `starter.py`(카드 파서), `properties.py`(`/PROP/SOLID`, `/PROP/SHELL` 분리 파서 — `Ishell=1/24`, `Ish3n=1/2`, QEPH `Dn=0.015`, `Iplas=0` 경고 / `Iplas=2` 거부), `resolve.py`(전역 참조 해결 & 단위 변환 — 모든 `Pending`은 스케일 전 해결 불변식), `materials.py`(탄성·금속 J2 소성), `materials_nonlinear.py`(M5 `LAW34`/`PRONY`/`LAW70`/`LAW42`/`FAIL/JOHNSON`), `engine.py`.
- **`miniexp/io/units.py`**: 상용 OpenRadioss/LS-DYNA 단위계 환산표(`unit_code.F` 접두사 + `t`/`tonne`/`in`/`ft`). 모호한 토큰(`ton`, `KG`)은 `ValueError`로 명시 거부합니다.

---

## 3. 30줄 확장 레시피 (Extension Recipes)

### 3.1 새 구성 방정식 추가
1. `miniexp/model/materials.py`에 `@dataclass class MyMaterial(Material)` 추가 (`law_type = "lawXX_name"`), `LAW_STATE_COLS`·`LAW_PLASTIC_STATE_COLS`(소성 시 `3`, 비소성 `0`) 등록 및 보조 테이블이 있으면 `estimate_material_table_bytes()`에 추가.
2. `miniexp/materials/lawXX_name.py`에 `make_lawXX_spec(prec: Precision) -> MaterialLawSpec` 구현 (`@functools.lru_cache(maxsize=4)`). J2 탄소성이라면 `make_j2_update(prec, Params, eval_yield)`를 재사용하고 `n_plastic_state=3`을 명시합니다.
3. `miniexp/materials/__init__.py`의 레지스트리에 등록하면 모든 기존 요소 핸들러·파손 기준과 자동 조합됩니다. (`_common.py` / `resources.py` / `hex8.py` / `tet4.py` 수정 불필요!)

### 3.2 새 파손 기준 추가
1. `miniexp/model/materials.py`에 `FailureModel` 하위 데이터클래스 추가, `_validate_failure_state_cols`에 필요 상태 열 수 등록.
2. `miniexp/materials/failure.py`에 `FailureLawSpec` 팩토리 작성 후 `FAILURE_FACTORIES`에 등록.

### 3.3 새 요소 패밀리 추가 (예: M4 `tet4`, M6 `shell4`)
1. `miniexp/elements/<elem>.py`에 `ElementHandler` 프로토콜 구현:
   - 클래스 속성: `elem_type`, `nodes_per_elem`, `has_rotational_dofs`
   - 메서드: `estimate_block_bytes`, `init_block`(무상태 유지!), `assemble_mass`, `reassemble_active_mass`, `launch_internal_forces`, `extract_cell_fields`
2. `miniexp/elements/__init__.py`의 `_load_default_handlers()`에 등록.
3. `miniexp/io/vtk.py`의 `VTK_CELL_TYPES`에 VTK 셀 타입 코드 확인(이미 `tet4: 10`, `shell4: 9`, `tri3: 5`, `hex8: 12` 준비됨).

### 3.4 새 Radioss `.rad` 키워드 추가
1. 모든 행 파싱은 반드시 `miniexp/io/rad/cards.py`의 `_parse_row_floats`, `_parse_row_ints`, `_parse_mixed_row`만 사용합니다.
2. 미지원 옵션·플래그는 침묵 무시하지 말고 즉시 `ValueError`로 거부합니다.
3. 단위 환산이 필요한 물성/하중은 `miniexp/io/rad/starter.py`의 `_apply_unit_scale()`에 추가합니다.

---

## 4. 품질 검증 및 멀티에이전트 워크플로

- 전체 테스트: `.venv\Scripts\python.exe -m pytest -v -s tests/`
- 스케일링 벤치마크: `.venv\Scripts\python.exe examples\bench_scaling.py --sizes 200,1000 --cycles 40`
- 매뉴얼 빌드: `.venv\Scripts\python.exe docs\build_manual.py`
- 이식형 아키텍처 자문관: `.agents/agents/fem-architecture-advisor/` (Antigravity `Gemini Carbon High`) 및 `.codex/agents/fem_architecture_advisor.toml` (Codex `gpt-6.3-astra xhigh`).
- **원격 OpenClaw 연동 메모 (선택)**: 로컬 Windows 노드(`home-pc`)가 원격 OpenClaw 게이트웨이에 연결되어 있을 때, CLI 설정에 `gateway.mode=remote`, `gateway.remote.url=ws://<HOST>:18789`, `gateway.remote.token=<TOKEN>`을 한 번 등록하면 `openclaw agent` 및 `openclaw health`로 원격 비서(영구 메모리·텔레그램 허브)와 연결할 수 있습니다. (토큰·인증 정보는 절대 저장소에 커밋하지 않습니다.)
